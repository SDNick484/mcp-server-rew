"""The apply workflow and the `apply` command: a round optimized from room-simulator responses, written to the fake
`minidsp` CLI."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest

from fake_minidsp import FakeDevice
from fake_room import config_dict, config_toml, make_backend
from rew_subopt import config
from rew_subopt.cli import main
from rew_subopt.config import Config, parse_config
from rew_subopt.dsp.base import DeviceLimits, DspState, neutral
from rew_subopt.dsp.minidsp import DspStateUnknown, MinidspBackend, record_current_state
from rew_subopt.errors import DspError
from rew_subopt.grid import log_grid
from rew_subopt.session import Session, create_session, open_session
from rew_subopt.sim import small_room
from rew_subopt.workflow.apply import (
    ApplyRefused,
    apply,
    last_applied,
    propose_apply,
    write_log,
)
from rew_subopt.workflow.optimize import optimize_round

TINY = {"solver_popsize": 4, "solver_maxiter": 12, "per_sub_peq_bands": 2}
TINY_TOML = "[optimize]\nsolver_popsize = 4\nsolver_maxiter = 12\nper_sub_peq_bands = 2\n"
WIDE = log_grid((10.0, 200.0))


def make_config(binary: Path | str = "minidsp", **optimize: Any) -> Config:
    raw = config_dict(binary)
    raw["optimize"] = {**TINY, **optimize}
    return parse_config(raw)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture
def fake(tmp_path: Path) -> FakeDevice:
    return FakeDevice(tmp_path)


@pytest.fixture
def cfg(fake: FakeDevice) -> Config:
    return make_config(fake.binary)


def optimized_session(cfg: Config, name: str = "s1") -> Session:
    """A session whose round 1 holds simulator responses stored the way `measure` stores them, optimized."""
    scenario = small_room()
    s = create_session(name, cfg)
    s.set_seats(list(scenario.seats))
    s.new_round("A front left, B rear")
    for k, seat in enumerate(scenario.seats, start=1):
        for sub, label in (("Sub A", "A"), ("Sub B", "B")):
            r = scenario.response(sub, seat, WIDE)
            s.save_derived(1, f"seat{k}_sub{label}", {"frequencies": r.frequencies, "response": r.values})
    optimize_round(s, 1)
    return s


@pytest.fixture
def session(data: Path, cfg: Config) -> Session:
    return optimized_session(cfg)


@pytest.fixture
def dsp(fake: FakeDevice, tmp_path: Path, session: Session) -> MinidspBackend:
    b = make_backend(fake, tmp_path, tmp_path / "default_backups")
    record_current_state(b, neutral(b.labels, b.limits))
    fake.clear_log()
    return b


def backups(session: Session) -> list[Path]:
    return sorted(session.dsp_backup_dir().glob("*.json"))


# --- propose -----------------------------------------------------------------------------------------------------


def test_propose_shows_the_diff_and_writes_nothing(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    p = propose_apply(session, 1, dsp, cfg=make_config(fake.binary))
    assert p.applicable and p.problems == ()
    assert p.current == dsp.prepare(neutral(["A", "B"], DeviceLimits()))
    assert fake.writes() == [] and backups(session) == []
    # Structured and text forms list the same settings, and each change is one the target makes.
    assert len(p.changes) == len(p.lines) > 0
    for c, line in zip(p.changes, p.lines, strict=True):
        assert line.startswith(f"{c.where} {c.setting}: ") and line.endswith(f"-> {c.proposed}")
        assert c.current is not None and c.current != c.proposed
    assert any(c.setting == "gain" for c in p.changes)
    # Every PEQ slot is filled; unused ones are bypassed.
    for o in p.target.outputs.values():
        assert len(o.peq) == DeviceLimits().peq_bands_per_output and o.peq[-1].bypass
    d = json.loads(json.dumps(p.to_dict()))
    assert d["applicable"] is True and d["current_known"] is True and len(d["changes"]) == len(p.changes)


def test_propose_with_unknown_current_state(session: Session, fake: FakeDevice, tmp_path: Path) -> None:
    b = make_backend(fake, tmp_path, tmp_path / "b")  # no record of what the device holds
    p = propose_apply(session, 1, b, cfg=make_config(fake.binary))
    assert p.current is None and "record-only" in (p.current_note or "")
    assert all(c.current is None for c in p.changes) and all("? -> " in line for line in p.lines)
    # Applying is refused by the backend before any backup or write; nothing is logged.
    with pytest.raises(DspStateUnknown):
        apply(session, 1, b, cfg=make_config(fake.binary), confirm=True)
    assert fake.writes() == [] and backups(session) == [] and write_log(session) == []


# --- apply -------------------------------------------------------------------------------------------------------


def test_no_write_without_confirm(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    with pytest.raises(ApplyRefused, match="confirm"):
        apply(session, 1, dsp, cfg=make_config(fake.binary), confirm=False)
    assert fake.log() == []  # the device was not even asked
    assert backups(session) == [] and write_log(session) == []


def test_apply_writes_backs_up_first_reads_back_and_logs(
    session: Session, fake: FakeDevice, dsp: MinidspBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = make_config(fake.binary)
    before = dsp.read_state()
    proposal = propose_apply(session, 1, dsp, cfg=cfg)
    seen: list[list[Path]] = []
    real_write = dsp._write

    def spy(cmds: Any) -> None:
        seen.append(backups(session))  # what was on disk when the commands went out
        real_write(cmds)

    monkeypatch.setattr(dsp, "_write", spy)
    summary = apply(session, 1, dsp, cfg=cfg, confirm=True)

    assert len(seen) == 1 and seen[0] == [summary.backup]  # the backup existed before the write
    assert summary.backup.parent == session.dsp_backup_dir()
    saved = json.loads(summary.backup.read_text())
    assert DspState.from_dict(saved["state"]) == before
    assert dsp.read_state() == proposal.target  # read back
    assert fake.writes()  # and the device was written
    # The write is logged: what, when, and the backup.
    (entry,) = write_log(session)
    assert entry["action"] == "apply" and entry["round"] == 1 and entry["outcome"] == "ok"
    assert entry["backup"] == str(summary.backup) and entry["time_utc"] == summary.applied_utc
    assert DspState.from_dict(entry["state"]) == proposal.target
    assert entry["input_hash"] == json.loads((session.round_dir(1) / "result.json").read_text())["input_hash"]
    assert last_applied(session, 1) == entry and last_applied(session, 2) is None
    assert summary.log == session.root / "dsp_writes.jsonl"
    assert json.loads(json.dumps(summary.to_dict()))["backup"] == str(summary.backup)


def test_read_back_mismatch_raises_with_the_backup_path(
    session: Session, fake: FakeDevice, dsp: MinidspBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = make_config(fake.binary)
    held = dsp.read_state()
    monkeypatch.setattr(dsp, "read_state", lambda: held)  # the backend keeps reporting the old state
    with pytest.raises(DspError, match="not the ones written") as exc:
        apply(session, 1, dsp, cfg=cfg, confirm=True)
    (backup,) = backups(session)
    assert str(backup) in str(exc.value) and f"rew-subopt restore {backup}" in str(exc.value)
    (entry,) = write_log(session)
    assert entry["outcome"].startswith("failed: ") and entry["backup"] == str(backup)
    assert last_applied(session) is None


def test_failed_write_check_names_the_backup_and_is_logged(
    session: Session, fake: FakeDevice, dsp: MinidspBackend
) -> None:
    fake.set(after_write_master={"preset": 1})  # the backend's own post-write check fails
    with pytest.raises(DspError, match="did not complete") as exc:
        apply(session, 1, dsp, cfg=make_config(fake.binary), confirm=True)
    (backup,) = backups(session)
    assert str(backup) in str(exc.value)
    (entry,) = write_log(session)
    assert entry["outcome"].startswith("failed: ") and entry["backup"] == str(backup)


def test_a_nak_names_the_backup(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    fake.set(fail_on="delay")
    with pytest.raises(DspError) as exc:
        apply(session, 1, dsp, cfg=make_config(fake.binary), confirm=True)
    (backup,) = backups(session)
    assert str(backup) in str(exc.value)


def test_refuses_when_the_config_changed(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    changed = make_config(fake.binary, max_cut_db=10.0)
    p = propose_apply(session, 1, dsp, cfg=changed)
    assert not p.applicable and "optimize.max_cut_db: 12.0 in the result, 10.0 now" in p.problems[0]
    with pytest.raises(ApplyRefused, match="max_cut_db"):
        apply(session, 1, dsp, cfg=changed, confirm=True)
    assert fake.writes() == [] and backups(session) == [] and write_log(session) == []

    # The verify thresholds are not optimizer settings: changing them does not block an apply.
    assert propose_apply(session, 1, dsp, cfg=make_config(fake.binary, verify_max_db=6.0)).applicable


def test_refuses_when_the_subs_changed(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    raw = config_dict(fake.binary)
    raw["optimize"] = TINY
    raw["dsp"]["outputs"] = {"A": 1, "C": 2}
    p = propose_apply(session, 1, dsp, cfg=parse_config(raw))
    assert any("subs ['A', 'B']" in x and "['A', 'C']" in x for x in p.problems)


def test_refuses_when_the_device_limits_differ(
    session: Session, fake: FakeDevice, dsp: MinidspBackend, tmp_path: Path
) -> None:
    other = dataclasses.replace(DeviceLimits(), max_delay_ms=10.0)
    b = MinidspBackend(
        outputs={"A": 1, "B": 2},
        backup_dir=tmp_path,
        binary=str(fake.binary),
        ledger_path=tmp_path / "ledger.json",
        limits=other,
    )
    with pytest.raises(ApplyRefused, match=r"device limits differ.*limits\.max_delay_ms: 20\.0 in the result, 10\.0"):
        apply(session, 1, b, cfg=make_config(fake.binary), confirm=True)
    assert fake.writes() == []


def test_refuses_a_round_that_is_not_optimized(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    session.new_round("not measured")
    with pytest.raises(ApplyRefused, match="Round 2 has not been optimized"):
        apply(session, 2, dsp, cfg=make_config(fake.binary), confirm=True)
    assert fake.writes() == []


# --- the command -------------------------------------------------------------------------------------------------


@pytest.fixture
def cli(data: Path, fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Session:
    path = tmp_path / "config.toml"
    path.write_text(config_toml(fake.binary) + TINY_TOML)
    monkeypatch.setenv(config.CONFIG_ENV, str(path))
    cfg = config.load_config()
    s = optimized_session(cfg, "cli")
    b = MinidspBackend.from_config(cfg, s.dsp_backup_dir())
    record_current_state(b, neutral(b.labels, b.limits))
    fake.clear_log()
    return s


def test_cli_shows_the_diff_and_stops_on_no(
    cli: Session, fake: FakeDevice, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda msg="": asked.append(msg) or "n")
    assert main(["apply"]) == 1
    out = capsys.readouterr().out
    assert "Changes:" in out and "Nothing changed." in out
    # At least one owned setting is listed with its old and new value; which ones change depends on the optimizer.
    assert re.search(r"^  (Sub [AB]|Input) [^:]+: .+ -> .+$", out, re.M)
    assert len(asked) == 1 and "backup is saved first" in asked[0]
    assert fake.writes() == [] and write_log(open_session("cli")) == []


def test_cli_yes_applies(cli: Session, fake: FakeDevice, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["apply", "--yes"]) == 0
    out = capsys.readouterr().out
    (backup,) = sorted(cli.dsp_backup_dir().glob("*.json"))
    assert f"rew-subopt restore {backup}" in out and "Next: rew-subopt verify" in out
    assert "Rerun Dirac" in out
    assert fake.writes() and last_applied(cli) is not None


def test_cli_refusal_is_an_error(
    cli: Session, fake: FakeDevice, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "config.toml").write_text(
        config_toml(fake.binary) + TINY_TOML.replace("per_sub_peq_bands = 2", "per_sub_peq_bands = 3")
    )
    assert main(["apply", "--yes"]) == 1
    assert "per_sub_peq_bands: 2 in the result, 3 now" in capsys.readouterr().err
    assert fake.writes() == []
