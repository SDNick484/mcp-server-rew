"""The `check` workflow and command against the fake room, the fake `minidsp` CLI, and a fake REW."""

from __future__ import annotations

from pathlib import Path

import pytest

from fake_minidsp import FakeDevice
from fake_room import FakeRew, RoomIO, config_dict, config_toml, make_backend, make_cfg
from rew_subopt import audio, config
from rew_subopt.cli import main
from rew_subopt.commands import check as check_cmd
from rew_subopt.dsp.base import neutral
from rew_subopt.dsp.minidsp import MinidspBackend, record_current_state
from rew_subopt.workflow.check import run_check

DRIFT_S = 2.0


@pytest.fixture
def fake(tmp_path: Path) -> FakeDevice:
    return FakeDevice(tmp_path)


@pytest.fixture
def dsp(fake: FakeDevice, tmp_path: Path) -> MinidspBackend:
    b = make_backend(fake, tmp_path, tmp_path / "backups")
    record_current_state(b, neutral(b.labels, b.limits))
    fake.clear_log()
    return b


def test_everything_ok(fake: FakeDevice, dsp: MinidspBackend) -> None:
    report = run_check(make_cfg(), RoomIO(fake), dsp, FakeRew().client(), drift_s=DRIFT_S)
    assert [(i.name, i.status) for i in report.items] == [
        ("devices", "ok"),
        ("calibration", "ok"),
        ("rew", "ok"),
        ("dsp", "ok"),
        ("drift", "ok"),
    ]
    assert report.ok and report.drift_ppm is not None and abs(report.drift_ppm) < 5
    assert report.limits is not None and report.limits.peq_bands_per_output == 10
    assert "sensitivity -1.25 dB" in report.item("calibration").detail
    assert fake.writes() == []  # check never writes to the miniDSP
    assert report.to_dict()["ok"] is True


def test_rew_down_is_a_warning(fake: FakeDevice, dsp: MinidspBackend) -> None:
    report = run_check(make_cfg(), RoomIO(fake), dsp, FakeRew(down=True).client(), drift_s=DRIFT_S)
    assert report.item("rew").status == "warn" and report.ok


def test_drift_above_the_threshold_warns(fake: FakeDevice, dsp: MinidspBackend) -> None:
    io = RoomIO(fake)
    io.stretch_ppm = 400.0
    report = run_check(make_cfg(), io, dsp, None, drift_s=DRIFT_S)
    item = report.item("drift")
    assert item.status == "warn" and report.ok
    assert report.drift_ppm == pytest.approx(400.0, abs=20.0)


def test_unrecorded_minidsp_fails_naming_record_only(fake: FakeDevice, tmp_path: Path) -> None:
    b = make_backend(fake, tmp_path, tmp_path / "backups")
    report = run_check(make_cfg(), RoomIO(fake), b, None, drift_s=DRIFT_S)
    item = report.item("dsp")
    assert item.status == "fail" and "rew-subopt restore --record-only" in item.detail
    assert not report.ok


def test_missing_devices_and_cal(fake: FakeDevice, dsp: MinidspBackend, tmp_path: Path) -> None:
    raw = config_dict(fake.binary, tmp_path / "missing.txt")
    raw["audio"]["output_device"] = "Nope"
    report = run_check(config.parse_config(raw), RoomIO(fake), dsp, None, drift_s=DRIFT_S)
    assert report.item("devices").status == "fail" and "Nope" in report.item("devices").detail
    assert report.item("drift").status == "fail"
    assert report.item("calibration").status == "fail"
    assert report.item("dsp").status == "ok"
    assert report.item("rew").status == "warn"


def test_cli(
    fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(config_toml(fake.binary))
    monkeypatch.setenv(config.CONFIG_ENV, str(cfg_path))
    io = RoomIO(fake)
    monkeypatch.setattr(audio, "PortAudioIO", lambda: io)
    monkeypatch.setattr(check_cmd, "RewClient", FakeRew(down=True).client)

    assert main(["check", "--drift-seconds", "2"]) == 1  # the miniDSP's settings are not on record yet
    out = capsys.readouterr().out
    assert "[FAIL] dsp:" in out and "restore --record-only" in out and "Not ready" in out

    b = MinidspBackend.from_config(config.load_config(), tmp_path)
    record_current_state(b, neutral(b.labels, b.limits))
    assert main(["check", "--drift-seconds", "2"]) == 0
    out = capsys.readouterr().out
    assert "[WARN] rew:" in out and "[ok  ] drift:" in out and "Ready, with warnings." in out
