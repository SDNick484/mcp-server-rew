from __future__ import annotations

from pathlib import Path

import pytest

from fake_minidsp import FakeDevice
from rew_subopt.cli import main
from rew_subopt.config import data_dir
from rew_subopt.dsp.base import DeviceLimits, DspState, OutputSettings, PeqBand, neutral
from rew_subopt.dsp.minidsp import MinidspBackend, load_backup, record_current_state


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDevice:
    device = FakeDevice(tmp_path)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[dsp]\noutputs = {{ A = 1, B = 2 }}\nminidsp_binary = "{device.binary}"\n')
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(cfg))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return device


def backend(tmp_path: Path) -> MinidspBackend:
    return MinidspBackend(
        outputs={"A": 1, "B": 2},
        backup_dir=tmp_path / "sessions" / "s1" / "dsp_backups",
        binary=str(tmp_path / "minidsp"),
    )


def tuned() -> DspState:
    return DspState(
        outputs={"A": OutputSettings(-3.0, 2.5, False, False, (PeqBand(45.0, 4.0, -6.0),)), "B": OutputSettings(-1.0)}
    )


def written_backup(tmp_path: Path) -> Path:
    """Record neutral, write a tuned state, and return the backup that holds neutral."""
    b = backend(tmp_path)
    assert b.ledger_path == data_dir() / "minidsp_state.json"
    record_current_state(b, neutral(b.labels, DeviceLimits()))
    return b.write_owned(tuned())


def test_restore_shows_the_diff_and_writes_with_yes(
    fake: FakeDevice, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    point = written_backup(tmp_path)
    assert main(["restore", str(point), "--yes"]) == 0
    out = capsys.readouterr().out
    assert "Sub A gain: -3 dB -> 0 dB" in out
    assert "Sub A PEQ 1: 45 Hz, Q 4, -6 dB -> bypassed" in out
    assert "Restored." in out
    assert fake.load()["outputs"][0]["gain"] == 0.0
    assert backend(tmp_path).read_state() == neutral(["A", "B"], DeviceLimits())
    saved = sorted(point.parent.glob("*.json"))
    assert len(saved) == 2 and load_backup(saved[-1]).state == backend(tmp_path).prepare(tuned())


def test_restore_asks_and_a_no_changes_nothing(
    fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    point = written_backup(tmp_path)
    fake.clear_log()
    questions: list[str] = []
    monkeypatch.setattr("builtins.input", lambda q: questions.append(q) or "n")
    assert main(["restore", str(point)]) == 1
    assert questions == ["Write these settings to the miniDSP? [y/N] "]
    assert "Nothing changed." in capsys.readouterr().out
    assert fake.writes() == []
    assert fake.load()["outputs"][0]["gain"] == -3.0


def test_restore_asks_and_a_yes_writes(fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    point = written_backup(tmp_path)
    monkeypatch.setattr("builtins.input", lambda q: "y")
    assert main(["restore", str(point)]) == 0
    assert fake.load()["outputs"][0]["gain"] == 0.0


def test_end_of_input_counts_as_no(fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    point = written_backup(tmp_path)

    def eof(q: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert main(["restore", str(point)]) == 1
    assert fake.load()["outputs"][0]["gain"] == -3.0


def test_restore_of_the_current_state_does_nothing(
    fake: FakeDevice, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    written_backup(tmp_path)
    b = backend(tmp_path)
    again = b.write_owned(tuned())  # its backup holds the tuned state, which is current
    fake.clear_log()
    assert main(["restore", str(again)]) == 0
    assert "already holds these settings" in capsys.readouterr().out
    assert fake.writes() == []


def test_restore_without_a_record_explains_record_only(
    fake: FakeDevice, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    point = written_backup(tmp_path)
    (data_dir() / "minidsp_state.json").unlink()
    assert main(["restore", str(point), "--yes"]) == 1
    captured = capsys.readouterr()
    assert "Sub A gain: ? -> 0 dB" in captured.out
    assert "--record-only" in captured.err
    assert fake.load()["outputs"][0]["gain"] == -3.0


def test_record_only_neutral_writes_nothing_and_enables_writes(
    fake: FakeDevice, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["restore", "neutral", "--record-only", "--yes"]) == 0
    assert "Recorded." in capsys.readouterr().out
    assert fake.writes() == []
    assert backend(tmp_path).read_state() == neutral(["A", "B"], DeviceLimits())


def test_record_only_from_a_backup_file(fake: FakeDevice, tmp_path: Path) -> None:
    point = written_backup(tmp_path)
    fake.clear_log()
    assert main(["restore", str(point), "--record-only", "--yes"]) == 0
    assert fake.writes() == []
    assert backend(tmp_path).read_state() == neutral(["A", "B"], DeviceLimits())


def test_a_missing_backup_is_an_error(fake: FakeDevice, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["restore", str(tmp_path / "nope.json"), "--yes"]) == 1
    assert "no backup file" in capsys.readouterr().err
