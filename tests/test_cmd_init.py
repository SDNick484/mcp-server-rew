from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from rew_subopt import audio, config
from rew_subopt.audio import AudioError, DeviceInfo, Kind
from rew_subopt.cli import main
from rew_subopt.commands import init

DEVICES = [
    DeviceInfo(0, "HDA Intel PCH: HDMI 0 (hw:0,3)", 0, 8, 48000.0),
    DeviceInfo(1, "UMIK-1: USB Audio (hw:2,0)", 2, 0, 48000.0),
]


class FakeIO:
    def __init__(self, devices: list[DeviceInfo] | None = None, fail: bool = False) -> None:
        self.devices, self.fail = DEVICES if devices is None else devices, fail

    def list_devices(self) -> list[DeviceInfo]:
        if self.fail:
            raise AudioError("no PortAudio")
        return self.devices

    def find_device(self, substring: str, kind: Kind) -> DeviceInfo:
        return audio.match_device(self.devices, substring, kind)

    def play_record(
        self,
        play_buffer: NDArray[np.float32],
        out_dev: int,
        out_channels: int,
        in_dev: int,
        sample_rate: int,
        tail_s: float,
    ) -> NDArray[np.float32]:
        raise AssertionError("init never plays audio")


@pytest.fixture
def cfg_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "conf" / "config.toml"
    monkeypatch.setenv(config.CONFIG_ENV, str(path))
    return path


def run_init(io: FakeIO | None = None) -> int:
    return init.run(argparse.Namespace(), io=io or FakeIO())


def test_writes_default_config_when_missing(cfg_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_init() == 0
    assert cfg_path.read_text() == config.default_config_text()
    out = capsys.readouterr().out
    assert f"Wrote a default config to {cfg_path}" in out
    assert "[0] HDA Intel PCH: HDMI 0" in out and "[1] UMIK-1" in out


def test_never_overwrites_an_existing_config(cfg_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path.parent.mkdir(parents=True)
    mine = '[audio]\noutput_device = "Custom"\n'
    cfg_path.write_text(mine)
    run_init()
    assert cfg_path.read_text() == mine
    assert f"Config already exists at {cfg_path}" in capsys.readouterr().out


def test_write_default_config_loses_a_race_without_overwriting(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    assert init.write_default_config(p) is True
    p.write_text("keep")
    assert init.write_default_config(p) is False
    assert p.read_text() == "keep"


def test_reports_the_cal_file_state(cfg_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cal = tmp_path / "mic.txt"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(f'[mic]\ncal_file = "{cal}"\n')
    run_init()
    assert "no mic calibration file" in capsys.readouterr().out
    cal.write_text("20 0.0\n")
    assert run_init() == 0
    assert f"the mic calibration file at {cal} is not usable" in capsys.readouterr().out
    cal.write_text('"Sens Factor =-1.25dB"\n20 0.0\n200 1.0\n')
    run_init()
    assert f"Mic calibration file found at {cal}: 2 points, 20 to 200 Hz, sensitivity -1.25 dB" in (
        capsys.readouterr().out
    )


def test_reports_device_matches_and_warns_on_ambiguity(cfg_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_init()
    out = capsys.readouterr().out
    assert "output device 'HDMI' matches [0]" in out and "input device 'UMIK-1' matches [1]" in out
    twin = DEVICES + [DeviceInfo(2, "HDA Intel PCH: HDMI 1 (hw:0,7)", 0, 8, 48000.0)]
    run_init(FakeIO(twin))
    assert "Warning: 'HDMI' matches 2 output devices" in capsys.readouterr().out


def test_missing_portaudio_is_reported_not_fatal(cfg_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_init(FakeIO(fail=True)) == 0
    assert "Cannot list devices: no PortAudio" in capsys.readouterr().out
    assert cfg_path.exists()


def test_invalid_existing_config_returns_1_and_is_untouched(cfg_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("[audio]\nsample_rate = -1\n")
    assert run_init() == 1
    assert "sample_rate must be greater than 0" in capsys.readouterr().out
    assert cfg_path.read_text() == "[audio]\nsample_rate = -1\n"


def test_registered_as_a_cli_command(cfg_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio.PortAudioIO, "list_devices", lambda self: DEVICES)
    assert main(["init"]) == 0
    assert cfg_path.exists()
