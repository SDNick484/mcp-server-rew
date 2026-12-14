"""The `level` workflow and command: readings against the green ranges, no level ever changed, volume recorded."""

from __future__ import annotations

from pathlib import Path

import pytest

from fake_minidsp import FakeDevice
from fake_room import RoomIO, config_toml, make_cfg
from rew_subopt import audio, config
from rew_subopt.cal import load_cal, parse_cal
from rew_subopt.cli import main
from rew_subopt.session import create_session, open_session
from rew_subopt.workflow.level import CLICK_PEAK_RANGE_DBFS, NOISE_SPL_RANGE_DB, measure_levels, record_volume

CFG = make_cfg()
CAL = load_cal(CFG.mic.cal_file)
NOISE_S = 2.0


def io_at(noise_spl: float | None = None, base: float | None = None) -> RoomIO:
    io = RoomIO()
    if noise_spl is not None and base is not None:
        io.sub_scale = 10 ** ((noise_spl - base) / 20)
    return io


def test_readings_track_the_volume_and_report_each_range() -> None:
    first = measure_levels(CFG, RoomIO(), CAL, noise_s=NOISE_S)
    assert first.noise.value is not None
    base = first.noise.value
    lo, hi = NOISE_SPL_RANGE_DB

    quiet = measure_levels(CFG, io_at(lo - 6, base), CAL, noise_s=NOISE_S)
    assert quiet.noise.status == "low" and "raise the AVR volume" in quiet.noise.detail

    good = measure_levels(CFG, io_at((lo + hi) / 2, base), CAL, noise_s=NOISE_S)
    assert good.noise.status == "ok"
    assert good.noise.value == pytest.approx((lo + hi) / 2, abs=0.5)
    assert good.click.status == "ok"
    assert CLICK_PEAK_RANGE_DBFS[0] < (good.click.value or 0) < CLICK_PEAK_RANGE_DBFS[1]
    assert good.ok and good.to_dict()["ok"] is True

    loud = measure_levels(CFG, io_at(hi + 6, base), CAL, noise_s=NOISE_S)
    assert loud.noise.status == "high"


def test_near_clipping_is_high_whatever_the_spl() -> None:
    io = RoomIO()
    io.sub_scale = 30.0  # the noise peaks within the headroom below the clip limit
    report = measure_levels(CFG, io, None, noise_s=NOISE_S)
    assert report.noise.status == "high" and "clip limit" in report.noise.detail


def test_without_sensitivity_spl_is_unknown() -> None:
    cal = parse_cal("20 0.0\n200 0.0\n")
    report = measure_levels(CFG, RoomIO(), cal, noise_s=NOISE_S)
    assert report.noise.status == "unknown" and report.noise.value is None and not report.ok


def test_click_too_quiet_and_too_loud() -> None:
    io = RoomIO()
    io.ref_gain = 0.001
    assert measure_levels(CFG, io, CAL, noise_s=NOISE_S).click.status == "low"
    io.ref_gain = 8.0
    assert measure_levels(CFG, io, CAL, noise_s=NOISE_S).click.status == "high"


def test_record_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    s = create_session("lv", CFG)
    s.new_round("layout 1")
    record_volume(s, "-25 dB")
    again = open_session("lv")
    assert again.avr_volume == "-25 dB" and again.rounds[0].avr_volume == "-25 dB"


def test_cli_records_the_volume_and_never_touches_the_minidsp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeDevice(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(config_toml(fake.binary))
    monkeypatch.setenv(config.CONFIG_ENV, str(cfg_path))
    monkeypatch.setattr(audio, "PortAudioIO", lambda: RoomIO(fake))
    create_session("cli", config.load_config()).new_round("layout 1")

    main(["level", "--seconds", "2", "--volume", "-30 dB"])
    out = capsys.readouterr().out
    assert "noise:" in out and "click:" in out and "never changes a level" in out
    assert "Recorded AVR volume '-30 dB'" in out
    assert open_session("cli").avr_volume == "-30 dB"
    assert fake.log() == []  # not even a status read
