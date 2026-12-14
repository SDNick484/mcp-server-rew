from __future__ import annotations

from pathlib import Path

import pytest

from rew_subopt.config import (
    Config,
    config_path,
    data_dir,
    default_config_text,
    load_config,
    parse_config,
)
from rew_subopt.errors import ConfigError


def test_defaults_match_the_spec() -> None:
    c = Config()
    assert (c.audio.output_device, c.audio.output_channels, c.audio.sub_channel) == ("HDMI", 8, 4)
    assert (c.audio.reference_channel, c.audio.input_device, c.audio.sample_rate) == (1, "UMIK-1", 48000)
    assert c.mic.cal_file == "~/.config/rew-subopt/umik1_90deg.txt"
    assert (c.sweep.start_hz, c.sweep.end_hz, c.sweep.length_s, c.sweep.level_dbfs) == (10, 250, 6, -20)
    assert c.dsp.backend == "minidsp" and c.dsp.outputs == {"A": 1, "B": 2} and c.dsp.max_delay_ms == 20
    o = c.optimize
    assert o.band_hz == (20, 120) and o.shared_eq == "light" and o.house_curve == "harman"
    assert (o.harman_gain_db, o.harman_corner_hz, o.max_cut_db, o.max_boost_db) == (5, 105, 12, 3)
    assert (o.per_sub_peq_bands, o.shared_peq_bands, o.seed) == (3, 5, 1)


def test_defaults_for_values_the_spec_names_elsewhere() -> None:
    s, o = Config().sweep, Config().optimize
    assert (s.reference_margin_db, s.ambiguity_db, s.clip_dbfs, s.sweep_snr_db) == (20, 6, -1, 30)
    assert (s.repeat_timing_ms, s.repeat_magnitude_db, s.click_gap_ms) == (0.1, 0.5, 500)
    assert s.highpass_hz > 0 and s.highpass_hz_by_sub == {}
    assert (o.weight_seat_variance, o.weight_target, o.boost_penalty_per_db, o.q_penalty_above) == (1.0, 0.5, 0.2, 10)
    assert (o.verify_median_db, o.verify_max_db) == (2, 4)
    assert (o.efficiency_penalty_per_db, o.efficiency_allowance_db) == (5.0, 1.0)
    assert o.seat1_weight > 1 and o.grid_points_per_octave == 48


def test_default_config_text_parses_to_the_defaults() -> None:
    import tomllib

    assert parse_config(tomllib.loads(default_config_text())) == Config()


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text("")
    assert load_config(p) == Config()


def test_partial_override(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text('[audio]\noutput_device = "Foo"\n[optimize]\nband_hz = [25, 100]\nshared_eq = "target"\n')
    c = load_config(p)
    assert c.audio.output_device == "Foo" and c.audio.sub_channel == 4
    assert c.optimize.band_hz == (25.0, 100.0) and c.optimize.shared_eq == "target"


def test_missing_file(tmp_path: Path) -> None:
    assert load_config(tmp_path / "nope.toml") == Config()
    with pytest.raises(ConfigError, match="rew-subopt init"):
        load_config(tmp_path / "nope.toml", required=True)


def test_invalid_toml(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text("[audio\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(p)


def test_unreadable_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config(tmp_path)  # a directory


@pytest.mark.parametrize(
    ("raw", "expect"),
    [
        ({"bogus": {}}, "unknown key 'bogus'"),
        ({"audio": 3}, "[audio] must be a table"),
        ({"audio": {"nope": 1}}, "[audio] has an unknown key 'nope'"),
        ({"audio": {"output_device": ""}}, "output_device must be a non-empty string"),
        ({"audio": {"output_channels": "8"}}, "output_channels must be a whole number"),
        ({"audio": {"output_channels": True}}, "output_channels must be a whole number"),
        ({"audio": {"output_channels": 0}}, "output_channels must be greater than 0"),
        ({"audio": {"sub_channel": 9}}, "sub_channel must be between 1 and output_channels (8)"),
        ({"audio": {"reference_channel": 4}}, "must differ"),
        ({"audio": {"sample_rate": 0}}, "sample_rate must be greater than 0"),
        ({"mic": {"cal_file": 5}}, "cal_file must be a non-empty string"),
        ({"sweep": {"start_hz": "x"}}, "start_hz must be a number"),
        ({"sweep": {"start_hz": 300}}, "start_hz (300) must be below end_hz (250)"),
        ({"sweep": {"length_s": 0}}, "length_s must be greater than 0"),
        ({"sweep": {"level_dbfs": 3}}, "level_dbfs must be 0 or below"),
        ({"sweep": {"clip_dbfs": 1}}, "clip_dbfs must be 0 or below"),
        ({"sweep": {"click_gap_ms": -1}}, "click_gap_ms must be 0 or more"),
        ({"sweep": {"end_hz": 30000}}, "below half the sample rate"),
        ({"sweep": {"highpass_hz_by_sub": [1]}}, "highpass_hz_by_sub must be a table"),
        ({"sweep": {"highpass_hz_by_sub": {"A": -3}}}, "sub 'A' must be 0 or more"),
        ({"sweep": {"highpass_hz_by_sub": {"Z": 15}}}, "names sub 'Z', which is not in [dsp] outputs"),
        ({"dsp": {"backend": "other"}}, "backend must be one of minidsp"),
        ({"dsp": {"max_delay_ms": 0}}, "max_delay_ms must be greater than 0"),
        ({"dsp": {"outputs": {}}}, "outputs must be a non-empty table"),
        ({"dsp": {"outputs": {"A": "1"}}}, "outputs must be a non-empty table"),
        ({"dsp": {"outputs": {"A": 0, "B": 1}}}, "numbers start at 1"),
        ({"dsp": {"outputs": {"A": 1, "B": 1}}}, "its own output number"),
        ({"optimize": {"band_hz": [20]}}, "band_hz must be two numbers"),
        ({"optimize": {"band_hz": [120, 20]}}, "0 < low < high"),
        ({"optimize": {"band_hz": [5, 120]}}, "must lie inside the sweep range"),
        ({"optimize": {"shared_eq": "heavy"}}, "shared_eq must be one of light, target, off"),
        ({"optimize": {"house_curve": ""}}, "house_curve must be a non-empty string"),
        ({"optimize": {"max_cut_db": -1}}, "max_cut_db must be 0 or more"),
        ({"optimize": {"max_boost_db": -1}}, "max_boost_db must be 0 or more"),
        ({"optimize": {"efficiency_penalty_per_db": -1}}, "efficiency_penalty_per_db must be 0 or more"),
        ({"optimize": {"efficiency_allowance_db": -0.5}}, "efficiency_allowance_db must be 0 or more"),
        ({"optimize": {"harman_corner_hz": 0}}, "harman_corner_hz must be greater than 0"),
        ({"optimize": {"seat1_weight": 0}}, "seat1_weight must be greater than 0"),
        ({"optimize": {"per_sub_peq_bands": -1}}, "per_sub_peq_bands must be 0 or more"),
        ({"optimize": {"seed": 1.5}}, "seed must be a whole number"),
        ({"optimize": {"grid_points_per_octave": 0}}, "grid_points_per_octave must be greater than 0"),
        ({"optimize": {"verify_max_db": 0}}, "verify_max_db must be greater than 0"),
        ({"optimize": {"boost_penalty_per_db": -0.1}}, "boost_penalty_per_db must be 0 or more"),
    ],
)
def test_each_validation_failure(raw: dict[str, object], expect: str) -> None:
    with pytest.raises(ConfigError) as exc:
        parse_config(raw)
    assert any(expect in p for p in exc.value.problems), exc.value.problems


def test_all_problems_reported_at_once() -> None:
    raw = {"audio": {"sample_rate": 0, "sub_channel": 99}, "sweep": {"length_s": -1}, "optimize": {"shared_eq": "x"}}
    with pytest.raises(ConfigError) as exc:
        parse_config(raw)
    assert len(exc.value.problems) >= 4
    assert all(p.endswith(".") for p in exc.value.problems)
    assert str(exc.value).count("; ") == len(exc.value.problems) - 1


def test_xdg_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("REW_SUBOPT_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert config_path() == tmp_path / "cfg" / "rew-subopt" / "config.toml"
    assert data_dir() == tmp_path / "data" / "rew-subopt"


def test_default_paths_without_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("REW_SUBOPT_CONFIG", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", "")  # empty counts as unset
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert config_path() == tmp_path / ".config" / "rew-subopt" / "config.toml"
    assert data_dir() == tmp_path / ".local" / "share" / "rew-subopt"


def test_config_override_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    p = tmp_path / "x.toml"
    p.write_text("[audio]\nsample_rate = 44100\n")
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(p))
    assert config_path() == p
    assert load_config().audio.sample_rate == 44100
