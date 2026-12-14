"""Load and validate ~/.config/rew-subopt/config.toml into frozen dataclasses.

Field names match the example TOML in the design spec, section by section. Validation collects every problem and
reports them together, as plain sentences, in a ConfigError.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from rew_subopt.errors import ConfigError

CONFIG_ENV = "REW_SUBOPT_CONFIG"
SHARED_EQ_MODES = ("light", "target", "off")
DSP_BACKENDS = ("minidsp",)


@dataclass(frozen=True)
class AudioConfig:
    output_device: str = "HDMI"  # substring match against PortAudio names
    output_channels: int = 8  # 7.1 PCM over HDMI
    sub_channel: int = 4  # LFE index (1-based) in the HDMI layout
    reference_channel: int = 1  # front left, for the timing click
    input_device: str = "UMIK-1"
    sample_rate: int = 48000


@dataclass(frozen=True)
class MicConfig:
    cal_file: str = "~/.config/rew-subopt/umik1_90deg.txt"


@dataclass(frozen=True)
class SweepConfig:
    start_hz: float = 10.0
    end_hz: float = 250.0
    length_s: float = 6.0
    level_dbfs: float = -20.0  # starting level, user adjusts; never raised by the tool
    # Capture validation thresholds (the spec's "Capture and timing reference").
    reference_margin_db: float = 20.0  # click peak above the noise floor
    ambiguity_db: float = 6.0  # second click peak at least this far down
    clip_dbfs: float = -1.0  # input peak must stay below this
    sweep_snr_db: float = 30.0
    repeat_timing_ms: float = 0.1  # repeat captures must agree in timing within this
    repeat_magnitude_db: float = 0.5  # ... and in magnitude within this
    click_gap_ms: float = 500.0  # room-decay gap between the click and the sweep
    # High-pass on the sweep itself, protecting subs from content below their range.
    highpass_hz: float = 12.0  # default for every sub
    highpass_hz_by_sub: dict[str, float] = field(default_factory=dict)  # per-sub override, keyed by sub label


@dataclass(frozen=True)
class DspConfig:
    backend: str = "minidsp"
    outputs: dict[str, int] = field(default_factory=lambda: {"A": 1, "B": 2})  # device output per sub label
    max_delay_ms: float = 20.0  # optimizer search range, capped by the device
    minidsp_binary: str = "minidsp"  # the minidsp-rs CLI: a name on PATH or a path
    input: int = 1  # device input carrying the sub signal; its PEQ holds the shared EQ


@dataclass(frozen=True)
class OptimizeConfig:
    band_hz: tuple[float, float] = (20.0, 120.0)
    shared_eq: str = "light"  # light | target | off
    house_curve: str = "harman"  # harman | flat | path to a REW house curve file
    harman_gain_db: float = 5.0
    harman_corner_hz: float = 105.0
    max_cut_db: float = 12.0
    max_boost_db: float = 3.0
    per_sub_peq_bands: int = 3
    shared_peq_bands: int = 5
    seed: int = 1
    grid_points_per_octave: int = 48
    seat1_weight: float = 2.0  # seat 1 is the main listening position; the other seats weigh 1.0
    # Objective weights (the spec's "Optimizer").
    weight_seat_variance: float = 1.0
    weight_target: float = 0.5
    boost_penalty_per_db: float = 0.2
    q_penalty_above: float = 10.0
    efficiency_penalty_per_db: float = 5.0  # per dB of output lost to cancellation beyond the allowance
    efficiency_allowance_db: float = 1.0  # efficiency may fall this far below the baseline's before it costs
    # Differential evolution budget (scipy's popsize and maxiter); tests shrink these to stay fast.
    solver_popsize: int = 15
    solver_maxiter: int = 200
    # Verify passes when the median absolute difference and the worst point stay within these.
    verify_median_db: float = 2.0
    verify_max_db: float = 4.0


@dataclass(frozen=True)
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    mic: MicConfig = field(default_factory=MicConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    dsp: DspConfig = field(default_factory=DspConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)


# --- paths -----------------------------------------------------------------------------------------------------


def _xdg(var: str, fallback: str) -> Path:
    value = os.environ.get(var, "")
    return Path(value) if value else Path.home() / fallback  # an empty variable counts as unset (XDG spec)


def config_path() -> Path:
    """REW_SUBOPT_CONFIG if set, else $XDG_CONFIG_HOME/rew-subopt/config.toml (default ~/.config)."""
    override = os.environ.get(CONFIG_ENV, "")
    if override:
        return Path(override).expanduser()
    return _xdg("XDG_CONFIG_HOME", ".config") / "rew-subopt" / "config.toml"


def data_dir() -> Path:
    """$XDG_DATA_HOME/rew-subopt (default ~/.local/share/rew-subopt): sessions and DSP backups live under it."""
    return _xdg("XDG_DATA_HOME", ".local/share") / "rew-subopt"


# --- validation ------------------------------------------------------------------------------------------------


class _Problems:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str) -> None:
        self.items.append(text)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(raw: dict[str, Any], section: str, key: str, default: float, p: _Problems) -> float:
    if key not in raw:
        return default
    v = raw[key]
    if not _is_num(v):
        p.add(f"[{section}] {key} must be a number, got {v!r}.")
        return default
    return float(v)


def _int(raw: dict[str, Any], section: str, key: str, default: int, p: _Problems) -> int:
    if key not in raw:
        return default
    v = raw[key]
    if isinstance(v, bool) or not isinstance(v, int):
        p.add(f"[{section}] {key} must be a whole number, got {v!r}.")
        return default
    return v


def _str(raw: dict[str, Any], section: str, key: str, default: str, p: _Problems) -> str:
    if key not in raw:
        return default
    v = raw[key]
    if not isinstance(v, str) or not v.strip():
        p.add(f"[{section}] {key} must be a non-empty string, got {v!r}.")
        return default
    return v


def _unknown(raw: dict[str, Any], section: str, known: set[str], p: _Problems) -> None:
    for key in sorted(set(raw) - known):
        p.add(f"[{section}] has an unknown key {key!r}. Known keys: {', '.join(sorted(known))}.")


def _section(raw: dict[str, Any], name: str, p: _Problems) -> dict[str, Any]:
    v = raw.get(name, {})
    if not isinstance(v, dict):
        p.add(f"[{name}] must be a table, got {v!r}.")
        return {}
    return v


def _positive(section: str, key: str, value: float, p: _Problems) -> None:
    if value <= 0:
        p.add(f"[{section}] {key} must be greater than 0, got {value:g}.")


def _non_negative(section: str, key: str, value: float, p: _Problems) -> None:
    if value < 0:
        p.add(f"[{section}] {key} must be 0 or more, got {value:g}.")


def _audio(raw: dict[str, Any], p: _Problems) -> AudioConfig:
    d = AudioConfig()
    _unknown(raw, "audio", {f.name for f in fields(AudioConfig)}, p)
    c = AudioConfig(
        output_device=_str(raw, "audio", "output_device", d.output_device, p),
        output_channels=_int(raw, "audio", "output_channels", d.output_channels, p),
        sub_channel=_int(raw, "audio", "sub_channel", d.sub_channel, p),
        reference_channel=_int(raw, "audio", "reference_channel", d.reference_channel, p),
        input_device=_str(raw, "audio", "input_device", d.input_device, p),
        sample_rate=_int(raw, "audio", "sample_rate", d.sample_rate, p),
    )
    _positive("audio", "output_channels", c.output_channels, p)
    _positive("audio", "sample_rate", c.sample_rate, p)
    for key in ("sub_channel", "reference_channel"):
        ch = getattr(c, key)
        if not 1 <= ch <= c.output_channels:
            p.add(f"[audio] {key} must be between 1 and output_channels ({c.output_channels}), got {ch}.")
    if c.sub_channel == c.reference_channel:
        p.add("[audio] sub_channel and reference_channel must differ: the click and the sweep need separate channels.")
    return c


def _mic(raw: dict[str, Any], p: _Problems) -> MicConfig:
    _unknown(raw, "mic", {"cal_file"}, p)
    return MicConfig(cal_file=_str(raw, "mic", "cal_file", MicConfig().cal_file, p))


def _sweep(raw: dict[str, Any], p: _Problems) -> SweepConfig:
    d = SweepConfig()
    _unknown(raw, "sweep", {f.name for f in fields(SweepConfig)}, p)
    n = {
        key: _num(raw, "sweep", key, getattr(d, key), p)
        for key in (
            "start_hz",
            "end_hz",
            "length_s",
            "level_dbfs",
            "reference_margin_db",
            "ambiguity_db",
            "clip_dbfs",
            "sweep_snr_db",
            "repeat_timing_ms",
            "repeat_magnitude_db",
            "click_gap_ms",
            "highpass_hz",
        )
    }
    by_sub: dict[str, float] = {}
    if "highpass_hz_by_sub" in raw:
        v = raw["highpass_hz_by_sub"]
        if not isinstance(v, dict) or not all(isinstance(k, str) and _is_num(x) for k, x in v.items()):
            p.add("[sweep] highpass_hz_by_sub must be a table of sub label to frequency in Hz, e.g. { A = 15 }.")
        else:
            by_sub = {k: float(x) for k, x in v.items()}
    for key in ("start_hz", "end_hz", "length_s", "reference_margin_db", "ambiguity_db", "sweep_snr_db"):
        _positive("sweep", key, n[key], p)
    for key in ("repeat_timing_ms", "repeat_magnitude_db", "click_gap_ms", "highpass_hz"):
        _non_negative("sweep", key, n[key], p)
    if n["start_hz"] > 0 and n["end_hz"] > 0 and n["start_hz"] >= n["end_hz"]:
        p.add(f"[sweep] start_hz ({n['start_hz']:g}) must be below end_hz ({n['end_hz']:g}).")
    if n["level_dbfs"] > 0:
        p.add(f"[sweep] level_dbfs must be 0 or below (dBFS), got {n['level_dbfs']:g}.")
    if n["clip_dbfs"] > 0:
        p.add(f"[sweep] clip_dbfs must be 0 or below (dBFS), got {n['clip_dbfs']:g}.")
    for label, hz in by_sub.items():
        if hz < 0:
            p.add(f"[sweep] highpass_hz_by_sub for sub {label!r} must be 0 or more, got {hz:g}.")
    return SweepConfig(highpass_hz_by_sub=by_sub, **n)


def _dsp(raw: dict[str, Any], p: _Problems) -> DspConfig:
    d = DspConfig()
    _unknown(raw, "dsp", {f.name for f in fields(DspConfig)}, p)
    backend = _str(raw, "dsp", "backend", d.backend, p)
    if backend not in DSP_BACKENDS:
        p.add(f"[dsp] backend must be one of {', '.join(DSP_BACKENDS)}, got {backend!r}.")
    max_delay = _num(raw, "dsp", "max_delay_ms", d.max_delay_ms, p)
    _positive("dsp", "max_delay_ms", max_delay, p)
    outputs = dict(d.outputs)
    if "outputs" in raw:
        v = raw["outputs"]
        if (
            not isinstance(v, dict)
            or not v
            or not all(
                isinstance(k, str) and k and isinstance(x, int) and not isinstance(x, bool) for k, x in v.items()
            )
        ):
            p.add("[dsp] outputs must be a non-empty table of sub label to output number, e.g. { A = 1, B = 2 }.")
        else:
            outputs = dict(v)
            if any(x < 1 for x in outputs.values()):
                p.add("[dsp] outputs numbers start at 1.")
            if len(set(outputs.values())) != len(outputs):
                p.add("[dsp] outputs must give each sub its own output number.")
    minidsp_binary = _str(raw, "dsp", "minidsp_binary", d.minidsp_binary, p)
    dsp_input = _int(raw, "dsp", "input", d.input, p)
    _positive("dsp", "input", dsp_input, p)
    return DspConfig(
        backend=backend, outputs=outputs, max_delay_ms=max_delay, minidsp_binary=minidsp_binary, input=dsp_input
    )


def _optimize(raw: dict[str, Any], p: _Problems) -> OptimizeConfig:
    d = OptimizeConfig()
    _unknown(raw, "optimize", {f.name for f in fields(OptimizeConfig)}, p)
    band = d.band_hz
    if "band_hz" in raw:
        v = raw["band_hz"]
        if not (isinstance(v, list) and len(v) == 2 and all(_is_num(x) for x in v)):
            p.add("[optimize] band_hz must be two numbers, low then high, e.g. [20, 120].")
        elif not 0 < v[0] < v[1]:
            p.add(f"[optimize] band_hz must satisfy 0 < low < high, got [{v[0]:g}, {v[1]:g}].")
        else:
            band = (float(v[0]), float(v[1]))
    shared_eq = _str(raw, "optimize", "shared_eq", d.shared_eq, p)
    if shared_eq not in SHARED_EQ_MODES:
        p.add(f"[optimize] shared_eq must be one of {', '.join(SHARED_EQ_MODES)}, got {shared_eq!r}.")
    n: dict[str, Any] = {
        key: _num(raw, "optimize", key, getattr(d, key), p)
        for key in (
            "harman_gain_db",
            "harman_corner_hz",
            "max_cut_db",
            "max_boost_db",
            "seat1_weight",
            "weight_seat_variance",
            "weight_target",
            "boost_penalty_per_db",
            "q_penalty_above",
            "efficiency_penalty_per_db",
            "efficiency_allowance_db",
            "verify_median_db",
            "verify_max_db",
        )
    }
    i: dict[str, Any] = {
        key: _int(raw, "optimize", key, getattr(d, key), p)
        for key in (
            "per_sub_peq_bands",
            "shared_peq_bands",
            "seed",
            "grid_points_per_octave",
            "solver_popsize",
            "solver_maxiter",
        )
    }
    for key in ("harman_corner_hz", "seat1_weight", "q_penalty_above", "verify_median_db", "verify_max_db"):
        _positive("optimize", key, n[key], p)
    for key in ("harman_gain_db", "max_cut_db", "max_boost_db", "weight_seat_variance", "weight_target"):
        _non_negative("optimize", key, n[key], p)
    _non_negative("optimize", "boost_penalty_per_db", n["boost_penalty_per_db"], p)
    for key in ("efficiency_penalty_per_db", "efficiency_allowance_db"):
        _non_negative("optimize", key, n[key], p)
    for key in ("per_sub_peq_bands", "shared_peq_bands"):
        _non_negative("optimize", key, i[key], p)
    for key in ("grid_points_per_octave", "solver_popsize", "solver_maxiter"):
        _positive("optimize", key, i[key], p)
    return OptimizeConfig(
        band_hz=band,
        shared_eq=shared_eq,
        house_curve=_str(raw, "optimize", "house_curve", d.house_curve, p),
        **n,
        **i,
    )


def parse_config(raw: dict[str, Any]) -> Config:
    """Validate a parsed TOML table into a Config. Raises ConfigError listing every problem found."""
    p = _Problems()
    _unknown(raw, "top level", {"audio", "mic", "sweep", "dsp", "optimize"}, p)
    cfg = Config(
        audio=_audio(_section(raw, "audio", p), p),
        mic=_mic(_section(raw, "mic", p), p),
        sweep=_sweep(_section(raw, "sweep", p), p),
        dsp=_dsp(_section(raw, "dsp", p), p),
        optimize=_optimize(_section(raw, "optimize", p), p),
    )
    # Cross-section checks.
    if cfg.sweep.end_hz >= cfg.audio.sample_rate / 2:
        p.add(
            f"[sweep] end_hz ({cfg.sweep.end_hz:g}) must be below half the sample rate ({cfg.audio.sample_rate / 2:g})."
        )
    lo, hi = cfg.optimize.band_hz
    if lo < cfg.sweep.start_hz or hi > cfg.sweep.end_hz:
        p.add(
            f"[optimize] band_hz [{lo:g}, {hi:g}] must lie inside the sweep range "
            f"[{cfg.sweep.start_hz:g}, {cfg.sweep.end_hz:g}]."
        )
    for label in cfg.sweep.highpass_hz_by_sub:
        if label not in cfg.dsp.outputs:
            p.add(f"[sweep] highpass_hz_by_sub names sub {label!r}, which is not in [dsp] outputs.")
    if p.items:
        raise ConfigError(p.items)
    return cfg


def load_config(path: Path | None = None, *, required: bool = False) -> Config:
    """Load the config file (default: config_path()). A missing file gives the defaults unless `required`.

    Raises ConfigError for an unreadable file, invalid TOML, or any invalid value, listing every problem at once.
    """
    target = path if path is not None else config_path()
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        if required:
            raise ConfigError([f"No config file at {target}. Run `rew-subopt init` to create one."]) from None
        return Config()
    except OSError as e:
        raise ConfigError([f"Cannot read {target}: {e.strerror or e}."]) from e
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError([f"{target} is not valid TOML: {e}."]) from e
    return parse_config(raw)


def default_config_text() -> str:
    """A commented config file holding every default. `rew-subopt init` writes it."""
    return _DEFAULT_TEXT


_DEFAULT_TEXT = """\
# rew-subopt configuration. Every value shown is the default; delete a line to use the default.

[audio]
output_device = "HDMI"          # substring match against PortAudio device names
output_channels = 8             # 7.1 PCM over HDMI
sub_channel = 4                 # LFE index (1-based) in the HDMI layout
reference_channel = 1           # front left, for the timing click
input_device = "UMIK-1"         # substring match against PortAudio device names
sample_rate = 48000

[mic]
cal_file = "~/.config/rew-subopt/umik1_90deg.txt"   # the mic's per-serial calibration file

[sweep]
start_hz = 10
end_hz = 250
length_s = 6
level_dbfs = -20                # starting level; the tool never raises it
# Capture validation: a capture that fails any of these is rejected, not guessed.
reference_margin_db = 20        # timing click must exceed the noise floor by this much
ambiguity_db = 6                # a second click peak must be at least this far down
clip_dbfs = -1                  # input peak must stay below this
sweep_snr_db = 30               # sweep SNR required in the band
repeat_timing_ms = 0.1          # repeat captures must agree in timing within this
repeat_magnitude_db = 0.5       # ... and in magnitude within this
click_gap_ms = 500              # room-decay gap between the click and the sweep
# High-pass on the sweep, protecting subs from content below their range.
highpass_hz = 12
# highpass_hz_by_sub = { A = 15, B = 20 }   # per-sub override

[dsp]
backend = "minidsp"
outputs = { A = 1, B = 2 }      # device output per sub
max_delay_ms = 20               # optimizer search range, capped by the device
minidsp_binary = "minidsp"      # the minidsp-rs CLI: a name on PATH or a full path
input = 1                       # device input carrying the sub signal; its PEQ holds the shared EQ

[optimize]
band_hz = [20, 120]
shared_eq = "light"             # light | target | off
house_curve = "harman"          # harman | flat | path to a REW house curve file
harman_gain_db = 5
harman_corner_hz = 105
max_cut_db = 12
max_boost_db = 3
per_sub_peq_bands = 3
shared_peq_bands = 5
seed = 1
grid_points_per_octave = 48
seat1_weight = 2.0              # seat 1 is the main listening position
# Objective weights.
weight_seat_variance = 1.0
weight_target = 0.5
boost_penalty_per_db = 0.2
q_penalty_above = 10
efficiency_penalty_per_db = 5.0 # per dB of output lost to cancellation between subs, beyond the allowance
efficiency_allowance_db = 1.0   # dB below the baseline's efficiency that costs nothing
# Solver budget (differential evolution population size and iterations).
solver_popsize = 15
solver_maxiter = 200
# Verify passes when the median difference and the worst point stay within these (dB).
verify_median_db = 2
verify_max_db = 4
"""
