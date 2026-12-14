"""`level`: help the user set the AVR volume. Plays pink noise on the LFE channel and reports its SPL at the mic, then
plays the timing click and reports its peak, each against a green range.

The tool never changes a level here: it does not touch the miniDSP and plays only at `sweep.level_dbfs`. The user turns
the AVR volume until both readings are in range, and the volume they settle on is recorded in the session
(`record_volume`) so every round is measured at the same volume.

The green ranges are starting points, to be tuned on hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import signal

from rew_subopt import audio, capture
from rew_subopt.cal import Calibration
from rew_subopt.config import Config
from rew_subopt.errors import CaptureRejected, ConfigError
from rew_subopt.session import Session
from rew_subopt.workflow import find_devices, play_record

LevelStatus = Literal["low", "ok", "high", "unknown"]

NOISE_SPL_RANGE_DB = (70.0, 85.0)  # band-limited pink noise at the mic, dB SPL
CLICK_PEAK_RANGE_DBFS = (-40.0, -6.0)  # the recorded click's peak
HEADROOM_DB = 6.0  # the noise must peak this far below the clip limit: room modes make the sweep peak higher
NOISE_S = 10.0
SETTLE_S = 0.5  # the start of the noise recording left out of the reading (fade-in and stream latency)


@dataclass(frozen=True)
class LevelReading:
    name: str  # "noise" or "click"
    value: float | None  # dB SPL for the noise, dBFS for the click; None when it could not be measured
    unit: str
    low: float
    high: float
    status: LevelStatus
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "range": [self.low, self.high],
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LevelReport:
    noise: LevelReading
    click: LevelReading
    noise_rms_dbfs: float  # the in-band RMS level the mic recorded
    noise_peak_dbfs: float

    @property
    def ok(self) -> bool:
        return self.noise.status == "ok" and self.click.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "noise": self.noise.to_dict(),
            "click": self.click.to_dict(),
            "noise_rms_dbfs": _finite(self.noise_rms_dbfs),
            "noise_peak_dbfs": _finite(self.noise_peak_dbfs),
        }


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def _status(value: float, low: float, high: float) -> LevelStatus:
    if value < low:
        return "low"
    if value > high:
        return "high"
    return "ok"


_ADVICE = {
    "low": "too quiet: raise the AVR volume",
    "high": "too loud: lower the AVR volume",
    "ok": "in range",
}


def measure_levels(cfg: Config, io: audio.AudioIO, cal: Calibration | None, *, noise_s: float = NOISE_S) -> LevelReport:
    """Play the pink noise, then the click, and report both against their green ranges. Changes no level."""
    devices = find_devices(io, cfg)
    fs = cfg.audio.sample_rate

    # Pink noise on the sub channel; read the in-band RMS after it settles.
    noise = capture.pink_noise(cfg, noise_s)
    rec = play_record(io, cfg, devices, noise.buffer)
    lo_hz, hi_hz = cfg.optimize.band_hz
    sos = signal.butter(4, [lo_hz, hi_hz], btype="bandpass", fs=fs, output="sos")
    start, stop = int(round(SETTLE_S * fs)), min(rec.size, noise.buffer.shape[0])
    in_band = signal.sosfilt(sos, rec)[start:stop] if stop > start else np.zeros(0)
    rms = capture.rms_dbfs(in_band)
    peak = capture.peak_dbfs(rec)
    lo_spl, hi_spl = NOISE_SPL_RANGE_DB
    spl: float | None = None
    if cal is not None and math.isfinite(rms):
        try:
            spl = cal.spl_db(rms)
        except ConfigError:
            spl = None
    if peak > cfg.sweep.clip_dbfs - HEADROOM_DB:
        status: LevelStatus = "high"
        detail = (
            f"input peak {peak:.1f} dBFS leaves less than {HEADROOM_DB:g} dB below the clip limit of "
            f"{cfg.sweep.clip_dbfs:g} dBFS: lower the AVR volume"
        )
    elif spl is None:
        status = "unknown"
        detail = f"in-band level {rms:.1f} dBFS; SPL unknown (no calibration sensitivity)"
    else:
        status = _status(spl, lo_spl, hi_spl)
        detail = f"{spl:.1f} dB SPL ({_ADVICE[status]}; aim for {lo_spl:g} to {hi_spl:g})"
    noise_reading = LevelReading("noise", spl, "dB SPL", lo_spl, hi_spl, status, detail)

    # The click alone: the stimulus up to where the sweep would start.
    stim = capture.build_stimulus(cfg)
    rec = play_record(io, cfg, devices, stim.buffer[: stim.sweep_offset])
    padded = np.pad(rec, (0, max(0, stim.sweep_offset - rec.size)))
    click_peak = capture.click_peak_dbfs(padded, stim)
    lo_c, hi_c = CLICK_PEAK_RANGE_DBFS
    if not math.isfinite(click_peak):
        click = LevelReading("click", None, "dBFS", lo_c, hi_c, "low", "nothing recorded: is the mic connected?")
    else:
        c_status = _status(click_peak, lo_c, hi_c)
        c_detail = f"peak {click_peak:.1f} dBFS ({_ADVICE[c_status]}; aim for {lo_c:g} to {hi_c:g})"
        try:
            arrival = capture.find_click(
                padded[: stim.sweep_offset], stim.click, fs, cfg.sweep.reference_margin_db, cfg.sweep.ambiguity_db
            )
            c_detail += f"; the click stands {arrival.margin_db:.0f} dB above the noise"
        except CaptureRejected as e:
            if c_status == "ok":
                c_status = "low"
            c_detail += f"; {e.reason}"
        click = LevelReading("click", click_peak, "dBFS", lo_c, hi_c, c_status, c_detail)

    return LevelReport(noise=noise_reading, click=click, noise_rms_dbfs=rms, noise_peak_dbfs=peak)


def record_volume(session: Session, volume: str, round_number: int | None = None) -> None:
    """Record the AVR volume the user settled on, for the session and the round (default: the latest)."""
    session.record_avr_volume(volume, round_number)
