"""Filter math the optimizer and the reports share: RBJ biquads at the DSP sample rate, gain, delay and polarity
factors, and quantization to what the device accepts.

Every response function is vectorised over a frequency array (normally a `grid.log_grid` grid, in Hz) and returns a
complex128 array of the same shape. Coefficients follow the Audio EQ Cookbook (Robert Bristow-Johnson), normalised so
a0 = 1. The default sample rate is the miniDSP 2x4 HD's 96 kHz, so predicted and real responses match.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from rew_subopt.dsp.base import DeviceLimits, OutputSettings, PeqBand

DEFAULT_SAMPLE_RATE = 96000

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]


def peaking_coeffs(
    freq_hz: float, q: float, gain_db: float, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[FloatArray, FloatArray]:
    """RBJ peaking EQ as (b, a), each of length 3, normalised so a[0] == 1.

    Signature: peaking_coeffs(freq_hz, q, gain_db, sample_rate=96000).
    """
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b = np.array([1.0 + alpha * amp, -2.0 * cos_w0, 1.0 - alpha * amp])
    a = np.array([1.0 + alpha / amp, -2.0 * cos_w0, 1.0 - alpha / amp])
    return b / a[0], a / a[0]


def low_shelf_coeffs(
    freq_hz: float, q: float, gain_db: float, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[FloatArray, FloatArray]:
    """RBJ low shelf as (b, a), normalised so a[0] == 1. `q` sets the slope (alpha = sin(w0) / (2 q)).

    Signature: low_shelf_coeffs(freq_hz, q, gain_db, sample_rate=96000). The gain at freq_hz is half of gain_db.
    """
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    t = 2.0 * math.sqrt(amp) * alpha
    b = np.array(
        [
            amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + t),
            2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0),
            amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - t),
        ]
    )
    a = np.array(
        [
            (amp + 1.0) + (amp - 1.0) * cos_w0 + t,
            -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0),
            (amp + 1.0) + (amp - 1.0) * cos_w0 - t,
        ]
    )
    return b / a[0], a / a[0]


def biquad_response(
    b: npt.ArrayLike, a: npt.ArrayLike, freqs_hz: npt.ArrayLike, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> ComplexArray:
    """Complex response H(e^jw) of the biquad (b, a) at each frequency in `freqs_hz`.

    Signature: biquad_response(b, a, freqs_hz, sample_rate=96000) -> complex128 array like freqs_hz.
    """
    bb = np.asarray(b, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64) / sample_rate
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    num = bb[0] + bb[1] * z1 + bb[2] * z2
    den = aa[0] + aa[1] * z1 + aa[2] * z2
    out: ComplexArray = (num / den).astype(np.complex128)
    return out


def peaking_response(
    freqs_hz: npt.ArrayLike, freq_hz: float, q: float, gain_db: float, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> ComplexArray:
    """Complex response of one RBJ peaking filter on `freqs_hz`."""
    b, a = peaking_coeffs(freq_hz, q, gain_db, sample_rate)
    return biquad_response(b, a, freqs_hz, sample_rate)


def low_shelf_response(
    freqs_hz: npt.ArrayLike, freq_hz: float, q: float, gain_db: float, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> ComplexArray:
    """Complex response of one RBJ low shelf on `freqs_hz`."""
    b, a = low_shelf_coeffs(freq_hz, q, gain_db, sample_rate)
    return biquad_response(b, a, freqs_hz, sample_rate)


def band_response(band: PeqBand, freqs_hz: npt.ArrayLike, sample_rate: int = DEFAULT_SAMPLE_RATE) -> ComplexArray:
    """Response of one `PeqBand` (peaking). A bypassed band is unity."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    if band.bypass:
        return np.ones(f.shape, dtype=np.complex128)
    return peaking_response(f, band.freq_hz, band.q, band.gain_db, sample_rate)


def cascade_response(
    bands: Iterable[PeqBand], freqs_hz: npt.ArrayLike, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> ComplexArray:
    """Product of the responses of `bands`; bypassed bands contribute unity and an empty cascade is unity."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    total = np.ones(f.shape, dtype=np.complex128)
    for band in bands:
        total = total * band_response(band, f, sample_rate)
    return total


def gain_factor(gain_db: float) -> complex:
    """Linear amplitude factor for a gain in dB."""
    return complex(10.0 ** (gain_db / 20.0))


def delay_factor(freqs_hz: npt.ArrayLike, delay_ms: float) -> ComplexArray:
    """exp(-j 2 pi f tau) for a delay of `delay_ms` milliseconds, on `freqs_hz`."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    out: ComplexArray = np.exp(-2j * np.pi * f * (delay_ms / 1000.0)).astype(np.complex128)
    return out


def polarity_factor(invert: bool) -> complex:
    """-1 when inverted, else +1."""
    return complex(-1.0 if invert else 1.0)


def output_response(
    settings: OutputSettings, freqs_hz: npt.ArrayLike, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> ComplexArray:
    """What one sub output's owned settings do to the signal: gain * polarity * delay * PEQ cascade.

    A muted output is zero. Signature: output_response(settings, freqs_hz, sample_rate=96000).
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    if settings.mute:
        return np.zeros(f.shape, dtype=np.complex128)
    factor = gain_factor(settings.gain_db) * polarity_factor(settings.invert)
    return factor * delay_factor(f, settings.delay_ms) * cascade_response(settings.peq, f, sample_rate)


_EPS = 1e-9


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(max(value, lo), hi)


def _snap(value: float, step: float, lo: float, hi: float) -> float:
    """Round `value` to a multiple of `step`, then, if that left [lo, hi], move to the nearest multiple inside it.

    So a bound that is not a step multiple is never exceeded by rounding: the result is the largest multiple at or
    below `hi` (or the smallest at or above `lo`). Floating-point noise is trimmed to 9 decimals.
    """
    n = round(value / step)
    n = min(n, math.floor(hi / step + _EPS))
    n = max(n, math.ceil(lo / step - _EPS))
    return min(max(round(n * step, 9), lo), hi) if lo <= hi else round(n * step, 9)


def quantize_gain(gain_db: float, limits: DeviceLimits, cap_db: float | None = None) -> float:
    """Round a gain to the device step and clamp to its range. `cap_db` is an upper bound that rounding never
    exceeds (the result is a step multiple at or below the cap)."""
    lo, hi = limits.gain_range_db
    if cap_db is not None:
        hi = min(hi, cap_db)
    return _snap(gain_db, limits.gain_step_db, lo, hi)


def quantize_band(band: PeqBand, limits: DeviceLimits, max_boost_db: float | None = None) -> PeqBand:
    """Round and clamp one PEQ band: frequency and Q into their ranges, gain to the step, never above the boost
    cap. Frequency and Q have no device step, so they are rounded to 0.1 Hz and 0.01."""
    freq = _clamp(round(band.freq_hz, 1), *limits.freq_range_hz)
    q = _clamp(round(band.q, 2), *limits.q_range)
    gain = quantize_gain(band.gain_db, limits, cap_db=max_boost_db)
    return dataclasses.replace(band, freq_hz=freq, q=q, gain_db=gain)


def quantize(settings: OutputSettings, limits: DeviceLimits, max_boost_db: float | None = None) -> OutputSettings:
    """Quantize one output's settings to `limits`: gain to the step and never above 0 dB, delay to the step and
    within [0, max_delay_ms], each PEQ band via `quantize_band` (boosts never above `max_boost_db` when given).

    Signature: quantize(settings, limits, max_boost_db=None) -> OutputSettings. Idempotent.
    """
    delay = _snap(settings.delay_ms, limits.delay_step_ms, 0.0, limits.max_delay_ms)
    return dataclasses.replace(
        settings,
        gain_db=quantize_gain(settings.gain_db, limits, cap_db=0.0),
        delay_ms=delay,
        peq=tuple(quantize_band(b, limits, max_boost_db) for b in settings.peq),
    )
