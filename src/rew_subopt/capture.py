"""One capture's signal processing: the play buffer, and a recording turned into a reference-aligned response.

Layout of the play buffer (spec, "Capture and timing reference"):

    [pre-roll] [click on the reference channel] [gap] [log sweep on the sub channel] [tail]

`analyse` finds the click's arrival in the recording by cross-correlation and deconvolves the sweep. The sub's
impulse response and complex response are expressed with time zero at the reference arrival, so the stream start
offset (and any fixed latency) cancels: between two subs measured at the same seat, the reference path is the same,
and the difference in their timings is real.

A capture that fails a check raises CaptureRejected with the reason. Nothing here is guessed: a missing, weak, or
doubled click is a rejection, never a fallback.

No audio I/O happens here; `audio.py` plays and records the buffers built here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import fft as sfft
from scipy import signal

from rew_subopt.cal import Calibration
from rew_subopt.config import Config
from rew_subopt.errors import CaptureRejected
from rew_subopt.grid import Response, log_grid

Array = npt.NDArray[np.float64]

CLICK_BAND_HZ = (2000.0, 4000.0)
CLICK_LENGTH_S = 0.004  # the band-limited burst: a Hann-windowed 2 to 4 kHz FIR
PRE_ROLL_S = 0.05  # silence before the click, so its correlation is never cut at the buffer start
TAIL_S = 1.0  # silence after the sweep: latency plus the room's decay
HIGHPASS_ORDER = 4  # 24 dB/octave on the sweep itself
IR_PRE_S = 0.1  # the kept impulse response starts this long before its peak ...
IR_POST_S = 0.5  # ... and ends this long after it
IR_FADE_IN_S = 0.05
IR_FADE_OUT_S = 0.1
REGULARIZATION = 1e-4  # Kirkeby inverse: epsilon relative to the sweep's peak power spectrum
NOISE_FLOOR_EXCLUDE_S = 0.005  # around the click peak, left out of the noise floor estimate
AMBIGUITY_EXCLUDE_S = 0.0015  # around the click peak, where the correlation's own main lobe lives
SNR_GUARD_S = 0.05  # the noise window ends this long before the earliest expected sweep arrival
SNR_MIN_NOISE_S = 0.05  # shorter noise windows cannot measure the noise floor: reject
NULL_EXCLUDE_DB = 20.0  # repeat-take magnitude comparison ignores points this far below the band's median level
DRIFT_WARN_PPM = 100.0  # warn above this; a constant drift cancels between subs measured with the same stimulus


# --- small helpers -----------------------------------------------------------------------------------------------


def peak_dbfs(x: npt.ArrayLike) -> float:
    """Peak level in dBFS (full scale = 1.0). Silence gives -inf."""
    a = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    return 20.0 * math.log10(peak) if peak > 0 else -math.inf


def rms_dbfs(x: npt.ArrayLike) -> float:
    """RMS level as 20 log10(rms), full scale = 1.0 (a full-scale sine reads -3.01). Silence gives -inf."""
    a = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
    return 20.0 * math.log10(rms) if rms > 0 else -math.inf


def _db(ratio: float) -> float:
    return 20.0 * math.log10(ratio) if ratio > 0 else -math.inf


def _mono(recording: npt.ArrayLike) -> Array:
    a = np.asarray(recording, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != 1:
        raise ValueError(f"the recording must be one channel, got shape {a.shape}")
    return a


def _parabolic(y: Array, i: int) -> float:
    """Sub-sample position of the extremum at index i, from a parabola through its neighbours."""
    if i <= 0 or i >= y.size - 1:
        return float(i)
    a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
    denom = a - 2.0 * b + c
    if denom == 0.0:
        return float(i)
    return i + 0.5 * (a - c) / denom


def _fade(n: int, fade_in: int, fade_out: int) -> Array:
    w = np.ones(n)
    if fade_in > 0:
        w[:fade_in] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade_in) / fade_in)
    if fade_out > 0:
        w[n - fade_out :] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(fade_out) + 1) / fade_out)
    return w


def _band_window(freqs: Array, lo: float, hi: float, nyquist: float, taper_octaves: float = 1.0) -> Array:
    """1 inside [lo, hi], half-cosine tapers (in log frequency) over taper_octaves below lo and above hi, else 0."""
    w = np.zeros_like(freqs)
    w[(freqs >= lo) & (freqs <= hi)] = 1.0
    k = 2.0**taper_octaves
    lo_edge, hi_edge = lo / k, min(hi * k, nyquist)
    rise = (freqs > lo_edge) & (freqs < lo)
    w[rise] = 0.5 - 0.5 * np.cos(np.pi * np.log(freqs[rise] / lo_edge) / math.log(lo / lo_edge))
    if hi_edge > hi:
        fall = (freqs > hi) & (freqs < hi_edge)
        w[fall] = 0.5 + 0.5 * np.cos(np.pi * np.log(freqs[fall] / hi) / math.log(hi_edge / hi))
    return w


# --- the stimulus ------------------------------------------------------------------------------------------------


def make_click(sample_rate: int, level_dbfs: float) -> Array:
    """The timing click: a Hann-windowed 2 to 4 kHz band-pass FIR, peak scaled to level_dbfs."""
    if sample_rate <= 2.2 * CLICK_BAND_HZ[1]:
        raise ValueError(f"sample rate {sample_rate} is too low for the {CLICK_BAND_HZ[1]:g} Hz timing click")
    taps = int(round(CLICK_LENGTH_S * sample_rate)) | 1  # odd, so the burst is symmetric
    h = np.asarray(signal.firwin(taps, CLICK_BAND_HZ, pass_zero=False, window="hann", fs=sample_rate))
    out: Array = h / np.max(np.abs(h)) * 10.0 ** (level_dbfs / 20.0)
    return out


def make_sweep(
    sample_rate: int, start_hz: float, end_hz: float, length_s: float, level_dbfs: float, highpass_hz: float
) -> Array:
    """A Farina exponential sine sweep with a fade-in and fade-out, high-passed, peak scaled to level_dbfs."""
    n = int(round(length_s * sample_rate))
    if n < 2:
        raise ValueError("the sweep is too short")
    t = np.arange(n) / sample_rate
    rate = math.log(end_hz / start_hz)
    x = np.sin(2.0 * np.pi * start_hz * length_s / rate * (np.exp(t * rate / length_s) - 1.0))
    if highpass_hz > 0:
        sos = signal.butter(HIGHPASS_ORDER, highpass_hz, btype="highpass", fs=sample_rate, output="sos")
        x = signal.sosfilt(sos, x)
    # The fade-in covers at least three cycles of the start frequency; the fade-out a few cycles of the end.
    fade_in = int(min(max(3.0 / start_hz, 0.05), length_s / 4.0) * sample_rate)
    fade_out = int(min(max(3.0 / end_hz, 0.01), length_s / 4.0) * sample_rate)
    x = x * _fade(n, fade_in, fade_out)
    out: Array = x / np.max(np.abs(x)) * 10.0 ** (level_dbfs / 20.0)
    return out


@dataclass(frozen=True, eq=False)
class Stimulus:
    """The play buffer for one capture and where each part of it sits.

    `buffer` is (samples, output_channels). `reference_channel` and `sub_channel` are 0-based column indices.
    Offsets are sample indices into the buffer. The sweep's high-pass and fades are part of `sweep`, and the
    deconvolution divides by the sweep as played, so they do not appear in the measured response.
    """

    buffer: Array
    sample_rate: int
    reference_channel: int
    sub_channel: int
    click: Array
    click_offset: int
    sweep: Array
    sweep_offset: int
    start_hz: float
    end_hz: float
    level_dbfs: float
    highpass_hz: float

    @property
    def sweep_end(self) -> int:
        return self.sweep_offset + self.sweep.size

    def inverse_filter(self, n_fft: int) -> npt.NDArray[np.complex128]:
        """The regularized inverse of the sub channel as an rfft spectrum of length n_fft // 2 + 1.

        conj(S) / (|S|^2 + eps) times a band window that is 1 from start_hz to end_hz and tapers to 0 an octave
        outside. Multiplying a recording's rfft by it gives the impulse response with lag 0 at the buffer start.
        """
        s = sfft.rfft(self.buffer[:, self.sub_channel], n_fft)
        power = np.abs(s) ** 2
        eps = REGULARIZATION * float(np.max(power))
        freqs = sfft.rfftfreq(n_fft, 1.0 / self.sample_rate)
        w = _band_window(freqs, self.start_hz, self.end_hz, self.sample_rate / 2.0)
        out: npt.NDArray[np.complex128] = np.conj(s) / (power + eps) * w
        return out


def highpass_for(cfg: Config, sub: str | None) -> float:
    """The sweep high-pass frequency for sub label `sub` (its override, else the default)."""
    if sub is not None and sub in cfg.sweep.highpass_hz_by_sub:
        return cfg.sweep.highpass_hz_by_sub[sub]
    return cfg.sweep.highpass_hz


def build_stimulus(cfg: Config, sub: str | None = None) -> Stimulus:
    """The play buffer for one capture of sub `sub` (its label selects the sweep's high-pass).

    Nothing in the buffer peaks above `sweep.level_dbfs`: the click and the sweep are each scaled to it.
    """
    fs = cfg.audio.sample_rate
    sw = cfg.sweep
    hp = highpass_for(cfg, sub)
    click = make_click(fs, sw.level_dbfs)
    sweep = make_sweep(fs, sw.start_hz, sw.end_hz, sw.length_s, sw.level_dbfs, hp)
    click_offset = int(round(PRE_ROLL_S * fs))
    sweep_offset = click_offset + click.size + int(round(sw.click_gap_ms / 1000.0 * fs))
    n = sweep_offset + sweep.size + int(round(TAIL_S * fs))
    buf = np.zeros((n, cfg.audio.output_channels))
    ref_ch, sub_ch = cfg.audio.reference_channel - 1, cfg.audio.sub_channel - 1
    buf[click_offset : click_offset + click.size, ref_ch] = click
    buf[sweep_offset : sweep_offset + sweep.size, sub_ch] = sweep
    return Stimulus(
        buffer=buf,
        sample_rate=fs,
        reference_channel=ref_ch,
        sub_channel=sub_ch,
        click=click,
        click_offset=click_offset,
        sweep=sweep,
        sweep_offset=sweep_offset,
        start_hz=sw.start_hz,
        end_hz=sw.end_hz,
        level_dbfs=sw.level_dbfs,
        highpass_hz=hp,
    )


# --- the timing reference ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClickArrival:
    """Where the click starts in a recording segment (fractional sample index) and how clean its peak is."""

    index: float
    margin_db: float  # correlation peak above the noise floor (median of the correlation envelope)
    ambiguity_db: float  # how far the strongest other peak is below it (inf if there is none)


def find_click(segment: Array, click: Array, sample_rate: int, margin_db: float, ambiguity_db: float) -> ClickArrival:
    """Locate the click in `segment` by cross-correlation. Raises CaptureRejected if it is weak or ambiguous."""
    if segment.size < click.size * 4:
        raise CaptureRejected("the recording is too short to search for the timing click")
    corr = signal.correlate(segment, click, mode="valid", method="fft")
    env = np.abs(signal.hilbert(corr))
    k = int(np.argmax(env))
    peak = float(env[k])
    if not peak > 0:
        raise CaptureRejected("no timing click found: the reference channel was silent in the recording")
    excl = int(round(NOISE_FLOOR_EXCLUDE_S * sample_rate))
    mask = np.ones(env.size, dtype=bool)
    mask[max(0, k - excl) : k + excl + 1] = False
    floor = float(np.median(env[mask])) if mask.any() else 0.0
    margin = _db(peak / floor) if floor > 0 else math.inf
    if margin < margin_db:
        raise CaptureRejected(
            f"timing click not found cleanly: its peak is {margin:.1f} dB above the noise floor, "
            f"{margin_db:g} dB needed (missing click, too quiet, or too much noise)"
        )
    near = int(round(AMBIGUITY_EXCLUDE_S * sample_rate))
    peaks, _ = signal.find_peaks(env)
    others = [float(env[p]) for p in peaks if abs(int(p) - k) > near]
    second = _db(peak / max(others)) if others else math.inf
    if second < ambiguity_db:
        raise CaptureRejected(
            f"timing click is ambiguous: a second peak is only {second:.1f} dB below the first, "
            f"{ambiguity_db:g} dB needed (doubled click or a strong reflection)"
        )
    # Refine on the carrier: the largest |correlation| within half a carrier period of the envelope peak.
    half = max(1, int(sample_rate / sum(CLICK_BAND_HZ)))
    lo, hi = max(0, k - half), min(corr.size, k + half + 1)
    mag = np.abs(corr)
    j = lo + int(np.argmax(mag[lo:hi]))
    return ClickArrival(index=_parabolic(mag, j), margin_db=margin, ambiguity_db=second)


# --- one capture -------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CaptureResult:
    """One analysed capture. Times are seconds relative to the reference click's arrival.

    `response` is the complex response on the config's grid, as recorded amplitude over played amplitude, with the
    mic calibration applied when one was given. `ir[n]` is the impulse response at time `ir_start_s + n / sample_rate`.
    """

    response: Response
    ir: Array
    ir_start_s: float
    sample_rate: int
    arrival_s: float  # the impulse response's peak
    latency_s: float  # reference arrival after the stream start: stream latency plus the reference's acoustic path
    reference_margin_db: float
    reference_ambiguity_db: float
    peak_dbfs: float
    snr_db: float
    calibrated: bool


def _sweep_snr_db(rec: Array, stim: Stimulus, ref_lag: float, click_end: float) -> float:
    """In-band SNR: band-passed power while the sweep arrives over band-passed power in the quiet gap before it."""
    fs = stim.sample_rate
    sos = signal.butter(4, [stim.start_hz, stim.end_hz], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, rec)
    lag = int(round(ref_lag))
    gap = stim.sweep_offset - (stim.click_offset + stim.click.size)
    n0 = int(round(click_end)) + gap // 2
    n1 = stim.sweep_offset + lag - int(round(SNR_GUARD_S * fs))
    if n1 - n0 < SNR_MIN_NOISE_S * fs:
        raise CaptureRejected("the gap before the sweep is too short to measure the noise floor; lengthen click_gap_ms")
    s0, s1 = stim.sweep_offset + lag, min(stim.sweep_end + lag, y.size)
    noise = float(np.mean(y[n0:n1] ** 2))
    total = float(np.mean(y[s0:s1] ** 2))
    if noise <= 0:
        return math.inf
    return 10.0 * math.log10(max(total - noise, 1e-300) / noise)


def analyse(recording: npt.ArrayLike, stimulus: Stimulus, cfg: Config, cal: Calibration | None = None) -> CaptureResult:
    """Turn one recording of `stimulus` into a reference-aligned impulse and complex response.

    Checks, in order, each raising CaptureRejected: the recording covers the whole buffer; the input did not clip;
    the click's peak clears the noise floor and has no rival peak; the in-band sweep SNR is high enough.
    """
    rec = _mono(recording)
    sw = cfg.sweep
    fs = stimulus.sample_rate
    if fs != cfg.audio.sample_rate:
        raise ValueError(f"stimulus sample rate {fs} differs from the config's {cfg.audio.sample_rate}")
    if rec.size < stimulus.buffer.shape[0]:
        raise CaptureRejected(
            f"the recording is shorter than the play buffer ({rec.size} of {stimulus.buffer.shape[0]} samples)"
        )
    pk = peak_dbfs(rec)
    if pk >= sw.clip_dbfs:
        raise CaptureRejected(
            f"input peak {pk:.2f} dBFS reaches the clip limit of {sw.clip_dbfs:g} dBFS; lower the level"
        )

    # Timing reference: the click must arrive before the sweep is due, so search the part before sweep_offset.
    arrival = find_click(rec[: stimulus.sweep_offset], stimulus.click, fs, sw.reference_margin_db, sw.ambiguity_db)
    ref_lag = arrival.index - stimulus.click_offset  # stream latency plus the reference path, in samples

    snr = _sweep_snr_db(rec, stimulus, ref_lag, arrival.index + stimulus.click.size)
    if snr < sw.sweep_snr_db:
        raise CaptureRejected(f"in-band sweep SNR is {snr:.1f} dB, {sw.sweep_snr_db:g} dB needed")

    # Deconvolve: lag 0 of ir_full is the stream start, so the click's lag ref_lag is the time origin.
    n_fft = sfft.next_fast_len(rec.size + stimulus.buffer.shape[0])
    ir_full = sfft.irfft(sfft.rfft(rec, n_fft) * stimulus.inverse_filter(n_fft), n_fft)
    causal = np.abs(ir_full[: rec.size])
    p = int(np.argmax(causal))
    pre, post = int(round(IR_PRE_S * fs)), int(round(IR_POST_S * fs))
    start = p - pre
    ir = ir_full.take(np.arange(start, p + post), mode="wrap")
    ir = ir * _fade(ir.size, int(round(IR_FADE_IN_S * fs)), int(round(IR_FADE_OUT_S * fs)))

    grid = log_grid(cfg.optimize.band_hz, cfg.optimize.grid_points_per_octave)
    t = (start + np.arange(ir.size) - ref_lag) / fs
    values = np.exp(-2j * np.pi * np.outer(grid, t)) @ ir
    response = Response(grid, values)
    if cal is not None:
        response = cal.apply(response)
    return CaptureResult(
        response=response,
        ir=ir,
        ir_start_s=float(t[0]),
        sample_rate=fs,
        arrival_s=(_parabolic(causal, p) - ref_lag) / fs,
        latency_s=ref_lag / fs,
        reference_margin_db=arrival.margin_db,
        reference_ambiguity_db=arrival.ambiguity_db,
        peak_dbfs=pk,
        snr_db=snr,
        calibrated=cal is not None,
    )


# --- repeat takes ------------------------------------------------------------------------------------------------


class NeedAnotherTake(CaptureRejected):
    """Two takes disagree: the caller captures a third and calls combine_takes with all three."""


def _same_grid(a: Response, b: Response) -> None:
    if a.frequencies.shape != b.frequencies.shape or not np.array_equal(a.frequencies, b.frequencies):
        raise ValueError("responses are on different frequency grids")


def relative_delay_s(a: Response, b: Response) -> float:
    """How much later `a` arrives than `b`, in seconds, from the weighted slope of their phase difference.

    A constant phase offset (a polarity flip, say) goes into the intercept, not the delay.
    """
    _same_grid(a, b)
    phi = np.unwrap(np.angle(a.values * np.conj(b.values)))
    w = np.abs(a.values) * np.abs(b.values)
    x = -2.0 * np.pi * a.frequencies
    design = np.stack([np.ones_like(x), x], axis=1) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(design, phi * np.sqrt(w), rcond=None)
    return float(coef[1])


def magnitude_difference_db(a: Response, b: Response) -> float:
    """The largest |dB difference| across the band, ignoring nulls more than NULL_EXCLUDE_DB below the median level."""
    _same_grid(a, b)
    da, db = a.magnitude_db(), b.magnitude_db()
    level = np.minimum(da, db)
    keep = level >= np.median(level) - NULL_EXCLUDE_DB
    return float(np.max(np.abs(da - db)[keep]))


@dataclass(frozen=True)
class TakeAgreement:
    delay_ms: float
    magnitude_db: float

    def within(self, timing_ms: float, magnitude_db: float) -> bool:
        return abs(self.delay_ms) <= timing_ms and self.magnitude_db <= magnitude_db


def compare_takes(a: CaptureResult, b: CaptureResult) -> TakeAgreement:
    """How two takes of the same sub at the same seat differ in timing and magnitude."""
    return TakeAgreement(
        delay_ms=1000.0 * relative_delay_s(a.response, b.response),
        magnitude_db=magnitude_difference_db(a.response, b.response),
    )


def combine_takes(
    takes: Sequence[CaptureResult], *, timing_ms: float = 0.1, magnitude_db: float = 0.5
) -> tuple[CaptureResult, list[int]]:
    """Check repeat takes agree and merge them. Returns the merged result and the indices of dropped takes.

    Takes agree when timing is within `timing_ms` and magnitude within `magnitude_db` (pass the config's
    `repeat_timing_ms` and `repeat_magnitude_db`). Two that disagree raise NeedAnotherTake. With three or more, the
    take that disagrees most is dropped, repeatedly, until the rest all agree; if fewer than two are left, the
    capture is rejected. The merged response is the mean of the kept takes' complex responses; its `ir` and other
    fields are the first kept take's.
    """
    if len(takes) < 2:
        raise ValueError("combine_takes needs at least two takes")
    kept = list(range(len(takes)))

    def score(i: int, j: int) -> float:
        d = compare_takes(takes[i], takes[j])
        return max(abs(d.delay_ms) / timing_ms if timing_ms > 0 else math.inf, d.magnitude_db / magnitude_db)

    scores = {(i, j): score(i, j) for i in kept for j in kept if i < j}
    while True:
        worst = {i: max(scores[min(i, j), max(i, j)] for j in kept if j != i) for i in kept}
        if all(v <= 1.0 for v in worst.values()):
            break
        if len(takes) == 2:
            d = compare_takes(takes[0], takes[1])
            raise NeedAnotherTake(
                f"two takes disagree (timing {d.delay_ms:+.3f} ms, magnitude {d.magnitude_db:.2f} dB; "
                f"limits {timing_ms:g} ms and {magnitude_db:g} dB): take a third"
            )
        if len(kept) <= 2:
            raise CaptureRejected(
                f"no two of the {len(takes)} takes agree within {timing_ms:g} ms and {magnitude_db:g} dB"
            )
        totals = {i: sum(scores[min(i, j), max(i, j)] for j in kept if j != i) for i in kept}
        drop = max(kept, key=lambda i: (totals[i], i))
        kept.remove(drop)
    first = takes[kept[0]]
    mean = np.mean([takes[i].response.values for i in kept], axis=0)
    merged = CaptureResult(
        response=Response(first.response.frequencies, mean),
        ir=first.ir,
        ir_start_s=first.ir_start_s,
        sample_rate=first.sample_rate,
        arrival_s=first.arrival_s,
        latency_s=first.latency_s,
        reference_margin_db=min(takes[i].reference_margin_db for i in kept),
        reference_ambiguity_db=min(takes[i].reference_ambiguity_db for i in kept),
        peak_dbfs=max(takes[i].peak_dbfs for i in kept),
        snr_db=min(takes[i].snr_db for i in kept),
        calibrated=first.calibrated,
    )
    return merged, [i for i in range(len(takes)) if i not in kept]


# --- clock drift -------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DriftStimulus:
    """A long buffer with the click on the reference channel at both ends, `separation` samples apart."""

    buffer: Array
    sample_rate: int
    click: Array
    first_offset: int
    separation: int


def build_drift_stimulus(cfg: Config, duration_s: float = 30.0) -> DriftStimulus:
    """The setup-time drift test: a click, `duration_s` of silence, a click, then a short tail."""
    fs = cfg.audio.sample_rate
    click = make_click(fs, cfg.sweep.level_dbfs)
    first = int(round(PRE_ROLL_S * fs))
    sep = int(round(duration_s * fs))
    n = first + sep + click.size + int(round(TAIL_S * fs))
    buf = np.zeros((n, cfg.audio.output_channels))
    ch = cfg.audio.reference_channel - 1
    buf[first : first + click.size, ch] = click
    buf[first + sep : first + sep + click.size, ch] = click
    return DriftStimulus(buffer=buf, sample_rate=fs, click=click, first_offset=first, separation=sep)


@dataclass(frozen=True)
class DriftEstimate:
    ppm: float  # positive: the recording clock runs fast relative to playback (more samples between the clicks)
    warn: bool  # |ppm| above the warning threshold


def estimate_drift(
    recording: npt.ArrayLike, stimulus: DriftStimulus, cfg: Config, warn_ppm: float = DRIFT_WARN_PPM
) -> DriftEstimate:
    """Clock drift between playback and capture, in ppm, from the two clicks' arrivals. Rejects unclear clicks."""
    rec = _mono(recording)
    sw = cfg.sweep
    mid = stimulus.first_offset + stimulus.separation // 2
    if rec.size < stimulus.first_offset + stimulus.separation + 2 * stimulus.click.size:
        raise CaptureRejected("the drift recording ends before the second click")
    a = find_click(rec[:mid], stimulus.click, stimulus.sample_rate, sw.reference_margin_db, sw.ambiguity_db)
    b = find_click(rec[mid:], stimulus.click, stimulus.sample_rate, sw.reference_margin_db, sw.ambiguity_db)
    ppm = ((b.index + mid - a.index) / stimulus.separation - 1.0) * 1e6
    return DriftEstimate(ppm=ppm, warn=abs(ppm) > warn_ppm)


# --- level setup -------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LevelSignal:
    """A play buffer for level setup, with its own levels in dBFS."""

    buffer: Array
    sample_rate: int
    rms_dbfs: float
    peak_dbfs: float


def pink_noise(cfg: Config, duration_s: float = 10.0, seed: int | None = None) -> LevelSignal:
    """Pink noise band-limited to `optimize.band_hz`, on the sub channel, peaking at `sweep.level_dbfs`.

    Seeded (`optimize.seed` unless given), so the same config gives the same buffer.
    """
    fs = cfg.audio.sample_rate
    n = int(round(duration_s * fs))
    rng = np.random.default_rng(cfg.optimize.seed if seed is None else seed)
    spec = sfft.rfft(rng.standard_normal(n))
    freqs = sfft.rfftfreq(n, 1.0 / fs)
    lo, hi = cfg.optimize.band_hz
    shape = np.zeros_like(freqs)
    nz = freqs > 0
    shape[nz] = _band_window(freqs[nz], lo, hi, fs / 2.0, taper_octaves=1.0 / 3.0) / np.sqrt(freqs[nz])
    x = sfft.irfft(spec * shape, n)
    x = x * _fade(n, int(0.1 * fs), int(0.1 * fs))
    x = x / np.max(np.abs(x)) * 10.0 ** (cfg.sweep.level_dbfs / 20.0)
    buf = np.zeros((n, cfg.audio.output_channels))
    buf[:, cfg.audio.sub_channel - 1] = x
    return LevelSignal(buffer=buf, sample_rate=fs, rms_dbfs=rms_dbfs(x), peak_dbfs=peak_dbfs(x))


def click_peak_dbfs(recording: npt.ArrayLike, stimulus: Stimulus) -> float:
    """The recorded click's peak in dBFS: the input peak before the sweep is due."""
    return peak_dbfs(_mono(recording)[: stimulus.sweep_offset])
