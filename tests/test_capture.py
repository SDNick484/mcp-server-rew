"""The capture pipeline against synthetic recordings built from a known response (no room simulator, no audio)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy import fft as sfft
from scipy import signal

from rew_subopt.cal import Calibration
from rew_subopt.capture import (
    CaptureResult,
    NeedAnotherTake,
    Stimulus,
    analyse,
    build_drift_stimulus,
    build_stimulus,
    click_peak_dbfs,
    combine_takes,
    estimate_drift,
    peak_dbfs,
    pink_noise,
    relative_delay_s,
)
from rew_subopt.config import Config, parse_config
from rew_subopt.errors import CaptureRejected
from rew_subopt.grid import Response

FS = 16000  # high enough for the 2 to 4 kHz click, low enough to keep the tests fast
Array = npt.NDArray[np.float64]


def make_cfg(**sweep: Any) -> Config:
    return parse_config(
        {
            "audio": {"sample_rate": FS, "output_channels": 3, "reference_channel": 1, "sub_channel": 3},
            "sweep": {"length_s": 1.0, "click_gap_ms": 300, **sweep},
            "dsp": {"outputs": {"A": 1, "B": 2}},
        }
    )


CFG = make_cfg()


def sub_response(f: Array) -> npt.NDArray[np.complex128]:
    """A known sub: 2nd-order high-pass at 25 Hz times 2nd-order low-pass at 90 Hz, gain 0.3."""
    w = 2 * np.pi * f
    b_hp, a_hp = signal.butter(2, 2 * np.pi * 25, btype="highpass", analog=True)
    b_lp, a_lp = signal.butter(2, 2 * np.pi * 90, btype="lowpass", analog=True)
    _, h_hp = signal.freqs(b_hp, a_hp, w)
    _, h_lp = signal.freqs(b_lp, a_lp, w)
    out: npt.NDArray[np.complex128] = 0.3 * h_hp * h_lp
    return out


def simulate(
    stim: Stimulus,
    *,
    sub_delay_s: float,
    ref_delay_s: float = 0.002,
    latency_s: float = 0.0,
    noise: Array | None = None,
    drift_ppm_samples: int = 0,
    extra_click_s: float | None = None,
    click_gain: float = 0.5,
) -> Array:
    """The mic signal: the reference click through a pure delay, the sweep through sub_response, plus latency."""
    n = stim.buffer.shape[0]
    nfft = sfft.next_fast_len(2 * n)
    f = sfft.rfftfreq(nfft, 1 / FS)
    ref = sfft.rfft(stim.buffer[:, stim.reference_channel], nfft) * click_gain
    y = ref * np.exp(-2j * np.pi * f * (latency_s + ref_delay_s))
    if extra_click_s is not None:
        y = y + ref * np.exp(-2j * np.pi * f * (latency_s + ref_delay_s + extra_click_s))
    fz = np.maximum(f, 1e-6)
    sub = sfft.rfft(stim.buffer[:, stim.sub_channel], nfft) * sub_response(fz)
    y = y + sub * np.exp(-2j * np.pi * f * (latency_s + sub_delay_s))
    rec: Array = sfft.irfft(y, nfft)
    if drift_ppm_samples:
        # Resampling a padded copy by one part in `pad` gives a clock drift of 1e6 / pad ppm per extra sample.
        pad = 200_000
        rec = signal.resample(
            rec[:pad] if rec.size >= pad else np.pad(rec, (0, pad - rec.size)), pad + drift_ppm_samples
        )
    rec = rec[:n]
    if noise is not None:
        rec = rec + noise[:n]
    return rec


def lowband_noise(n: int, rms: float, seed: int) -> Array:
    x = np.random.default_rng(seed).standard_normal(n)
    x = signal.sosfilt(signal.butter(4, 300, fs=FS, output="sos"), x)
    out: Array = x / np.sqrt(np.mean(x**2)) * rms
    return out


def white_noise(n: int, rms: float, seed: int) -> Array:
    return np.random.default_rng(seed).standard_normal(n) * rms


# --- the stimulus ------------------------------------------------------------------------------------------------


def test_stimulus_layout_and_level() -> None:
    stim = build_stimulus(CFG, "A")
    limit = 10 ** (CFG.sweep.level_dbfs / 20)
    assert np.max(np.abs(stim.buffer)) <= limit * (1 + 1e-12)
    assert peak_dbfs(stim.sweep) == pytest.approx(CFG.sweep.level_dbfs)
    assert stim.buffer.shape[1] == 3
    ref = stim.buffer[:, 0]
    sub = stim.buffer[:, 2]
    assert not stim.buffer[:, 1].any()
    assert np.flatnonzero(ref).min() >= stim.click_offset
    assert np.flatnonzero(ref).max() < stim.click_offset + stim.click.size
    assert np.flatnonzero(sub).min() >= stim.sweep_offset
    assert stim.sweep_offset - (stim.click_offset + stim.click.size) == round(0.3 * FS)
    assert stim.sweep.size == FS
    assert stim.sweep[0] == 0.0  # faded in


def test_click_is_band_limited_to_2_to_4_khz() -> None:
    stim = build_stimulus(CFG)
    spec = np.abs(np.fft.rfft(stim.click, 8192))
    f = np.fft.rfftfreq(8192, 1 / FS)
    assert 2000 <= f[np.argmax(spec)] <= 4000
    assert np.max(spec[f < 1000]) < 0.01 * np.max(spec)


def test_sweep_highpass_per_sub() -> None:
    cfg = make_cfg(highpass_hz=12, highpass_hz_by_sub={"B": 30})
    a, b = build_stimulus(cfg, "A"), build_stimulus(cfg, "B")
    assert a.highpass_hz == 12 and b.highpass_hz == 30
    f = np.fft.rfftfreq(4 * FS, 1 / FS)
    sa, sb = np.abs(np.fft.rfft(a.sweep, 4 * FS)), np.abs(np.fft.rfft(b.sweep, 4 * FS))
    band = (f > 14) & (f < 18)
    assert np.mean(sb[band]) < 0.2 * np.mean(sa[band])  # B's 30 Hz high-pass removes most of 14 to 18 Hz


def test_low_sample_rate_rejected_for_click() -> None:
    cfg = parse_config({"audio": {"sample_rate": 8000}, "sweep": {"length_s": 1.0}})
    with pytest.raises(ValueError, match="too low"):
        build_stimulus(cfg)


# --- analyse -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sub_s", "ref_s", "latency_s"),
    [(0.0071, 0.0023, 0.0042), (0.0010, 0.0120, 0.0500)],  # the second sub is closer than the reference speaker
)
def test_recovers_known_response_relative_to_reference(sub_s: float, ref_s: float, latency_s: float) -> None:
    stim = build_stimulus(CFG, "A")
    rec = simulate(stim, sub_delay_s=sub_s, ref_delay_s=ref_s, latency_s=latency_s)
    res = analyse(rec, stim, CFG)
    grid = res.response.frequencies
    expected = Response(grid, sub_response(grid) * np.exp(-2j * np.pi * grid * (sub_s - ref_s)))
    assert np.max(np.abs(res.response.magnitude_db() - expected.magnitude_db())) < 0.1
    assert abs(relative_delay_s(res.response, expected)) < 5e-6
    phase_err = np.angle(res.response.values * np.conj(expected.values))
    assert np.max(np.abs(phase_err)) < np.radians(2)
    assert res.latency_s == pytest.approx(latency_s + ref_s, abs=1e-5)
    assert res.ir_start_s < res.arrival_s < res.ir_start_s + res.ir.size / FS
    assert res.snr_db > 60 and res.reference_margin_db > 40
    assert not res.calibrated


def test_stream_offset_does_not_change_relative_timing_between_subs() -> None:
    stim_a, stim_b = build_stimulus(CFG, "A"), build_stimulus(CFG, "B")
    a = analyse(simulate(stim_a, sub_delay_s=0.0040, latency_s=0.0031), stim_a, CFG)
    b = analyse(simulate(stim_b, sub_delay_s=0.0065, latency_s=0.0117), stim_b, CFG)
    assert b.latency_s - a.latency_s == pytest.approx(0.0086, abs=1e-5)  # the stream offsets differ ...
    assert relative_delay_s(b.response, a.response) == pytest.approx(0.0025, abs=1e-5)  # ... the timing does not


def test_clock_drift_of_a_few_ppm_stays_within_tolerance() -> None:
    stim_a, stim_b = build_stimulus(CFG, "A"), build_stimulus(CFG, "B")
    a = analyse(simulate(stim_a, sub_delay_s=0.0040, latency_s=0.003, drift_ppm_samples=1), stim_a, CFG)
    b = analyse(simulate(stim_b, sub_delay_s=0.0065, latency_s=0.009, drift_ppm_samples=1), stim_b, CFG)
    tol_s = CFG.sweep.repeat_timing_ms / 1000
    assert abs(relative_delay_s(b.response, a.response) - 0.0025) < tol_s / 10
    clean = analyse(simulate(stim_a, sub_delay_s=0.0040, latency_s=0.003), stim_a, CFG)
    assert abs(relative_delay_s(a.response, clean.response)) < tol_s / 10


def test_noise_lowers_snr_and_trips_rejection_at_threshold() -> None:
    stim = build_stimulus(CFG)
    n = stim.buffer.shape[0]
    quiet = analyse(simulate(stim, sub_delay_s=0.005, noise=lowband_noise(n, 1e-4, 1)), stim, CFG)
    noisy_rec = simulate(stim, sub_delay_s=0.005, noise=lowband_noise(n, 1e-3, 1))
    noisy = analyse(noisy_rec, stim, make_cfg(sweep_snr_db=1))
    assert noisy.snr_db == pytest.approx(quiet.snr_db - 20, abs=1.0)
    s = noisy.snr_db
    analyse(noisy_rec, stim, make_cfg(sweep_snr_db=s - 0.1))
    with pytest.raises(CaptureRejected, match="SNR"):
        analyse(noisy_rec, stim, make_cfg(sweep_snr_db=s + 0.1))
    with pytest.raises(CaptureRejected, match="SNR"):
        analyse(simulate(stim, sub_delay_s=0.005, noise=lowband_noise(n, 1e-2, 1)), stim, CFG)


def test_clipped_input_is_rejected() -> None:
    stim = build_stimulus(CFG)
    rec = simulate(stim, sub_delay_s=0.005)
    rec = rec / np.max(np.abs(rec)) * 0.95  # -0.45 dBFS, above the -1 dBFS limit
    with pytest.raises(CaptureRejected, match="clip"):
        analyse(rec, stim, CFG)
    analyse(rec * 0.8, stim, CFG)  # -2.4 dBFS is fine


def test_missing_click_is_rejected() -> None:
    stim = build_stimulus(CFG)
    n = stim.buffer.shape[0]
    silent = simulate(stim, sub_delay_s=0.005, click_gain=0.0)
    with pytest.raises(CaptureRejected, match="timing click"):
        analyse(silent, stim, CFG)
    noisy = silent + white_noise(n, 1e-4, 2)
    with pytest.raises(CaptureRejected, match="noise floor"):
        analyse(noisy, stim, CFG)


def test_weak_click_fails_the_margin() -> None:
    stim = build_stimulus(CFG)
    n = stim.buffer.shape[0]
    rec = simulate(stim, sub_delay_s=0.005, click_gain=0.002, noise=white_noise(n, 1e-3, 3))
    with pytest.raises(CaptureRejected, match="noise floor"):
        analyse(rec, stim, CFG)


def test_doubled_click_is_rejected_not_guessed() -> None:
    stim = build_stimulus(CFG)
    rec = simulate(stim, sub_delay_s=0.005, extra_click_s=0.08)
    with pytest.raises(CaptureRejected, match="ambiguous"):
        analyse(rec, stim, CFG)
    # A reflection well below the ambiguity limit is accepted.
    n = stim.buffer.shape[0]
    reflected = simulate(stim, sub_delay_s=0.005) + 0.2 * (
        simulate(stim, sub_delay_s=0.005, extra_click_s=0.003) - simulate(stim, sub_delay_s=0.005)
    )
    assert analyse(reflected[:n], stim, CFG).reference_ambiguity_db > CFG.sweep.ambiguity_db


def test_short_recording_is_rejected() -> None:
    stim = build_stimulus(CFG)
    rec = simulate(stim, sub_delay_s=0.005)
    with pytest.raises(CaptureRejected, match="shorter"):
        analyse(rec[: stim.sweep_end - 10], stim, CFG)


def test_calibration_is_applied() -> None:
    stim = build_stimulus(CFG)
    rec = simulate(stim, sub_delay_s=0.005)
    cal = Calibration(np.array([10.0, 1000.0]), np.array([2.0, 2.0]), -1.0)
    plain, calibrated = analyse(rec, stim, CFG), analyse(rec, stim, CFG, cal)
    assert calibrated.calibrated
    assert np.allclose(calibrated.response.magnitude_db(), plain.response.magnitude_db() - 2.0)
    assert np.allclose(np.angle(calibrated.response.values), np.angle(plain.response.values))


def test_deterministic() -> None:
    stim1, stim2 = build_stimulus(CFG, "A"), build_stimulus(CFG, "A")
    assert np.array_equal(stim1.buffer, stim2.buffer)
    n = stim1.buffer.shape[0]
    rec = simulate(stim1, sub_delay_s=0.005, noise=lowband_noise(n, 1e-4, 4))
    r1, r2 = analyse(rec, stim1, CFG), analyse(rec.copy(), stim2, CFG)
    assert np.array_equal(r1.response.values, r2.response.values)
    assert np.array_equal(r1.ir, r2.ir)
    assert r1.snr_db == r2.snr_db and r1.arrival_s == r2.arrival_s


# --- repeat takes ------------------------------------------------------------------------------------------------


def _take(stim: Stimulus, seed: int, sub_delay_s: float = 0.005, gain: float = 1.0) -> CaptureResult:
    n = stim.buffer.shape[0]
    rec = simulate(stim, sub_delay_s=sub_delay_s, latency_s=0.001 * seed, noise=lowband_noise(n, 1e-4, seed))
    res = analyse(rec * gain, stim, CFG)
    return res


@pytest.fixture(scope="module")
def takes() -> dict[str, CaptureResult]:
    stim = build_stimulus(CFG)
    return {
        "a": _take(stim, 1),
        "b": _take(stim, 2),
        "late": _take(stim, 3, sub_delay_s=0.0055),  # 0.5 ms late: a slipped reference, say
        "loud": _take(stim, 4, gain=1.2),  # 1.6 dB louder
    }


def test_two_agreeing_takes_are_averaged(takes: dict[str, CaptureResult]) -> None:
    merged, dropped = combine_takes([takes["a"], takes["b"]])
    assert dropped == []
    expected = (takes["a"].response.values + takes["b"].response.values) / 2
    assert np.allclose(merged.response.values, expected)


def test_two_disagreeing_takes_ask_for_a_third(takes: dict[str, CaptureResult]) -> None:
    with pytest.raises(NeedAnotherTake, match="take a third"):
        combine_takes([takes["a"], takes["late"]])
    with pytest.raises(NeedAnotherTake):
        combine_takes([takes["loud"], takes["b"]])


def test_outlier_of_three_is_dropped(takes: dict[str, CaptureResult]) -> None:
    for order, outlier in (
        (["a", "late", "b"], 1),
        (["late", "a", "b"], 0),
        (["a", "b", "loud"], 2),
    ):
        merged, dropped = combine_takes([takes[k] for k in order])
        assert dropped == [outlier]
        assert abs(relative_delay_s(merged.response, takes["a"].response)) < 1e-5


def test_three_that_all_disagree_are_rejected(takes: dict[str, CaptureResult]) -> None:
    with pytest.raises(CaptureRejected, match="no two"):
        combine_takes([takes["a"], takes["late"], takes["loud"]])


def test_combine_needs_two() -> None:
    with pytest.raises(ValueError):
        combine_takes([])


def test_relative_delay_ignores_polarity() -> None:
    grid = np.geomspace(20, 120, 50)
    base = sub_response(grid)
    a = Response(grid, -base * np.exp(-2j * np.pi * grid * 0.003))
    assert relative_delay_s(a, Response(grid, base)) == pytest.approx(0.003, abs=1e-9)


# --- drift -------------------------------------------------------------------------------------------------------


def _drift_recording(cfg: Config, extra: int) -> tuple[Array, int]:
    stim = build_drift_stimulus(cfg, duration_s=10.0)
    x = stim.buffer[:, 0] * 0.5  # reference channel 1
    x = np.roll(x, 37)  # stream latency
    n = x.size
    return signal.resample(x, n + extra), n


@pytest.mark.parametrize("extra", [0, 1, -1])
def test_drift_estimate_a_few_ppm(extra: int) -> None:
    rec, n = _drift_recording(CFG, extra)
    est = estimate_drift(rec, build_drift_stimulus(CFG, duration_s=10.0), CFG)
    assert est.ppm == pytest.approx(extra / n * 1e6, abs=0.3)
    assert abs(extra / n * 1e6) < 10 and not est.warn


def test_large_drift_warns() -> None:
    rec, n = _drift_recording(CFG, 40)
    est = estimate_drift(rec, build_drift_stimulus(CFG, duration_s=10.0), CFG)
    assert est.ppm == pytest.approx(40 / n * 1e6, abs=0.5)
    assert est.ppm > 100 and est.warn


def test_drift_missing_second_click_is_rejected() -> None:
    stim = build_drift_stimulus(CFG, duration_s=10.0)
    x = stim.buffer[:, 0].copy()
    x[stim.first_offset + stim.separation // 2 :] = 0
    with pytest.raises(CaptureRejected):
        estimate_drift(x, stim, CFG)


# --- level setup -------------------------------------------------------------------------------------------------


def test_pink_noise_band_level_and_determinism() -> None:
    p1, p2 = pink_noise(CFG, duration_s=2.0), pink_noise(CFG, duration_s=2.0)
    assert np.array_equal(p1.buffer, p2.buffer)
    assert not np.array_equal(p1.buffer, pink_noise(CFG, duration_s=2.0, seed=99).buffer)
    x = p1.buffer[:, 2]
    assert not p1.buffer[:, :2].any()
    assert p1.peak_dbfs == pytest.approx(CFG.sweep.level_dbfs)
    assert p1.rms_dbfs < p1.peak_dbfs - 6
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(x.size, 1 / FS)
    lo, hi = CFG.optimize.band_hz
    in_band = spec[(f >= lo) & (f <= hi)].sum()
    assert in_band / spec.sum() > 0.85
    # Pink: equal energy per octave, so 20 to 40 Hz and 60 to 120 Hz carry about the same.
    e1 = spec[(f >= 30) & (f < 45)].sum()
    e2 = spec[(f >= 60) & (f < 90)].sum()
    assert math.isclose(10 * math.log10(e1 / e2), 0, abs_tol=1.5)


def test_click_peak() -> None:
    stim = build_stimulus(CFG)
    rec = simulate(stim, sub_delay_s=0.005, click_gain=0.5)
    assert click_peak_dbfs(rec, stim) == pytest.approx(CFG.sweep.level_dbfs + 20 * math.log10(0.5), abs=0.5)
