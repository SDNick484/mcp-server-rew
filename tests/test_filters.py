from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal

from rew_subopt.dsp.base import DeviceLimits, OutputSettings, PeqBand
from rew_subopt.filters import (
    biquad_response,
    cascade_response,
    delay_factor,
    gain_factor,
    low_shelf_coeffs,
    low_shelf_response,
    output_response,
    peaking_coeffs,
    peaking_response,
    polarity_factor,
    quantize,
    quantize_band,
)
from rew_subopt.grid import log_grid

FS = 96000
GRID = log_grid((10.0, 20000.0))


def _db(h: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.abs(h))


def test_peaking_coefficients_match_hand_computed_rbj_example() -> None:
    # w0 = pi/2 (fs/4), Q = 0.5 => alpha = 1; A = 2 (gain 40 log10 2 dB).
    # Cookbook: b = [1 + aA, 0, 1 - aA] = [3, 0, -1]; a = [1 + a/A, 0, 1 - a/A] = [1.5, 0, 0.5]; divide by a0.
    b, a = peaking_coeffs(FS / 4, 0.5, 40 * math.log10(2), FS)
    assert b == pytest.approx([2.0, 0.0, -2.0 / 3.0], abs=1e-12)
    assert a == pytest.approx([1.0, 0.0, 1.0 / 3.0], abs=1e-12)


def test_peaking_response_matches_scipy_freqz() -> None:
    b, a = peaking_coeffs(60.0, 2.5, -7.0, FS)
    _, h = signal.freqz(b, a, worN=GRID, fs=FS)
    assert np.allclose(peaking_response(GRID, 60.0, 2.5, -7.0, FS), h, atol=1e-12)


def test_low_shelf_response_matches_scipy_freqz() -> None:
    b, a = low_shelf_coeffs(105.0, 0.7071, 5.0, FS)
    _, h = signal.freqz(b, a, worN=GRID, fs=FS)
    assert np.allclose(low_shelf_response(GRID, 105.0, 0.7071, 5.0, FS), h, atol=1e-12)


@pytest.mark.parametrize("gain", [-9.0, 3.0, 6.0])
def test_peaking_gain_at_centre_equals_band_gain(gain: float) -> None:
    h = peaking_response(np.array([60.0]), 60.0, 3.0, gain, FS)
    assert _db(h)[0] == pytest.approx(gain, abs=1e-9)


def test_peaking_is_unity_far_away() -> None:
    h = peaking_response(np.array([0.5, 20000.0]), 60.0, 4.0, 6.0, FS)
    assert _db(h)[1] == pytest.approx(0.0, abs=0.3)
    h_dc = peaking_response(np.array([1e-3]), 60.0, 4.0, 6.0, FS)
    assert _db(h_dc)[0] == pytest.approx(0.0, abs=1e-3)


def test_peaking_bandwidth_matches_q() -> None:
    # RBJ: the -/+ half-gain points are Q-bandwidth apart; for a boost, the points at half the dB gain
    # satisfy f_hi - f_lo ~ f0 / Q (exact on the analog prototype, close at 96 kHz for a low f0).
    f0, q, gain = 100.0, 4.0, 6.0
    fine = np.geomspace(20.0, 500.0, 200001)
    mag = _db(peaking_response(fine, f0, q, gain, FS))
    inside = fine[mag >= gain / 2]
    assert (inside[-1] - inside[0]) == pytest.approx(f0 / q, rel=0.01)


def test_zero_gain_is_unity() -> None:
    assert np.allclose(peaking_response(GRID, 80.0, 1.0, 0.0, FS), 1.0, atol=1e-12)


def test_low_shelf_shape() -> None:
    db = _db(low_shelf_response(np.array([1.0, 10000.0]), 105.0, 0.7071, 5.0, FS))
    assert db[0] == pytest.approx(5.0, abs=0.01)
    assert db[1] == pytest.approx(0.0, abs=0.05)


def test_cascade_is_product_and_bypass_is_unity() -> None:
    a = PeqBand(50.0, 2.0, 4.0)
    b = PeqBand(90.0, 3.0, -5.0)
    off = PeqBand(70.0, 1.0, 10.0, bypass=True)
    expected = peaking_response(GRID, 50.0, 2.0, 4.0, FS) * peaking_response(GRID, 90.0, 3.0, -5.0, FS)
    assert np.allclose(cascade_response([a, off, b], GRID, FS), expected)
    assert np.allclose(cascade_response([off], GRID, FS), 1.0)
    assert np.allclose(cascade_response([], GRID, FS), 1.0)


def test_factors() -> None:
    assert gain_factor(-6.0) == pytest.approx(10 ** (-6 / 20))
    assert polarity_factor(True) == -1 and polarity_factor(False) == 1
    f = np.array([100.0, 250.0])
    d = delay_factor(f, 2.0)
    assert np.allclose(np.abs(d), 1.0)
    assert np.allclose(np.angle(d), -2 * np.pi * f * 0.002 + 2 * np.pi * np.round(f * 0.002))


def test_output_response_composes_and_mute() -> None:
    s = OutputSettings(gain_db=-3.0, delay_ms=1.5, invert=True, peq=(PeqBand(60.0, 2.0, 3.0),))
    expected = gain_factor(-3.0) * -1 * delay_factor(GRID, 1.5) * peaking_response(GRID, 60.0, 2.0, 3.0, FS)
    assert np.allclose(output_response(s, GRID, FS), expected)
    assert np.all(output_response(OutputSettings(mute=True), GRID, FS) == 0)


def test_responses_are_vectorised_and_shaped_like_input() -> None:
    assert peaking_response(GRID, 60.0, 2.0, 3.0).shape == GRID.shape
    assert biquad_response([1, 0, 0], [1, 0, 0], GRID).shape == GRID.shape


LIMITS = DeviceLimits()


def test_quantize_rounds_to_steps() -> None:
    s = OutputSettings(gain_db=-3.04, delay_ms=1.0)
    q = quantize(s, LIMITS)
    assert q.gain_db == pytest.approx(-3.0)
    assert q.delay_ms / LIMITS.delay_step_ms == pytest.approx(round(q.delay_ms / LIMITS.delay_step_ms))


def test_quantize_never_gains_above_zero() -> None:
    assert quantize(OutputSettings(gain_db=0.04), LIMITS).gain_db == 0.0
    assert quantize(OutputSettings(gain_db=5.0), LIMITS).gain_db == 0.0
    assert quantize(OutputSettings(gain_db=-500.0), LIMITS).gain_db == -127.0


def test_quantize_clamps_delay() -> None:
    assert quantize(OutputSettings(delay_ms=-1.0), LIMITS).delay_ms == 0.0
    assert quantize(OutputSettings(delay_ms=99.0), LIMITS).delay_ms <= LIMITS.max_delay_ms


def test_quantize_delay_never_exceeds_max_when_not_step_multiple() -> None:
    lim = DeviceLimits(max_delay_ms=1.0, delay_step_ms=0.3)
    assert quantize(OutputSettings(delay_ms=5.0), lim).delay_ms == pytest.approx(0.9)


def test_quantize_boost_never_exceeds_cap() -> None:
    band = PeqBand(60.0, 2.0, 3.04)
    assert quantize_band(band, LIMITS, max_boost_db=3.0).gain_db == pytest.approx(3.0)
    # a cap that is not a step multiple is rounded down, never up
    assert quantize_band(PeqBand(60.0, 2.0, 3.0), LIMITS, max_boost_db=2.97).gain_db == pytest.approx(2.9)
    assert quantize_band(PeqBand(60.0, 2.0, -20.0), LIMITS, max_boost_db=3.0).gain_db == pytest.approx(-20.0)


def test_quantize_band_clamps_freq_and_q_and_keeps_bypass() -> None:
    b = quantize_band(PeqBand(5.0, 500.0, 1.0, bypass=True), LIMITS)
    assert b.freq_hz == 10.0 and b.q == 128.0 and b.bypass


def test_quantize_is_idempotent_and_within_limits_for_many_values() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        s = OutputSettings(
            gain_db=float(rng.uniform(-30, 10)),
            delay_ms=float(rng.uniform(-5, 30)),
            peq=tuple(
                PeqBand(float(rng.uniform(1, 30000)), float(rng.uniform(0.1, 200)), float(rng.uniform(-20, 10)))
                for _ in range(3)
            ),
        )
        q = quantize(s, LIMITS, max_boost_db=3.0)
        assert q.gain_db <= 0.0
        assert 0.0 <= q.delay_ms <= LIMITS.max_delay_ms
        for b in q.peq:
            assert b.gain_db <= 3.0 + 1e-9
            assert LIMITS.q_range[0] <= b.q <= LIMITS.q_range[1]
            assert LIMITS.freq_range_hz[0] <= b.freq_hz <= LIMITS.freq_range_hz[1]
        assert quantize(q, LIMITS, max_boost_db=3.0) == q
