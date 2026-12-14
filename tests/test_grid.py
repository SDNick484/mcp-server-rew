from __future__ import annotations

import math

import numpy as np
import pytest

from rew_subopt.grid import Response, log_grid


def test_default_band_point_count_and_ends() -> None:
    g = log_grid((20, 120))
    assert len(g) == math.ceil(math.log2(6) * 48) + 1 == 126
    assert g[0] == 20 and g[-1] == pytest.approx(120)


def test_spacing_is_uniform_and_at_most_one_48th_octave() -> None:
    g = log_grid((20, 120))
    steps = np.diff(np.log2(g))
    assert np.allclose(steps, steps[0])
    assert steps[0] <= 1 / 48 + 1e-12


def test_exact_octaves() -> None:
    g = log_grid((20, 80), points_per_octave=12)
    assert len(g) == 25
    assert g[12] == pytest.approx(40)


def test_deterministic() -> None:
    assert np.array_equal(log_grid((20, 120)), log_grid((20, 120)))


@pytest.mark.parametrize("band", [(0, 10), (10, 10), (120, 20)])
def test_bad_band(band: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        log_grid(band)


def test_bad_points_per_octave() -> None:
    with pytest.raises(ValueError):
        log_grid((20, 120), 0)


def test_response_magnitude_and_phase() -> None:
    r = Response(np.array([20.0, 40.0, 80.0]), np.array([1 + 0j, 2j, 0j]))
    assert r.magnitude_db() == pytest.approx([0.0, 20 * math.log10(2), -240.0])
    assert r.phase_rad()[1] == pytest.approx(math.pi / 2)


def test_response_validates_shape_and_order() -> None:
    with pytest.raises(ValueError):
        Response(np.array([20.0, 40.0]), np.array([1 + 0j]))
    with pytest.raises(ValueError):
        Response(np.array([40.0, 20.0]), np.array([1 + 0j, 1 + 0j]))
    with pytest.raises(ValueError):
        Response(np.array([0.0, 20.0]), np.array([1 + 0j, 1 + 0j]))


def test_response_on_grid() -> None:
    f = np.array([10.0, 100.0, 1000.0])
    r = Response(f, np.array([1 + 0j, 2 + 0j, 3 + 0j]))
    out = r.on_grid(np.array([10.0, 100.0]))
    assert out.values.real == pytest.approx([1, 2])
    with pytest.raises(ValueError):
        r.on_grid(np.array([5.0, 100.0]))
