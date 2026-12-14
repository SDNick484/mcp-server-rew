"""The log frequency grid every response and the optimizer share, and the complex `Response` type."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

DEFAULT_POINTS_PER_OCTAVE = 48
_DB_FLOOR = 1e-12  # magnitude floor so an exact zero gives -240 dB, not -inf


def log_grid(
    band_hz: tuple[float, float], points_per_octave: int = DEFAULT_POINTS_PER_OCTAVE
) -> npt.NDArray[np.float64]:
    """Log-spaced frequencies from band_hz[0] to band_hz[1] inclusive, spacing at most 1/points_per_octave octave.

    The end points are exact. The point count is ceil(octaves * points_per_octave) + 1, so it never depends on
    floating-point accumulation.
    """
    lo, hi = band_hz
    if not (0 < lo < hi):
        raise ValueError(f"band must satisfy 0 < low < high, got {band_hz!r}")
    if points_per_octave < 1:
        raise ValueError("points_per_octave must be at least 1")
    n = math.ceil(math.log2(hi / lo) * points_per_octave) + 1
    grid: npt.NDArray[np.float64] = np.geomspace(lo, hi, n)
    return grid


@dataclass(frozen=True, eq=False)
class Response:
    """A complex frequency response: strictly increasing frequencies (Hz) and one complex value per frequency."""

    frequencies: npt.NDArray[np.float64]
    values: npt.NDArray[np.complex128]

    def __post_init__(self) -> None:
        f = np.asarray(self.frequencies, dtype=np.float64)
        v = np.asarray(self.values, dtype=np.complex128)
        if f.ndim != 1 or v.shape != f.shape:
            raise ValueError("frequencies and values must be 1-D arrays of the same length")
        if f.size and (not np.all(np.diff(f) > 0) or f[0] <= 0):
            raise ValueError("frequencies must be positive and strictly increasing")
        object.__setattr__(self, "frequencies", f)
        object.__setattr__(self, "values", v)

    def magnitude_db(self) -> npt.NDArray[np.float64]:
        """20 log10 |value|, floored at -240 dB."""
        out: npt.NDArray[np.float64] = 20.0 * np.log10(np.maximum(np.abs(self.values), _DB_FLOOR))
        return out

    def phase_rad(self) -> npt.NDArray[np.float64]:
        """The wrapped phase in radians."""
        out: npt.NDArray[np.float64] = np.angle(self.values)
        return out

    def on_grid(self, grid_hz: npt.NDArray[np.float64]) -> Response:
        """Resample onto grid_hz (linear in log-frequency, on real and imaginary parts). Outside the data: error."""
        if grid_hz.size and (grid_hz[0] < self.frequencies[0] or grid_hz[-1] > self.frequencies[-1]):
            raise ValueError("grid extends beyond the response's frequency range")
        lf = np.log(self.frequencies)
        lg = np.log(grid_hz)
        re = np.interp(lg, lf, self.values.real)
        im = np.interp(lg, lf, self.values.imag)
        return Response(np.asarray(grid_hz, dtype=np.float64), re + 1j * im)
