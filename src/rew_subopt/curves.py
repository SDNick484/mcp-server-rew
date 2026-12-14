"""Target (house) curves as magnitudes in dB on a frequency grid: the built-in `harman` low shelf, `flat`, and REW
house curve files.

All functions are vectorised over the grid (Hz) and return a float64 dB array of the same shape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from rew_subopt.config import Config
from rew_subopt.errors import ConfigError
from rew_subopt.filters import DEFAULT_SAMPLE_RATE, low_shelf_response

HARMAN_Q = 0.7071067811865476  # 1/sqrt(2): a maximally flat shelf, no overshoot

FloatArray = npt.NDArray[np.float64]


def flat_db(freqs_hz: npt.ArrayLike) -> FloatArray:
    """0 dB everywhere."""
    return np.zeros(np.asarray(freqs_hz, dtype=np.float64).shape, dtype=np.float64)


def harman_db(
    freqs_hz: npt.ArrayLike, gain_db: float = 5.0, corner_hz: float = 105.0, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> FloatArray:
    """The Harman bass shelf: an RBJ low shelf of `gain_db` (default +5) with its corner at `corner_hz` (default 105)
    and Q 1/sqrt(2). Close to `gain_db` well below the corner and 0 dB well above it; half the gain at the corner.

    Signature: harman_db(freqs_hz, gain_db=5.0, corner_hz=105.0, sample_rate=96000).
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    if gain_db == 0.0:
        return np.zeros(f.shape, dtype=np.float64)
    mag = np.abs(low_shelf_response(f, corner_hz, HARMAN_Q, gain_db, sample_rate))
    out: FloatArray = 20.0 * np.log10(mag)
    return out


def parse_house_curve(text: str, source: str = "house curve") -> tuple[FloatArray, FloatArray]:
    """Parse a REW house curve: lines of `frequency dB` separated by whitespace, commas, or semicolons; lines whose
    first non-blank character is `*` are comments, as are blank lines. Returns (frequencies_hz, db), sorted.

    Raises ConfigError for a malformed line, a non-positive frequency, a repeated frequency, or no data lines.
    """
    freqs: list[float] = []
    dbs: list[float] = []
    problems: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().lstrip("﻿")
        if not line or line.startswith("*"):
            continue
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            if len(parts) < 2:
                raise ValueError
            f, d = float(parts[0]), float(parts[1])
        except ValueError:
            problems.append(f"{source} line {lineno}: expected 'frequency dB', got {raw.strip()!r}.")
            continue
        if not (f > 0 and np.isfinite(f) and np.isfinite(d)):
            problems.append(f"{source} line {lineno}: frequency must be positive and values finite.")
            continue
        freqs.append(f)
        dbs.append(d)
    if not problems and not freqs:
        problems.append(f"{source} has no data lines.")
    if not problems and len(set(freqs)) != len(freqs):
        problems.append(f"{source} repeats a frequency.")
    if problems:
        raise ConfigError(problems)
    order = np.argsort(freqs)
    return np.asarray(freqs, dtype=np.float64)[order], np.asarray(dbs, dtype=np.float64)[order]


def load_house_curve(path: str | Path) -> tuple[FloatArray, FloatArray]:
    """Read and parse a REW house curve file (`~` is expanded). Raises ConfigError if unreadable or malformed."""
    p = Path(path).expanduser()
    try:
        text = p.read_text(encoding="utf-8-sig")
    except OSError as e:
        raise ConfigError([f"Cannot read house curve {p}: {e.strerror or e}."]) from e
    except UnicodeDecodeError as e:
        raise ConfigError([f"House curve {p} is not text: {e}."]) from e
    return parse_house_curve(text, source=str(p))


def interpolate_curve(curve_freqs_hz: npt.ArrayLike, curve_db: npt.ArrayLike, freqs_hz: npt.ArrayLike) -> FloatArray:
    """Interpolate a curve linearly in log frequency, holding the end values flat outside its range."""
    out: FloatArray = np.interp(
        np.log(np.asarray(freqs_hz, dtype=np.float64)),
        np.log(np.asarray(curve_freqs_hz, dtype=np.float64)),
        np.asarray(curve_db, dtype=np.float64),
    )
    return out


def curve_db(
    name_or_path: str,
    freqs_hz: npt.ArrayLike,
    *,
    harman_gain_db: float = 5.0,
    harman_corner_hz: float = 105.0,
) -> FloatArray:
    """The named curve (`harman`, `flat`) or the house curve file at that path, in dB on `freqs_hz`."""
    if name_or_path == "harman":
        return harman_db(freqs_hz, harman_gain_db, harman_corner_hz)
    if name_or_path == "flat":
        return flat_db(freqs_hz)
    f, d = load_house_curve(name_or_path)
    return interpolate_curve(f, d, freqs_hz)


def target_for(cfg: Config, grid: npt.ArrayLike) -> FloatArray:
    """The target magnitude in dB on `grid` for `cfg.optimize.house_curve`, with the Harman gain and corner from
    the same section.

    Signature: target_for(cfg: Config, grid: frequencies in Hz) -> float64 dB array like grid.
    """
    o = cfg.optimize
    return curve_db(o.house_curve, grid, harman_gain_db=o.harman_gain_db, harman_corner_hz=o.harman_corner_hz)
