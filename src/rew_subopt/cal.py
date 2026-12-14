"""UMIK-1 style microphone calibration files: parse, put on the frequency grid, apply, and scale to SPL.

The file is plain text. Data rows are `frequency_hz  dB` (an optional third phase column is ignored), separated by
spaces, tabs, commas, or semicolons. Lines starting with `*` or `"` are comments, and other lines that do not start
with a number (a column header such as `Freq(Hz) dB`) are skipped. The sensitivity is read from a `Sens Factor`
line (`"Sens Factor =-1.378dB, AGain =18dB, SERNO: ..."`) or a `Sensitivity` line, quoted, starred, or bare.

The calibration is magnitude only: the measured response is divided by the mic's own response, and its phase is left
alone. The sensitivity sets the absolute SPL scale, see `Calibration.spl_db`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rew_subopt.errors import ConfigError
from rew_subopt.grid import Response

# The sound pressure level the sensitivity figure refers to: the level of a standard acoustic calibrator.
REFERENCE_SPL_DB = 94.0
# dBFS here follows AES17: a full-scale sine reads 0 dBFS RMS, so an RMS value r reads 20 log10(r * sqrt(2)).
_SINE_RMS_TO_DBFS = 20.0 * math.log10(math.sqrt(2.0))

_SENS_RE = re.compile(r"sens(?:itivity)?(?:\s*factor)?\s*[=:]?\s*([-+]?\d+(?:\.\d*)?)\s*db", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[\s,;]+")


@dataclass(frozen=True, eq=False)
class Calibration:
    """A mic calibration: its magnitude response in dB at `frequencies`, and the sensitivity in dB if given."""

    frequencies: npt.NDArray[np.float64]
    db: npt.NDArray[np.float64]
    sensitivity_db: float | None

    def db_on_grid(self, grid_hz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The calibration in dB on grid_hz: linear in log frequency, holding the end values outside its range."""
        out: npt.NDArray[np.float64] = np.interp(np.log(grid_hz), np.log(self.frequencies), self.db)
        return out

    def apply(self, response: Response) -> Response:
        """Remove the mic's own response from a measured response (magnitude only; the phase is unchanged)."""
        gain = 10.0 ** (-self.db_on_grid(response.frequencies) / 20.0)
        return Response(response.frequencies, response.values * gain)

    def spl_db(self, rms_dbfs: float) -> float:
        """Sound pressure level for a recorded RMS level `rms_dbfs` (20 log10 of the plain RMS, full scale = 1).

        Model: the sensitivity figure is the AES17 level (a full-scale sine reads 0 dBFS) the mic records for a
        94 dB SPL calibrator, so SPL = 94 + (level in AES17 dBFS) - sensitivity. Unverified against a calibrator.
        """
        if self.sensitivity_db is None:
            raise ConfigError(["The calibration file has no sensitivity (Sens Factor) line, so SPL is unknown."])
        return REFERENCE_SPL_DB + rms_dbfs + _SINE_RMS_TO_DBFS - self.sensitivity_db


def _number(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_cal(text: str, source: str = "calibration file") -> Calibration:
    """Parse the text of a calibration file. Raises ConfigError listing every problem found."""
    problems: list[str] = []
    sensitivity: float | None = None
    rows: list[tuple[float, float]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().lstrip("﻿")
        if not line:
            continue
        m = _SENS_RE.search(line)
        if m and sensitivity is None:
            sensitivity = float(m.group(1))
        if line[0] in "*\"'" or m:
            continue
        tokens = [t for t in _SPLIT_RE.split(line) if t]
        first = _number(tokens[0])
        if first is None:
            continue  # a column header or other text line
        second = _number(tokens[1]) if len(tokens) > 1 else None
        if second is None:
            problems.append(f"{source} line {lineno}: expected a frequency and a dB value, got {raw.strip()!r}.")
            continue
        if first <= 0:
            problems.append(f"{source} line {lineno}: frequency must be above 0, got {first:g}.")
            continue
        rows.append((first, second))
    if len(rows) < 2:
        problems.append(f"{source}: needs at least two frequency and dB rows, found {len(rows)}.")
    freqs = np.array([r[0] for r in rows], dtype=np.float64)
    db = np.array([r[1] for r in rows], dtype=np.float64)
    if freqs.size >= 2 and not np.all(np.diff(freqs) > 0):
        problems.append(f"{source}: frequencies must be strictly increasing.")
    if problems:
        raise ConfigError(problems)
    return Calibration(frequencies=freqs, db=db, sensitivity_db=sensitivity)


def load_cal(path: str | Path) -> Calibration:
    """Read and parse a calibration file (`~` is expanded). Raises ConfigError if it is missing or invalid."""
    target = Path(path).expanduser()
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ConfigError([f"Cannot read the calibration file {target}: {e.strerror or e}."]) from e
    return parse_cal(text, source=str(target))
