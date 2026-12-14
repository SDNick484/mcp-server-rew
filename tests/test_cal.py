from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rew_subopt.cal import Calibration, load_cal, parse_cal
from rew_subopt.errors import ConfigError
from rew_subopt.grid import Response, log_grid

FIXTURE = Path(__file__).parent / "fixtures" / "umik1_example_cal.txt"


def test_parse_fixture() -> None:
    cal = load_cal(FIXTURE)
    assert cal.sensitivity_db == pytest.approx(-1.25)
    assert cal.frequencies[0] == 10.0 and cal.frequencies[-1] == 20000.0
    assert cal.db[2] == 0.0
    assert cal.frequencies.size == 8


@pytest.mark.parametrize(
    "header",
    [
        '"Sens Factor =-1.25dB, AGain =18dB, SERNO: EXAMPLE"',
        "Sens Factor =-1.25dB, SESNO: EXAMPLE",
        "*Sens Factor = -1.25 dB",
        '"Sensitivity: -1.25 dB"',
        "* sensitivity -1.25dB",
    ],
)
def test_header_variants(header: str) -> None:
    cal = parse_cal(f"{header}\n20 1.0\n40 2.0\n")
    assert cal.sensitivity_db == pytest.approx(-1.25)
    assert list(cal.db) == [1.0, 2.0]


def test_comments_column_header_separators_and_phase_column() -> None:
    text = '* a comment\n"another comment"\nFreq(Hz)  dB  Phase\n\n20,1.5,10\n40;2.5;20\n80\t-0.5\t30\n'
    cal = parse_cal(text)
    assert cal.sensitivity_db is None
    assert list(cal.frequencies) == [20.0, 40.0, 80.0]
    assert list(cal.db) == [1.5, 2.5, -0.5]


def test_errors_are_collected() -> None:
    with pytest.raises(ConfigError) as e:
        parse_cal("20 1\n10 2\n40\n")
    text = str(e.value)
    assert "line 3" in text and "strictly increasing" in text


def test_too_few_rows_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="at least two"):
        parse_cal('"Sens Factor =0dB"\n20 1\n')
    with pytest.raises(ConfigError, match="Cannot read"):
        load_cal(tmp_path / "nope.txt")


def test_interpolation_is_log_linear_and_holds_ends() -> None:
    cal = Calibration(np.array([20.0, 80.0]), np.array([0.0, 2.0]), None)
    out = cal.db_on_grid(np.array([10.0, 20.0, 40.0, 80.0, 200.0]))
    assert np.allclose(out, [0.0, 0.0, 1.0, 2.0, 2.0])


def test_apply_is_magnitude_only() -> None:
    cal = load_cal(FIXTURE)
    grid = log_grid((20, 120))
    values = np.exp(1j * np.linspace(0, 3, grid.size))
    out = cal.apply(Response(grid, values))
    assert np.allclose(np.angle(out.values), np.angle(values))
    assert np.allclose(out.magnitude_db(), -cal.db_on_grid(grid))
    assert out.magnitude_db()[0] == pytest.approx(1.0)  # the file says the mic reads 1 dB low at 20 Hz


def test_spl_scale_from_sensitivity() -> None:
    cal = load_cal(FIXTURE)
    # A full-scale-sine-referenced level equal to the sensitivity is the 94 dB calibrator level.
    rms_at_94 = -1.25 - 20 * math.log10(math.sqrt(2))
    assert cal.spl_db(rms_at_94) == pytest.approx(94.0)
    assert cal.spl_db(rms_at_94 - 20) == pytest.approx(74.0)
    with pytest.raises(ConfigError, match="no sensitivity"):
        parse_cal("20 0\n40 0\n").spl_db(-20)
