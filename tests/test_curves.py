from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rew_subopt.config import Config, OptimizeConfig
from rew_subopt.curves import (
    flat_db,
    harman_db,
    interpolate_curve,
    load_house_curve,
    parse_house_curve,
    target_for,
)
from rew_subopt.errors import ConfigError
from rew_subopt.grid import log_grid

GRID = log_grid((20.0, 120.0))

CURVE = """\
* REW house curve
* a comment
20 6.0
  50\t3.0

200, 0.0
"""


def test_parse_with_comments_and_separators() -> None:
    f, d = parse_house_curve(CURVE)
    assert f.tolist() == [20.0, 50.0, 200.0]
    assert d.tolist() == [6.0, 3.0, 0.0]


def test_parse_sorts_and_rejects_bad_input() -> None:
    f, _ = parse_house_curve("100 0\n20 5\n")
    assert f.tolist() == [20.0, 100.0]
    for bad in ["", "* only comments\n", "20\n", "abc 3\n", "0 3\n", "20 1\n20 2\n", "-5 1\n"]:
        with pytest.raises(ConfigError):
            parse_house_curve(bad)


def test_parse_reports_every_bad_line() -> None:
    with pytest.raises(ConfigError) as e:
        parse_house_curve("x 1\n20 2\ny 3\n")
    assert len(e.value.problems) == 2


def test_interpolation_is_log_frequency_and_flat_outside() -> None:
    f = np.array([10.0, 1000.0])
    d = np.array([0.0, 10.0])
    assert interpolate_curve(f, d, [100.0])[0] == pytest.approx(5.0)  # halfway in log frequency
    assert interpolate_curve(f, d, [1.0, 1e5]).tolist() == [0.0, 10.0]


def test_harman_shape() -> None:
    db = harman_db(np.array([20.0, 105.0, 2000.0]))
    assert db[0] == pytest.approx(5.0, abs=0.35)
    assert db[1] == pytest.approx(2.5, abs=0.1)  # half the shelf gain at the corner
    assert abs(db[2]) < 0.05
    mono = harman_db(GRID)
    assert np.all(np.diff(mono) <= 1e-12)  # falls monotonically


def test_harman_parameters_and_zero_gain() -> None:
    assert harman_db(np.array([20.0]), gain_db=8.0, corner_hz=150.0)[0] > 7.0
    assert np.all(harman_db(GRID, gain_db=0.0) == 0.0)


def test_flat() -> None:
    assert np.all(flat_db(GRID) == 0.0) and flat_db(GRID).shape == GRID.shape


def test_target_for_presets_and_file(tmp_path: Path) -> None:
    cfg = Config()
    assert np.allclose(target_for(cfg, GRID), harman_db(GRID, 5.0, 105.0))
    flat = Config(optimize=OptimizeConfig(house_curve="flat"))
    assert np.all(target_for(flat, GRID) == 0.0)
    p = tmp_path / "curve.txt"
    p.write_text(CURVE)
    filed = Config(optimize=OptimizeConfig(house_curve=str(p)))
    t = target_for(filed, np.array([20.0, 50.0, 10.0, 1000.0]))
    assert t.tolist() == pytest.approx([6.0, 3.0, 6.0, 0.0])


def test_target_for_uses_configured_harman_values() -> None:
    cfg = Config(optimize=OptimizeConfig(harman_gain_db=3.0, harman_corner_hz=80.0))
    assert np.allclose(target_for(cfg, GRID), harman_db(GRID, 3.0, 80.0))


def test_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_house_curve(tmp_path / "nope.txt")
