from __future__ import annotations

from pathlib import Path

import pytest

from rew_subopt.cli import main
from rew_subopt.curves import parse_house_curve


def test_export_harman_round_trips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(tmp_path / "absent.toml"))
    out = tmp_path / "target.txt"
    assert main(["export-target", "--curve", "harman", str(out)]) == 0
    f, d = parse_house_curve(out.read_text())
    assert f[0] == pytest.approx(10.0) and f[-1] == pytest.approx(20000.0)
    assert d[0] == pytest.approx(5.0, abs=0.35) and abs(d[-1]) < 0.05
    assert out.read_text().startswith("* rew-subopt target curve: harman")


def test_export_defaults_to_config_curve_and_is_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text('[optimize]\nhouse_curve = "flat"\n')
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(cfg))
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    assert main(["export-target", str(a)]) == 0 and main(["export-target", str(b)]) == 0
    assert a.read_text() == b.read_text()
    assert all(x == 0.0 for x in parse_house_curve(a.read_text())[1])


def test_export_help_says_experimental(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["export-target", "--help"])
    assert "EXPERIMENTAL" in capsys.readouterr().out


def test_export_bad_curve_file_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(tmp_path / "absent.toml"))
    assert main(["export-target", "--curve", str(tmp_path / "missing.txt"), str(tmp_path / "o.txt")]) == 1
    assert "error:" in capsys.readouterr().err
