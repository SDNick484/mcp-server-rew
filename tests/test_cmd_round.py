from __future__ import annotations

from pathlib import Path

import pytest

from rew_subopt import session as sess
from rew_subopt.cli import main


@pytest.fixture(autouse=True)
def xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(tmp_path / "missing.toml"))


def test_round_new_creates_default_session(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["round", "new", "A left, B right", "--notes", "first try"]) == 0
    assert "Round 1" in capsys.readouterr().out
    s = sess.current_session()
    assert s is not None and s.rounds[0].label == "A left, B right" and s.rounds[0].notes == "first try"


def test_round_new_twice_and_list(capsys: pytest.CaptureFixture[str]) -> None:
    main(["round", "new", "one"])
    main(["round", "new", "two"])
    capsys.readouterr()
    assert main(["round", "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["1\tnew\tone", "2\tnew\ttwo"]


def test_round_list_empty(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["round", "list"]) == 0
    assert "No rounds yet" in capsys.readouterr().out


def test_round_new_empty_label_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["round", "new", " "]) == 1
    assert "label" in capsys.readouterr().err
