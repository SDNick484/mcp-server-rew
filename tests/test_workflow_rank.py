"""`rank`: ordering, refusals, and the command, with hand-made result files and one real optimized pair."""

from __future__ import annotations

from typing import Any

import pytest

from rew_subopt import session as sess
from rew_subopt.cli import main
from rew_subopt.config import Config
from rew_subopt.session import Session
from rew_subopt.workflow.optimize import optimize_round
from rew_subopt.workflow.rank import RankRefused, rank_rounds
from test_workflow_optimize import TINY, modal_scenario, store


@pytest.fixture(autouse=True)
def xdg(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(tmp_path / "missing.toml"))


def fake_result(score: float, **extra: Any) -> dict[str, Any]:
    def ev(rank: float, spread: float, null: float) -> dict[str, Any]:
        return {
            "rank_score": rank,
            "max_seat_spread_db": spread,
            "worst_null_db": null,
            "headroom": [
                {"label": "A", "gain_cut_db": 0.0, "mean_cut_db": 1.5, "max_cut_db": 4.0},
                {"label": "B", "gain_cut_db": 2.0, "mean_cut_db": 3.0, "max_cut_db": 6.0},
            ],
            **extra,
        }

    return {
        "label": "layout",
        "shared_eq": "light",
        "band_hz": [20.0, 120.0],
        "baseline": ev(score + 10.0, 12.0, 9.0),
        "optimized": ev(score, 5.0 + score, 3.0),
    }


def rounds(n: int, volume: str | None = "-25 dB") -> Session:
    s = sess.create_session("s1", Config())
    s.set_seats(["Seat 1", "Seat 2"])
    for i in range(n):
        s.new_round(f"layout {i + 1}")
    if volume:
        s.record_avr_volume(volume, 1)
        for r in s.rounds[1:]:
            s.record_avr_volume(volume, r.number)
    return s


def test_order_by_score_with_columns() -> None:
    s = rounds(3)
    for n, score in ((1, 4.0), (2, 1.5), (3, 2.5)):
        s.write_result(n, fake_result(score))
    ranking = rank_rounds(s)
    assert [r.round for r in ranking.rows] == [2, 3, 1]
    assert [r.rank for r in ranking.rows] == [1, 2, 3]
    best = ranking.rows[0]
    assert best.rank_score == 1.5 and best.baseline_score == 11.5
    assert best.max_seat_spread_db == 6.5 and best.worst_null_db == 3.0 and best.headroom_cut_db == 3.0
    text = ranking.text()
    assert text.index("layout 2") < text.index("layout 3") < text.index("layout 1")
    for col in ("Score", "Baseline", "Spread dB", "Null dB", "Cut dB"):
        assert col in text


def test_ties_keep_round_order() -> None:
    s = rounds(2)
    s.write_result(1, fake_result(2.0))
    s.write_result(2, fake_result(2.0))
    assert [r.round for r in rank_rounds(s).rows] == [1, 2]


def test_unoptimized_rounds_are_listed_not_ranked() -> None:
    s = rounds(3)
    s.write_result(2, fake_result(1.0))
    ranking = rank_rounds(s)
    assert [r.round for r in ranking.rows] == [2]
    assert ranking.not_optimized == (1, 3)
    assert "Not optimized yet: 1, 3" in ranking.text()


def test_no_results_yet() -> None:
    ranking = rank_rounds(rounds(1))
    assert ranking.rows == () and "No optimized rounds yet" in ranking.text()


def test_refuses_mismatched_avr_volume() -> None:
    s = rounds(2)
    s.record_avr_volume("-20 dB", 2)
    s.write_result(1, fake_result(1.0))
    s.write_result(2, fake_result(2.0))
    with pytest.raises(RankRefused, match="different AVR volume notes") as e:
        rank_rounds(s)
    assert "-25 dB" in str(e.value) and "-20 dB" in str(e.value)


def test_refuses_mismatched_seats() -> None:
    s = rounds(2)
    s.rounds[1].seats = ["Seat 1", "Seat 3"]
    s.save()
    s.write_result(1, fake_result(1.0))
    s.write_result(2, fake_result(2.0))
    with pytest.raises(RankRefused, match="different seats"):
        rank_rounds(s)


def test_refusal_names_every_reason() -> None:
    s = rounds(2)
    s.rounds[1].seats = ["Seat 1"]
    s.rounds[1].avr_volume = None
    s.write_result(1, fake_result(1.0))
    s.write_result(2, fake_result(2.0))
    with pytest.raises(RankRefused) as e:
        rank_rounds(s)
    assert len(e.value.reasons) == 2


def test_refuses_results_scored_differently() -> None:
    s = rounds(2)
    s.write_result(1, fake_result(1.0))
    other = fake_result(2.0)
    other["shared_eq"] = "target"
    s.write_result(2, other)
    with pytest.raises(RankRefused, match="scored differently"):
        rank_rounds(s)


def test_a_mismatched_round_that_is_not_optimized_does_not_block() -> None:
    s = rounds(3)
    s.record_avr_volume("-10 dB", 3)
    s.write_result(1, fake_result(1.0))
    s.write_result(2, fake_result(2.0))
    assert [r.round for r in rank_rounds(s).rows] == [1, 2]


def test_extra_measure_becomes_a_column() -> None:
    s = rounds(2)
    s.write_result(1, fake_result(1.0, efficiency_db=3.25))
    s.write_result(2, fake_result(2.0, efficiency_db=0.5))
    ranking = rank_rounds(s)
    assert ranking.rows[0].extras == {"efficiency_db": 3.25}
    assert "efficiency_db" in ranking.text()
    assert ranking.to_dict()["rows"][0]["efficiency_db"] == 3.25


def test_rank_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["rank"]) == 0
    assert "No rounds yet" in capsys.readouterr().out
    s = rounds(2)
    s.write_result(1, fake_result(3.0))
    s.write_result(2, fake_result(1.0))
    assert main(["rank"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[:2] == ["1", "2"]


def test_rank_command_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    s = rounds(2)
    s.record_avr_volume("-20 dB", 2)
    s.write_result(1, fake_result(3.0))
    s.write_result(2, fake_result(1.0))
    assert main(["rank"]) == 1
    assert "Cannot rank these rounds" in capsys.readouterr().err


def test_rank_two_real_rounds() -> None:
    """Two layouts optimized from simulator responses: the ranking matches the stored scores."""
    scenario = modal_scenario()
    s = sess.create_session("s1", Config(optimize=TINY))
    s.set_seats(list(scenario.seats))
    s.record_avr_volume("-25 dB")
    for n, sc in ((1, scenario), (2, modal_scenario(swap=True))):
        s.new_round(f"layout {n}")
        s.record_avr_volume("-25 dB", n)
        store(s, n, sc)
        optimize_round(s, n)
    ranking = rank_rounds(s)
    assert sorted(r.round for r in ranking.rows) == [1, 2]
    assert ranking.rows[0].rank_score <= ranking.rows[1].rank_score
    assert all(r.rank_score <= r.baseline_score for r in ranking.rows)
