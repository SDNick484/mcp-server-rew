"""`verify_seat`: the one-seat-at-a-time entry point the MCP server uses; it must agree with `verify_round`."""

from __future__ import annotations

import json

import pytest

import test_workflow_verify as base
from rew_subopt.cal import load_cal
from rew_subopt.session import SessionError
from rew_subopt.workflow.verify import SeatVerify, VerifyRefused, verify_seat
from test_workflow_verify import Rig, applied

# The rig fixtures live in test_workflow_verify; re-bind them here so pytest finds them.
data = base.data
fake = base.fake
rig = base.rig


def seat(r: Rig, n: int | None, io_seat: int) -> SeatVerify:
    r.io.seat = io_seat
    return verify_seat(r.session, 1, n, r.io, r.dsp, None, cfg=r.cfg, cal=load_cal(r.cfg.mic.cal_file))


def test_seat_by_seat_equals_the_whole_round(rig: Rig) -> None:
    applied(rig)
    whole = rig.verify()
    first = seat(rig, None, 1)
    assert first.seat == 1 and first.remaining == (2,) and first.report is None and first.next_seat == 2
    second = seat(rig, None, 2)
    assert second.remaining == () and second.report is not None
    assert second.report.directory == rig.session.round_dir(1) / "verify" / "2"  # the whole round was run 1
    assert [s.passed for s in second.report.seats] == [s.passed for s in whole.seats]
    for a, b in zip(second.report.seats, whole.seats, strict=True):
        assert a.median_abs_db == pytest.approx(b.median_abs_db, abs=0.3)
    assert first.verdict.seat == 1 and second.verdict.seat == 2
    assert json.loads(second.report.report_path.read_text())["passed"] == second.report.passed


def test_naming_a_seat_a_run_holds_starts_a_new_run(rig: Rig) -> None:
    applied(rig)
    a = seat(rig, 1, 1)
    b = seat(rig, 1, 1)
    assert a.directory != b.directory and b.remaining == (2,)


def test_refusals_come_before_anything_plays(rig: Rig) -> None:
    plays = len(rig.io.audible)
    with pytest.raises(VerifyRefused):  # nothing applied: the DSP does not hold the round's settings
        seat(rig, 1, 1)
    assert len(rig.io.audible) == plays
    applied(rig)
    with pytest.raises(SessionError, match="not one of this round's seats"):
        seat(rig, 3, 1)
