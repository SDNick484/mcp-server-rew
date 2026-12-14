"""The optimizer against the room simulator.

The simulator's presets are dominated by the direct path (their modal term is very weak), so the tests that need
room modes, peaks, and nulls use the same geometry with `direct_path=False` (`_modal`). The solver budget is shrunk
through config for speed: `FAST` is population 6, 30 generations, and two PEQ bands per sub; `TINY` (population 4,
12 generations) serves the many-room property test. The delay and polarity tests search only gain and delay, so a
modest budget finds the exact answer.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest

from rew_subopt import filters
from rew_subopt.config import Config, OptimizeConfig
from rew_subopt.curves import target_for
from rew_subopt.dsp.base import DeviceLimits, DspState, OutputSettings, PeqBand, bypassed_bands
from rew_subopt.grid import log_grid
from rew_subopt.optimize import (
    NULL_DEPTH_DB,
    OptimizeResult,
    _ctx,
    _peaking,
    boost_into_null,
    evaluate,
    optimize,
    seat_weights,
    trend_db,
)
from rew_subopt.sim import Room, Scenario, Source, medium_room, small_room

GRID = log_grid((20.0, 120.0))
LABELS = ["A", "B"]
LIMITS = DeviceLimits()
FAST = OptimizeConfig(solver_popsize=6, solver_maxiter=30, per_sub_peq_bands=2)
TINY = OptimizeConfig(solver_popsize=4, solver_maxiter=12, per_sub_peq_bands=2)


def _h(scenario: Scenario) -> np.ndarray:
    return scenario.h_matrix(GRID)


def _modal(scenario: Scenario) -> Scenario:
    room = scenario.room
    return Scenario(Room(room.dimensions, rt60_s=room.rt60_s, direct_path=False), scenario.subs, scenario.seats)


SCENES = {
    "small": small_room,
    "medium": medium_room,
    "small-modal": lambda: _modal(small_room()),
    "medium-modal": lambda: _modal(medium_room()),
}


def _run(h: np.ndarray, cfg: OptimizeConfig, limits: DeviceLimits = LIMITS, **kw: float) -> OptimizeResult:
    target = target_for(Config(optimize=cfg), GRID)
    return optimize(h, GRID, LABELS, seat_weights(h.shape[1], cfg), cfg, limits, target, **kw)


@functools.cache
def _cached(preset: str, shared_eq: str) -> OptimizeResult:
    return _run(_h(SCENES[preset]()), dataclasses.replace(FAST, shared_eq=shared_eq))


def _active(bands: tuple[PeqBand, ...]) -> list[PeqBand]:
    return [b for b in bands if not b.bypass]


# --- building blocks ---------------------------------------------------------------------------------------------


def test_vectorised_peaking_matches_filters() -> None:
    ctx = _ctx(GRID, np.zeros((1, 1, GRID.size), complex), np.ones(1), np.zeros(GRID.size), OptimizeConfig(), 96000)
    fc = np.array([[31.5, 63.0], [80.0, 119.0]])
    q = np.array([[0.7, 4.0], [12.0, 0.4]])
    g = np.array([[-6.0, 3.0], [-12.0, 1.5]])
    got = _peaking(ctx, fc, q, g)
    for i in range(2):
        for j in range(2):
            want = filters.peaking_response(GRID, fc[i, j], q[i, j], g[i, j], 96000)
            np.testing.assert_allclose(got[i, j], want, rtol=1e-12, atol=1e-12)


def test_trend_of_a_line_is_the_line_inside() -> None:
    line = 3.0 * np.log2(GRID)
    t = trend_db(line, GRID)
    np.testing.assert_allclose(t[30:-30], line[30:-30], atol=1e-9)


def test_seat_weights() -> None:
    assert seat_weights(3, OptimizeConfig(seat1_weight=2.5)).tolist() == [2.5, 1.0, 1.0]
    with pytest.raises(ValueError):
        seat_weights(0, OptimizeConfig())


def test_baseline_is_neutral_and_scored() -> None:
    r = _cached("small", "light")
    for o in r.baseline.state.outputs.values():
        assert (o.gain_db, o.delay_ms, o.invert, o.mute) == (0.0, 0.0, False, False)
        assert not _active(o.peq)
    assert not _active(r.baseline.state.input_peq)
    h = _h(small_room())
    assert np.allclose(r.baseline.predicted, h.sum(axis=0))
    assert r.baseline.rank_score == r.baseline.stage1_terms.score_without_target
    assert r.baseline.terms.boost_db == 0.0


def test_evaluate_reports_every_term() -> None:
    h = _h(small_room())
    cfg = OptimizeConfig(shared_eq="target")
    state = DspState(
        {
            "A": OutputSettings(gain_db=1.0, peq=(PeqBand(50.0, 14.0, 2.0),)),
            "B": OutputSettings(gain_db=-3.0, peq=(PeqBand(70.0, 2.0, -4.0),)),
        },
        (PeqBand(40.0, 1.0, 1.5),),
    )
    ev = evaluate(state, h, GRID, LABELS, seat_weights(3, cfg), cfg, target_for(Config(optimize=cfg), GRID))
    t = ev.terms
    assert t.gain_above_zero_db == pytest.approx(1.0)
    assert t.boost_db == pytest.approx(3.5)
    assert t.q_excess == pytest.approx(4.0)
    efficiency = cfg.efficiency_penalty_per_db * max(t.efficiency_drop_db - cfg.efficiency_allowance_db, 0.0)
    expected = (
        cfg.weight_seat_variance * t.seat_variance_db2
        + cfg.weight_target * t.target_deviation_db
        + cfg.boost_penalty_per_db * 4.5
        + 0.4
        + efficiency
    )
    assert t.score == pytest.approx(expected)
    assert ev.stage1_terms.boost_db == pytest.approx(2.0)  # the shared band is not part of stage 1
    assert ev.rank_score == t.score  # target mode ranks on the full score
    head = {x.label: x for x in ev.headroom}
    assert head["B"].gain_cut_db == pytest.approx(3.0)
    assert head["B"].max_cut_db >= head["B"].mean_cut_db > 0.0
    assert ev.max_seat_spread_db > 0.0 and ev.worst_null_db >= 0.0
    assert ev.efficiency_db <= 0.0
    assert ev.stage1_terms.efficiency_drop_db == t.efficiency_drop_db  # shared PEQ scales the sum and its bound alike


def test_rejects_bad_inputs() -> None:
    h = _h(small_room())
    w = seat_weights(3, FAST)
    target = np.zeros(GRID.size)
    with pytest.raises(ValueError, match="label"):
        optimize(h, GRID, ["A"], w, FAST, LIMITS, target)
    with pytest.raises(ValueError, match="weight"):
        optimize(h, GRID, LABELS, w[:2], FAST, LIMITS, target)
    with pytest.raises(ValueError, match="grid"):
        optimize(h, GRID[::-1], LABELS, w, FAST, LIMITS, target)
    with pytest.raises(ValueError, match="band_hz"):
        optimize(h, GRID, LABELS, w, dataclasses.replace(FAST, band_hz=(200.0, 300.0)), LIMITS, target)
    with pytest.raises(ValueError, match="shared_eq"):
        optimize(h, GRID, LABELS, w, dataclasses.replace(FAST, shared_eq="loud"), LIMITS, target)


# --- what the solver finds ---------------------------------------------------------------------------------------


def _free_field(subs: dict[str, Source], seats: dict[str, tuple[float, float, float]]) -> np.ndarray:
    # No room modes below 1 Hz: the direct path only.
    return Scenario(Room((8.0, 5.0, 3.0), max_mode_hz=1.0), subs, seats).h_matrix(GRID)


def test_recovers_the_delay_between_identical_subs_within_one_step() -> None:
    # Sub B is 1 m nearer the seat than sub A, so B must wait 1 / 343 s. One seat, so seat variance is 0 and the
    # target (the free-field +6 dB/octave slope, which the aligned pair follows exactly) is what pins the delay.
    h = _free_field({"A": Source((0.5, 2.5, 1.0)), "B": Source((1.5, 2.5, 1.0))}, {"Seat 1": (4.0, 2.5, 1.0)})
    cfg = OptimizeConfig(
        shared_eq="target", per_sub_peq_bands=0, shared_peq_bands=0, solver_popsize=10, solver_maxiter=60
    )
    target = 20.0 * np.log10(GRID)
    r = optimize(h, GRID, LABELS, seat_weights(1, cfg), cfg, LIMITS, target, max_delay_ms=10.0)
    out = r.optimized.state.outputs
    assert out["A"].delay_ms == 0.0
    assert out["B"].delay_ms == pytest.approx(1000.0 / 343.0, abs=LIMITS.delay_step_ms)
    assert r.optimized.terms.target_deviation_db < 0.05 < r.baseline.terms.target_deviation_db


@pytest.mark.parametrize("wired_inverted", [False, True])
def test_finds_polarity_of_co_located_different_subs(wired_inverted: bool) -> None:
    # Two different subs in one spot of a modal room: only the right polarity sums to the shape of A + B.
    room = small_room().room
    subs = {
        "A": Source((0.3, 0.3, 0.2), highpass_hz=25.0, lowpass_hz=120.0),
        "B": Source((0.3, 0.3, 0.2), sensitivity_db=-2.0, highpass_hz=40.0, lowpass_hz=70.0),
    }
    h = Scenario(room, subs, small_room().seats).h_matrix(GRID)
    cfg = OptimizeConfig(
        shared_eq="target", per_sub_peq_bands=0, shared_peq_bands=0, solver_popsize=10, solver_maxiter=60
    )
    w = seat_weights(3, cfg)
    levels = 20.0 * np.log10(np.abs(h.sum(axis=0)))
    target = (levels * w[:, None]).sum(axis=0) / w.sum()
    if wired_inverted:
        h[1] = -h[1]
    r = optimize(h, GRID, LABELS, w, cfg, LIMITS, target)
    out = r.optimized.state.outputs
    assert out["A"].invert is False
    assert out["B"].invert is wired_inverted
    assert out["B"].delay_ms == pytest.approx(0.0, abs=2 * LIMITS.delay_step_ms)
    assert out["A"].delay_ms == pytest.approx(0.0, abs=2 * LIMITS.delay_step_ms)


def test_inverting_a_sub_in_the_data_flips_only_its_polarity() -> None:
    plain = _cached("small", "light")
    h = _h(small_room())
    h[1] = -h[1]
    flipped = _run(h, dataclasses.replace(FAST, shared_eq="light"))
    a, b = plain.optimized.state.outputs, flipped.optimized.state.outputs
    assert b["B"].invert is not a["B"].invert
    assert dataclasses.replace(b["B"], invert=a["B"].invert) == a["B"]
    assert b["A"] == a["A"]
    np.testing.assert_array_equal(flipped.optimized.predicted, plain.optimized.predicted)


@pytest.mark.parametrize("preset", ["small", "medium", "small-modal", "medium-modal"])
@pytest.mark.parametrize("shared_eq", ["light", "target"])
def test_optimized_seat_variance_and_rank_beat_baseline(preset: str, shared_eq: str) -> None:
    r = _cached(preset, shared_eq)
    # The small preset only halved its seat variance, and only narrowed its worst seat spread, by cancelling the
    # subs (about 4.4 dB of output lost). Without cancellation the best is about 0.55 of the baseline at any budget,
    # and its worst single-frequency spread gets wider.
    ratio = 0.7 if preset == "small" else 0.5
    assert r.optimized.terms.seat_variance_db2 < ratio * r.baseline.terms.seat_variance_db2
    assert r.optimized.rank_score < r.baseline.rank_score
    if preset != "small":
        assert r.optimized.max_seat_spread_db < r.baseline.max_seat_spread_db
    assert r.optimized.terms.efficiency_drop_db <= FAST.efficiency_allowance_db + 0.1


def test_target_mode_fits_the_target_better_than_baseline() -> None:
    r = _cached("medium-modal", "target")
    assert r.optimized.terms.target_deviation_db < r.baseline.terms.target_deviation_db
    assert r.optimized.rank_score == r.optimized.terms.score


def test_reruns_are_identical() -> None:
    h = _h(SCENES["medium-modal"]())
    cfg = dataclasses.replace(FAST, shared_eq="target")
    first, second = _run(h, cfg), _run(h.copy(), cfg)
    assert first.optimized.state.to_dict() == second.optimized.state.to_dict()
    np.testing.assert_array_equal(first.optimized.predicted, second.optimized.predicted)
    assert first.optimized.terms == second.optimized.terms
    assert first.optimized.headroom == second.optimized.headroom
    assert first.polarity_scores == second.polarity_scores
    assert first.optimized.rank_score == second.optimized.rank_score
    assert first.optimized.efficiency_db == second.optimized.efficiency_db


def test_light_cuts_peaks_and_never_boosts() -> None:
    r = _cached("medium-modal", "light")
    shared = _active(r.optimized.state.input_peq)
    assert 1 <= len(shared) <= 3
    assert all(b.gain_db < 0.0 for b in shared)
    assert len(r.optimized.state.input_peq) == LIMITS.input_peq_bands
    assert r.optimized.terms.boost_db == r.optimized.stage1_terms.boost_db  # the shared bands add no boost
    # The peaks it was placed on are lower: compare the seat-weighted mean with and without the shared bands.
    w = seat_weights(5, FAST)
    shared_db = 20.0 * np.log10(np.abs(filters.cascade_response(r.optimized.state.input_peq, GRID)))
    assert shared_db.max() <= 1e-9
    levels = 20.0 * np.log10(np.abs(r.optimized.predicted))
    mean = (levels * w[:, None]).sum(axis=0) / w.sum()
    before = mean - shared_db
    assert (mean - trend_db(before, GRID)).max() < (before - trend_db(before, GRID)).max()


def test_off_leaves_shared_peq_empty() -> None:
    r = _run(_h(medium_room()), dataclasses.replace(TINY, shared_eq="off"))
    assert not _active(r.optimized.state.input_peq)
    assert r.optimized.rank_score == r.optimized.stage1_terms.score_without_target


# --- output lost to cancellation ----------------------------------------------------------------------------------


def _line() -> np.ndarray:
    # Two identical subs 1 m apart on the line through three seats, in a modal room (`direct_path=False`, so the
    # simulator's modal scale does not matter). Inverting B and delaying it makes the seats alike by cancelling the
    # pair: without the efficiency term the solver gives up more than 8 dB of output that way.
    subs = {"A": Source((0.5, 2.5, 1.0)), "B": Source((1.5, 2.5, 1.0))}
    seats = {"Seat 1": (4.0, 2.5, 1.0), "Seat 2": (5.0, 2.5, 1.0), "Seat 3": (6.0, 2.5, 1.0)}
    return Scenario(Room((8.0, 5.0, 3.0), direct_path=False), subs, seats).h_matrix(GRID)


def _neutral() -> DspState:
    return DspState({k: OutputSettings(peq=bypassed_bands(2)) for k in LABELS}, ())


def test_efficiency_is_the_sum_against_the_coherent_sum() -> None:
    cfg = OptimizeConfig()
    target = np.zeros(GRID.size)
    h = _h(small_room())
    one = evaluate(_neutral(), h[:1], GRID, ["A"], seat_weights(3, cfg), cfg, target)
    assert one.efficiency_db == pytest.approx(0.0, abs=1e-12)  # a single sub cannot cancel
    assert one.terms.efficiency_drop_db == pytest.approx(0.0, abs=1e-12)
    # Two identical subs in one spot: in phase they reach the coherent sum, inverted they cancel completely.
    same = np.stack([h[0], h[0]])
    w = seat_weights(3, cfg)
    added = evaluate(_neutral(), same, GRID, LABELS, w, cfg, target)
    assert added.efficiency_db == pytest.approx(0.0, abs=1e-9)
    flipped = dataclasses.replace(_neutral(), outputs={**_neutral().outputs, "B": OutputSettings(invert=True)})
    cancelled = evaluate(flipped, same, GRID, LABELS, w, cfg, target)
    assert cancelled.efficiency_db < -100.0
    assert cancelled.terms.efficiency_drop_db == pytest.approx(-cancelled.efficiency_db, abs=1e-9)
    expected = cfg.efficiency_penalty_per_db * (cancelled.terms.efficiency_drop_db - cfg.efficiency_allowance_db)
    assert cancelled.terms.score == pytest.approx(cfg.weight_target * cancelled.terms.target_deviation_db + expected)
    # A sub cut is headroom, not cancellation: B at -6 dB in phase still reaches its coherent sum.
    cut = dataclasses.replace(_neutral(), outputs={**_neutral().outputs, "B": OutputSettings(gain_db=-6.0)})
    assert evaluate(cut, same, GRID, LABELS, w, cfg, target).efficiency_db == pytest.approx(0.0, abs=1e-9)


def test_reference_efficiency_does_not_depend_on_wiring() -> None:
    # The reference is the better polarity case, so a sub wired inverted is not a free 'improvement' to cancel into.
    cfg = OptimizeConfig()
    h = _line()
    w = seat_weights(3, cfg)
    target = np.zeros(GRID.size)
    plain = evaluate(_neutral(), h, GRID, LABELS, w, cfg, target)
    h[1] = -h[1]
    wired = evaluate(_neutral(), h, GRID, LABELS, w, cfg, target)
    assert min(plain.terms.efficiency_drop_db, wired.terms.efficiency_drop_db) == pytest.approx(0.0, abs=1e-12)
    # One reference for both: efficiency plus drop is the reference efficiency.
    reference = plain.efficiency_db + plain.terms.efficiency_drop_db
    assert wired.efficiency_db + wired.terms.efficiency_drop_db == pytest.approx(reference, abs=1e-9)
    assert reference == pytest.approx(max(plain.efficiency_db, wired.efficiency_db), abs=1e-12)


def test_line_cancels_without_the_efficiency_term() -> None:
    # The case is real: with the term switched off the solver gives up several dB to cancellation.
    cfg = dataclasses.replace(TINY, efficiency_penalty_per_db=0.0)
    r = _run(_line(), cfg, max_delay_ms=10.0)
    assert r.optimized.terms.efficiency_drop_db > 4.0


@pytest.mark.parametrize("shared_eq", ["light", "target", "off"])
def test_does_not_win_by_cancelling_the_subs(shared_eq: str) -> None:
    cfg = dataclasses.replace(FAST, shared_eq=shared_eq)
    r = _run(_line(), cfg, max_delay_ms=10.0)
    # The penalty is a hinge, so the solver may sit on the allowance; quantizing the delay can move it a little.
    assert r.optimized.terms.efficiency_drop_db <= cfg.efficiency_allowance_db + 0.1
    assert r.optimized.efficiency_db >= r.baseline.efficiency_db - cfg.efficiency_allowance_db - 0.1
    assert r.optimized.terms.seat_variance_db2 < 0.8 * r.baseline.terms.seat_variance_db2
    assert r.optimized.rank_score < r.baseline.rank_score


# --- hard limits -------------------------------------------------------------------------------------------------


def _rooms() -> list[tuple[str, np.ndarray]]:
    seats = {"Seat 1": (2.4, 3.0, 1.1), "Seat 2": (3.0, 3.1, 1.1), "Seat 3": (1.8, 3.1, 1.0), "Seat 4": (2.4, 3.6, 1.1)}
    odd = Scenario(
        Room((4.9, 4.1, 2.4), rt60_s=0.35, direct_path=False),
        {"A": Source((0.2, 0.2, 0.3), highpass_hz=20.0), "B": Source((4.7, 0.3, 0.3), sensitivity_db=4.0)},
        seats,
    )
    narrow = Scenario(
        Room((7.2, 3.1, 2.6), rt60_s=0.8, direct_path=False),
        {"A": Source((0.3, 1.55, 0.3), lowpass_hz=80.0), "B": Source((7.0, 0.3, 0.3), highpass_hz=35.0)},
        {"Seat 1": (4.0, 1.5, 1.1), "Seat 2": (4.0, 2.2, 1.1)},
    )
    return [
        ("small", _h(small_room())),
        ("medium-modal", _h(SCENES["medium-modal"]())),
        ("odd", _h(odd)),
        ("narrow", _h(narrow)),
    ]


@pytest.mark.parametrize("shared_eq", ["light", "target"])
def test_limits_are_never_exceeded(shared_eq: str) -> None:
    limits = DeviceLimits(max_delay_ms=5.0, q_range=(0.5, 15.0), peq_bands_per_output=6, input_peq_bands=4)
    cfg = dataclasses.replace(
        TINY, shared_eq=shared_eq, max_cut_db=6.25, max_boost_db=1.5, per_sub_peq_bands=3, shared_peq_bands=4
    )
    for name, h in _rooms():
        r = _run(h, cfg, limits, max_delay_ms=8.0)
        state = r.optimized.state
        gains = [o.gain_db for o in state.outputs.values()]
        delays = [o.delay_ms for o in state.outputs.values()]
        assert max(gains) == 0.0, name
        assert min(gains) >= -6.25, name
        assert min(delays) == 0.0, name
        assert max(delays) <= 5.0, name  # the device cap wins over max_delay_ms
        for label, o in state.outputs.items():
            assert o.mute is False
            assert len(o.peq) == limits.peq_bands_per_output
            assert len(_active(o.peq)) <= 3
            assert filters.quantize(o, dataclasses.replace(limits, max_delay_ms=5.0), 1.5) == o, (name, label)
            for b in _active(o.peq):
                assert -6.25 <= b.gain_db <= 1.5, (name, b)
        shared = _active(state.input_peq)
        assert len(state.input_peq) == limits.input_peq_bands
        assert len(shared) <= (3 if shared_eq == "light" else 4)
        for b in shared:
            assert -6.25 <= b.gain_db <= (0.0 if shared_eq == "light" else 1.5), (name, b)
        for b in [*shared, *(b for o in state.outputs.values() for b in _active(o.peq))]:
            assert 0.5 <= b.q <= 15.0 and 20.0 <= b.freq_hz <= 120.0, (name, b)
            assert b.gain_db == round(b.gain_db, 1)
        w = seat_weights(h.shape[1], cfg)
        assert boost_into_null(state, h, GRID, LABELS, w, cfg) == [], name
        assert r.optimized.terms.gain_above_zero_db == 0.0


def test_boost_into_null_flags_a_boost_at_a_null() -> None:
    h = _h(SCENES["small-modal"]())
    cfg = OptimizeConfig()
    w = seat_weights(3, cfg)
    levels = 20.0 * np.log10(np.abs(h.sum(axis=0)))
    mean = (levels * w[:, None]).sum(axis=0) / w.sum()
    excess = mean - trend_db(mean, GRID)
    i = int(np.argmin(excess))
    assert excess[i] < -NULL_DEPTH_DB  # the small room has a real null
    f_null = round(float(GRID[i]), 1)
    neutral = DspState({k: OutputSettings(peq=bypassed_bands(2)) for k in LABELS}, ())
    boosted = dataclasses.replace(neutral, input_peq=(PeqBand(f_null, 4.0, 2.0),))
    assert boost_into_null(boosted, h, GRID, LABELS, w, cfg) == [f"input: +2 dB at {f_null:g} Hz"]
    cut = dataclasses.replace(neutral, input_peq=(PeqBand(f_null, 4.0, -2.0),))
    assert boost_into_null(cut, h, GRID, LABELS, w, cfg) == []
    sub_boost = dataclasses.replace(
        neutral, outputs={**neutral.outputs, "A": OutputSettings(peq=(PeqBand(f_null, 4.0, 1.0),))}
    )
    assert boost_into_null(sub_boost, h, GRID, LABELS, w, cfg) == [f"A: +1 dB at {f_null:g} Hz"]
