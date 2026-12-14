"""The optimizer: per-sub gain, delay, polarity, and PEQ (stage 1), then shared input PEQ (stage 2).

Pure: no I/O, no plotting, no clock. The design spec's "Optimizer" section is the contract.

Inputs are complex responses H[s, p, f] (sub, seat, frequency) on a log grid, reference-time aligned. The predicted
response at seat p is

    Y[p, f] = sum over s of pol_s * 10^(g_s/20) * exp(-j 2 pi f tau_s) * PEQ_s(f) * H[s, p, f], then * PEQ_shared(f)

Objective terms, all computed on dB levels within `band_hz` (lower is better):

- seat variance (dB^2): the mean over frequency of the seat-weighted variance across seats of 20 log10 |Y|;
- target deviation (dB): RMS of (seat-weighted mean level minus target) after the optimal overall level offset
  (the mean difference), so only the shape counts;
- boost (dB): the sum of the positive gains of every active PEQ band, weighted by `boost_penalty_per_db`;
- gain above 0 (dB): the sum of sub gains above 0 dB, same weight. Gains are normalised so the louder sub sits at
  0 dB and nothing is ever above it, so this is 0 for every solution this module returns; it is reported so a
  hand-made state is scored the same way;
- Q excess: the sum over active bands of (Q - `q_penalty_above`) where positive, weighted by `Q_PENALTY_PER_UNIT`;
- efficiency drop (dB): how far the efficiency falls below the baseline's, where efficiency is the seat-weighted
  mean over the band of 20 log10 |Y| minus 20 log10 of the coherent sum of the subs' own magnitudes,
  sum over s of |pol_s 10^(g_s/20) exp(-j 2 pi f tau_s) PEQ_s(f) H[s, p, f]| (the level the subs would reach if they
  all added in phase). Efficiency is at most 0 dB; the gap is output lost to cancellation between the subs, which
  sub cuts (headroom) do not show. The reference is every sub at 0 dB, no delay, no PEQ, in whichever polarity
  case (sub 0 fixed) is most efficient, so a room that already cancels is not blamed on the settings and the
  reference does not depend on how a sub happens to be wired. The drop costs `efficiency_penalty_per_db` per dB beyond
  `efficiency_allowance_db`. Without it, delays and polarity that partly cancel the subs flatten the seats and win
  on seat variance while throwing output away. Shared PEQ scales both sides alike, so it never changes efficiency.

Stage 1 drops the target term when `shared_eq` is "light" or "off" and keeps it for "target"; the ranking score is
the stage 1 score in the first case and the full score in the second.

Hard limits live in the parameter space, so no candidate the solver ever scores can break them:

- sub gains: relative gains are shifted so the largest is 0 dB, then clipped to [-max_cut_db, 0];
- delays: relative delays are shifted so the smallest is 0, then clipped to [0, min(max_delay_ms, device max)];
- PEQ gains: searched only within [-max_cut_db, max_boost_db] per band (shared "light" bands within
  [-max_cut_db, 0]);
- no boost into a null: a band with positive gain is forced to 0 dB when its centre lies in a null. A null is
  where a reference level is more than `NULL_DEPTH_DB` below its own trend (a moving average over
  `TREND_OCTAVES`). For a per-sub band the references are that sub's own seat-weighted mean level and the
  seat-weighted mean of all subs combined with the candidate's gains, delays, and polarity but no PEQ; for a
  shared band it is the stage 1 result. `boost_into_null` re-checks a finished state with the same rule.

The solver works on a vectorised copy of the filter math (`_peaking`, checked against `filters` in the tests); the
quantized result (`filters.quantize`) is scored with `filters.output_response`. Everything is seeded
(`OptimizeConfig.seed`, scipy `workers=1`), enumerations run in a fixed order, and ties keep the first, so identical
inputs give identical outputs.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import differential_evolution, minimize

from rew_subopt import filters
from rew_subopt.config import SHARED_EQ_MODES, OptimizeConfig
from rew_subopt.dsp.base import DeviceLimits, DspState, OutputSettings, PeqBand, bypassed_bands

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]

LIGHT_PEAK_DB = 3.0  # `light` cuts peaks standing more than this above the trend
LIGHT_MAX_BANDS = 3
LIGHT_SEARCH_OCTAVES = 1.0 / 3.0  # a light band's centre stays within this of the peak it was placed on
NULL_DEPTH_DB = 6.0  # deeper than this below the trend is a null: never boosted
TREND_OCTAVES = 1.0  # width of the moving average that defines the trend
Q_PENALTY_PER_UNIT = 0.1  # score per unit of Q above `q_penalty_above`
_DB_FLOOR = 1e-12


# --- results -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreTerms:
    """The objective broken into its terms (unweighted), and the two weighted totals."""

    seat_variance_db2: float
    target_deviation_db: float
    boost_db: float
    gain_above_zero_db: float
    q_excess: float
    efficiency_drop_db: float  # the reference efficiency minus this state's (positive is output lost to cancellation)
    score_without_target: float  # every weighted term except target deviation
    score: float  # every weighted term


@dataclass(frozen=True)
class SubHeadroom:
    """What the settings take away from one sub's output over the band, in dB (positive is a cut)."""

    label: str
    gain_cut_db: float  # the sub's own gain below 0 dB
    mean_cut_db: float  # mean over the band of gain, PEQ, and shared PEQ together (0 if that is a net boost)
    max_cut_db: float  # deepest point of the same chain (0 if it never cuts)


@dataclass(frozen=True, eq=False)
class Evaluation:
    """One DSP state scored against the measured responses."""

    state: DspState
    predicted: ComplexArray  # Y[p, f] on the full grid
    terms: ScoreTerms  # the whole state
    stage1_terms: ScoreTerms  # the same state without the shared input PEQ
    headroom: tuple[SubHeadroom, ...]
    max_seat_spread_db: float  # largest level difference between two seats at any frequency in the band
    worst_null_db: float  # deepest dip of any seat below its own trend in the band (0 if none)
    rank_score: float  # stage 1 score (light, off) or full score (target); lower is better
    efficiency_db: float  # band level of the sum against the subs' coherent sum; 0 is none lost, negative is loss


@dataclass(frozen=True, eq=False)
class OptimizeResult:
    optimized: Evaluation
    baseline: Evaluation  # every sub at 0 dB, no delay, no inversion, no PEQ
    shared_eq: str
    polarity_scores: tuple[tuple[tuple[bool, ...], float], ...]  # unquantized stage 1 objective per polarity case


# --- level helpers -----------------------------------------------------------------------------------------------


def seat_weights(n_seats: int, cfg: OptimizeConfig) -> FloatArray:
    """Seat 1 (index 0) weighs `seat1_weight`; every other seat weighs 1.0."""
    if n_seats < 1:
        raise ValueError("need at least one seat")
    w = np.ones(n_seats, dtype=np.float64)
    w[0] = cfg.seat1_weight
    return w


def _db(x: npt.ArrayLike) -> FloatArray:
    out: FloatArray = 20.0 * np.log10(np.maximum(np.abs(np.asarray(x)), _DB_FLOOR))
    return out


def _weighted_mean(levels: FloatArray, w: FloatArray) -> FloatArray:
    """Seat-weighted mean over axis -2 of levels[..., p, f]."""
    out: FloatArray = (levels * w[:, None]).sum(axis=-2) / w.sum()
    return out


def trend_db(level_db: npt.ArrayLike, freqs_hz: npt.ArrayLike, octaves: float = TREND_OCTAVES) -> FloatArray:
    """Moving average of dB curves (last axis) over `octaves` on a log grid, the window truncated at the ends."""
    lv = np.asarray(level_db, dtype=np.float64)
    f = np.asarray(freqs_hz, dtype=np.float64)
    n = lv.shape[-1]
    if n < 2:
        return lv.copy()
    per_octave = (n - 1) / math.log2(f[-1] / f[0])
    half = max(1, round(0.5 * octaves * per_octave))
    idx = np.arange(n)
    lo = np.maximum(idx - half, 0)
    hi = np.minimum(idx + half + 1, n)
    c = np.concatenate([np.zeros(lv.shape[:-1] + (1,)), np.cumsum(lv, axis=-1)], axis=-1)
    out: FloatArray = (c[..., hi] - c[..., lo]) / (hi - lo)
    return out


def _excess(level_db: FloatArray, f: FloatArray) -> FloatArray:
    """Level minus its trend (last axis)."""
    out: FloatArray = level_db - trend_db(level_db, f)
    return out


def _interp_last(values: FloatArray, log_f: FloatArray, log_x: FloatArray) -> FloatArray:
    """Linear interpolation of the curves values[..., F] at log_x[..., K], held flat outside the grid."""
    n = log_f.shape[0]
    i = np.clip(np.searchsorted(log_f, log_x, side="right") - 1, 0, n - 2)
    t = np.clip((log_x - log_f[i]) / (log_f[i + 1] - log_f[i]), 0.0, 1.0)
    v0 = np.take_along_axis(values, i, axis=-1)
    v1 = np.take_along_axis(values, i + 1, axis=-1)
    out: FloatArray = v0 * (1.0 - t) + v1 * t
    return out


def _in_null(excess_db: FloatArray, log_f: FloatArray, freq_hz: float) -> bool:
    v = _interp_last(excess_db[None, :], log_f, np.array([[math.log(freq_hz)]]))
    return bool(v[0, 0] < -NULL_DEPTH_DB)


def _active(bands: Sequence[PeqBand]) -> list[PeqBand]:
    return [b for b in bands if not b.bypass and b.gain_db != 0.0]


# --- context and the vectorised filter math ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Ctx:
    """Everything fixed during one optimize call, restricted to the band."""

    f: FloatArray
    log_f: FloatArray
    z1: ComplexArray  # exp(-j w) at the DSP rate
    z2: ComplexArray
    h: ComplexArray  # (S, P, F)
    w: FloatArray
    target: FloatArray
    cfg: OptimizeConfig
    sample_rate: int
    h_abs: FloatArray  # |H|, (S, P, F)
    base_efficiency: float  # the reference: every sub at 0 dB, no delay, no PEQ, the better polarity case


def _ctx(f: FloatArray, h: ComplexArray, w: FloatArray, target: FloatArray, cfg: OptimizeConfig, sr: int) -> _Ctx:
    z1 = np.exp(-1j * 2.0 * np.pi * f / sr)
    h_abs = np.abs(h)
    coherent = h_abs.sum(axis=0)
    flips = itertools.product((1.0, -1.0), repeat=h.shape[0] - 1)
    base = max(float(_efficiency(np.tensordot(np.array((1.0, *p)), h, axes=1), coherent, w)) for p in flips)
    return _Ctx(f, np.log(f), z1, z1 * z1, h, w, target, cfg, sr, h_abs, base)


def _efficiency(y: ComplexArray, coherent: FloatArray, w: FloatArray) -> FloatArray:
    """y (..., P, F) against the coherent sum of the subs' magnitudes (..., P, F): the band mean of the seat-weighted
    mean dB difference, shape (...). At most 0 (up to the dB floor)."""
    out: FloatArray = _weighted_mean(_db(y) - _db(coherent), w).mean(axis=-1)
    return out


def _efficiency_penalty(ctx: _Ctx, drop: FloatArray | float) -> FloatArray:
    cfg = ctx.cfg
    out: FloatArray = cfg.efficiency_penalty_per_db * np.maximum(np.asarray(drop) - cfg.efficiency_allowance_db, 0.0)
    return out


def _peaking(ctx: _Ctx, fc: FloatArray, q: FloatArray, g: FloatArray) -> ComplexArray:
    """RBJ peaking responses for arrays of (fc, q, g), shape (..., F); the formula of `filters.peaking_coeffs`."""
    amp = 10.0 ** (g / 40.0)
    w0 = 2.0 * np.pi * fc / ctx.sample_rate
    alpha = np.sin(w0) / (2.0 * q)
    c = -2.0 * np.cos(w0)
    a0 = 1.0 + alpha / amp
    b0 = (1.0 + alpha * amp) / a0
    b2 = (1.0 - alpha * amp) / a0
    a1 = c / a0
    a2 = (1.0 - alpha / amp) / a0
    num = b0[..., None] + a1[..., None] * ctx.z1 + b2[..., None] * ctx.z2
    den = 1.0 + a1[..., None] * ctx.z1 + a2[..., None] * ctx.z2
    out: ComplexArray = num / den
    return out


def _seat_variance(levels: FloatArray, w: FloatArray) -> FloatArray:
    """levels (..., P, F) -> mean over F of the seat-weighted variance across P, shape (...)."""
    mean = _weighted_mean(levels, w)
    var = (((levels - mean[..., None, :]) ** 2) * w[:, None]).sum(axis=-2) / w.sum()
    out: FloatArray = var.mean(axis=-1)
    return out


def _target_rms(mean_db: FloatArray, target: FloatArray) -> FloatArray:
    """RMS of (mean - target) after removing the best level offset, over the last axis."""
    dev = mean_db - target
    out: FloatArray = np.sqrt(((dev - dev.mean(axis=-1, keepdims=True)) ** 2).mean(axis=-1))
    return out


def _terms(
    ctx: _Ctx, y: ComplexArray, gains: Sequence[float], bands: Sequence[PeqBand], efficiency: float
) -> ScoreTerms:
    cfg = ctx.cfg
    levels = _db(y)
    drop = ctx.base_efficiency - efficiency
    seat_var = float(_seat_variance(levels, ctx.w))
    target_dev = float(_target_rms(_weighted_mean(levels, ctx.w), ctx.target))
    active = _active(bands)
    boost = float(sum(max(b.gain_db, 0.0) for b in active))
    above = float(sum(max(g, 0.0) for g in gains))
    q_ex = float(sum(max(b.q - cfg.q_penalty_above, 0.0) for b in active))
    rest = (
        cfg.weight_seat_variance * seat_var
        + cfg.boost_penalty_per_db * (boost + above)
        + Q_PENALTY_PER_UNIT * q_ex
        + float(_efficiency_penalty(ctx, drop))
    )
    return ScoreTerms(seat_var, target_dev, boost, above, q_ex, drop, rest, rest + cfg.weight_target * target_dev)


# --- scoring a state ---------------------------------------------------------------------------------------------


def _predict(state: DspState, labels: Sequence[str], h: ComplexArray, f: FloatArray, sample_rate: int) -> ComplexArray:
    y = np.zeros(h.shape[1:], dtype=np.complex128)
    for s, label in enumerate(labels):
        y = y + filters.output_response(state.outputs[label], f, sample_rate)[None, :] * h[s]
    out: ComplexArray = y * filters.cascade_response(state.input_peq, f, sample_rate)[None, :]
    return out


def _check_inputs(
    h: npt.ArrayLike,
    grid_hz: npt.ArrayLike,
    sub_labels: Sequence[str],
    weights: npt.ArrayLike,
    target_db: npt.ArrayLike,
    cfg: OptimizeConfig,
) -> tuple[ComplexArray, FloatArray, FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    hh = np.asarray(h, dtype=np.complex128)
    grid = np.asarray(grid_hz, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    target = np.asarray(target_db, dtype=np.float64)
    if hh.ndim != 3 or hh.shape[0] < 1 or hh.shape[1] < 1:
        raise ValueError("H must be a [sub, seat, frequency] array with at least one sub and one seat")
    if grid.ndim != 1 or grid.shape[0] != hh.shape[2] or not np.all(np.diff(grid) > 0) or grid[0] <= 0:
        raise ValueError("grid must be positive, strictly increasing, and match H's frequency axis")
    if len(sub_labels) != hh.shape[0] or len(set(sub_labels)) != len(sub_labels):
        raise ValueError("need one distinct label per sub")
    if w.shape != (hh.shape[1],) or not np.all(w > 0):
        raise ValueError("need one positive weight per seat")
    if target.shape != grid.shape:
        raise ValueError("target must have one value per grid point")
    if not (np.all(np.isfinite(hh)) and np.all(np.isfinite(target)) and np.all(np.isfinite(w))):
        raise ValueError("inputs must be finite")
    lo, hi = cfg.band_hz
    mask = (grid >= lo * (1 - 1e-12)) & (grid <= hi * (1 + 1e-12))
    if int(mask.sum()) < 2:
        raise ValueError(f"the grid has fewer than two points inside band_hz {cfg.band_hz!r}")
    return hh, grid, w, target, mask


def evaluate(
    state: DspState,
    h: npt.ArrayLike,
    grid_hz: npt.ArrayLike,
    sub_labels: Sequence[str],
    weights: npt.ArrayLike,
    cfg: OptimizeConfig,
    target_db: npt.ArrayLike,
    sample_rate: int = filters.DEFAULT_SAMPLE_RATE,
) -> Evaluation:
    """Score a DSP state against H[s, p, f] on `grid_hz`; sub s is `state.outputs[sub_labels[s]]`.

    Signature: evaluate(state, h, grid_hz, sub_labels, weights, cfg, target_db, sample_rate=96000) -> Evaluation.
    """
    hh, grid, w, target, mask = _check_inputs(h, grid_hz, sub_labels, weights, target_db, cfg)
    ctx = _ctx(grid[mask], hh[:, :, mask], w, target[mask], cfg, sample_rate)
    return _evaluation(state, ctx, hh, grid, list(sub_labels))


def _evaluation(state: DspState, ctx: _Ctx, h_full: ComplexArray, grid: FloatArray, labels: list[str]) -> Evaluation:
    sr = ctx.sample_rate
    y_full = _predict(state, labels, h_full, grid, sr)
    y1 = _predict(dataclasses.replace(state, input_peq=()), labels, ctx.h, ctx.f, sr)
    coherent = sum(
        np.abs(filters.output_response(state.outputs[label], ctx.f, sr))[None, :] * ctx.h_abs[s]
        for s, label in enumerate(labels)
    )
    efficiency = float(_efficiency(y1, np.asarray(coherent, dtype=np.float64), ctx.w))  # shared PEQ cancels out
    shared = filters.cascade_response(state.input_peq, ctx.f, sr)
    y = y1 * shared[None, :]
    gains = [state.outputs[label].gain_db for label in labels]
    sub_bands = [b for label in labels for b in state.outputs[label].peq]
    terms = _terms(ctx, y, gains, [*sub_bands, *state.input_peq], efficiency)
    stage1_terms = _terms(ctx, y1, gains, sub_bands, efficiency)

    shared_db = _db(shared)
    headroom = []
    for label in labels:
        o = state.outputs[label]
        chain = _db(filters.gain_factor(o.gain_db) * filters.cascade_response(o.peq, ctx.f, sr)) + shared_db
        headroom.append(
            SubHeadroom(label, max(-o.gain_db, 0.0), max(-float(chain.mean()), 0.0), max(-float(chain.min()), 0.0))
        )
    levels = _db(y)
    spread = float((levels.max(axis=0) - levels.min(axis=0)).max())
    worst_null = max(float((-_excess(levels, ctx.f)).max()), 0.0)
    rank = terms.score if ctx.cfg.shared_eq == "target" else stage1_terms.score_without_target
    return Evaluation(state, y_full, terms, stage1_terms, tuple(headroom), spread, worst_null, rank, efficiency)


def boost_into_null(
    state: DspState,
    h: npt.ArrayLike,
    grid_hz: npt.ArrayLike,
    sub_labels: Sequence[str],
    weights: npt.ArrayLike,
    cfg: OptimizeConfig,
    sample_rate: int = filters.DEFAULT_SAMPLE_RATE,
) -> list[str]:
    """Every positive-gain band of `state` centred in a null (the module docstring's rule); empty is good."""
    hh, grid, w, _, mask = _check_inputs(h, grid_hz, sub_labels, weights, np.zeros(np.shape(grid_hz)), cfg)
    f, log_f, hb = grid[mask], np.log(grid[mask]), hh[:, :, mask]
    labels = list(sub_labels)
    found = []
    refs = _null_references(state, labels, hb, f, w, sample_rate)
    for s, label in enumerate(labels):
        for b in _active(state.outputs[label].peq):
            if b.gain_db > 0 and any(_in_null(ex, log_f, b.freq_hz) for ex in refs[s]):
                found.append(f"{label}: +{b.gain_db:g} dB at {b.freq_hz:g} Hz")
    for b in _active(state.input_peq):
        if b.gain_db > 0 and any(_in_null(ex, log_f, b.freq_hz) for ex in refs[-1]):
            found.append(f"input: +{b.gain_db:g} dB at {b.freq_hz:g} Hz")
    return found


def _null_references(
    state: DspState, labels: list[str], h: ComplexArray, f: FloatArray, w: FloatArray, sr: int
) -> list[list[FloatArray]]:
    """Per sub: [own, combined without PEQ] excess curves; then one more entry, [stage 1 result], for shared bands."""
    no_peq = DspState({k: dataclasses.replace(v, peq=()) for k, v in state.outputs.items()}, ())
    combined = _excess(_weighted_mean(_db(_predict(no_peq, labels, h, f, sr)), w), f)
    stage1 = _excess(_weighted_mean(_db(_predict(dataclasses.replace(state, input_peq=()), labels, h, f, sr)), w), f)
    refs = [[_excess(_weighted_mean(_db(h[s]), w), f), combined] for s in range(len(labels))]
    return [*refs, [stage1]]


# --- the parameter space -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Limits:
    cut: float
    boost: float
    dmax: float
    f_lo: float
    f_hi: float
    q_lo: float
    q_hi: float


def _limits(cfg: OptimizeConfig, limits: DeviceLimits, max_delay_ms: float | None) -> _Limits:
    cut = max(min(cfg.max_cut_db, -limits.gain_range_db[0]), 0.0)
    boost = max(min(cfg.max_boost_db, limits.gain_range_db[1]), 0.0)
    dmax = limits.max_delay_ms if max_delay_ms is None else min(max_delay_ms, limits.max_delay_ms)
    f_lo = max(cfg.band_hz[0], limits.freq_range_hz[0])
    f_hi = min(cfg.band_hz[1], limits.freq_range_hz[1])
    q_lo = limits.q_range[0]
    q_hi = max(min(limits.q_range[1], 2.0 * cfg.q_penalty_above), q_lo)
    return _Limits(cut, boost, max(dmax, 0.0), f_lo, f_hi, q_lo, q_hi)


class _Space:
    """Box bounds per dimension; a dimension whose bounds are equal is fixed at its bound and not searched."""

    def __init__(self) -> None:
        self.bounds: list[tuple[float, float]] = []
        self.neutral: list[float] = []

    def add(self, lo: float, hi: float, neutral: float) -> int:
        self.bounds.append((lo, hi))
        self.neutral.append(min(max(neutral, lo), hi))
        return len(self.bounds) - 1

    @property
    def free(self) -> list[int]:
        return [i for i, (lo, hi) in enumerate(self.bounds) if hi > lo]

    def full(self, x_free: FloatArray) -> FloatArray:
        """Free values (D_free, N) -> full parameter matrix (D, N)."""
        n = x_free.shape[1]
        x = np.repeat(np.array(self.neutral, dtype=np.float64)[:, None], n, axis=1)
        x[self.free] = x_free
        return x


Objective = Callable[[FloatArray], FloatArray]  # parameters (D, N) -> scores (N,)


def _solve(space: _Space, fun: Objective, cfg: OptimizeConfig) -> FloatArray:
    """Seeded, vectorised differential evolution over the free dimensions, started from the neutral point, then an
    L-BFGS-B polish kept only if it improves. Returns the full parameter vector (D,)."""
    free = space.free
    if not free:
        return space.full(np.zeros((0, 1)))[:, 0]
    bounds = [space.bounds[i] for i in free]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    x0 = np.array([space.neutral[i] for i in free], dtype=np.float64)

    def f_pop(xf: FloatArray) -> FloatArray:
        return fun(space.full(np.asarray(xf, dtype=np.float64).reshape(len(free), -1)))

    def f_one(xf: FloatArray) -> float:
        return float(f_pop(xf)[0])

    res = differential_evolution(
        f_pop,
        bounds,
        seed=cfg.seed,
        workers=1,
        popsize=cfg.solver_popsize,
        maxiter=cfg.solver_maxiter,
        polish=False,
        x0=x0,
        vectorized=True,
        updating="deferred",
    )

    def f_and_grad(xf: FloatArray) -> tuple[float, FloatArray]:
        # Forward differences (backward at an upper bound), every column scored in one vectorised call.
        step = 1e-7 * np.maximum(1.0, np.abs(xf))
        step = np.where(xf + step > hi, -step, step)
        cols = np.concatenate([xf[:, None], xf[:, None] + np.diag(step)], axis=1)
        vals = f_pop(cols)
        return float(vals[0]), (vals[1:] - vals[0]) / step

    best_x = np.asarray(res.x, dtype=np.float64)
    best_f = f_one(best_x)
    pol = minimize(f_and_grad, best_x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    px = np.clip(np.asarray(pol.x, dtype=np.float64), lo, hi)
    if f_one(px) < best_f:
        best_x = px
    return space.full(best_x[:, None])[:, 0]


@dataclass(frozen=True)
class _Bands:
    """Indices of K PEQ bands' (log2 freq, log Q, gain) in the parameter matrix."""

    freq: list[int]
    q: list[int]
    gain: list[int]

    def read(self, x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """(fc, q, g), each (K, N)."""
        return 2.0 ** x[self.freq], np.exp(x[self.q]), x[self.gain]


def _add_bands(space: _Space, ranges: Sequence[tuple[float, float]], lim: _Limits, g_hi: float) -> _Bands:
    """One band per (f_lo, f_hi) centre range; Q and the cut floor from `lim`, gain at most g_hi."""
    freq, q, gain = [], [], []
    for f_lo, f_hi in ranges:
        freq.append(space.add(math.log2(f_lo), math.log2(f_hi), 0.5 * (math.log2(f_lo) + math.log2(f_hi))))
        q.append(space.add(math.log(lim.q_lo), math.log(lim.q_hi), 0.0))
        gain.append(space.add(-lim.cut, g_hi, 0.0))
    return _Bands(freq, q, gain)


def _project(g: FloatArray, fc: FloatArray, refs: Sequence[FloatArray], log_f: FloatArray) -> FloatArray:
    """Zero the positive gains whose centre lies in a null of any reference.

    g and fc are (..., K, N); each reference is an excess curve (F,) or a stack (..., N, F) matching g's leading axes.
    """
    lx = np.swapaxes(np.log(fc), -1, -2)  # (..., N, K)
    in_null = np.zeros(lx.shape, dtype=bool)
    for ref in refs:
        vals = _interp_last(np.broadcast_to(ref, lx.shape[:-1] + ref.shape[-1:]), log_f, lx)
        in_null |= vals < -NULL_DEPTH_DB
    out: FloatArray = np.where((g > 0) & np.swapaxes(in_null, -1, -2), 0.0, g)
    return out


def _q_excess(q: FloatArray, g: FloatArray, above: float) -> FloatArray:
    """Per candidate (last axis): the sum over bands with non-zero gain of (q - above) where positive."""
    ex = np.where(g != 0.0, np.maximum(q - above, 0.0), 0.0)
    out: FloatArray = ex.reshape(-1, ex.shape[-1]).sum(axis=0)
    return out


# --- stage 1 -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Stage1:
    space: _Space
    rel_gain: list[int]  # subs 1.. relative to sub 0
    rel_delay: list[int]
    bands: list[_Bands]  # per sub
    n_bands: int


def _stage1_space(n_subs: int, n_bands: int, lim: _Limits) -> _Stage1:
    space = _Space()
    rel_gain = [space.add(-lim.cut, lim.cut, 0.0) for _ in range(n_subs - 1)]
    rel_delay = [space.add(-lim.dmax, lim.dmax, 0.0) for _ in range(n_subs - 1)]
    bands = [_add_bands(space, [(lim.f_lo, lim.f_hi)] * n_bands, lim, lim.boost) for _ in range(n_subs)]
    return _Stage1(space, rel_gain, rel_delay, bands, n_bands)


@dataclass(frozen=True, eq=False)
class _Decoded:
    gains: FloatArray  # (S, N)
    delays: FloatArray  # (S, N)
    fc: FloatArray  # (S, K, N)
    q: FloatArray  # (S, K, N)
    g: FloatArray  # (S, K, N), after the null rule
    base: ComplexArray  # (S, N, F): polarity * gain * delay


def _decode_stage1(
    st: _Stage1, x: FloatArray, lim: _Limits, ctx: _Ctx, inverts: Sequence[bool], own: FloatArray
) -> _Decoded:
    n = x.shape[1]
    n_subs = len(inverts)
    r = np.concatenate([np.zeros((1, n)), x[st.rel_gain]])
    d = np.concatenate([np.zeros((1, n)), x[st.rel_delay]])
    gains = np.clip(r - r.max(axis=0), -lim.cut, 0.0)
    delays = np.clip(d - d.min(axis=0), 0.0, lim.dmax)
    pol = np.array([-1.0 if i else 1.0 for i in inverts])
    amp = pol[:, None] * 10.0 ** (gains / 20.0)
    base: ComplexArray = amp[:, :, None] * np.exp(-2j * np.pi * ctx.f * (delays[:, :, None] / 1000.0))
    if st.n_bands == 0:
        empty = np.zeros((n_subs, 0, n))
        return _Decoded(gains, delays, empty, empty, empty, base)
    reads = [b.read(x) for b in st.bands]
    fc = np.stack([rd[0] for rd in reads])
    q = np.stack([rd[1] for rd in reads])
    g = np.stack([rd[2] for rd in reads])
    y0 = np.einsum("snf,spf->npf", base, ctx.h)
    combined = _excess(_weighted_mean(_db(y0), ctx.w), ctx.f)  # (N, F)
    own_b = np.broadcast_to(own[:, None, :], (n_subs, n, own.shape[1]))
    g = _project(g, fc, [own_b, np.broadcast_to(combined, own_b.shape)], ctx.log_f)
    return _Decoded(gains, delays, fc, q, g, base)


def _stage1_objective(
    st: _Stage1, lim: _Limits, ctx: _Ctx, inverts: Sequence[bool], own: FloatArray, include_target: bool
) -> Objective:
    cfg = ctx.cfg

    def fun(x: FloatArray) -> FloatArray:
        dec = _decode_stage1(st, x, lim, ctx, inverts, own)
        chain = dec.base
        if st.n_bands:
            chain = chain * _peaking(ctx, dec.fc, dec.q, dec.g).prod(axis=1)
        y = np.einsum("snf,spf->npf", chain, ctx.h)
        levels = _db(y)
        coherent = np.einsum("snf,spf->npf", np.abs(chain), ctx.h_abs)
        drop = ctx.base_efficiency - _efficiency(y, coherent, ctx.w)
        boost = np.maximum(dec.g, 0.0).sum(axis=(0, 1)) + np.maximum(dec.gains, 0.0).sum(axis=0)
        score = (
            cfg.weight_seat_variance * _seat_variance(levels, ctx.w)
            + cfg.boost_penalty_per_db * boost
            + Q_PENALTY_PER_UNIT * _q_excess(dec.q, dec.g, cfg.q_penalty_above)
            + _efficiency_penalty(ctx, drop)
        )
        if include_target:
            score = score + cfg.weight_target * _target_rms(_weighted_mean(levels, ctx.w), ctx.target)
        out: FloatArray = score
        return out

    return fun


# --- stage 2 -----------------------------------------------------------------------------------------------------


def _light_peaks(excess: FloatArray, f: FloatArray, n_max: int) -> list[float]:
    """Centres of up to n_max regions standing more than LIGHT_PEAK_DB above the trend, largest first."""
    above = excess > LIGHT_PEAK_DB
    peaks: list[tuple[float, float]] = []
    i, n = 0, len(f)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        k = i + int(np.argmax(excess[i:j]))
        peaks.append((-float(excess[k]), float(f[k])))
        i = j
    peaks.sort()
    return [fc for _, fc in peaks[:n_max]]


def _stage2(ctx: _Ctx, y1: ComplexArray, limits: DeviceLimits, lim: _Limits) -> list[tuple[float, float, float]]:
    """Shared PEQ bands (fc, q, gain) for the stage 1 result y1 (P, F), before quantization."""
    cfg = ctx.cfg
    if cfg.shared_eq == "off":
        return []
    m1 = _weighted_mean(_db(y1), ctx.w)
    ex1 = _excess(m1, ctx.f)
    space = _Space()
    fun: Objective
    if cfg.shared_eq == "light":
        n_max = min(LIGHT_MAX_BANDS, cfg.shared_peq_bands, limits.input_peq_bands)
        span = 2.0**LIGHT_SEARCH_OCTAVES
        ranges = [(max(fc / span, lim.f_lo), min(fc * span, lim.f_hi)) for fc in _light_peaks(ex1, ctx.f, n_max)]
        bands = _add_bands(space, ranges, lim, 0.0)
        floor = np.minimum(ex1, 0.0)

        def light(x: FloatArray) -> FloatArray:
            fc, q, g = bands.read(x)
            r = ex1 + _db(_peaking(ctx, fc, q, g).prod(axis=0))  # (N, F)
            over = (np.maximum(r, 0.0) ** 2).mean(axis=-1)
            hole = (np.maximum(floor - r, 0.0) ** 2).mean(axis=-1)
            out: FloatArray = over + hole + Q_PENALTY_PER_UNIT * _q_excess(q, g, cfg.q_penalty_above)
            return out

        fun = light
    else:
        n = min(cfg.shared_peq_bands, limits.input_peq_bands)
        bands = _add_bands(space, [(lim.f_lo, lim.f_hi)] * n, lim, lim.boost)

        def target(x: FloatArray) -> FloatArray:
            fc, q, g = bands.read(x)
            g = _project(g, fc, [ex1], ctx.log_f)
            mean = m1 + _db(_peaking(ctx, fc, q, g).prod(axis=0))
            out: FloatArray = (
                cfg.weight_target * _target_rms(mean, ctx.target)
                + cfg.boost_penalty_per_db * np.maximum(g, 0.0).sum(axis=0)
                + Q_PENALTY_PER_UNIT * _q_excess(q, g, cfg.q_penalty_above)
            )
            return out

        fun = target
    if not bands.freq:
        return []
    x = _solve(space, fun, cfg)[:, None]
    fc, q, g = bands.read(x)
    g = np.minimum(g, 0.0) if cfg.shared_eq == "light" else _project(g, fc, [ex1], ctx.log_f)
    return [(float(fc[i, 0]), float(q[i, 0]), float(g[i, 0])) for i in range(len(bands.freq))]


# --- assembling a state ------------------------------------------------------------------------------------------


def _quantized_bands(
    raw: Sequence[tuple[float, float, float]], limits: DeviceLimits, max_boost_db: float, slots: int
) -> tuple[PeqBand, ...]:
    """Quantize, drop bands that became 0 dB, sort by frequency, and pad with bypassed slots."""
    q = [filters.quantize_band(PeqBand(fc, qq, g), limits, max_boost_db) for fc, qq, g in raw]
    active = sorted((b for b in q if b.gain_db != 0.0), key=lambda b: (b.freq_hz, b.q, b.gain_db))
    return tuple(active) + bypassed_bands(max(slots - len(active), 0))


def _zero_null_boosts(
    bands: tuple[PeqBand, ...], refs: Sequence[FloatArray], log_f: FloatArray, slots: int
) -> tuple[PeqBand, ...]:
    kept = [b for b in _active(bands) if not (b.gain_db > 0 and any(_in_null(ex, log_f, b.freq_hz) for ex in refs))]
    return tuple(kept) + bypassed_bands(max(slots - len(kept), 0))


# --- the entry point ---------------------------------------------------------------------------------------------


def optimize(
    h: npt.ArrayLike,
    grid_hz: npt.ArrayLike,
    sub_labels: Sequence[str],
    weights: npt.ArrayLike,
    cfg: OptimizeConfig,
    limits: DeviceLimits,
    target_db: npt.ArrayLike,
    *,
    max_delay_ms: float | None = None,
) -> OptimizeResult:
    """Optimize per-sub gain, delay, polarity, and PEQ, then shared PEQ, for H[s, p, f] on `grid_hz`.

    `sub_labels` name the subs in H's order (the `DspState` output keys); `weights` has one weight per seat
    (`seat_weights`); `target_db` is the target on the grid (`curves.target_for`); `max_delay_ms` is the delay search
    range (`DspConfig.max_delay_ms`), capped by `limits.max_delay_ms`. Filter math runs at `limits.dsp_sample_rate`.
    """
    if cfg.shared_eq not in SHARED_EQ_MODES:
        raise ValueError(f"shared_eq must be one of {SHARED_EQ_MODES}, got {cfg.shared_eq!r}")
    hh, grid, w, target, mask = _check_inputs(h, grid_hz, sub_labels, weights, target_db, cfg)
    labels = list(sub_labels)
    sr = limits.dsp_sample_rate
    ctx = _ctx(grid[mask], hh[:, :, mask], w, target[mask], cfg, sr)
    lim = _limits(cfg, limits, max_delay_ms)
    n_subs = hh.shape[0]
    n_bands = min(cfg.per_sub_peq_bands, limits.peq_bands_per_output) if lim.cut > 0 or lim.boost > 0 else 0
    own = np.stack([_excess(_weighted_mean(_db(ctx.h[s]), w), ctx.f) for s in range(n_subs)])

    # Stage 1: every polarity case for subs 1.. (sub 0 fixed), in a fixed order; the first best wins.
    st = _stage1_space(n_subs, n_bands, lim)
    include_target = cfg.shared_eq == "target"
    cases: list[tuple[tuple[bool, ...], float, FloatArray]] = []
    for flips in itertools.product((False, True), repeat=n_subs - 1):
        inverts = (False, *flips)
        fun = _stage1_objective(st, lim, ctx, inverts, own, include_target)
        x = _solve(st.space, fun, cfg)
        cases.append((inverts, float(fun(x[:, None])[0]), x))
    best = min(range(len(cases)), key=lambda i: (cases[i][1], i))
    inverts, _, x = cases[best]
    dec = _decode_stage1(st, x[:, None], lim, ctx, inverts, own)

    # Quantize. The gain floor is raised to -max_cut_db so rounding never cuts deeper than allowed.
    g_range = (max(limits.gain_range_db[0], -lim.cut), limits.gain_range_db[1])
    q_limits = dataclasses.replace(limits, gain_range_db=g_range, max_delay_ms=lim.dmax)
    slots = limits.peq_bands_per_output
    outputs = {}
    for s, label in enumerate(labels):
        raw = OutputSettings(float(dec.gains[s, 0]), float(dec.delays[s, 0]), inverts[s], False, ())
        bands = [(float(dec.fc[s, k, 0]), float(dec.q[s, k, 0]), float(dec.g[s, k, 0])) for k in range(n_bands)]
        outputs[label] = dataclasses.replace(
            filters.quantize(raw, q_limits), peq=_quantized_bands(bands, q_limits, lim.boost, slots)
        )
    # The null rule again, on the quantized gains, delays, and centres.
    refs = _null_references(DspState(outputs, ()), labels, ctx.h, ctx.f, w, sr)
    for s, label in enumerate(labels):
        peq = _zero_null_boosts(outputs[label].peq, refs[s], ctx.log_f, slots)
        outputs[label] = dataclasses.replace(outputs[label], peq=peq)

    # Stage 2: shared input PEQ on the quantized stage 1 result.
    y1 = _predict(DspState(outputs, ()), labels, ctx.h, ctx.f, sr)
    in_slots = limits.input_peq_bands
    shared_boost = 0.0 if cfg.shared_eq == "light" else lim.boost
    shared = _quantized_bands(_stage2(ctx, y1, limits, lim), q_limits, shared_boost, in_slots)
    stage1_ref = _excess(_weighted_mean(_db(y1), w), ctx.f)
    shared = _zero_null_boosts(shared, [stage1_ref], ctx.log_f, in_slots)

    neutral = DspState({label: OutputSettings(peq=bypassed_bands(slots)) for label in labels}, bypassed_bands(in_slots))
    return OptimizeResult(
        optimized=_evaluation(DspState(outputs, shared), ctx, hh, grid, labels),
        baseline=_evaluation(neutral, ctx, hh, grid, labels),
        shared_eq=cfg.shared_eq,
        polarity_scores=tuple((inv, score) for inv, score, _ in cases),
    )
