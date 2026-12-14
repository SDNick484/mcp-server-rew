"""Plots and the text summary for one optimized round.

Pure numpy except `write_plots`, which imports matplotlib lazily (and selects the Agg backend, so nothing needs a
display). The text carries the per-seat deviation from the house curve, which is how much Dirac Live (or another AVR
room correction) will still have to do, and the hand-off note.

Evaluation fields other than the ones named in `_KNOWN` are listed generically in the text when they are plain numbers,
so a new measure added to `optimize.Evaluation` shows up here without a change.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rew_subopt.dsp.base import OutputSettings, PeqBand
from rew_subopt.optimize import Evaluation, OptimizeResult

FloatArray = npt.NDArray[np.float64]

HANDOFF_NOTE = "Rerun Dirac whenever miniDSP settings change."
_KNOWN = {
    "state",
    "predicted",
    "terms",
    "stage1_terms",
    "headroom",
    "max_seat_spread_db",
    "worst_null_db",
    "rank_score",
}
_DB_FLOOR = 1e-12


@dataclass(frozen=True, eq=False)
class RoundData:
    """Everything the report needs about one optimized round."""

    round: int
    label: str
    session: str
    sub_labels: tuple[str, ...]
    seat_labels: tuple[str, ...]
    grid_hz: FloatArray
    target_db: FloatArray
    weights: FloatArray
    band_hz: tuple[float, float]
    house_curve: str
    avr_volume: str | None
    result: OptimizeResult


@dataclass(frozen=True)
class SeatDeviation:
    """One seat's level against the house curve over the band, after one overall level offset (Dirac sets the level)."""

    seat: str
    rms_db: float
    max_abs_db: float


def _levels(y: npt.ArrayLike) -> FloatArray:
    out: FloatArray = 20.0 * np.log10(np.maximum(np.abs(np.asarray(y)), _DB_FLOOR))
    return out


def _band_mask(grid: FloatArray, band_hz: tuple[float, float]) -> npt.NDArray[np.bool_]:
    return (grid >= band_hz[0] * (1 - 1e-12)) & (grid <= band_hz[1] * (1 + 1e-12))


def level_offset_db(data: RoundData) -> float:
    """The overall level offset that best matches the optimized seat-weighted mean level to the house curve."""
    m = _band_mask(data.grid_hz, data.band_hz)
    lv = _levels(data.result.optimized.predicted)[:, m]
    mean = (lv * data.weights[:, None]).sum(axis=0) / data.weights.sum()
    return float((mean - data.target_db[m]).mean())


def deviations(data: RoundData, evaluation: Evaluation | None = None) -> list[SeatDeviation]:
    """Per-seat deviation from the house curve for `evaluation` (default: the optimized one), using the optimized
    round's overall level offset for both so the two are comparable."""
    ev = evaluation if evaluation is not None else data.result.optimized
    m = _band_mask(data.grid_hz, data.band_hz)
    off = level_offset_db(data)
    out = []
    for p, seat in enumerate(data.seat_labels):
        d = _levels(ev.predicted[p])[m] - off - data.target_db[m]
        out.append(SeatDeviation(seat, float(np.sqrt(np.mean(d**2))), float(np.abs(d).max())))
    return out


def _peq_text(bands: tuple[PeqBand, ...]) -> str:
    active = [b for b in bands if not b.bypass and b.gain_db != 0.0]
    if not active:
        return "none"
    return ", ".join(f"{b.freq_hz:.1f} Hz Q {b.q:.2f} {b.gain_db:+.1f} dB" for b in active)


def _output_text(label: str, o: OutputSettings) -> str:
    pol = "inverted" if o.invert else "normal"
    return f"  Sub {label}: gain {o.gain_db:.1f} dB, delay {o.delay_ms:.2f} ms, polarity {pol}; PEQ: {_peq_text(o.peq)}"


def _extra_scalars(ev: Evaluation) -> list[str]:
    return [
        f.name
        for f in dataclasses.fields(ev)
        if f.name not in _KNOWN
        and isinstance(getattr(ev, f.name), int | float)
        and not isinstance(getattr(ev, f.name), bool)
    ]


def summary_text(data: RoundData) -> str:
    """The text report: scores against the baseline, the settings, the deviation from the house curve, and the hand-off
    note. Same data, same text."""
    r, base, opt = data.result, data.result.baseline, data.result.optimized
    lines = [
        f"Round {data.round}: {data.label} (session {data.session})",
        f"Ranking score {opt.rank_score:.3f} (baseline {base.rank_score:.3f}; lower is better; "
        f"shared EQ {r.shared_eq})",
        f"Max seat spread {opt.max_seat_spread_db:.1f} dB (baseline {base.max_seat_spread_db:.1f} dB)",
        f"Worst null {opt.worst_null_db:.1f} dB (baseline {base.worst_null_db:.1f} dB)",
    ]
    for name in _extra_scalars(opt):
        lines.append(
            f"{name.replace('_', ' ').capitalize()} {getattr(opt, name):.3g} (baseline {getattr(base, name):.3g})"
        )
    t = opt.terms
    lines.append(
        f"Score terms: seat variance {t.seat_variance_db2:.3f} dB^2, target deviation {t.target_deviation_db:.3f} dB, "
        f"boost {t.boost_db:.1f} dB, Q excess {t.q_excess:.2f}"
    )
    lines.append("Headroom (output given up to cuts):")
    for h in opt.headroom:
        lines.append(
            f"  Sub {h.label}: gain {h.gain_cut_db:.1f} dB, mean cut over the band {h.mean_cut_db:.1f} dB, "
            f"deepest {h.max_cut_db:.1f} dB"
        )
    lines.append("Settings:")
    lines.extend(_output_text(label, opt.state.outputs[label]) for label in data.sub_labels)
    lines.append(f"  Shared PEQ: {_peq_text(opt.state.input_peq)}")
    house = data.house_curve if data.house_curve in ("harman", "flat") else "file"
    lines.append(f"Deviation from the house curve ({house}) per seat (RMS, worst; this is what Dirac will have to do):")
    after, before = deviations(data), deviations(data, base)
    for a, b in zip(after, before, strict=True):
        lines.append(
            f"  {a.seat}: {a.rms_db:.1f} dB RMS, {a.max_abs_db:.1f} dB worst "
            f"(baseline {b.rms_db:.1f} and {b.max_abs_db:.1f})"
        )
    volume = data.avr_volume if data.avr_volume else "not recorded"
    lines.append(f"Hand-off: AVR volume used: {volume}. {HANDOFF_NOTE}")
    return "\n".join(lines) + "\n"


# --- plots ---------------------------------------------------------------------------------------------------------


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def write_plots(data: RoundData, directory: Path) -> list[Path]:
    """Write `seat_responses.png` (measured baseline, predicted, and the house curve per seat) and `scores.png`
    (the score terms, baseline against optimized) into `directory`. Returns the paths."""
    plt = _pyplot()
    directory.mkdir(parents=True, exist_ok=True)
    m = _band_mask(data.grid_hz, data.band_hz)
    f = data.grid_hz[m]
    target = data.target_db[m] + level_offset_db(data)
    opt, base = data.result.optimized, data.result.baseline

    n = len(data.seat_labels)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(8.0, 2.6 * n + 0.8), squeeze=False)
    try:
        for p, seat in enumerate(data.seat_labels):
            ax = axes[p, 0]
            ax.semilogx(f, _levels(base.predicted[p])[m], color="0.55", linestyle="--", label="measured (baseline)")
            ax.semilogx(f, _levels(opt.predicted[p])[m], color="tab:blue", label="predicted")
            ax.semilogx(f, target, color="tab:orange", linewidth=1.0, label="house curve (level matched)")
            ax.set_ylabel(f"{seat}\ndB")
            ax.grid(True, which="both", alpha=0.3)
        axes[0, 0].legend(loc="best", fontsize="small")
        axes[-1, 0].set_xlabel("Frequency (Hz)")
        fig.suptitle(f"Round {data.round}: {data.label}")
        fig.tight_layout()
        responses = directory / "seat_responses.png"
        fig.savefig(responses, dpi=110)
    finally:
        plt.close(fig)

    names = ["seat_variance_db2", "target_deviation_db", "boost_db", "q_excess", "score"]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    try:
        x = np.arange(len(names))
        ax.bar(x - 0.2, [getattr(base.terms, k) for k in names], 0.4, color="0.6", label="baseline")
        ax.bar(x + 0.2, [getattr(opt.terms, k) for k in names], 0.4, color="tab:blue", label="optimized")
        ax.set_xticks(x)
        ax.set_xticklabels([k.replace("_", " ") for k in names], rotation=20, ha="right")
        ax.set_title(f"Round {data.round}: score terms (unweighted, lower is better)")
        ax.legend()
        fig.tight_layout()
        scores = directory / "scores.png"
        fig.savefig(scores, dpi=110)
    finally:
        plt.close(fig)
    return [responses, scores]


def write_verify_plot(
    path: Path,
    title: str,
    grid_hz: FloatArray,
    seat_labels: tuple[str, ...],
    measured: npt.ArrayLike,
    predicted: npt.ArrayLike,
    max_db: float,
) -> Path:
    """Measured against predicted level per seat (complex responses [seat, f] on `grid_hz`), with the points more
    than `max_db` apart marked. Returns `path`."""
    plt = _pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    meas, pred = _levels(measured), _levels(predicted)
    n = len(seat_labels)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(8.0, 2.6 * n + 0.8), squeeze=False)
    try:
        for p, seat in enumerate(seat_labels):
            ax = axes[p, 0]
            ax.semilogx(grid_hz, pred[p], color="tab:blue", label="predicted")
            ax.semilogx(grid_hz, meas[p], color="tab:green", label="measured")
            off = np.abs(meas[p] - pred[p]) > max_db
            if off.any():
                ax.semilogx(grid_hz[off], meas[p][off], "x", color="tab:red", label=f"more than {max_db:g} dB off")
            ax.set_ylabel(f"{seat}\ndB")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="best", fontsize="small")
        axes[-1, 0].set_xlabel("Frequency (Hz)")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
    finally:
        plt.close(fig)
    return path
