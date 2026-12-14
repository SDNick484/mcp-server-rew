"""`verify`: re-measure after `apply` and compare with the prediction.

At every seat both subs play together through the applied settings: nothing is muted and nothing is written to the
DSP. Each seat is captured twice (a third time when the two disagree) and the merged response is compared with the
round's prediction for the settings the DSP holds. A seat passes when the median absolute level difference over the
optimizer band is within `[optimize] verify_median_db` (2 dB) and every point is within `verify_max_db` (4 dB).

Each run goes into a new directory, `rounds/<n>/verify/<run>/`: the raw WAVs (never overwritten), one derived
response per seat, `verify.json`, and `measured_vs_predicted.png`. When REW answers, each seat's measured response is
imported as `R<n> S<seat> verify` into the round's group.

On a fail the report names the seats and frequency ranges that are off and the backup the apply took, with the command
that restores it. It never restores on its own: a fail is usually something that moved (a seat, a door, the mic), not
bad settings.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.io import wavfile

from rew_subopt import audio, capture, report
from rew_subopt import optimize as optimizer
from rew_subopt.cal import Calibration
from rew_subopt.config import Config
from rew_subopt.curves import target_for
from rew_subopt.dsp.base import DspBackend
from rew_subopt.grid import Response, log_grid
from rew_subopt.rew import RewClient, push_or_warn, round_group_name
from rew_subopt.session import Session, SessionError, atomic_write_text
from rew_subopt.workflow import Devices, find_devices, play_record
from rew_subopt.workflow.apply import ApplyRefused, last_applied, prepare, read_current, result_state
from rew_subopt.workflow.optimize import config_of, load_round_responses, read_result, sub_labels

TAKES = 2
PLOT_NAME = "measured_vs_predicted.png"
_DB_FLOOR = 1e-12


class VerifyRefused(ApplyRefused):
    """Verify did not measure: the round is not optimized, or the DSP does not hold its settings."""


@dataclass(frozen=True)
class SeatVerdict:
    seat: int
    label: str
    passed: bool
    median_abs_db: float
    max_abs_db: float
    worst_hz: float
    level_offset_db: float  # median of measured minus predicted: an overall shift (AVR volume, mic gain) shows here
    off_ranges_hz: tuple[tuple[float, float], ...]  # where the difference exceeds the limit that failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "seat": self.seat,
            "label": self.label,
            "passed": self.passed,
            "median_abs_db": round(self.median_abs_db, 2),
            "max_abs_db": round(self.max_abs_db, 2),
            "worst_hz": round(self.worst_hz, 1),
            "level_offset_db": round(self.level_offset_db, 2),
            "off_ranges_hz": [[round(lo, 1), round(hi, 1)] for lo, hi in self.off_ranges_hz],
        }


@dataclass(frozen=True)
class VerifyReport:
    round: int
    label: str
    passed: bool
    seats: tuple[SeatVerdict, ...]
    median_limit_db: float
    max_limit_db: float
    directory: Path
    report_path: Path
    plot: Path
    backup: str | None  # the backup the last apply of this round took, offered for a restore on a fail
    warnings: tuple[str, ...]

    @property
    def failing(self) -> tuple[SeatVerdict, ...]:
        return tuple(s for s in self.seats if not s.passed)

    @property
    def restore_command(self) -> str | None:
        return f"rew-subopt restore {self.backup}" if self.backup else None

    def text(self) -> str:
        head = "PASS" if self.passed else "FAIL"
        lines = [
            f"Verify round {self.round} ({self.label}): {head}. A seat passes with a median difference within "
            f"{self.median_limit_db:g} dB and every point within {self.max_limit_db:g} dB."
        ]
        for s in self.seats:
            mark = "ok" if s.passed else "OFF"
            lines.append(
                f"  Seat {s.seat} ({s.label}): {mark}, median {s.median_abs_db:.1f} dB, worst {s.max_abs_db:.1f} dB "
                f"at {s.worst_hz:.0f} Hz, overall level {s.level_offset_db:+.1f} dB"
            )
            if s.off_ranges_hz:
                ranges = ", ".join(f"{lo:.0f} to {hi:.0f} Hz" for lo, hi in s.off_ranges_hz)
                lines.append(f"    off at {ranges}")
        if not self.passed:
            lines.append(
                "Nothing was restored. A fail is usually something that moved (a seat, a door, the mic) rather than "
                "bad settings; check the room and verify again."
            )
            if self.restore_command:
                lines.append(f"To put back the settings from before the apply: {self.restore_command}")
            else:
                lines.append("No apply of this round is on record, so there is no backup to offer.")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "label": self.label,
            "passed": self.passed,
            "seats": [s.to_dict() for s in self.seats],
            "failing_seats": [s.seat for s in self.failing],
            "median_limit_db": self.median_limit_db,
            "max_limit_db": self.max_limit_db,
            "directory": str(self.directory),
            "report": str(self.report_path),
            "plot": str(self.plot),
            "backup": self.backup,
            "restore_command": self.restore_command,
            "warnings": list(self.warnings),
        }


# --- comparing -----------------------------------------------------------------------------------------------------


def _db(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    out: npt.NDArray[np.float64] = 20.0 * np.log10(np.maximum(np.abs(np.asarray(x)), _DB_FLOOR))
    return out


def _ranges(grid: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    start: int | None = None
    for i, m in enumerate([*mask.tolist(), False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((float(grid[start]), float(grid[i - 1])))
            start = None
    return tuple(out)


def compare_seat(
    seat: int,
    label: str,
    grid_hz: npt.NDArray[np.float64],
    measured: npt.ArrayLike,
    predicted: npt.ArrayLike,
    median_db: float,
    max_db: float,
) -> SeatVerdict:
    """One seat's verdict from its measured and predicted complex responses on `grid_hz` (the optimizer band)."""
    d = _db(measured) - _db(predicted)
    a = np.abs(d)
    median_abs, worst = float(np.median(a)), int(np.argmax(a))
    max_ok, median_ok = bool(a.max() <= max_db), median_abs <= median_db
    if not max_ok:
        off = _ranges(grid_hz, a > max_db)
    elif not median_ok:
        off = _ranges(grid_hz, a > median_db)
    else:
        off = ()
    return SeatVerdict(
        seat=seat,
        label=label,
        passed=max_ok and median_ok,
        median_abs_db=median_abs,
        max_abs_db=float(a[worst]),
        worst_hz=float(grid_hz[worst]),
        level_offset_db=float(np.median(d)),
        off_ranges_hz=off,
    )


# --- capturing -----------------------------------------------------------------------------------------------------


def _new_run_dir(session: Session, round_number: int) -> Path:
    base = session.round_dir(round_number) / "verify"
    base.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        d = base / str(n)
        try:
            d.mkdir()
            return d
        except FileExistsError:
            n += 1


def _capture_seat(
    run_dir: Path, seat: int, io: audio.AudioIO, devices: Devices, cfg: Config, cal: Calibration | None
) -> capture.CaptureResult:
    """Two takes of both subs together, a third if they disagree. Every recording is saved before it is analysed."""
    subs = sub_labels(cfg)
    stim = capture.build_stimulus(cfg, max(subs, key=lambda s: capture.highpass_for(cfg, s)))  # protect every sub
    results: list[capture.CaptureResult] = []

    def take() -> None:
        rec = play_record(io, cfg, devices, stim.buffer)
        path = run_dir / f"seat{seat}_take{len(results) + 1}.wav"
        with path.open("xb") as f:  # a new run directory: never overwrites
            wavfile.write(f, cfg.audio.sample_rate, rec.astype(np.float32))
        results.append(capture.analyse(rec, stim, cfg, cal))

    limits = {"timing_ms": cfg.sweep.repeat_timing_ms, "magnitude_db": cfg.sweep.repeat_magnitude_db}
    for _ in range(TAKES):
        take()
    try:
        merged, _ = capture.combine_takes(results, **limits)
    except capture.NeedAnotherTake:
        take()
        merged, _ = capture.combine_takes(results, **limits)
    return merged


# --- the workflow --------------------------------------------------------------------------------------------------


def default_round(session: Session) -> int:
    """The round verify checks by default: the latest one applied, else the latest optimized round."""
    entry = last_applied(session)
    if entry is not None and isinstance(entry.get("round"), int):
        return int(entry["round"])
    for r in reversed(session.rounds):
        if r.status == "optimized":
            return r.number
    raise SessionError("No round has been optimized yet; run optimize and apply first.")


@dataclass(frozen=True)
class _Prediction:
    """What a verify compares against: the round, its seats, and the prediction for the settings the DSP holds."""

    label: str
    seat_labels: tuple[str, ...]
    grid: npt.NDArray[np.float64]
    predicted: npt.NDArray[np.complex128]


def _prepare(session: Session, round_number: int, dsp: DspBackend) -> _Prediction:
    """The refusals and the prediction, before anything plays: the round must be optimized and the DSP must hold its
    settings (VerifyRefused otherwise). The prediction is made from the round's measured responses and the settings
    on the device, on the optimizer's grid."""
    rnd = session.get_round(round_number)
    result = read_result(session, round_number)
    if result is None:
        raise VerifyRefused(f"Round {round_number} has not been optimized; run optimize and apply first.")
    held, note = read_current(dsp)
    if held is None:
        raise VerifyRefused(f"The miniDSP's owned settings are unknown, so there is nothing to verify: {note}")
    expected = prepare(dsp, result_state(result))
    if held != expected:
        raise VerifyRefused(
            f"The miniDSP does not hold round {round_number}'s settings; apply them first (rew-subopt apply "
            f"--round {round_number})."
        )
    snap = config_of(session)
    o = snap.optimize
    subs = sub_labels(snap)
    grid = log_grid(o.band_hz, o.grid_points_per_octave)
    h = load_round_responses(session, round_number, subs, grid)
    weights = optimizer.seat_weights(h.shape[1], o)
    predicted = optimizer.evaluate(held, h, grid, subs, weights, o, target_for(snap, grid)).predicted
    return _Prediction(rnd.label, tuple(rnd.seats), grid, predicted)


def _on_grid(r: capture.CaptureResult | Response, grid: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
    resp = r.response if isinstance(r, capture.CaptureResult) else r
    try:
        out: npt.NDArray[np.complex128] = resp.on_grid(grid).values
    except ValueError:
        raise SessionError(
            f"The capture covers {resp.frequencies[0]:g} to {resp.frequencies[-1]:g} Hz, which does "
            f"not include the optimizer band {grid[0]:g} to {grid[-1]:g} Hz."
        ) from None
    return out


def _save_seat(run_dir: Path, seat: int, r: capture.CaptureResult) -> None:
    np.savez(run_dir / f"seat{seat}.npz", frequencies=r.response.frequencies, response=r.response.values)


def _report(
    session: Session,
    round_number: int,
    pred: _Prediction,
    run_dir: Path,
    measured: npt.NDArray[np.complex128],
    rew: RewClient | None,
    cfg: Config,
) -> VerifyReport:
    """The verdicts, plot, REW push, and `verify.json` for a run whose every seat is measured."""
    grid, seat_labels = pred.grid, pred.seat_labels
    lim_median, lim_max = cfg.optimize.verify_median_db, cfg.optimize.verify_max_db
    verdicts = tuple(
        compare_seat(p + 1, label, grid, measured[p], pred.predicted[p], lim_median, lim_max)
        for p, label in enumerate(seat_labels)
    )
    passed = all(v.passed for v in verdicts)
    applied = last_applied(session, round_number)
    backup = str(applied["backup"]) if applied and applied.get("backup") else None
    plot = report.write_verify_plot(
        run_dir / PLOT_NAME,
        f"Round {round_number} verify: measured against predicted ({'pass' if passed else 'FAIL'})",
        grid,
        seat_labels,
        measured,
        pred.predicted,
        lim_max,
    )
    warnings = _push(rew, round_number, grid, measured)
    rep = VerifyReport(
        round=round_number,
        label=pred.label,
        passed=passed,
        seats=verdicts,
        median_limit_db=lim_median,
        max_limit_db=lim_max,
        directory=run_dir,
        report_path=run_dir / "verify.json",
        plot=plot,
        backup=backup,
        warnings=tuple(warnings),
    )
    atomic_write_text(rep.report_path, json.dumps(rep.to_dict(), indent=2, sort_keys=True) + "\n")
    return rep


def verify_round(
    session: Session,
    round_number: int,
    io: audio.AudioIO,
    dsp: DspBackend,
    rew: RewClient | None,
    *,
    cfg: Config,
    cal: Calibration | None,
    prompt: Callable[[str], object],
) -> VerifyReport:
    """Measure every seat of a round with both subs playing and compare with the prediction. See the module docstring.

    Refuses (VerifyRefused) before anything plays when the round is not optimized or the DSP does not hold its
    settings. Raises CaptureRejected, AudioError, or SessionError from the captures; the DSP is never written.
    """
    pred = _prepare(session, round_number, dsp)
    devices = find_devices(io, cfg)  # before the user is asked to do anything
    run_dir = _new_run_dir(session, round_number)
    measured = np.empty_like(pred.predicted)
    for p, label in enumerate(pred.seat_labels):
        seat = p + 1
        prompt(f"Put the mic at seat {seat} ({label}), keep the room quiet, and press Enter.")
        r = _capture_seat(run_dir, seat, io, devices, cfg, cal)
        _save_seat(run_dir, seat, r)
        measured[p] = _on_grid(r, pred.grid)
    return _report(session, round_number, pred, run_dir, measured, rew, cfg)


# --- one seat at a time (the MCP server's verify) --------------------------------------------------------------------


@dataclass(frozen=True)
class SeatVerify:
    """One seat of a verify run measured by `verify_seat`. `report` is set once the last seat of the run is in."""

    round: int
    seat: int
    verdict: SeatVerdict  # this seat alone against the prediction
    directory: Path
    measured: tuple[int, ...]  # seats in this run so far
    remaining: tuple[int, ...]  # seats still to measure, in order
    report: VerifyReport | None

    @property
    def next_seat(self) -> int | None:
        return self.remaining[0] if self.remaining else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "seat": self.seat,
            "verdict": self.verdict.to_dict(),
            "directory": str(self.directory),
            "measured": list(self.measured),
            "remaining": list(self.remaining),
            "report": self.report.to_dict() if self.report is not None else None,
        }


def _runs(session: Session, round_number: int) -> list[Path]:
    base = session.round_dir(round_number) / "verify"
    runs = [d for d in base.iterdir() if d.is_dir() and d.name.isdigit()] if base.is_dir() else []
    return sorted(runs, key=lambda d: int(d.name))


def _seats_in(run_dir: Path) -> list[int]:
    return sorted(int(p.stem[4:]) for p in run_dir.glob("seat*.npz") if p.stem[4:].isdigit())


def _run_for(session: Session, round_number: int, seat: int | None, count: int) -> Path:
    """The run the next seat goes into: the latest one that has no report yet and still has room (it does not hold
    `seat`, or, with `seat` None, it lacks a seat), else a new run."""
    runs = _runs(session, round_number)
    if runs:
        last = runs[-1]
        have = _seats_in(last)
        room = seat not in have if seat is not None else len(have) < count
        if not (last / "verify.json").exists() and room:
            return last
    return _new_run_dir(session, round_number)


def verify_seat(
    session: Session,
    round_number: int,
    seat: int | None,
    io: audio.AudioIO,
    dsp: DspBackend,
    rew: RewClient | None,
    *,
    cfg: Config,
    cal: Calibration | None,
) -> SeatVerify:
    """Measure one seat with both subs playing and compare it with the prediction; the report comes with the last seat.

    The same refusals, captures, and files as `verify_round`, but one seat per call so the caller can tell the user to
    move the mic between calls. `seat` None means the first seat the open run does not have yet (seat 1 starts a run).
    A run is the latest `verify/<n>/` directory without a `verify.json`; naming a seat that run already holds starts a
    new run. The DSP is never written.
    """
    pred = _prepare(session, round_number, dsp)
    count = len(pred.seat_labels)
    run_dir = _run_for(session, round_number, seat, count)
    have = _seats_in(run_dir)
    if seat is None:
        seat = next((k for k in range(1, count + 1) if k not in have), 1)
    if not 1 <= seat <= count:
        raise SessionError(f"Seat {seat} is not one of this round's seats (1 to {count}).")
    devices = find_devices(io, cfg)
    r = _capture_seat(run_dir, seat, io, devices, cfg, cal)
    _save_seat(run_dir, seat, r)
    mine = _on_grid(r, pred.grid)
    lim_median, lim_max = cfg.optimize.verify_median_db, cfg.optimize.verify_max_db
    verdict = compare_seat(
        seat, pred.seat_labels[seat - 1], pred.grid, mine, pred.predicted[seat - 1], lim_median, lim_max
    )
    measured_seats = _seats_in(run_dir)
    remaining = tuple(k for k in range(1, count + 1) if k not in measured_seats)
    final: VerifyReport | None = None
    if not remaining:
        stored = np.empty_like(pred.predicted)
        for k in range(1, count + 1):
            with np.load(run_dir / f"seat{k}.npz") as z:
                stored[k - 1] = _on_grid(Response(z["frequencies"], z["response"]), pred.grid)
        final = _report(session, round_number, pred, run_dir, stored, rew, cfg)
    return SeatVerify(round_number, seat, verdict, run_dir, tuple(measured_seats), remaining, final)


def _push(
    rew: RewClient | None, round_number: int, grid: npt.NDArray[np.float64], measured: npt.NDArray[np.complex128]
) -> list[str]:
    if rew is None:
        return ["REW not connected; verify measurements were not pushed to REW"]
    if not rew.available():
        return [f"REW API not reachable at {rew.base_url}; verify measurements were not pushed to REW"]
    warnings = []
    group = round_group_name(round_number)
    for p in range(measured.shape[0]):
        name = f"R{round_number} S{p + 1} verify"
        resp = Response(grid, measured[p])

        def push(name: str = name, resp: Response = resp) -> str | None:
            return rew.import_frequency_response(name, resp, group=group)

        _, warning = push_or_warn(push, name)
        if warning:
            warnings.append(warning)
    return warnings
