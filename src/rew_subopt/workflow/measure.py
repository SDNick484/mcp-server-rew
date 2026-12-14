"""`measure`: capture every sub at a seat (`measure_seat`), or every seat of a round (`measure_round`).

At a seat, the miniDSP's owned settings are backed up and set to neutral, and for each sub every other sub output is
muted. Both guards restore on the way out, also after a rejected capture or Ctrl-C. Each sub is captured twice; when
the two takes disagree a third is taken and the outlier dropped. Every recording is saved as a raw WAV before it is
analysed (so a rejected take is kept for diagnosis too), and the merged impulse and complex response are saved as a
derived file. Raw files are never overwritten: a rerun adds new take numbers.

REW is optional: when it answers, each sub's impulse response is imported into the round's group; when it does not,
the summary carries a warning and nothing else changes.

`measure_seat` is the unit the MCP server calls, one seat at a time, so it can tell the user to move the mic between
calls. `measure_round` is the CLI's loop over the seats with a `prompt` callback for the mic moves.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.io import wavfile

from rew_subopt import audio, capture
from rew_subopt.cal import Calibration
from rew_subopt.config import Config
from rew_subopt.dsp.base import DspBackend
from rew_subopt.rew import RewClient, measurement_name, push_or_warn, round_group_name
from rew_subopt.session import Seat, Session, SessionError
from rew_subopt.workflow import Devices, find_devices, isolate_guard, neutral_guard, play_record, sub_labels

TAKES = 2  # captures per sub per seat; a third is taken only when these disagree


@dataclass(frozen=True)
class SubSummary:
    """One sub at one seat. Times are milliseconds relative to the reference click's arrival."""

    sub: str
    arrival_ms: float
    snr_db: float
    reference_margin_db: float
    peak_dbfs: float
    takes: tuple[str, ...]  # raw WAV file names, in capture order
    dropped: tuple[str, ...]  # takes left out of the merged response
    derived: str  # the derived .npz file name

    @property
    def kept(self) -> int:
        return len(self.takes) - len(self.dropped)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub": self.sub,
            "arrival_ms": round(self.arrival_ms, 4),
            "snr_db": round(self.snr_db, 1),
            "reference_margin_db": round(self.reference_margin_db, 1),
            "peak_dbfs": round(self.peak_dbfs, 1),
            "takes": list(self.takes),
            "kept": self.kept,
            "dropped": list(self.dropped),
            "derived": self.derived,
        }


@dataclass(frozen=True)
class SeatSummary:
    round: int
    seat: int
    seat_label: str
    subs: tuple[SubSummary, ...]
    warnings: tuple[str, ...]
    dsp_backup: str  # the backup taken before the neutral write, restored afterwards

    def sub(self, label: str) -> SubSummary:
        for s in self.subs:
            if s.sub == label:
                return s
        raise KeyError(label)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "seat": self.seat,
            "seat_label": self.seat_label,
            "subs": [s.to_dict() for s in self.subs],
            "warnings": list(self.warnings),
            "dsp_backup": self.dsp_backup,
        }


@dataclass(frozen=True)
class RoundSummary:
    round: int
    seats: tuple[SeatSummary, ...] = field(default_factory=tuple)

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(w for s in self.seats for w in s.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {"round": self.round, "seats": [s.to_dict() for s in self.seats]}


@dataclass(frozen=True)
class _Captured:
    sub: str
    result: capture.CaptureResult
    takes: tuple[Path, ...]
    dropped: tuple[int, ...]


def _seat(session: Session, seat: int) -> Seat:
    if not session.seats:
        raise SessionError("The session has no seats yet; set the seat list before measuring.")
    for s in session.seats:
        if s.index == seat:
            return s
    raise SessionError(f"Seat {seat} is not in the session's seat list (1 to {len(session.seats)}).")


def _save_raw(session: Session, round_number: int, seat: int, sub: str, rec: npt.NDArray[np.float64], fs: int) -> Path:
    path = session.raw_take_path(round_number, seat, sub)
    with session.open_raw_for_write(path) as f:
        wavfile.write(f, fs, rec.astype(np.float32))
    return path


def _capture_sub(
    session: Session,
    round_number: int,
    seat: int,
    sub: str,
    io: audio.AudioIO,
    devices: Devices,
    cfg: Config,
    cal: Calibration | None,
) -> _Captured:
    """Two takes of one sub, a third if they disagree. Every recording is saved before it is analysed."""
    stim = capture.build_stimulus(cfg, sub)
    paths: list[Path] = []
    results: list[capture.CaptureResult] = []

    def take() -> None:
        rec = play_record(io, cfg, devices, stim.buffer)
        paths.append(_save_raw(session, round_number, seat, sub, rec, cfg.audio.sample_rate))
        results.append(capture.analyse(rec, stim, cfg, cal))

    limits = {"timing_ms": cfg.sweep.repeat_timing_ms, "magnitude_db": cfg.sweep.repeat_magnitude_db}
    for _ in range(TAKES):
        take()
    try:
        merged, dropped = capture.combine_takes(results, **limits)
    except capture.NeedAnotherTake:
        take()
        merged, dropped = capture.combine_takes(results, **limits)
    return _Captured(sub=sub, result=merged, takes=tuple(paths), dropped=tuple(dropped))


def _rew_name(round_number: int, seat: int, sub: str) -> str:
    try:
        return measurement_name(round_number, seat, sub)
    except ValueError:  # a sub label other than A or B: same pattern
        return f"R{round_number} S{seat} sub{sub}"


def _push_ir(rew: RewClient, name: str, r: capture.CaptureResult, group: str) -> str | None:
    """Import one impulse response into REW's round group; a warning instead of an error when REW refuses."""
    _, warning = push_or_warn(
        lambda: rew.import_impulse_response(name, r.ir, r.sample_rate, start_time=r.ir_start_s, group=group), name
    )
    return warning


def measure_seat(
    session: Session,
    round_number: int,
    seat: int,
    io: audio.AudioIO,
    dsp: DspBackend,
    rew: RewClient | None,
    *,
    cfg: Config,
    cal: Calibration | None,
) -> SeatSummary:
    """Capture every sub at one seat of a round and save the raw and derived files. See the module docstring.

    Raises CaptureRejected (a take failed validation, or no two takes agree), AudioError, DspError (including a
    miniDSP whose owned settings are not on record yet), or SessionError. On any of them, and on Ctrl-C, the miniDSP
    is back in the state it was in before the call.
    """
    session.get_round(round_number)
    seat_info = _seat(session, seat)
    devices = find_devices(io, cfg)  # before the miniDSP is touched
    backup_dir = session.dsp_backup_dir()
    captured: list[_Captured] = []
    with neutral_guard(dsp, backup_dir) as backup_path:
        for sub in sub_labels(cfg):
            with isolate_guard(dsp, sub, backup_dir):
                captured.append(_capture_sub(session, round_number, seat, sub, io, devices, cfg, cal))

    # The miniDSP is restored; save the derived files and push to REW.
    warnings: list[str] = []
    push = rew is not None and rew.available()
    if rew is None:
        warnings.append("REW not connected; impulse responses were not pushed to REW")
    elif not push:
        warnings.append(f"REW API not reachable at {rew.base_url}; impulse responses were not pushed to REW")
    subs: list[SubSummary] = []
    for c in captured:
        r = c.result
        derived = session.save_derived(
            round_number,
            f"seat{seat}_sub{c.sub}",
            {
                "ir": r.ir,
                "ir_start_s": np.float64(r.ir_start_s),
                "sample_rate": np.int64(r.sample_rate),
                "frequencies": r.response.frequencies,
                "response": r.response.values,
                "arrival_s": np.float64(r.arrival_s),
                "calibrated": np.bool_(r.calibrated),
                "takes": np.array([p.name for p in c.takes]),
                "dropped": np.array([c.takes[i].name for i in c.dropped], dtype=str),
            },
        )
        if push and rew is not None:
            warning = _push_ir(rew, _rew_name(round_number, seat, c.sub), r, round_group_name(round_number))
            if warning:
                warnings.append(warning)
        subs.append(
            SubSummary(
                sub=c.sub,
                arrival_ms=1000.0 * r.arrival_s,
                snr_db=r.snr_db,
                reference_margin_db=r.reference_margin_db,
                peak_dbfs=r.peak_dbfs,
                takes=tuple(p.name for p in c.takes),
                dropped=tuple(c.takes[i].name for i in c.dropped),
                derived=derived.name,
            )
        )
    return SeatSummary(
        round=round_number,
        seat=seat,
        seat_label=seat_info.label,
        subs=tuple(subs),
        warnings=tuple(warnings),
        dsp_backup=str(backup_path),
    )


def ensure_seats(session: Session, labels: Sequence[str] | None) -> list[Seat]:
    """The seat list to measure. The first round sets it from `labels`; later rounds reuse it (giving the same
    labels again is fine; different ones are refused once measurements exist)."""
    if labels is not None and [s.label for s in session.seats] != [x.strip() for x in labels]:
        session.set_seats(list(labels))
    if not session.seats:
        raise SessionError("No seats are set: give the seat list (seat 1, the main listening position, first).")
    return list(session.seats)


def measure_round(
    session: Session,
    round_number: int,
    io: audio.AudioIO,
    dsp: DspBackend,
    rew: RewClient | None,
    *,
    cfg: Config,
    cal: Calibration | None,
    prompt: Callable[[str], object],
    seats: Sequence[str] | None = None,
    on_seat: Callable[[SeatSummary], None] | None = None,
) -> RoundSummary:
    """Measure every seat of a round in order, calling `prompt` with a "move the mic" message before each seat.

    `seats` sets the seat list on the first round (see `ensure_seats`). `on_seat` is called with each seat's summary
    as it finishes. Any error stops the round; the seats already measured stay saved.
    """
    session.get_round(round_number)
    seat_list = ensure_seats(session, seats)
    find_devices(io, cfg)
    dsp.read_state()  # a miniDSP whose owned settings are unknown is refused before the user is asked to do anything
    done: list[SeatSummary] = []
    for s in seat_list:
        prompt(f"Put the mic at seat {s.index} ({s.label}), keep the room quiet, and press Enter.")
        summary = measure_seat(session, round_number, s.index, io, dsp, rew, cfg=cfg, cal=cal)
        done.append(summary)
        if on_seat is not None:
            on_seat(summary)
    return RoundSummary(round=round_number, seats=tuple(done))
