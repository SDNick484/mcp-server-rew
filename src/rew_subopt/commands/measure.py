"""`rew-subopt measure [--seats N] [--round N]`: capture each sub at each seat, prompting for the mic moves."""

from __future__ import annotations

import argparse

from rew_subopt import audio
from rew_subopt.config import load_config
from rew_subopt.dsp.base import DspBackend
from rew_subopt.errors import RewSubOptError
from rew_subopt.rew import RewClient
from rew_subopt.session import current_session
from rew_subopt.workflow import load_calibration, open_dsp
from rew_subopt.workflow.measure import SeatSummary, measure_round


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser("measure", help="capture each sub at each seat of a round, prompting for mic moves")
    p.add_argument("--seats", type=int, help="number of seats (first round only; later rounds reuse the seat list)")
    p.add_argument("--round", type=int, dest="round_number", help="round to measure (default: the latest)")
    p.set_defaults(run=run)


def _prompt(message: str) -> str:
    try:
        return input(message)
    except EOFError:
        raise RewSubOptError("No answer at the prompt (end of input); stopped before the next seat.") from None


def _print_seat(s: SeatSummary) -> None:
    print(f"Seat {s.seat} ({s.seat_label}):")
    for sub in s.subs:
        dropped = f", dropped {', '.join(sub.dropped)}" if sub.dropped else ""
        print(
            f"  sub {sub.sub}: arrival {sub.arrival_ms:+.2f} ms after the reference, SNR {sub.snr_db:.0f} dB, "
            f"{sub.kept} of {len(sub.takes)} takes kept{dropped}"
        )
    for w in s.warnings:
        print(f"  Warning: {w}")


def run(
    args: argparse.Namespace,
    io: audio.AudioIO | None = None,
    dsp: DspBackend | None = None,
    rew: RewClient | None = None,
) -> int:
    cfg = load_config()
    session = current_session()
    if session is None or not session.rounds:
        raise RewSubOptError('No round to measure. Start one with: rew-subopt round new "<label>"')
    number = args.round_number if args.round_number is not None else session.rounds[-1].number
    session.get_round(number)
    seats: list[str] | None = None
    if args.seats is not None and args.seats == len(session.seats):
        pass  # the seat list is already set: reuse its labels
    elif args.seats is not None:
        if args.seats < 1:
            raise RewSubOptError("--seats must be 1 or more.")
        seats = [f"Seat {k}" for k in range(1, args.seats + 1)]
    elif not session.seats:
        raise RewSubOptError("No seats are set yet: give --seats N on the first round (seat 1 is the main seat).")
    cal = load_calibration(cfg)
    if dsp is None:
        dsp = open_dsp(cfg, session.dsp_backup_dir())
    print(f"Measuring round {number} of session {session.name!r}. Ctrl-C stops and restores the miniDSP.")
    try:
        summary = measure_round(
            session,
            number,
            io or audio.PortAudioIO(),
            dsp,
            rew or RewClient(),
            cfg=cfg,
            cal=cal,
            prompt=_prompt,
            seats=seats,
            on_seat=_print_seat,
        )
    except KeyboardInterrupt:
        print("\nStopped. The miniDSP is back as it was; seats already measured are saved.")
        return 130
    print(f"Round {number}: {len(summary.seats)} seat(s) measured. The miniDSP is back as it was.")
    return 0
