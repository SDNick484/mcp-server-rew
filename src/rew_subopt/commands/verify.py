"""`rew-subopt verify [--round N]`: re-measure every seat with both subs playing and compare with the prediction."""

from __future__ import annotations

import argparse
import sys

from rew_subopt import audio
from rew_subopt.config import load_config
from rew_subopt.dsp.base import DspBackend
from rew_subopt.errors import RewSubOptError
from rew_subopt.rew import RewClient
from rew_subopt.session import current_session
from rew_subopt.workflow import load_calibration, open_dsp
from rew_subopt.workflow.verify import default_round, verify_round


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser(
        "verify", help="re-measure every seat with both subs and compare with the prediction (never restores)"
    )
    p.add_argument("--round", type=int, dest="round_number", metavar="N", help="round (default: the latest applied)")
    p.set_defaults(run=run)


def _prompt(message: str) -> str:
    try:
        return input(message)
    except EOFError:
        raise RewSubOptError("No answer at the prompt (end of input); stopped before the next seat.") from None


def run(
    args: argparse.Namespace,
    io: audio.AudioIO | None = None,
    dsp: DspBackend | None = None,
    rew: RewClient | None = None,
) -> int:
    cfg = load_config()
    session = current_session()
    if session is None or not session.rounds:
        raise RewSubOptError('No rounds yet. Start one with: rew-subopt round new "<label>"')
    number = args.round_number if args.round_number is not None else default_round(session)
    cal = load_calibration(cfg)
    if dsp is None:
        dsp = open_dsp(cfg, session.dsp_backup_dir())
    print(f"Verifying round {number} of session {session.name!r}: both subs play at every seat; nothing is changed.")
    try:
        report = verify_round(
            session, number, io or audio.PortAudioIO(), dsp, rew or RewClient(), cfg=cfg, cal=cal, prompt=_prompt
        )
    except KeyboardInterrupt:
        print("\nStopped. The miniDSP was not changed.")
        return 130
    print(report.text(), end="")
    print(f"Plot: {report.plot}")
    print(f"Report: {report.report_path}")
    for w in report.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0 if report.passed else 1
