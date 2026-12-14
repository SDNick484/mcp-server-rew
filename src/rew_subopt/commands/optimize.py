"""`rew-subopt optimize [--round N]`: optimize a measured round, write the result, plots, and text, push to REW."""

from __future__ import annotations

import argparse
import sys

from rew_subopt.errors import RewSubOptError
from rew_subopt.rew import RewClient
from rew_subopt.session import current_session
from rew_subopt.workflow.optimize import optimize_round


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser("optimize", help="Optimize a measured round (default: the latest) and write its report.")
    p.add_argument("--round", type=int, default=None, metavar="N", help="round number (default: the latest round)")
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    session = current_session()
    if session is None or not session.rounds:
        raise RewSubOptError('No rounds yet. Start one with: rew-subopt round new "<label>"')
    number = args.round if args.round is not None else session.rounds[-1].number
    with RewClient() as rew:
        summary = optimize_round(session, number, rew=rew)
    print(summary.text, end="")
    print("Files:")
    for path in (summary.result_path, summary.summary_path, *summary.plots):
        print(f"  {path}")
    if summary.matches_previous is not None:
        same = "identical to" if summary.matches_previous else "DIFFERENT from"
        print(f"Same inputs as the previous run; the result is {same} it.")
    for w in summary.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0
