"""`rew-subopt round new "<label>" [--notes ...]` and `rew-subopt round list`."""

from __future__ import annotations

import argparse

from rew_subopt.config import load_config
from rew_subopt.session import current_session, open_or_create_current


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    parser = subparsers.add_parser("round", help="Start or list placement rounds (one sub layout each).")
    sub = parser.add_subparsers(dest="round_command", metavar="<action>", required=True)
    new = sub.add_parser("new", help="Start a new round with a label for the sub layout.")
    new.add_argument("label", help='for example "A front left corner, B rear wall center"')
    new.add_argument("--notes", default="", help="free-text notes about the layout")
    new.set_defaults(action=run_new)
    lst = sub.add_parser("list", help="List the rounds in the current session.")
    lst.set_defaults(action=run_list)
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    return int(args.action(args))


def run_new(args: argparse.Namespace) -> int:
    session = open_or_create_current(load_config())
    rnd = session.new_round(args.label, args.notes)
    print(f"Round {rnd.number} started in session {session.name!r}: {rnd.label}")
    if not session.seats:
        print("No seats are set yet; set them before the first measurement.")
    return 0


def run_list(args: argparse.Namespace) -> int:
    session = current_session()
    if session is None or not session.rounds:
        print('No rounds yet. Start one with: rew-subopt round new "<label>"')
        return 0
    for r in session.rounds:
        notes = f" ({r.notes})" if r.notes else ""
        print(f"{r.number}\t{r.status}\t{r.label}{notes}")
    return 0
