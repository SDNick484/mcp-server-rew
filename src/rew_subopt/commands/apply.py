"""`rew-subopt apply [--round N] [--yes]`: show what an optimized round changes on the miniDSP, ask, then write it."""

from __future__ import annotations

import argparse

from rew_subopt.config import load_config
from rew_subopt.dsp.base import DspBackend
from rew_subopt.errors import RewSubOptError
from rew_subopt.report import HANDOFF_NOTE
from rew_subopt.session import Session, current_session
from rew_subopt.workflow import open_dsp
from rew_subopt.workflow.apply import ApplyRefused, apply, propose_apply


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser(
        "apply",
        help="write an optimized round's settings to the miniDSP (shows the changes and asks first)",
    )
    p.add_argument("--round", type=int, dest="round_number", metavar="N", help="round (default: latest optimized)")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.set_defaults(run=run)


def _confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _latest_optimized(session: Session) -> int:
    for r in reversed(session.rounds):
        if r.status == "optimized":
            return r.number
    raise RewSubOptError("No round has been optimized yet. Run: rew-subopt optimize")


def run(args: argparse.Namespace, dsp: DspBackend | None = None) -> int:
    cfg = load_config()
    session = current_session()
    if session is None or not session.rounds:
        raise RewSubOptError('No rounds yet. Start one with: rew-subopt round new "<label>"')
    number = args.round_number if args.round_number is not None else _latest_optimized(session)
    if dsp is None:
        dsp = open_dsp(cfg, session.dsp_backup_dir())
    proposal = propose_apply(session, number, dsp, cfg=cfg)
    print(f"Round {number} ({proposal.label}):")
    if proposal.problems:
        raise ApplyRefused("Cannot apply: " + " ".join(proposal.problems))
    if proposal.current is None:
        print(f"The miniDSP's current owned settings are unknown: {proposal.current_note}")
    elif not proposal.lines:
        print("The miniDSP already holds these settings; writing them again.")
    print("Settings:" if proposal.current is None else "Changes:")
    for line in proposal.lines:
        print(f"  {line}")
    if not args.yes and not _confirm("Write these settings to the miniDSP (a backup is saved first)?"):
        print("Nothing changed.")
        return 1
    summary = apply(session, number, dsp, cfg=cfg, confirm=True)
    print(f"Applied. The settings it replaced are saved in {summary.backup}")
    print(f"  (put them back with: rew-subopt restore {summary.backup})")
    print(f"Logged in {summary.log}. Next: rew-subopt verify. {HANDOFF_NOTE}")
    return 0
