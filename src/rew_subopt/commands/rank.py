"""`rew-subopt rank`: list the optimized rounds by score, the answer to "where should the subs go"."""

from __future__ import annotations

import argparse

from rew_subopt.session import current_session
from rew_subopt.workflow.rank import rank_rounds


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser("rank", help="Rank the optimized rounds, best sub placement first.")
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    session = current_session()
    if session is None or not session.rounds:
        print('No rounds yet. Start one with: rew-subopt round new "<label>"')
        return 0
    print(rank_rounds(session).text(), end="")
    return 0
