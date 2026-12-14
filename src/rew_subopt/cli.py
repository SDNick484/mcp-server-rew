"""The `rew-subopt` entry point. Subcommands come from rew_subopt.commands.COMMANDS."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

from rew_subopt import __version__, commands
from rew_subopt.errors import RewSubOptError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rew-subopt", description="Automated multi-sub measurement and optimization.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    for name in commands.COMMANDS:
        importlib.import_module(f"rew_subopt.commands.{name}").register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run = getattr(args, "run", None)
    if run is None:
        parser.print_help(sys.stderr)
        return 2
    try:
        code = run(args)
    except RewSubOptError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
