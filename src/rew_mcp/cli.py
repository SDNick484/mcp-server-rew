"""The `mcp-server-rew` entry point: `mcp-server-rew [serve]` speaks MCP over stdio (the client launches it).

Stdio only: there is no HTTP transport and nothing listens on a network port. Logs go to stderr (stdout is the
transport), with addresses and secrets redacted.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence

from rew_mcp import __version__
from rew_mcp.logsafe import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-server-rew", description="MCP server for automated multi-sub measurement and optimization (stdio)"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd")
    serve = sub.add_parser("serve", help="run the MCP server over stdio (the default)")
    serve.add_argument("-v", "--verbose", action="count", default=0, help="debug logging")
    serve.add_argument("--no-redact", action="store_true", help="do not mask addresses in logs (secrets stay masked)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    verbose = getattr(args, "verbose", 0)
    unredacted = getattr(args, "no_redact", False) or os.environ.get("REW_MCP_LOG_UNREDACTED") in ("1", "true")
    setup_logging(logging.DEBUG if verbose else logging.INFO, redacted=not unredacted)
    from rew_mcp.server import mcp  # imported here so --version and --help stay fast

    mcp.run()  # stdio: JSON-RPC over stdin/stdout
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
