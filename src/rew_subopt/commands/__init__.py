"""The rew-subopt subcommands, discovered from COMMANDS.

Each entry names a module in this package, `commands/<name>.py`, that exposes:

    register(subparsers) -> None   # add its parser; call parser.set_defaults(run=run)
    run(args) -> int               # the exit code

A command module holds only argument handling and printing. Engine logic goes in engine modules (for example
`rew_subopt/workflow/`) so the MCP server can call the same functions.

COMMANDS is one module name per line. Append yours as a new line; never reflow or reorder the others.
"""

COMMANDS: list[str] = [
    # One module name per line, e.g. "init",
    "round",
    "init",
    "export_target",
    "optimize",
    "rank",
    "restore",
    "check",
    "level",
    "measure",
    "apply",
    "verify",
]
