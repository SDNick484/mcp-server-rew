"""`rew-subopt restore <backup>`: put a saved miniDSP state back, after showing what changes and asking.

`--record-only` writes nothing to the device: it records the file's state (or `neutral`) as what the device holds
now. minidsp-rs cannot read the owned settings back, so that record is how the tool learns them the first time.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from rew_subopt.config import load_config
from rew_subopt.dsp.base import DspState, neutral
from rew_subopt.dsp.minidsp import (
    DspStateUnknown,
    MinidspBackend,
    describe_diff,
    load_backup,
    record_current_state,
    restore,
)

NEUTRAL = "neutral"


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "restore",
        help="put a saved miniDSP backup back",
        description="Show the difference between the miniDSP's owned settings and a backup, then write the backup "
        "back after confirmation. The state it replaces is backed up beside it first.",
    )
    p.add_argument("backup", help="a backup file, e.g. sessions/<session>/dsp_backups/<timestamp>.json")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument(
        "--record-only",
        action="store_true",
        help="write nothing: record the backup's state (or 'neutral') as what the miniDSP holds now",
    )
    p.set_defaults(run=run)


def _confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def run(args: argparse.Namespace) -> int:
    config = load_config()
    record_only: bool = args.record_only
    if record_only and args.backup == NEUTRAL:
        path = None
        backend = MinidspBackend.from_config(config, backup_dir=Path.cwd())
        target: DspState = neutral(backend.labels, backend.limits)
    else:
        path = Path(args.backup).expanduser()
        b = load_backup(path)
        backend = MinidspBackend.from_config(config, backup_dir=path.parent)
        target = b.state
        print(f"Backup {path.name}: taken {b.created_utc or 'at an unknown time'}, preset {b.preset + 1}.")
        if b.uncertain:
            print("It was taken after a write that did not finish; it holds the last state known to be on the device.")
    target = backend.prepare(target)

    current: DspState | None
    try:
        current = backend.read_state()
    except DspStateUnknown as e:
        current = None
        print(f"The miniDSP's current owned settings are unknown: {e}")
    lines = describe_diff(current, target)
    if current is not None and not lines:
        print("The miniDSP already holds these settings.")
        if not record_only:
            return 0
    else:
        print("Changes:" if current is not None else "Settings:")
        for line in lines:
            print(f"  {line}")

    if record_only:
        question = "Record these as what the miniDSP holds now (nothing is written to it)?"
    else:
        question = "Write these settings to the miniDSP?"
    if not args.yes and not _confirm(question):
        print("Nothing changed.")
        return 1
    if record_only:
        record_current_state(backend, target)
        print("Recorded.")
        return 0
    assert path is not None
    saved = restore(backend, path)
    print(f"Restored. The settings it replaced are saved in {saved}.")
    return 0
