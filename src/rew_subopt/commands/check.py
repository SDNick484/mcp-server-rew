"""`rew-subopt check`: audio devices, mic calibration, REW API, miniDSP, and a clock drift test."""

from __future__ import annotations

import argparse

from rew_subopt import audio
from rew_subopt.config import data_dir, load_config
from rew_subopt.dsp.base import DspBackend
from rew_subopt.errors import DspError
from rew_subopt.rew import RewClient
from rew_subopt.workflow import open_dsp
from rew_subopt.workflow.check import DRIFT_TEST_S, run_check

_MARK = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser("check", help="check devices, the cal file, REW, the miniDSP, and clock drift")
    p.add_argument(
        "--drift-seconds",
        type=float,
        default=DRIFT_TEST_S,
        help=f"length of the clock drift test (default {DRIFT_TEST_S:g} s)",
    )
    p.set_defaults(run=run)


def run(
    args: argparse.Namespace,
    io: audio.AudioIO | None = None,
    dsp: DspBackend | None = None,
    rew: RewClient | None = None,
) -> int:
    cfg = load_config()
    if dsp is None:
        try:
            dsp = open_dsp(cfg, data_dir() / "dsp_backups")  # check never writes, so nothing lands there
        except DspError as e:
            print(f"Cannot open the DSP backend: {e}")
    print(f"Playing a {args.drift_seconds:g} s clock drift test (two clicks on the reference speaker).")
    report = run_check(cfg, io or audio.PortAudioIO(), dsp, rew or RewClient(), drift_s=args.drift_seconds)
    for item in report.items:
        print(f"[{_MARK[item.status]}] {item.name}: {item.detail}")
    if report.ok:
        print("Ready to measure." if all(i.status == "ok" for i in report.items) else "Ready, with warnings.")
        return 0
    print("Not ready: fix the failures above.")
    return 1
