"""`rew-subopt level`: pink noise and the timing click, each against a green range; records the AVR volume used."""

from __future__ import annotations

import argparse

from rew_subopt import audio
from rew_subopt.config import load_config
from rew_subopt.errors import ConfigError
from rew_subopt.session import current_session
from rew_subopt.workflow import load_calibration
from rew_subopt.workflow.level import NOISE_S, measure_levels, record_volume

_MARK = {"ok": "ok  ", "low": "LOW ", "high": "HIGH", "unknown": "??? "}


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser("level", help="level setup: pink noise SPL and click peak at the mic")
    p.add_argument("--volume", help='the AVR volume to record in the session, e.g. "-25 dB" (asked for if omitted)')
    p.add_argument("--seconds", type=float, default=NOISE_S, help=f"pink noise length (default {NOISE_S:g} s)")
    p.set_defaults(run=run)


def _ask(question: str) -> str:
    try:
        return input(question).strip()
    except EOFError:
        return ""


def run(args: argparse.Namespace, io: audio.AudioIO | None = None) -> int:
    cfg = load_config()
    try:
        cal = load_calibration(cfg)
    except ConfigError as e:
        print(f"Warning: {e}. SPL cannot be shown.")
        cal = None
    print("Playing pink noise on the LFE channel, then the timing click on the reference speaker.")
    print("This tool never changes a level: adjust the AVR volume and run it again until both read ok.")
    report = measure_levels(cfg, io or audio.PortAudioIO(), cal, noise_s=args.seconds)
    for r in (report.noise, report.click):
        print(f"[{_MARK[r.status]}] {r.name}: {r.detail}")

    session = current_session()
    if session is None:
        print('No session yet: the AVR volume is recorded once one exists (rew-subopt round new "<label>").')
        return 0 if report.ok else 1
    volume = args.volume
    if volume is None and report.ok:
        volume = _ask("AVR volume used (as shown on the AVR, blank to skip): ")
    if volume:
        record_volume(session, volume)
        print(f"Recorded AVR volume {volume!r} in session {session.name!r}.")
    return 0 if report.ok else 1
