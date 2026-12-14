"""`rew-subopt init`: write a default config if none exists, list audio devices, check the mic cal file."""

from __future__ import annotations

import argparse
from pathlib import Path

from rew_subopt import audio, config
from rew_subopt.cal import load_cal
from rew_subopt.errors import ConfigError


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser("init", help="write the config, list audio devices, check the cal file")
    p.set_defaults(run=run)


def write_default_config(path: Path) -> bool:
    """Write the default config to `path` unless a file is already there. Returns True when it wrote one."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as f:  # "x": never overwrite, even if a file appears meanwhile
            f.write(config.default_config_text())
    except FileExistsError:
        return False
    return True


def run(args: argparse.Namespace, io: audio.AudioIO | None = None) -> int:
    path = config.config_path()
    if write_default_config(path):
        print(f"Wrote a default config to {path}. Edit it to match your setup.")
    else:
        print(f"Config already exists at {path}; left unchanged.")

    print("Audio devices:")
    try:
        devices = (io or audio.PortAudioIO()).list_devices()
    except audio.AudioError as e:
        print(f"  Cannot list devices: {e}")
        devices = []
    for d in devices:
        print(f"  {d.describe()}")

    try:
        cfg = config.load_config(path)
    except ConfigError as e:
        print("The config has problems:")
        for problem in e.problems:
            print(f"  {problem}")
        return 1

    checks: tuple[tuple[str, str, audio.Kind], ...] = (
        ("output", cfg.audio.output_device, "output"),
        ("input", cfg.audio.input_device, "input"),
    )
    for label, substring, kind in checks:
        if not devices:
            break
        try:
            match = audio.match_device(devices, substring, kind)
            print(f"The {label} device {substring!r} matches {match.describe()}.")
        except audio.AudioError as e:
            print(f"Warning: {e}")

    cal = Path(cfg.mic.cal_file).expanduser()
    if cal.is_file():
        try:
            parsed = load_cal(cal)
        except ConfigError as e:
            print(f"Warning: the mic calibration file at {cal} is not usable: {e}")
            return 0
        sens = "no sensitivity line" if parsed.sensitivity_db is None else f"sensitivity {parsed.sensitivity_db:g} dB"
        print(
            f"Mic calibration file found at {cal}: {parsed.frequencies.size} points, "
            f"{parsed.frequencies[0]:g} to {parsed.frequencies[-1]:g} Hz, {sens}."
        )
    else:
        print(f"Warning: no mic calibration file at {cal}. Set [mic] cal_file in {path} to the file for your mic.")
    return 0
