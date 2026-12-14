#!/usr/bin/env python3
"""A stand-in for the minidsp-rs `minidsp` CLI, for tests. Standard library only.

It keeps a 2x4 HD's state in the JSON file named by FAKE_MINIDSP_STATE (created with defaults if missing), logs every
argv it is given, and implements the subset of the CLI the backend calls, plus the master and non-owned commands so a
test can see if one is ever sent. Command shapes follow minidsp-rs's clap definitions
(minidsp/src/bin/minidsp/main.rs): `minidsp [-o json] [<subcommand> ...]`, `output <n> gain -- <dB>`, and so on.

Knobs in the state file, for tests:
- "fail_on": a string; any command whose words contain it exits 1, like a device NAK (a batch stops there).
- "hang_on": a string; any command containing it sleeps for 30 s (for timeouts).
- "after_write_master": a dict merged into the master status after any write (read-back differs).
- "devices": the list of product names `probe` reports (empty: no device).
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from typing import Any

WRITE_GROUPS = ("output", "input", "gain", "mute", "config", "source", "dirac")


def default_state() -> dict[str, Any]:
    def peqs() -> list[dict[str, Any]]:
        return [{"coeffs": [1.0, 0.0, 0.0, 0.0, 0.0], "bypass": False} for _ in range(10)]

    return {
        "devices": ["2x4HD"],
        "master": {"preset": 0, "source": "Toslink", "volume": -20.0, "mute": False, "dirac": False},
        "outputs": [
            {"gain": 0.0, "delay_ms": 0.0, "invert": False, "mute": False, "peq": peqs(), "other": []} for _ in range(4)
        ],
        "inputs": [{"gain": 0.0, "mute": False, "peq": peqs(), "other": []} for _ in range(2)],
        "log": [],
        "fail_on": None,
        "hang_on": None,
        "after_write_master": None,
    }


def onoff(v: str) -> bool:
    if v in ("on", "true"):
        return True
    if v in ("off", "false"):
        return False
    raise ValueError(f"expected `on`, `true`, `off`, `false`, got {v!r}")


def peq_cmd(peqs: list[dict[str, Any]], words: list[str]) -> None:
    target, action, *rest = words
    idx = range(len(peqs)) if target == "all" else [int(target)]
    for i in idx:
        if i >= len(peqs):
            raise ValueError("Error: OutOfRange")
        if action == "set":
            if len(rest) != 5:
                raise ValueError("biquad coefficients are always 5 floating point values")
            peqs[i]["coeffs"] = [float(x) for x in rest]
        elif action == "bypass":
            peqs[i]["bypass"] = onoff(rest[0])
        elif action == "clear":
            peqs[i] = {"coeffs": [1.0, 0.0, 0.0, 0.0, 0.0], "bypass": False}
        else:
            raise ValueError(f"unknown peq action {action!r}")


def run(state: dict[str, Any], argv: list[str]) -> int:
    words = list(argv)
    fmt = "text"
    if words[:1] == ["-o"]:
        fmt = words[1]
        words = words[2:]
    # clap: `--` ends option parsing; the words after it are positionals. Drop the marker.
    words = [w for w in words if w != "--"]
    joined = " ".join(argv)
    if state.get("hang_on") and state["hang_on"] in joined:
        time.sleep(30)
    if not state["devices"]:
        print("Error: No devices found", file=sys.stderr)
        return 1
    if state.get("fail_on") and state["fail_on"] in joined:
        print("Error: device did not acknowledge the command", file=sys.stderr)
        return 1

    if words in ([], ["status"]):
        summary = {"master": state["master"], "input_levels": [-120.0, -120.0], "output_levels": [-120.0] * 4}
        print(json.dumps(summary, indent=2) if fmt == "json" else f"MasterStatus {state['master']}")
        return 0
    if words == ["probe"]:
        for i, name in enumerate(state["devices"]):
            print(f"{i}: Found {name} with serial 12345{i} at usb: [hw_id: 10, dsp_version: 100]")
        return 0

    group = words[0]
    if group not in WRITE_GROUPS:
        print(f"error: unrecognized subcommand '{group}'", file=sys.stderr)
        return 2
    try:
        if group == "output":
            out = state["outputs"][int(words[1])]
            cmd, args = words[2], words[3:]
            if cmd == "gain":
                out["gain"] = float(args[0])
            elif cmd == "delay":
                ms = float(args[0])
                if round(ms * 96) > 8000:
                    raise ValueError("Delay should be within [0, 80] ms")
                out["delay_ms"] = ms
            elif cmd == "invert":
                out["invert"] = onoff(args[0])
            elif cmd == "mute":
                out["mute"] = onoff(args[0])
            elif cmd == "peq":
                peq_cmd(out["peq"], args)
            else:  # crossover, compressor, fir: never owned, only recorded
                out["other"].append(words[2:])
        elif group == "input":
            inp = state["inputs"][int(words[1])]
            if words[2] == "peq":
                peq_cmd(inp["peq"], words[3:])
            else:  # gain, mute, routing: never owned, only recorded
                inp["other"].append(words[2:])
        elif group == "gain":
            state["master"]["volume"] = float(words[1])
        elif group == "mute":
            state["master"]["mute"] = onoff(words[1])
        elif group == "config":
            state["master"]["preset"] = int(words[1])
        elif group == "source":
            state["master"]["source"] = words[1]
        elif group == "dirac":
            state["master"]["dirac"] = onoff(words[1])
    except (IndexError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if state.get("after_write_master"):
        state["master"].update(state["after_write_master"])
    return 0


class FakeDevice:
    """Test helper: a wrapper script that runs this fake with the current interpreter, and its state file."""

    def __init__(self, directory: Any) -> None:
        from pathlib import Path

        directory = Path(directory)
        self.state_path = directory / "fake_minidsp_state.json"
        self.binary = directory / "minidsp"
        script = Path(__file__).resolve()
        self.binary.write_text(
            f'#!/bin/sh\nFAKE_MINIDSP_STATE="{self.state_path}" exec "{sys.executable}" -I -S "{script}" "$@"\n'
        )
        self.binary.chmod(0o755)
        self.save(default_state())

    def load(self) -> dict[str, Any]:
        with open(self.state_path, encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)
        return data

    def save(self, state: dict[str, Any]) -> None:
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def set(self, **knobs: Any) -> None:
        state = self.load()
        state.update(knobs)
        self.save(state)

    def log(self) -> list[list[str]]:
        return [list(a) for a in self.load()["log"]]

    def writes(self) -> list[list[str]]:
        """Logged commands other than status and probe."""
        return [a for a in self.log() if a not in (["-o", "json"], ["probe"], [], ["status"], ["-f", "-"])]

    def clear_log(self) -> None:
        self.set(log=[])


def main() -> int:
    path = os.environ["FAKE_MINIDSP_STATE"]
    try:
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
    except FileNotFoundError:
        state = default_state()
    argv = sys.argv[1:]
    if argv[:1] == ["-f"]:
        # `minidsp -f -`: one command per line, '#' comments and blank lines skipped, stop at the first failure.
        state["log"].append(argv)
        text = sys.stdin.read()  # the backend always passes `-f -`
        code = 0
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            words = shlex.split(line)
            state["log"].append(words)
            code = run(state, words)
            if code:
                break
    else:
        state["log"].append(argv)
        code = run(state, argv)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
