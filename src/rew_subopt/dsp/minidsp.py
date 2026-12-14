"""miniDSP 2x4 HD backend over the `minidsp` CLI from minidsp-rs (github.com/mrene/minidsp-rs).

What the tool owns, and nothing else: on each configured sub output its gain, delay, invert, mute and PEQ slots, and
the PEQ slots of the configured input (the shared EQ). Routing, crossovers, compressors, FIR, input gain, master
volume, master mute, source and preset are never written: `_check_owned` refuses any other command before it runs.

minidsp-rs cannot read per-output settings back from the device (its status output holds only the master status and
the level meters; its docs say the settings "cannot be read back"). So this backend keeps a ledger: a JSON record of
the owned settings it last wrote, per device preset, under the data directory. `read_state()` returns the ledger, and
a write is checked by the device acknowledging every command (the CLI exits non-zero on a NAK) and by re-reading the
master status to confirm the preset and source did not change underneath it. Before the first write on a device the
owner records what it holds (`record_current_state`, or `rew-subopt restore --record-only`); without that record
every write is refused, because there would be nothing to back up.

Every write goes through `_guarded_write`, which saves a backup file before the first command and is the only caller
of `_write`; `_write` refuses to run unless that backup exists. A write that fails part way leaves the ledger marked
uncertain, and the backup taken before it is the way back.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rew_subopt.config import Config, data_dir
from rew_subopt.dsp.base import DeviceLimits, DspBackend, DspState, OutputSettings, PeqBand, neutral
from rew_subopt.errors import DspError

log = logging.getLogger(__name__)

PRODUCT = "2x4HD"  # the product name minidsp-rs prints for this device (protocol/src/device/m2x4hd.rs)
NUM_OUTPUTS = 4
NUM_INPUTS = 2
DEFAULT_TIMEOUT_S = 15.0
PER_COMMAND_S = 1.0  # added to the timeout per command in a batch
LEDGER_NAME = "minidsp_state.json"
BACKUP_FORMAT = "rew-subopt-dsp-backup"
FORMAT_VERSION = 1


class DspStateUnknown(DspError):
    """The owned settings on the device are not known: no ledger, a ledger for another preset or output mapping, or
    a write that did not finish."""


# --- the ledger and backups ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ledger:
    preset: int
    outputs: dict[str, int]
    input: int
    state: DspState  # the last state known to be on the device
    uncertain: bool = False  # a write started and did not finish: the device holds a mix of `state` and `pending`
    pending: DspState | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FORMAT_VERSION,
            "backend": "minidsp",
            "product": PRODUCT,
            "preset": self.preset,
            "outputs": dict(sorted(self.outputs.items())),
            "input": self.input,
            "state": self.state.to_dict(),
            "uncertain": self.uncertain,
            "pending": self.pending.to_dict() if self.pending is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> _Ledger:
        pending = d.get("pending")
        return cls(
            preset=int(d["preset"]),
            outputs={str(k): int(v) for k, v in d["outputs"].items()},
            input=int(d["input"]),
            state=DspState.from_dict(d["state"]),
            uncertain=bool(d.get("uncertain", False)),
            pending=DspState.from_dict(pending) if pending else None,
        )


@dataclass(frozen=True)
class Backup:
    """A saved owned state. `uncertain` backups were taken after a write that did not finish: `state` is the last
    state known to be on the device, and `pending` is what that write was trying to set."""

    path: Path
    created_utc: str
    preset: int
    outputs: dict[str, int]
    input: int
    state: DspState
    uncertain: bool
    pending: DspState | None


def load_backup(path: Path) -> Backup:
    """Read and check a backup file. Raises DspError naming what is wrong."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DspError(f"no backup file at {path}") from None
    except (OSError, ValueError) as e:
        raise DspError(f"cannot read backup {path}: {e}") from e
    if not isinstance(raw, dict) or raw.get("format") != BACKUP_FORMAT:
        raise DspError(f"{path} is not a rew-subopt miniDSP backup")
    if raw.get("version") != FORMAT_VERSION:
        raise DspError(f"{path} is backup format version {raw.get('version')!r}; this tool reads {FORMAT_VERSION}")
    try:
        ledger = _Ledger.from_dict(raw)
    except (KeyError, TypeError, ValueError) as e:
        raise DspError(f"{path} is damaged: {e!r}") from e
    return Backup(
        path=path,
        created_utc=str(raw.get("created_utc", "")),
        preset=ledger.preset,
        outputs=ledger.outputs,
        input=ledger.input,
        state=ledger.state,
        uncertain=ledger.uncertain,
        pending=ledger.pending,
    )


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _new_backup_file(backup_dir: Path, data: dict[str, Any]) -> Path:
    """`<backup_dir>/<UTC timestamp>.json`, never overwriting an existing file."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    text = json.dumps(data, indent=2) + "\n"
    for n in range(1000):
        path = backup_dir / (f"{stamp}.json" if n == 0 else f"{stamp}-{n}.json")
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(text)
        except FileExistsError:
            continue
        return path
    raise DspError(f"cannot create a backup file in {backup_dir}")


# --- PEQ coefficients ------------------------------------------------------------------------------------------


def peaking_coefficients(band: PeqBand, sample_rate: int) -> tuple[float, float, float, float, float]:
    """RBJ peaking biquad in the order and sign convention `minidsp ... peq <n> set` takes: b0, b1, b2, a1, a2,
    normalized by a0, with a1 and a2 negated (miniDSP's convention, as in REW's miniDSP filter export)."""
    a = 10.0 ** (band.gain_db / 40.0)
    w0 = 2.0 * math.pi * band.freq_hz / sample_rate
    alpha = math.sin(w0) / (2.0 * band.q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha / a
    return (
        (1.0 + alpha * a) / a0,
        (-2.0 * cos_w0) / a0,
        (1.0 - alpha * a) / a0,
        (2.0 * cos_w0) / a0,
        -(1.0 - alpha / a) / a0,
    )


# --- diffs -----------------------------------------------------------------------------------------------------


def _band_text(b: PeqBand) -> str:
    return "bypassed" if b.bypass else f"{b.freq_hz:g} Hz, Q {b.q:g}, {b.gain_db:+g} dB"


def _peq_diff(where: str, old: Sequence[PeqBand], new: Sequence[PeqBand]) -> list[str]:
    lines = []
    for i in range(max(len(old), len(new))):
        o = _band_text(old[i]) if i < len(old) else "bypassed"
        n = _band_text(new[i]) if i < len(new) else "bypassed"
        if o != n:
            lines.append(f"{where} PEQ {i + 1}: {o} -> {n}")
    return lines


def describe_diff(current: DspState | None, target: DspState) -> list[str]:
    """One line per owned setting that differs, in a fixed order. `current` None means unknown: every setting is
    listed as `? -> value`."""
    lines: list[str] = []
    for label in sorted(target.outputs):
        t = target.outputs[label]
        c = current.outputs.get(label) if current is not None else None
        where = f"Sub {label}"
        pairs = [
            ("gain", f"{t.gain_db:g} dB", None if c is None else f"{c.gain_db:g} dB"),
            ("delay", f"{t.delay_ms:g} ms", None if c is None else f"{c.delay_ms:g} ms"),
            ("invert", "on" if t.invert else "off", None if c is None else ("on" if c.invert else "off")),
            ("mute", "on" if t.mute else "off", None if c is None else ("on" if c.mute else "off")),
        ]
        for name, new, old in pairs:
            if old != new:
                lines.append(f"{where} {name}: {old if old is not None else '?'} -> {new}")
        if c is None:
            lines.extend(f"{where} PEQ {i + 1}: ? -> {_band_text(b)}" for i, b in enumerate(t.peq))
        else:
            lines.extend(_peq_diff(where, c.peq, t.peq))
    if current is None:
        lines.extend(f"Input PEQ {i + 1}: ? -> {_band_text(b)}" for i, b in enumerate(target.input_peq))
    else:
        lines.extend(_peq_diff("Input", current.input_peq, target.input_peq))
    return lines


# --- SIGINT deferral -------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _sigint_deferred() -> Iterator[None]:
    """Hold Ctrl-C until the block ends, then raise KeyboardInterrupt. A write or a restore is never cut in half by
    it. Only possible in the main thread; elsewhere this does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    received: list[int] = []

    def handler(signum: int, frame: object) -> None:
        received.append(signum)

    old = signal.signal(signal.SIGINT, handler)
    if old is None:  # a handler not installed from Python: leave it alone
        signal.signal(signal.SIGINT, signal.default_int_handler)
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)
        if received:
            raise KeyboardInterrupt


# --- the backend -----------------------------------------------------------------------------------------------

_NUM = r"-?\d+(\.\d+)?(e[-+]?\d+)?"
_ONOFF = ("on", "off")


class MinidspBackend(DspBackend):
    """The 2x4 HD over the `minidsp` CLI. `outputs` maps sub label to device output number (1-based, as in the
    config); `input_number` is the device input whose PEQ holds the shared EQ (1-based). Writes without an explicit
    `backup_dir` back up into `backup_dir`."""

    def __init__(
        self,
        *,
        outputs: Mapping[str, int],
        backup_dir: Path,
        binary: str = "minidsp",
        input_number: int = 1,
        ledger_path: Path | None = None,
        limits: DeviceLimits | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        if not outputs:
            raise DspError("no sub outputs configured")
        for label, n in outputs.items():
            if not 1 <= n <= NUM_OUTPUTS:
                raise DspError(f"sub {label!r} is on output {n}; the {PRODUCT} has outputs 1 to {NUM_OUTPUTS}")
        if len(set(outputs.values())) != len(outputs):
            raise DspError("each sub needs its own output")
        if not 1 <= input_number <= NUM_INPUTS:
            raise DspError(f"input {input_number} does not exist; the {PRODUCT} has inputs 1 to {NUM_INPUTS}")
        self.outputs = dict(sorted(outputs.items()))
        self.input_number = input_number
        self.binary = binary
        self.backup_dir = backup_dir
        self.ledger_path = ledger_path if ledger_path is not None else data_dir() / LEDGER_NAME
        self.limits = limits if limits is not None else DeviceLimits()
        self.timeout_s = timeout_s
        self._backup_in_hand: Path | None = None

    @classmethod
    def from_config(cls, config: Config, backup_dir: Path, ledger_path: Path | None = None) -> MinidspBackend:
        return cls(
            outputs=config.dsp.outputs,
            backup_dir=backup_dir,
            binary=config.dsp.minidsp_binary,
            input_number=config.dsp.input,
            ledger_path=ledger_path,
        )

    @property
    def labels(self) -> list[str]:
        return list(self.outputs)

    # --- running the CLI ---

    def _invoke(self, args: Sequence[str], stdin: str | None = None, timeout_s: float | None = None) -> str:
        argv = [self.binary, *args]
        timeout = timeout_s if timeout_s is not None else self.timeout_s
        try:
            r = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError:
            raise DspError(
                f"the minidsp CLI ({self.binary!r}) was not found; install minidsp-rs or set [dsp] minidsp_binary"
            ) from None
        except subprocess.TimeoutExpired:
            raise DspError(f"`minidsp {' '.join(args)}` did not finish within {timeout:g} s") from None
        except OSError as e:
            raise DspError(f"cannot run {self.binary!r}: {e}") from e
        if r.returncode != 0:
            detail = (r.stderr.strip() or r.stdout.strip()).splitlines()
            tail = detail[-1] if detail else f"exit status {r.returncode}"
            raise DspError(f"`minidsp {' '.join(args)}` failed: {tail}")
        return r.stdout

    def _check_owned(self, args: Sequence[str]) -> None:
        """Refuse any write that is not an owned setting on an owned channel."""
        outs = {str(n - 1) for n in self.outputs.values()}
        peq_max = self.limits.peq_bands_per_output
        in_peq_max = self.limits.input_peq_bands
        a = list(args)
        ok = False
        if len(a) >= 3 and a[0] == "output" and a[1] in outs:
            rest = a[2:]
            ok = (
                (
                    len(rest) == 3
                    and rest[0] in ("gain", "delay")
                    and rest[1] == "--"
                    and bool(re.fullmatch(_NUM, rest[2]))
                )
                or (len(rest) == 2 and rest[0] in ("invert", "mute") and rest[1] in _ONOFF)
                or self._peq_ok(rest, peq_max)
            )
        elif len(a) >= 3 and a[0] == "input" and a[1] == str(self.input_number - 1):
            ok = self._peq_ok(a[2:], in_peq_max)
        if not ok:
            raise DspError(f"refusing to send a command the tool does not own: minidsp {' '.join(a)}")

    @staticmethod
    def _peq_ok(rest: Sequence[str], slots: int) -> bool:
        if len(rest) < 4 or rest[0] != "peq" or not rest[1].isdigit() or int(rest[1]) >= slots:
            return False
        if rest[2] == "bypass":
            return len(rest) == 4 and rest[3] in _ONOFF
        return (
            rest[2] == "set"
            and len(rest) == 9
            and rest[3] == "--"
            and all(re.fullmatch(_NUM, x, re.IGNORECASE) for x in rest[4:])
        )

    def _write(self, cmds: Sequence[Sequence[str]]) -> None:
        """Send owned commands as one `minidsp -f -` batch (one line each, read from stdin; the CLI stops at the
        first command that fails). Every command is checked before any is sent."""
        if self._backup_in_hand is None or not self._backup_in_hand.is_file():
            raise DspError("refusing to write to the miniDSP without a saved backup")
        for args in cmds:
            self._check_owned(args)
        lines = [" ".join(args) for args in cmds]
        for line in lines:
            log.info("minidsp %s", line)
        self._invoke(["-f", "-"], stdin="\n".join(lines) + "\n", timeout_s=self.timeout_s + PER_COMMAND_S * len(lines))

    # --- reading ---

    def probe(self) -> str:
        """The product name of the one connected device. Refuses none, several, or a product other than the 2x4 HD."""
        out = self._invoke(["probe"])
        products = re.findall(r"Found (.+?) with serial", out)
        if not products:
            raise DspError("no miniDSP found (minidsp probe listed no device)")
        if len(products) > 1:
            raise DspError(f"{len(products)} miniDSP devices found; connect only the one to control")
        if products[0] != PRODUCT:
            raise DspError(f"the connected device is a {products[0]!r}; this backend drives the {PRODUCT}")
        return str(products[0])

    def status(self) -> dict[str, Any]:
        """The device's master status (`minidsp -o json`): preset, source, volume, mute."""
        out = self._invoke(["-o", "json"])
        try:
            raw = json.loads(out)
            master = raw["master"]
        except (ValueError, KeyError, TypeError) as e:
            raise DspError(f"cannot parse the minidsp status output: {e!r}") from e
        if not isinstance(master, dict) or not isinstance(master.get("preset"), int):
            raise DspError("the minidsp status output does not say which preset is active")
        return master

    def _load_ledger(self) -> _Ledger | None:
        try:
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            raise DspStateUnknown(f"the miniDSP state record {self.ledger_path} is unreadable: {e}") from e
        try:
            return _Ledger.from_dict(raw)
        except (KeyError, TypeError, ValueError) as e:
            raise DspStateUnknown(f"the miniDSP state record {self.ledger_path} is damaged: {e!r}") from e

    def _known_ledger(self, preset: int) -> _Ledger:
        """The ledger, if it describes this device as configured now. Uncertain ledgers are returned."""
        ledger = self._load_ledger()
        if ledger is None:
            raise DspStateUnknown(
                "there is no record of the miniDSP's owned settings, and minidsp-rs cannot read output gain, delay, "
                "invert, mute or PEQ back from the device. Record what it holds first: "
                "`rew-subopt restore --record-only <backup file>`, or `rew-subopt restore --record-only neutral` "
                "after setting those to neutral in the miniDSP plugin."
            )
        if ledger.outputs != self.outputs or ledger.input != self.input_number:
            raise DspStateUnknown(
                f"the miniDSP state record is for outputs {ledger.outputs} and input {ledger.input}, but the config "
                f"now says outputs {self.outputs} and input {self.input_number}; record the current settings again"
            )
        if ledger.preset != preset:
            raise DspStateUnknown(
                f"the miniDSP is on preset {preset + 1}, but the state record is for preset {ledger.preset + 1}"
            )
        return ledger

    def read_state(self) -> DspState:
        """The owned settings, from the ledger, checked against the device's active preset."""
        ledger = self._known_ledger(self.status()["preset"])
        if ledger.uncertain:
            raise DspStateUnknown(
                "a write to the miniDSP did not finish, so its owned settings are uncertain; restore the backup "
                "taken before it (`rew-subopt restore <backup>`)"
            )
        return ledger.state

    def read_limits(self) -> DeviceLimits:
        """minidsp-rs reports none of these, so they come from configuration; the probe confirms the device."""
        self.probe()
        return self.limits

    # --- validation and commands ---

    def prepare(self, state: DspState) -> DspState:
        """Check `state` against the device and quantize it to what the device holds: gain to the gain step, delay
        to whole samples, PEQ filled to every slot with bypassed bands. Raises DspError on anything out of range."""
        lim = self.limits
        if sorted(state.outputs) != sorted(self.outputs):
            raise DspError(f"the state is for subs {sorted(state.outputs)}, the config has {sorted(self.outputs)}")
        outputs = {}
        for label in sorted(state.outputs):
            o = state.outputs[label]
            where = f"sub {label}"
            if not math.isfinite(o.gain_db) or o.gain_db > 0.0 or o.gain_db < lim.gain_range_db[0]:
                raise DspError(f"{where}: gain {o.gain_db:g} dB is outside {lim.gain_range_db[0]:g} to 0 dB")
            if not math.isfinite(o.delay_ms) or not 0.0 <= o.delay_ms <= lim.max_delay_ms:
                raise DspError(f"{where}: delay {o.delay_ms:g} ms is outside 0 to {lim.max_delay_ms:g} ms")
            gain = round(round(o.gain_db / lim.gain_step_db) * lim.gain_step_db, 6) + 0.0
            samples = round(o.delay_ms * lim.dsp_sample_rate / 1000.0)
            delay = samples * 1000.0 / lim.dsp_sample_rate
            peq = self._prepare_peq(f"{where} PEQ", o.peq, lim.peq_bands_per_output)
            outputs[label] = OutputSettings(gain, delay, o.invert, o.mute, peq)
        input_peq = self._prepare_peq("input PEQ", state.input_peq, lim.input_peq_bands)
        return DspState(outputs=outputs, input_peq=input_peq)

    def _prepare_peq(self, where: str, bands: Sequence[PeqBand], slots: int) -> tuple[PeqBand, ...]:
        lim = self.limits
        if len(bands) > slots:
            raise DspError(f"{where}: {len(bands)} bands, the device has {slots}")
        for i, b in enumerate(bands):
            if b.bypass:
                continue
            if not all(math.isfinite(x) for x in (b.freq_hz, b.q, b.gain_db)):
                raise DspError(f"{where} {i + 1}: not a finite number")
            if not lim.freq_range_hz[0] <= b.freq_hz <= lim.freq_range_hz[1]:
                raise DspError(f"{where} {i + 1}: {b.freq_hz:g} Hz is outside the device range")
            if not lim.q_range[0] <= b.q <= lim.q_range[1]:
                raise DspError(f"{where} {i + 1}: Q {b.q:g} is outside the device range")
        spare = PeqBand(freq_hz=1000.0, q=1.0, gain_db=0.0, bypass=True)
        return tuple(bands) + (spare,) * (slots - len(bands))

    def _peq_commands(self, prefix: list[str], bands: Sequence[PeqBand]) -> list[list[str]]:
        cmds = []
        for k, b in enumerate(bands):
            if b.bypass:
                cmds.append([*prefix, "peq", str(k), "bypass", "on"])
            else:
                coeffs = peaking_coefficients(b, self.limits.dsp_sample_rate)
                cmds.append([*prefix, "peq", str(k), "set", "--", *(f"{c:.10g}" for c in coeffs)])
                cmds.append([*prefix, "peq", str(k), "bypass", "off"])
        return cmds

    def _commands(self, state: DspState) -> list[list[str]]:
        """Every owned setting of a prepared state. An output being muted is muted first; one being unmuted is
        unmuted last, so nothing plays while its other settings change."""
        cmds: list[list[str]] = []
        for label, number in self.outputs.items():
            o = state.outputs[label]
            out = ["output", str(number - 1)]
            mute = [*out, "mute", "on" if o.mute else "off"]
            body = [
                [*out, "gain", "--", f"{o.gain_db:g}"],
                [*out, "delay", "--", f"{o.delay_ms:.6f}"],
                [*out, "invert", "on" if o.invert else "off"],
                *self._peq_commands(out, o.peq),
            ]
            cmds.extend([mute, *body] if o.mute else [*body, mute])
        cmds.extend(self._peq_commands(["input", str(self.input_number - 1)], state.input_peq))
        return cmds

    # --- writing ---

    def snapshot(self, backup_dir: Path | None = None) -> Path:
        """Save the owned state to `<backup_dir>/<timestamp>.json` and return the path. An uncertain record is saved
        as an uncertain backup. Refuses when there is no record for this device."""
        return self._snapshot(self._known_ledger(self.status()["preset"]), backup_dir)

    def _snapshot(self, ledger: _Ledger, backup_dir: Path | None) -> Path:
        data = {"format": BACKUP_FORMAT, "created_utc": datetime.now(UTC).isoformat(), **ledger.to_dict()}
        path = _new_backup_file(backup_dir if backup_dir is not None else self.backup_dir, data)
        log.info("miniDSP backup saved: %s", path)
        return path

    def _guarded_write(
        self,
        update: Callable[[_Ledger], tuple[DspState, list[list[str]], dict[str, bool] | None]],
        backup_dir: Path | None,
        on_backup: Callable[[Path], None] | None = None,
        expect_preset: int | None = None,
    ) -> Path:
        """The one write path: probe, back up, mark the ledger uncertain, send, check, commit.

        `update(ledger)` gives the target state, the commands, and None for a full write (every owned setting, which
        makes the state known again even after an earlier write failed) or the mutes a mute-only write sets."""
        self.probe()
        before = self.status()
        preset = before["preset"]
        if expect_preset is not None and preset != expect_preset:
            raise DspError(f"the miniDSP is on preset {preset + 1}, but this state is for preset {expect_preset + 1}")
        ledger = self._known_ledger(preset)
        target, cmds, mutes_only = update(ledger)
        for cmd in cmds:  # refuse before anything is backed up, marked or sent
            self._check_owned(cmd)
        path = self._snapshot(ledger, backup_dir)
        if on_backup is not None:
            on_backup(path)
        _write_json_atomic(self.ledger_path, replace(ledger, uncertain=True, pending=target).to_dict())
        with _sigint_deferred():
            self._backup_in_hand = path
            try:
                self._write(cmds)
            except DspError as e:
                raise DspError(f"{e}. The miniDSP may be part-written; the state before is in {path}") from e
            finally:
                self._backup_in_hand = None
            after = self.status()
            for key in ("preset", "source"):
                if after.get(key) != before.get(key):
                    raise DspError(
                        f"the miniDSP {key} changed during the write ({before.get(key)!r} -> {after.get(key)!r}); "
                        f"its owned settings are uncertain. The state before is in {path}"
                    )
            if mutes_only is None or not ledger.uncertain:
                committed = replace(ledger, state=target, uncertain=False, pending=None)
            else:  # mutes written onto an uncertain device: only the mutes became known
                pending = _apply_mutes(ledger.pending, mutes_only) if ledger.pending is not None else None
                committed = replace(ledger, state=target, pending=pending)
            _write_json_atomic(self.ledger_path, committed.to_dict())
        return path

    def write_owned(
        self, state: DspState, backup_dir: Path | None = None, *, on_backup: Callable[[Path], None] | None = None
    ) -> Path:
        """Write every owned setting (unused PEQ slots bypassed) after saving a backup; return the backup's path."""
        target = self.prepare(state)
        return self._guarded_write(lambda _: (target, self._commands(target), None), backup_dir, on_backup)

    def write_state(self, state: DspState) -> None:
        self.write_owned(state)

    def set_mutes(self, mutes: Mapping[str, bool], backup_dir: Path | None = None) -> Path:
        """Mute or unmute several sub outputs in one backed-up write."""
        unknown = sorted(set(mutes) - set(self.outputs))
        if unknown:
            raise DspError(f"no such sub: {', '.join(unknown)}")

        wanted = dict(mutes)

        def update(ledger: _Ledger) -> tuple[DspState, list[list[str]], dict[str, bool] | None]:
            cmds = [
                ["output", str(self.outputs[label] - 1), "mute", "on" if on else "off"] for label, on in wanted.items()
            ]
            return _apply_mutes(ledger.state, wanted), cmds, wanted

        return self._guarded_write(update, backup_dir)

    def set_mute(self, label: str, mute: bool) -> None:
        self.set_mutes({label: mute})

    def restore_backup(self, path: Path, backup_dir: Path | None = None) -> Path:
        """Write a backup's state back (after backing up the current state); return the new backup's path."""
        b = load_backup(path)
        if b.outputs != self.outputs or b.input != self.input_number:
            raise DspError(
                f"{path} is for outputs {b.outputs} and input {b.input}; the config has {self.outputs} and input "
                f"{self.input_number}"
            )
        target = self.prepare(b.state)
        return self._guarded_write(
            lambda _: (target, self._commands(target), None),
            backup_dir if backup_dir is not None else path.parent,
            expect_preset=b.preset,
        )


def _apply_mutes(state: DspState, mutes: Mapping[str, bool]) -> DspState:
    outputs = {label: replace(o, mute=mutes.get(label, o.mute)) for label, o in state.outputs.items()}
    return replace(state, outputs=outputs)


# --- the operations the workflow uses ---------------------------------------------------------------------------


def backup(backend: MinidspBackend, backup_dir: Path) -> Path:
    """Save the owned state to `<backup_dir>/<timestamp>.json` (a session passes its `dsp_backups/`)."""
    return backend.snapshot(backup_dir)


def restore(backend: MinidspBackend, path: Path, backup_dir: Path | None = None) -> Path:
    """Put a backup back. The state it replaces is backed up first, beside it unless `backup_dir` is given."""
    return backend.restore_backup(path, backup_dir)


def record_current_state(backend: MinidspBackend, state: DspState) -> None:
    """Record `state` as what the device holds now, without writing to it. For a device this tool has not written
    before (minidsp-rs cannot read the owned settings back), or after the settings were changed in the plugin."""
    target = backend.prepare(state)
    preset = backend.status()["preset"]
    ledger = _Ledger(preset=preset, outputs=backend.outputs, input=backend.input_number, state=target)
    _write_json_atomic(backend.ledger_path, ledger.to_dict())


def _finish(cleanup: Callable[[], object], failing: BaseException | None) -> None:
    """Run a restore step. If the block already failed, a failing restore is noted on that error rather than
    hiding it."""
    try:
        with _sigint_deferred():
            cleanup()
    except BaseException as e:
        if failing is None:
            raise
        failing.add_note(f"restoring the miniDSP also failed: {e}")


@contextlib.contextmanager
def muted_except(backend: MinidspBackend, keep: str, backup_dir: Path | None = None) -> Iterator[None]:
    """Mute every sub output but `keep` (which is unmuted) for the block, then put every mute back as it was, also
    on an exception or Ctrl-C."""
    if keep not in backend.outputs:
        raise DspError(f"no such sub: {keep}")
    prior = {label: o.mute for label, o in backend.read_state().outputs.items()}
    wanted = {label: label != keep for label in prior}
    changed = {label: on for label, on in wanted.items() if prior[label] != on}
    failing: BaseException | None = None
    try:
        if changed:
            backend.set_mutes(changed, backup_dir)
        yield
    except BaseException as e:
        failing = e
        raise
    finally:
        if changed:
            _finish(lambda: backend.set_mutes({label: prior[label] for label in changed}, backup_dir), failing)


@contextlib.contextmanager
def neutral_for_measurement(backend: MinidspBackend, backup_dir: Path) -> Iterator[Path]:
    """Back up, set the owned settings to neutral (0 dB, 0 ms, no invert, unmuted, PEQ bypassed), and yield the
    backup's path. On exit, also on an exception or Ctrl-C, the backup is restored."""
    taken: list[Path] = []
    failing: BaseException | None = None
    try:
        labels = backend.labels
        backend.write_owned(neutral(labels, backend.read_limits()), backup_dir, on_backup=taken.append)
        yield taken[0]
    except BaseException as e:
        failing = e
        raise
    finally:
        if taken:
            _finish(lambda: backend.restore_backup(taken[0], backup_dir), failing)
