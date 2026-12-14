"""`apply`: write an optimized round's settings to the DSP, safely.

`propose_apply` reads the round's `result.json` and the DSP's current owned settings and returns the difference, as
text lines and as structured changes, without touching the device. It also lists every reason the result cannot be
applied: its config snapshot (the optimizer settings, the sub labels, and the device limits it was computed against)
must equal the current one.

`apply` refuses unless `confirm=True`, and refuses on any of those reasons. Then it writes every owned setting (unused
PEQ slots bypassed) through the backend's one write path, which saves a backup first, and reads the state back. Every
write, also one that fails, is logged to the session's `dsp_writes.jsonl` with what was written, when, and the backup.

The read-back is only as good as the backend's. minidsp-rs cannot read a 2x4 HD's output settings back, so the miniDSP
backend checks that every command was acknowledged and that the preset and source did not change, and `read_state()`
returns its ledger of what it wrote. `apply` compares that to the intended state; it does not read the device itself.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rew_subopt.config import Config
from rew_subopt.dsp import minidsp
from rew_subopt.dsp.base import DeviceLimits, DspBackend, DspState, OutputSettings, PeqBand
from rew_subopt.errors import DspError, RewSubOptError
from rew_subopt.session import Session
from rew_subopt.workflow.optimize import read_result, sub_labels

LOG_NAME = "dsp_writes.jsonl"
_NOT_SCORED = ("verify_median_db", "verify_max_db")  # config keys the optimizer does not read


class ApplyRefused(RewSubOptError):
    """A round's settings were not written: no confirmation, no result, or a result that no longer fits."""


@dataclass(frozen=True)
class SettingChange:
    """One owned setting that the write changes. `current` is None when the current settings are unknown."""

    where: str  # "Sub A", "Input"
    setting: str  # "gain", "delay", "invert", "mute", "PEQ 3"
    current: str | None
    proposed: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ApplyProposal:
    """What `apply` would write. `problems` lists every reason it would refuse; empty means it can be applied."""

    round: int
    label: str
    target: DspState  # the round's settings as the device will hold them (quantized, every PEQ slot filled)
    current: DspState | None  # None: the current owned settings are unknown
    current_note: str | None  # why they are unknown
    changes: tuple[SettingChange, ...]
    lines: tuple[str, ...]  # the same changes as text, one per setting
    problems: tuple[str, ...]

    @property
    def applicable(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "label": self.label,
            "applicable": self.applicable,
            "problems": list(self.problems),
            "current_known": self.current is not None,
            "current_note": self.current_note,
            "changes": [c.to_dict() for c in self.changes],
            "lines": list(self.lines),
            "target": self.target.to_dict(),
        }


@dataclass(frozen=True)
class ApplySummary:
    round: int
    label: str
    backup: Path  # the owned state before the write; `rew-subopt restore <backup>` puts it back
    log: Path
    applied_utc: str
    changes: tuple[SettingChange, ...]
    lines: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "label": self.label,
            "backup": str(self.backup),
            "log": str(self.log),
            "applied_utc": self.applied_utc,
            "changes": [c.to_dict() for c in self.changes],
            "lines": list(self.lines),
        }


# --- the result and its config snapshot ----------------------------------------------------------------------------


def result_state(result: dict[str, Any]) -> DspState:
    """The optimized owned state stored in a `result.json`."""
    try:
        return DspState.from_dict(result["optimized"]["state"])
    except (KeyError, TypeError, ValueError) as e:
        raise ApplyRefused(f"The round's result.json has no usable optimized state ({e!r}).") from e


def current_settings(cfg: Config, limits: DeviceLimits) -> dict[str, Any]:
    """The settings snapshot `optimize_round` stores in `result.json` under "config", for `cfg` and `limits` now."""
    settings = {"optimize": dataclasses.asdict(cfg.optimize), "max_delay_ms": cfg.dsp.max_delay_ms}
    settings["limits"] = limits.to_dict()
    out: dict[str, Any] = json.loads(json.dumps(settings))
    return out


def _differences(path: str, then: Any, now: Any) -> list[str]:
    if isinstance(then, dict) and isinstance(now, dict):
        out: list[str] = []
        for key in sorted(set(then) | set(now)):
            if path == "optimize" and key in _NOT_SCORED:
                continue
            sub = f"{path}.{key}" if path else str(key)
            if key not in then or key not in now:
                where = "the current config" if key not in now else "the result"
                out.append(f"{sub} is missing from {where}")
            else:
                out.extend(_differences(sub, then[key], now[key]))
        return out
    return [] if then == now else [f"{path}: {then!r} in the result, {now!r} now"]


def snapshot_problems(result: dict[str, Any], cfg: Config, limits: DeviceLimits) -> list[str]:
    """Every way the result's config snapshot differs from the current config and device limits. Empty: it fits."""
    problems: list[str] = []
    subs = sub_labels(cfg)
    if result.get("subs") != subs:
        problems.append(f"The result is for subs {result.get('subs')}, the config now has {subs}.")
    then = result.get("config")
    if not isinstance(then, dict):
        return [*problems, "The result has no config snapshot; optimize the round again."]
    now = current_settings(cfg, limits)
    changed = _differences("", then, now)
    limit_changes = [c for c in changed if c.startswith("limits")]
    other = [c for c in changed if not c.startswith("limits")]
    if other:
        problems.append(
            "The config has changed since the round was optimized: " + "; ".join(other) + ". "
            "Put those settings back, or start a new session and measure again."
        )
    if limit_changes:
        problems.append(
            "The device limits differ from the ones the round was optimized for: " + "; ".join(limit_changes) + "."
        )
    return problems


# --- the diff ------------------------------------------------------------------------------------------------------


def _band_text(b: PeqBand) -> str:
    return "bypassed" if b.bypass else f"{b.freq_hz:g} Hz, Q {b.q:g}, {b.gain_db:+g} dB"


def _onoff(v: bool) -> str:
    return "on" if v else "off"


def _peq_changes(where: str, old: tuple[PeqBand, ...] | None, new: tuple[PeqBand, ...]) -> list[SettingChange]:
    out: list[SettingChange] = []
    for i, b in enumerate(new):
        proposed = _band_text(b)
        if old is None:
            out.append(SettingChange(where, f"PEQ {i + 1}", None, proposed))
            continue
        current = _band_text(old[i]) if i < len(old) else "bypassed"
        if current != proposed:
            out.append(SettingChange(where, f"PEQ {i + 1}", current, proposed))
    return out


def _output_changes(label: str, old: OutputSettings | None, new: OutputSettings) -> list[SettingChange]:
    where = f"Sub {label}"
    pairs = [
        ("gain", None if old is None else f"{old.gain_db:g} dB", f"{new.gain_db:g} dB"),
        ("delay", None if old is None else f"{old.delay_ms:g} ms", f"{new.delay_ms:g} ms"),
        ("invert", None if old is None else _onoff(old.invert), _onoff(new.invert)),
        ("mute", None if old is None else _onoff(old.mute), _onoff(new.mute)),
    ]
    out = [SettingChange(where, name, cur, prop) for name, cur, prop in pairs if cur != prop]
    return out + _peq_changes(where, None if old is None else old.peq, new.peq)


def diff(current: DspState | None, target: DspState) -> list[SettingChange]:
    """Each owned setting that differs, in the order `minidsp.describe_diff` lists them. `current` None: unknown,
    every setting is listed."""
    out: list[SettingChange] = []
    for label in sorted(target.outputs):
        old = current.outputs.get(label) if current is not None else None
        if current is not None and old is None:
            old = OutputSettings()
        out.extend(_output_changes(label, old, target.outputs[label]))
    out.extend(_peq_changes("Input", None if current is None else current.input_peq, target.input_peq))
    return out


# --- backend dispatch ----------------------------------------------------------------------------------------------
#
# Like the guards in `workflow/__init__.py`: the backed-up write and the quantization live with the backend. A second
# backend adds its own branch here.


def prepare(dsp: DspBackend, state: DspState) -> DspState:
    """`state` as the device will hold it (quantized, every PEQ slot filled). Raises DspError when out of range."""
    if isinstance(dsp, minidsp.MinidspBackend):
        return dsp.prepare(state)
    return state


def read_current(dsp: DspBackend) -> tuple[DspState | None, str | None]:
    """The owned settings on record, or (None, why) when the backend cannot say what the device holds."""
    try:
        return dsp.read_state(), None
    except minidsp.DspStateUnknown as e:
        return None, str(e)


def _backed_up_write(dsp: DspBackend, state: DspState, backup_dir: Path, taken: list[Path]) -> None:
    if isinstance(dsp, minidsp.MinidspBackend):
        dsp.write_owned(state, backup_dir, on_backup=taken.append)
        return
    raise DspError(f"no backed-up write for the {type(dsp).__name__} backend")


# --- the write log -------------------------------------------------------------------------------------------------


def log_path(session: Session) -> Path:
    return session.root / LOG_NAME


def _log(session: Session, entry: dict[str, Any]) -> Path:
    """Append one JSON line to the session's write log (created on demand)."""
    path = log_path(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
    return path


def write_log(session: Session) -> list[dict[str, Any]]:
    """Every logged write, oldest first. Lines that do not parse are skipped."""
    try:
        text = log_path(session).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            out.append(entry)
    return out


def last_applied(session: Session, round_number: int | None = None) -> dict[str, Any] | None:
    """The latest successful apply (of `round_number`, or of any round), or None."""
    for item in reversed(write_log(session)):
        ok = item.get("action") == "apply" and item.get("outcome") == "ok"
        if ok and (round_number is None or item.get("round") == round_number):
            found: dict[str, Any] = item
            return found
    return None


# --- the workflow --------------------------------------------------------------------------------------------------


def _result(session: Session, round_number: int) -> dict[str, Any]:
    session.get_round(round_number)
    result = read_result(session, round_number)
    if result is None:
        raise ApplyRefused(f"Round {round_number} has not been optimized; run optimize first.")
    return result


def propose_apply(session: Session, round_number: int, dsp: DspBackend, *, cfg: Config) -> ApplyProposal:
    """The difference between the DSP's owned settings and round `round_number`'s result, and every reason the result
    cannot be applied. Reads only; nothing is written. `cfg` is the current config (the one the backend runs with)."""
    rnd = session.get_round(round_number)
    result = _result(session, round_number)
    problems = snapshot_problems(result, cfg, dsp.read_limits())
    state = result_state(result)
    try:
        target = prepare(dsp, state)
    except DspError as e:
        problems.append(f"The device would not accept the result: {e}.")
        target = state
    current, note = read_current(dsp)
    changes = diff(current, target)
    lines = minidsp.describe_diff(current, target)
    return ApplyProposal(
        round=round_number,
        label=rnd.label,
        target=target,
        current=current,
        current_note=note,
        changes=tuple(changes),
        lines=tuple(lines),
        problems=tuple(problems),
    )


def apply(session: Session, round_number: int, dsp: DspBackend, *, cfg: Config, confirm: bool) -> ApplySummary:
    """Write round `round_number`'s settings to the DSP. See the module docstring.

    Raises ApplyRefused (no `confirm=True`, not optimized, or a snapshot that differs; nothing was written or backed
    up), or DspError (the write or the read-back failed; the message names the backup to restore).
    """
    if not confirm:
        raise ApplyRefused(
            f"Round {round_number} was not applied: writing to the miniDSP needs confirmation (confirm=True). "
            "Show the user the proposed changes first."
        )
    proposal = propose_apply(session, round_number, dsp, cfg=cfg)
    if proposal.problems:
        raise ApplyRefused(f"Round {round_number} was not applied. " + " ".join(proposal.problems))
    target = proposal.target
    result = _result(session, round_number)
    entry: dict[str, Any] = {
        "action": "apply",
        "round": round_number,
        "label": proposal.label,
        "input_hash": result.get("input_hash"),
        "state": target.to_dict(),
        "changes": [c.to_dict() for c in proposal.changes],
    }
    taken: list[Path] = []

    def fail(message: str) -> DspError:
        """Log the failed write (the backup was taken) and return the error to raise."""
        entry.update(time_utc=datetime.now(UTC).isoformat(), backup=str(taken[0]), outcome=f"failed: {message}")
        _log(session, entry)
        return DspError(message)

    try:
        _backed_up_write(dsp, target, session.dsp_backup_dir(), taken)
    except DspError as e:
        if not taken:  # refused before anything was backed up or sent: nothing to log
            raise
        raise fail(f"The write did not complete: {e}") from e
    backup = taken[0]
    try:
        held = dsp.read_state()
    except DspError as e:
        raise fail(
            f"Could not read the settings back after the write ({e}). The state before is in {backup}; "
            f"`rew-subopt restore {backup}` puts it back."
        ) from e
    if held != target:
        mismatch = minidsp.describe_diff(held, target)
        raise fail(
            "The settings read back after the write are not the ones written ("
            + "; ".join(mismatch or ["the states differ"])
            + f"). The state before is in {backup}; `rew-subopt restore {backup}` puts it back."
        )
    when = datetime.now(UTC).isoformat()
    entry.update(time_utc=when, backup=str(backup), outcome="ok")
    path = _log(session, entry)
    return ApplySummary(
        round=round_number,
        label=proposal.label,
        backup=backup,
        log=path,
        applied_utc=when,
        changes=proposal.changes,
        lines=proposal.lines,
    )
