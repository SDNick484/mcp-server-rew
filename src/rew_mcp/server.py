"""The MCP server: session-level tools over the engine's workflow functions, stdio only.

The language model drives the session (which seat, which round, whether to apply) and the engine does every bit of the
math. Each tool calls exactly one engine workflow function and turns its summary into a small dictionary: numbers that
matter (scores, delays, gains, efficiency), short text, and absolute paths to PNG plots. A tool never returns a sample
array or a raw response (`tests/test_mcp_server.py` walks every result to check).

Measuring is a conversation: the tool cannot move the mic, so every result that needs the user to do something says
what, in `next`. `measure_seat` and `verify` take one seat per call so the model can tell the user to move the mic in
between. The writes (`apply`, `restore`) refuse without `confirm=true` and are logged.

How a decorated function becomes a tool (same as the sibling servers): the docstring is the description written for
the model, the signature is the input schema, and annotations come from `tools.py`.

Hardware is reached through four small factories (`load_cfg`, `audio_io`, `open_dsp`, `rew_client`) that the tests
replace with fakes. One hardware operation runs at a time: a second call while one is running is refused, not queued,
because two sweeps (or a sweep and a write) on one device would ruin both.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import anyio.to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from rew_mcp import __version__
from rew_mcp.tools import ACT, ACT_IDEMPOTENT, DESTRUCTIVE, READ_ONLY, trim_tools
from rew_subopt import audio
from rew_subopt.config import Config, config_path, data_dir, load_config
from rew_subopt.dsp import minidsp
from rew_subopt.dsp.base import DspBackend
from rew_subopt.errors import ConfigError, DspError, RewSubOptError
from rew_subopt.report import HANDOFF_NOTE
from rew_subopt.rew import RewClient
from rew_subopt.session import Session, SessionError, current_session, open_or_create_current
from rew_subopt.workflow import find_devices, load_calibration
from rew_subopt.workflow import open_dsp as engine_open_dsp
from rew_subopt.workflow.apply import apply as apply_round
from rew_subopt.workflow.apply import propose_apply as propose_round
from rew_subopt.workflow.measure import ensure_seats
from rew_subopt.workflow.measure import measure_seat as measure_one_seat
from rew_subopt.workflow.optimize import optimize_round, read_result
from rew_subopt.workflow.rank import rank_rounds as rank_all
from rew_subopt.workflow.verify import default_round, verify_seat

log = logging.getLogger(__name__)

T = TypeVar("T")

MAX_ROUNDS_LISTED = 50  # the most recent rounds `status` lists

INSTRUCTIONS = (
    "Measures a room with a measurement microphone and optimizes the delay, gain, polarity, and parametric EQ of two "
    "or more subwoofers, then writes the result to the DSP after the user confirms. A deterministic engine does all "
    "the math: you drive the session and relay what it says. Call status first. Then: start_round(label) for a sub "
    "layout (the first round also needs the seat list), measure_seat(seat) once per seat, optimize(), and "
    "rank_rounds() to compare layouts. The user moves the microphone, not you: before each measure_seat or verify "
    "call, ask them to put the mic at that seat and keep the room quiet, and use the `next` field of each result to "
    "say what comes next. propose_apply(round) shows what would change on the DSP; show it to the user and call apply "
    "only after they agree, with confirm=true. Then verify(), one seat at a time. If verify fails, tell the user what "
    "is off and offer the backup to restore; never restore on your own. Results are summaries and paths to plots, "
    "never raw data."
)

mcp = MCPServer("rew", version=__version__, instructions=INSTRUCTIONS)

_busy = threading.Lock()


# --- hardware factories (tests replace these) ---------------------------------


def load_cfg() -> Config:
    return load_config()


def audio_io() -> audio.AudioIO:
    return audio.PortAudioIO()


def open_dsp(cfg: Config, backup_dir: Path) -> DspBackend:
    return engine_open_dsp(cfg, backup_dir)


def rew_client() -> RewClient:
    return RewClient()


# --- helpers ------------------------------------------------------------------

_RECORD_ONLY_STEP = (
    " This is a one-time step for the person at the computer: it has to be run in a terminal, and no tool here does "
    "it for them (the server never records the device's state on its own, because a wrong record would let it "
    "overwrite settings it never saw). Ask them to run it, then try again."
)


def _fail(e: BaseException) -> ToolError:
    """The message a tool error carries: the engine's own sentence, never a traceback."""
    if isinstance(e, ToolError):
        return e
    if isinstance(e, minidsp.DspStateUnknown):
        return ToolError(f"{e}{_RECORD_ONLY_STEP}")
    if isinstance(e, ConfigError):
        return ToolError("The config file has problems: " + " ".join(e.problems))
    if isinstance(e, RewSubOptError):
        return ToolError(str(e))
    log.exception("unexpected error in a tool")
    return ToolError(f"Unexpected {type(e).__name__}: {e}. The details are in the server's log (stderr).")


async def _hardware(fn: Callable[[], T], *, name: str) -> T:
    """Run `fn` in a worker thread, one at a time, turning every engine error into a ToolError."""
    if not _busy.acquire(blocking=False):
        raise ToolError(
            "Another operation is still running (a measurement, verify, or write). Wait for it to finish, then try "
            "again."
        )

    def run() -> T:
        try:
            return fn()
        finally:
            _busy.release()

    log.info("tool %s started", name)
    try:
        return await anyio.to_thread.run_sync(run)
    except Exception as e:
        raise _fail(e) from e


def _session() -> Session:
    s = current_session()
    if s is None or not s.rounds:
        raise ToolError("There is no round yet. Start one with start_round(label).")
    return s


def _round(session: Session, number: int | None) -> int:
    return number if number is not None else session.rounds[-1].number


def _optimized_round(session: Session, number: int | None) -> int:
    if number is not None:
        return number
    for r in reversed(session.rounds):
        if r.status == "optimized":
            return r.number
    raise ToolError("No round has been optimized yet. Call optimize() first.")


def _path(p: Path | str) -> str:
    return str(Path(p).resolve())


def _seat_label(session: Session, seat: int) -> str:
    return next((s.label for s in session.seats if s.index == seat), f"Seat {seat}")


def _move_mic(session: Session, seat: int, call: str) -> str:
    return (
        f"Ask the user to put the microphone at seat {seat} ({_seat_label(session, seat)}) and keep the room quiet, "
        f"then call {call}."
    )


# --- status -------------------------------------------------------------------


def _status() -> dict[str, Any]:
    out: dict[str, Any] = {"version": __version__}
    path = config_path()
    out["config_file"] = {"path": str(path), "found": path.exists()}
    hints: list[str] = []
    if not path.exists():
        hints.append(
            "There is no config file yet. Ask the user to run `rew-subopt init` in a terminal: it writes a default "
            "one and lists the audio devices. Then they set the output and input devices, the mic calibration file, "
            "and the sub outputs in it."
        )
    try:
        cfg: Config | None = load_cfg()
    except ConfigError as e:
        cfg = None
        out["config_file"]["problems"] = list(e.problems)
        hints.append("The config file has problems (listed): ask the user to fix them, then call status again.")

    session = current_session()
    if session is None:
        out["session"] = None
    else:
        out["session"] = {
            "name": session.name,
            "seats": [{"seat": s.index, "label": s.label} for s in session.seats],
            "avr_volume": session.avr_volume,
            "rounds": [
                {"round": r.number, "label": r.label, "status": r.status} for r in session.rounds[-MAX_ROUNDS_LISTED:]
            ],
        }
    if cfg is None:
        return {**out, "hint": " ".join(hints)}

    if not _busy.acquire(blocking=False):  # a measurement owns the hardware: do not probe it
        out["busy"] = True
        hints.append("An operation is running; the hardware was not probed.")
    else:
        try:
            out["audio"] = _probe_audio(cfg)
            out["dsp"] = _probe_dsp(cfg, session)
            out["rew"] = _probe_rew()
        finally:
            _busy.release()
    if session is None:
        hints.append("No session yet: start_round(label, seats=[...]) creates one with the first round.")
    if hints:
        out["hint"] = " ".join(hints)
    return out


def _probe_audio(cfg: Config) -> dict[str, Any]:
    try:
        devices = find_devices(audio_io(), cfg)
    except RewSubOptError as e:  # AudioError names the candidates
        return {"ok": False, "detail": str(e)}
    return {"ok": True, "output": devices.output.describe(), "input": devices.input.describe()}


def _probe_dsp(cfg: Config, session: Session | None) -> dict[str, Any]:
    backup_dir = session.dsp_backup_dir() if session is not None else data_dir() / "dsp_backups"
    try:
        dsp = open_dsp(cfg, backup_dir)
        limits = dsp.read_limits()
    except DspError as e:
        return {"reachable": False, "detail": str(e)}
    out: dict[str, Any] = {
        "reachable": True,
        "max_delay_ms": limits.max_delay_ms,
        "peq_bands_per_output": limits.peq_bands_per_output,
    }
    try:
        dsp.read_state()
        out["state_known"] = True
    except minidsp.DspStateUnknown as e:
        out["state_known"] = False
        out["detail"] = f"{e}{_RECORD_ONLY_STEP}"
    except DspError as e:
        out["state_known"] = False
        out["detail"] = str(e)
    return out


def _probe_rew() -> dict[str, Any]:
    try:
        with rew_client() as rew:
            ok = rew.available()
            return {"reachable": ok, "url": rew.base_url, "note": None if ok else "optional: nothing is pushed to REW"}
    except Exception as e:  # REW is optional; never let its probe fail the status
        return {"reachable": False, "note": f"optional: {e}"}


@mcp.tool(title="Get status", annotations=READ_ONLY)
async def status() -> dict[str, Any]:
    """The state of everything a session needs: the config file, the audio output and input devices, whether the DSP
    answers and whether its owned settings are on record, whether REW answers (optional), and the current session with
    its seats and rounds. Call this first. `hint` says what to do about anything that is missing."""
    return await _hardware_free(_status)


async def _hardware_free(fn: Callable[[], T]) -> T:
    """Run a read-only function in a worker thread (it takes the hardware lock itself, if it needs it)."""
    try:
        return await anyio.to_thread.run_sync(fn)
    except Exception as e:
        raise _fail(e) from e


# --- start_round --------------------------------------------------------------


@mcp.tool(title="Start a round", annotations=ACT)
async def start_round(
    label: Annotated[
        str,
        Field(
            min_length=1, max_length=200, description="The sub layout, e.g. 'A front left corner, B rear wall center'."
        ),
    ],
    notes: Annotated[str, Field(max_length=1000, description="Free-text notes about the layout.")] = "",
    seats: Annotated[
        list[str] | None,
        Field(
            max_length=12,
            description="Seat labels, main listening seat first. Needed once, for the first round of a session; "
            "later rounds reuse them.",
        ),
    ] = None,
) -> dict[str, Any]:
    """Start a placement round: one layout of the subs, measured at every seat. Creates the session on first use. The
    seats are fixed once any measurement exists, so give them with the first round."""

    def run() -> dict[str, Any]:
        session = open_or_create_current(load_cfg())
        if seats is not None:
            ensure_seats(session, seats)
        elif not session.seats:
            raise ToolError(
                "No seats are set yet. Call start_round again with seats=[...]: one label per listening position, "
                "the main seat first (for example ['Seat 1', 'Seat 2'])."
            )
        rnd = session.new_round(label, notes)
        return {
            "round": rnd.number,
            "label": rnd.label,
            "session": session.name,
            "seats": [{"seat": s.index, "label": s.label} for s in session.seats],
            "next": "Make sure the subs are where the label says. " + _move_mic(session, 1, "measure_seat(seat=1)"),
        }

    return await _hardware_free(run)


# --- measure_seat -------------------------------------------------------------


@mcp.tool(title="Measure one seat", annotations=ACT)
async def measure_seat(
    seat: Annotated[int, Field(ge=1, le=12, description="The seat number, 1 for the main seat.")],
    round: Annotated[int | None, Field(ge=1, description="Round number; omit for the latest.")] = None,
) -> dict[str, Any]:
    """Capture every sub, one at a time, at one seat of a round. The user must already have put the mic at that seat
    and the room must be quiet: ask them first. Takes a minute or two (sweeps play through the system; the DSP is put
    back as it was afterwards). Raises a clear error if a capture is rejected; fix the cause and call again."""

    def run() -> dict[str, Any]:
        cfg = load_cfg()
        session = _session()
        number = _round(session, round)
        cal = load_calibration(cfg)
        dsp = open_dsp(cfg, session.dsp_backup_dir())
        with rew_client() as rew:
            s = measure_one_seat(session, number, seat, audio_io(), dsp, rew, cfg=cfg, cal=cal)
        out = s.to_dict()
        out["subs"] = [
            {k: v for k, v in sub.items() if k in ("sub", "arrival_ms", "snr_db", "peak_dbfs", "kept", "dropped")}
            for sub in out["subs"]
        ]
        if seat < len(session.seats):
            out["next"] = _move_mic(session, seat + 1, f"measure_seat(seat={seat + 1})")
        else:
            out["next"] = f"Every seat has been measured. Call optimize(round={number})."
        return out

    return await _hardware(run, name="measure_seat")


# --- optimize and rank --------------------------------------------------------


def _evaluation(ev: dict[str, Any]) -> dict[str, Any]:
    terms = ev.get("terms", {})
    return {
        "rank_score": ev.get("rank_score"),
        "max_seat_spread_db": ev.get("max_seat_spread_db"),
        "worst_null_db": ev.get("worst_null_db"),
        "efficiency_db": ev.get("efficiency_db"),
        "efficiency_drop_db": terms.get("efficiency_drop_db"),
    }


@mcp.tool(title="Optimize a round", annotations=ACT_IDEMPOTENT)
async def optimize(
    round: Annotated[int | None, Field(ge=1, description="Round number; omit for the latest.")] = None,
) -> dict[str, Any]:
    """Compute the best delay, gain, polarity, and EQ for a measured round, and write its report and plots. The same
    measurements always give the same answer. Returns the scores against the unoptimized baseline, the settings per
    sub, the efficiency (output lost to cancellation between the subs: 0 dB is none, and `efficiency_drop_db` is how
    far it fell below the baseline's), and the plot paths. Nothing is written to the DSP."""

    def run() -> dict[str, Any]:
        session = _session()
        number = _round(session, round)
        with rew_client() as rew:
            s = optimize_round(session, number, rew=rew)
        stored = read_result(session, number) or {}
        optimized, baseline = stored.get("optimized", {}), stored.get("baseline", {})
        outputs = optimized.get("state", {}).get("outputs", {})
        return {
            "round": s.round,
            "label": s.label,
            "optimized": _evaluation(optimized),
            "baseline": _evaluation(baseline),
            "subs": {
                label: {k: o.get(k) for k in ("gain_db", "delay_ms", "invert")} for label, o in sorted(outputs.items())
            },
            "matches_previous": s.matches_previous,
            "summary": s.text,
            "summary_file": _path(s.summary_path),
            "plots": [_path(p) for p in s.plots],
            "warnings": list(s.warnings),
            "next": "Show the user the summary and plots. To compare layouts call rank_rounds(); to see what applying "
            f"would change call propose_apply(round={s.round}).",
        }

    return await _hardware_free(run)


@mcp.tool(title="Rank rounds", annotations=READ_ONLY)
async def rank_rounds() -> dict[str, Any]:
    """List the optimized rounds, best sub placement first, by ranking score (lower is better), with each round's seat
    spread, worst null, cut, and efficiency. Refuses, naming why, when the rounds are not comparable (different seats,
    AVR volume, or scoring settings)."""

    def run() -> dict[str, Any]:
        s = current_session()
        if s is None or not s.rounds:
            raise ToolError("There is no round yet. Start one with start_round(label).")
        ranking = rank_all(s)
        return {**ranking.to_dict(), "text": ranking.text()}

    return await _hardware_free(run)


# --- propose_apply and apply --------------------------------------------------


@mcp.tool(title="Show what apply would change", annotations=READ_ONLY)
async def propose_apply(
    round: Annotated[int | None, Field(ge=1, description="Round number; omit for the latest optimized round.")] = None,
) -> dict[str, Any]:
    """Show, without writing anything, how an optimized round's settings differ from what the DSP holds now, one line
    per changed setting, and every reason the round cannot be applied (`problems`). Show the lines to the user."""

    def run() -> dict[str, Any]:
        cfg = load_cfg()
        session = _session()
        number = _optimized_round(session, round)
        dsp = open_dsp(cfg, session.dsp_backup_dir())
        p = propose_round(session, number, dsp, cfg=cfg)
        return {
            "round": p.round,
            "label": p.label,
            "applicable": p.applicable,
            "problems": list(p.problems),
            "current_known": p.current is not None,
            "current_note": p.current_note,
            "lines": list(p.lines),
            "next": (
                f"Show the user these changes. If they agree, call apply(round={p.round}, confirm=true)."
                if p.applicable
                else "It cannot be applied yet: tell the user the problems."
            ),
        }

    return await _hardware(run, name="propose_apply")


@mcp.tool(title="Apply a round to the DSP", annotations=DESTRUCTIVE)
async def apply(
    round: Annotated[int, Field(ge=1, description="The round to apply.")],
    confirm: Annotated[
        bool,
        Field(description="Must be true. Only after the user has seen propose_apply's changes and agreed."),
    ] = False,
) -> dict[str, Any]:
    """Write an optimized round's settings to the DSP. Refused unless confirm=true. The settings it replaces are saved
    to a backup file first (returned as `backup`), the write is checked, and it is logged. Never call this without
    the user's agreement to the changes propose_apply showed."""
    log.warning("apply requested: round %s, confirm=%s", round, confirm)

    def run() -> dict[str, Any]:
        cfg = load_cfg()
        session = _session()
        dsp = open_dsp(cfg, session.dsp_backup_dir())
        s = apply_round(session, round, dsp, cfg=cfg, confirm=confirm)
        log.warning("apply wrote round %s to the DSP; backup %s", round, s.backup)
        return {
            "round": s.round,
            "label": s.label,
            "applied_utc": s.applied_utc,
            "backup": _path(s.backup),
            "log": _path(s.log),
            "lines": list(s.lines),
            "next": "Applied. Verify it: ask the user to put the mic at seat 1, then call verify(). "
            f"To undo, restore(backup='{_path(s.backup)}', confirm=true). {HANDOFF_NOTE}",
        }

    return await _hardware(run, name="apply")


# --- verify -------------------------------------------------------------------


@mcp.tool(title="Verify an applied round", annotations=ACT)
async def verify(
    seat: Annotated[
        int | None,
        Field(ge=1, le=12, description="The seat to measure; omit for the next one (seat 1 starts a run)."),
    ] = None,
    round: Annotated[int | None, Field(ge=1, description="Round number; omit for the latest applied.")] = None,
) -> dict[str, Any]:
    """Re-measure one seat with both subs playing, after apply, and compare it with the prediction. One seat per
    call: each result says which seat to do next and what to ask the user to move; the last seat's result carries the
    pass or fail for the round, the seats and frequencies that are off, and the plot. Nothing is written to the DSP,
    and a fail never restores by itself: tell the user what is off and offer the backup."""

    def run() -> dict[str, Any]:
        cfg = load_cfg()
        session = _session()
        number = round if round is not None else default_round(session)
        cal = load_calibration(cfg)
        dsp = open_dsp(cfg, session.dsp_backup_dir())
        with rew_client() as rew:
            v = verify_seat(session, number, seat, audio_io(), dsp, rew, cfg=cfg, cal=cal)
        out: dict[str, Any] = {
            "round": v.round,
            "seat": v.seat,
            "seat_result": v.verdict.to_dict(),
            "measured": list(v.measured),
            "remaining": list(v.remaining),
        }
        if v.next_seat is not None:
            out["next"] = _move_mic(session, v.next_seat, f"verify(seat={v.next_seat}, round={v.round})")
            return out
        rep = v.report
        assert rep is not None
        out["passed"] = rep.passed
        out["failing_seats"] = [s.seat for s in rep.failing]
        out["seats"] = [s.to_dict() for s in rep.seats]
        out["text"] = rep.text()
        out["plot"] = _path(rep.plot)
        out["report"] = _path(rep.report_path)
        out["backup"] = rep.backup
        out["warnings"] = list(rep.warnings)
        if rep.passed:
            out["next"] = "Every seat is within the limits. Show the user the result and the plot."
        else:
            restore_hint = (
                f" To put back the settings from before the apply: restore(backup='{rep.backup}', confirm=true), but "
                "only if the user asks."
                if rep.backup
                else ""
            )
            out["next"] = (
                "Some seats are off. A fail is usually something that moved (a seat, a door, the mic), not bad "
                "settings: tell the user which seats and frequencies, ask them to check the room, and offer to "
                "verify again." + restore_hint
            )
        return out

    return await _hardware(run, name="verify")


# --- restore ------------------------------------------------------------------


def _backup_path(backup: str) -> Path:
    """The backup file, which must be inside this tool's own data directory: the model names the file, so it is not
    trusted to name any other."""
    path = Path(backup).expanduser()
    if not path.is_absolute():
        raise ToolError("Give the backup's absolute path, as apply or verify returned it.")
    root = data_dir().resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ToolError(f"{backup} is outside this tool's data directory ({root}); only its own backups are restored.")
    return resolved


@mcp.tool(title="Restore a DSP backup", annotations=DESTRUCTIVE)
async def restore(
    backup: Annotated[str, Field(max_length=1000, description="Absolute path of a backup file apply or verify named.")],
    confirm: Annotated[
        bool,
        Field(description="Must be true. Only after the user has asked for the restore and seen what it changes."),
    ] = False,
) -> dict[str, Any]:
    """Put a saved DSP backup back. Refused unless confirm=true; without it the refusal lists what the restore would
    change, so the user can see it. The settings it replaces are saved beside the backup first, and the write is
    logged. Only backups inside this tool's own data directory are accepted."""
    log.warning("restore requested: %s, confirm=%s", backup, confirm)

    def run() -> dict[str, Any]:
        path = _backup_path(backup)
        cfg = load_cfg()
        dsp = open_dsp(cfg, path.parent)
        if not isinstance(dsp, minidsp.MinidspBackend):
            raise ToolError(f"restore is not available for the {type(dsp).__name__} backend.")
        b = minidsp.load_backup(path)
        target = dsp.prepare(b.state)
        try:
            current = dsp.read_state()
            note = None
        except minidsp.DspStateUnknown as e:
            current, note = None, str(e)
        lines = minidsp.describe_diff(current, target)
        if not confirm:
            raise ToolError(
                "Not restored: writing to the DSP needs confirmation (confirm=true), after the user has seen what "
                "changes. It would change: " + ("; ".join(lines) if lines else "nothing, the DSP already holds these.")
            )
        saved = minidsp.restore(dsp, path)
        log.warning("restore wrote %s to the DSP; the replaced settings are in %s", path.name, saved.name)
        return {
            "restored": path.name,
            "taken_utc": b.created_utc or None,
            "replaced_settings_saved_in": _path(saved),
            "current_note": note,
            "lines": lines,
            "next": "Restored. Tell the user, and offer to verify.",
        }

    return await _hardware(run, name="restore")


trim_tools(mcp)

__all__ = ["SessionError", "mcp"]
