"""Session, round, and seat model with the on-disk store.

Layout under `data_dir()`:

    current                                  name of the current session (plain text)
    sessions/<session>/session.json          config snapshot, AVR volume, seats, rounds
    sessions/<session>/rounds/<n>/seat<k>_sub<A|B>_take<t>.wav   raw captures, never overwritten
    sessions/<session>/rounds/<n>/ir/*.npz   derived IRs and responses (reprocessing adds files)
    sessions/<session>/rounds/<n>/result.json
    sessions/<session>/dsp_backups/<timestamp>.json   written by the DSP backend; this module gives the directory

Seats and the AVR volume belong to the session so rounds are comparable. Seat 1 is the main listening position.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np

from rew_subopt.config import Config, data_dir
from rew_subopt.errors import RewSubOptError

SCHEMA_VERSION = 1
DEFAULT_SESSION = "default"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SUB_RE = re.compile(r"^[A-Za-z0-9]+$")


class SessionError(RewSubOptError):
    """A session, round, or seat operation was refused (bad name, locked seats, existing raw file, newer schema)."""


@dataclass
class Seat:
    index: int  # 1-based; seat 1 is the main listening position
    label: str


@dataclass
class Round:
    number: int
    label: str
    notes: str = ""
    status: str = "new"  # new | optimized
    seats: list[str] = field(default_factory=list)  # seat labels this round was set up with
    avr_volume: str | None = None


# --- file helpers ------------------------------------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` through a temp file in the same directory, then rename. No partial file is left behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _check_name(name: str) -> str:
    if not _NAME_RE.match(name):
        raise SessionError(f"Invalid session name {name!r}: use letters, digits, dot, dash, and underscore.")
    return name


# --- the session -------------------------------------------------------------------------------------------------


class Session:
    """One measurement session on disk. Every mutating method saves session.json atomically."""

    def __init__(
        self,
        root: Path,
        name: str,
        config: dict[str, Any],
        avr_volume: str | None = None,
        seats: list[Seat] | None = None,
        rounds: list[Round] | None = None,
    ) -> None:
        self.root = root
        self.name = name
        self.config = config
        self.avr_volume = avr_volume
        self.seats: list[Seat] = seats if seats is not None else []
        self.rounds: list[Round] = rounds if rounds is not None else []

    # paths

    @property
    def path(self) -> Path:
        return self.root / "session.json"

    def round_dir(self, number: int) -> Path:
        return self.root / "rounds" / str(number)

    def dsp_backup_dir(self) -> Path:
        """Directory the DSP backend writes `<timestamp>.json` backups into (created on demand)."""
        d = self.root / "dsp_backups"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # persistence

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "config": self.config,
            "avr_volume": self.avr_volume,
            "seats": [asdict(s) for s in self.seats],
            "rounds": [asdict(r) for r in self.rounds],
        }

    def save(self) -> None:
        atomic_write_text(self.path, _dump(self.to_dict()))

    # rounds

    def get_round(self, number: int) -> Round:
        for r in self.rounds:
            if r.number == number:
                return r
        raise SessionError(f"Session {self.name!r} has no round {number}.")

    def new_round(self, label: str, notes: str = "") -> Round:
        label = label.strip()
        if not label:
            raise SessionError("A round needs a label, for example 'A front left corner, B rear wall center'.")
        number = max((r.number for r in self.rounds), default=0) + 1
        rnd = Round(
            number=number,
            label=label,
            notes=notes,
            seats=[s.label for s in self.seats],
            avr_volume=self.avr_volume,
        )
        self.rounds.append(rnd)
        (self.round_dir(number) / "ir").mkdir(parents=True, exist_ok=True)
        self.save()
        return rnd

    # seats and volume

    def has_measurements(self) -> bool:
        return any(self.root.glob("rounds/*/seat*_sub*_take*.wav"))

    def set_seats(self, labels: list[str]) -> list[Seat]:
        """Set the seat list (seat 1 first). Refused once any raw capture exists: later rounds must reuse the seats."""
        cleaned = [s.strip() for s in labels]
        if not cleaned or any(not s for s in cleaned):
            raise SessionError("The seat list needs at least one seat, and every seat needs a label.")
        if len(set(cleaned)) != len(cleaned):
            raise SessionError("Seat labels must be unique.")
        if self.has_measurements():
            raise SessionError("Seats are locked: measurements exist. Start a new session to use different seats.")
        self.seats = [Seat(index=i, label=s) for i, s in enumerate(cleaned, start=1)]
        for r in self.rounds:
            r.seats = list(cleaned)
        self.save()
        return self.seats

    def record_avr_volume(self, volume: str, round_number: int | None = None) -> None:
        """Record the AVR volume note for the session and for a round (default: the latest round, if any)."""
        volume = volume.strip()
        if not volume:
            raise SessionError("The AVR volume note cannot be empty.")
        self.avr_volume = volume
        target = round_number if round_number is not None else (self.rounds[-1].number if self.rounds else None)
        if target is not None:
            self.get_round(target).avr_volume = volume
        self.save()

    # raw captures

    def raw_take_path(self, round_number: int, seat: int, sub: str) -> Path:
        """Path for the next unused take of this seat and sub. Open it with `open_raw_for_write`."""
        self.get_round(round_number)
        if seat < 1 or (self.seats and seat > len(self.seats)):
            raise SessionError(f"Seat {seat} is not in the session's seat list (1 to {len(self.seats)}).")
        if not _SUB_RE.match(sub):
            raise SessionError(f"Invalid sub label {sub!r}.")
        d = self.round_dir(round_number)
        d.mkdir(parents=True, exist_ok=True)
        take = 1
        while (d / f"seat{seat}_sub{sub}_take{take}.wav").exists():
            take += 1
        return d / f"seat{seat}_sub{sub}_take{take}.wav"

    def open_raw_for_write(self, path: Path) -> IO[bytes]:
        """Open a raw capture exclusively. An existing file is an error: raw data is never overwritten."""
        try:
            return path.open("xb")
        except FileExistsError:
            raise SessionError(f"Refusing to overwrite raw capture {path.name}.") from None

    # derived data and results

    def save_derived(self, round_number: int, name: str, arrays: dict[str, Any]) -> Path:
        """Save arrays to `ir/<name>.npz`. If that exists, a new file `<name>_2.npz`, `_3`, ... is made instead."""
        self.get_round(round_number)
        if not _NAME_RE.match(name):
            raise SessionError(f"Invalid derived file name {name!r}.")
        d = self.round_dir(round_number) / "ir"
        d.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=d, prefix=f".{name}.", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, **arrays)
                f.flush()
                os.fsync(f.fileno())
            n = 1
            while True:
                final = d / (f"{name}.npz" if n == 1 else f"{name}_{n}.npz")
                try:
                    os.link(tmp, final)  # fails if it exists, so a derived file is never replaced
                    return final
                except FileExistsError:
                    n += 1
        finally:
            tmp.unlink(missing_ok=True)

    def write_result(self, round_number: int, result: dict[str, Any]) -> Path:
        """Write `result.json` (optimizer output and scores) atomically and mark the round optimized."""
        rnd = self.get_round(round_number)
        path = self.round_dir(round_number) / "result.json"
        atomic_write_text(path, _dump(result))
        rnd.status = "optimized"
        self.save()
        return path

    def comparable(self, round_a: int, round_b: int) -> list[str]:
        """Reasons two rounds cannot be compared (empty list: comparable). `rank` refuses on any reason."""
        a, b = self.get_round(round_a), self.get_round(round_b)
        reasons: list[str] = []
        if a.seats != b.seats:
            reasons.append(f"Rounds {a.number} and {b.number} used different seats ({a.seats} vs {b.seats}).")
        if a.avr_volume != b.avr_volume:
            reasons.append(
                f"Rounds {a.number} and {b.number} have different AVR volume notes "
                f"({a.avr_volume!r} vs {b.avr_volume!r})."
            )
        return reasons


# --- create, open, current pointer -------------------------------------------------------------------------------


def sessions_dir() -> Path:
    return data_dir() / "sessions"


def _current_file() -> Path:
    return data_dir() / "current"


def _config_snapshot(config: Config) -> dict[str, Any]:
    snapshot: dict[str, Any] = json.loads(json.dumps(asdict(config)))
    return snapshot  # tuples become lists, as they will after a reload


def create_session(name: str, config: Config | None = None, *, make_current: bool = True) -> Session:
    _check_name(name)
    root = sessions_dir() / name
    if (root / "session.json").exists():
        raise SessionError(f"Session {name!r} already exists.")
    session = Session(root, name, _config_snapshot(config if config is not None else Config()))
    session.save()
    if make_current:
        set_current(name)
    return session


def open_session(name: str) -> Session:
    _check_name(name)
    path = sessions_dir() / name / "session.json"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SessionError(f"No session named {name!r}.") from None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise SessionError(f"{path} is not valid JSON: {e}.") from e
    version = raw.get("schema_version") if isinstance(raw, dict) else None
    if not isinstance(version, int):
        raise SessionError(f"{path} has no schema_version; it is not a session file this tool wrote.")
    if version > SCHEMA_VERSION:
        raise SessionError(
            f"{path} uses session format {version}, but this version of rew-subopt understands up to "
            f"{SCHEMA_VERSION}. Upgrade rew-subopt to open it."
        )
    return Session(
        path.parent,
        raw["name"],
        raw["config"],
        raw.get("avr_volume"),
        [Seat(**s) for s in raw.get("seats", [])],
        [Round(**r) for r in raw.get("rounds", [])],
    )


def set_current(name: str) -> None:
    atomic_write_text(_current_file(), name + "\n")


def current_session_name() -> str | None:
    try:
        name = _current_file().read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return name or None


def current_session() -> Session | None:
    name = current_session_name()
    return open_session(name) if name else None


def open_or_create_current(config: Config | None = None) -> Session:
    """The current session; if there is none, create `default` and make it current."""
    existing = current_session()
    if existing is not None:
        return existing
    return create_session(DEFAULT_SESSION, config)
