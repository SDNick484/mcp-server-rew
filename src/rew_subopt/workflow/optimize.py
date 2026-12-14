"""`optimize`: run the optimizer on a measured round and keep the result.

Reads the derived responses `measure` saved (`ir/seat<k>_sub<L>.npz`, the latest reprocessing of each, with
`frequencies` and complex `response`), builds H[sub, seat, f] on the optimizer grid, runs `optimize.optimize`, and
writes

    rounds/<n>/result.json     parameters, score terms, baseline, headroom, spread, worst null, house curve deviation,
                               the config snapshot, and a hash of the inputs
    rounds/<n>/summary.txt     the text report
    rounds/<n>/plots/*.png     measured against predicted per seat, and the score terms

The result holds no clock and no random state: the same inputs give the same file, and a rerun says whether it matched
the previous one. REW is optional: when it answers, `R<n> S<seat> predicted` (and the house curve) are imported into
the round's group; when it does not, the summary carries a warning and nothing else changes.

`result.json` and the text are built from the optimizer's dataclass fields, so a measure added to `Evaluation` appears
in both without a change here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rew_subopt import optimize as optimizer
from rew_subopt import report
from rew_subopt.config import Config, parse_config
from rew_subopt.curves import target_for
from rew_subopt.dsp.base import DeviceLimits
from rew_subopt.grid import Response, log_grid
from rew_subopt.rew import RewClient, predicted_name, push_or_warn, round_group_name
from rew_subopt.session import Session, SessionError, atomic_write_text

RESULT_SCHEMA = 1
_SKIP = {"state", "predicted"}  # Evaluation fields that are not scalars or small tables


def sub_labels(cfg: Config) -> list[str]:
    """The sub labels from `[dsp] outputs`, sorted (the order `measure` captures them in)."""
    return sorted(cfg.dsp.outputs)


def config_of(session: Session) -> Config:
    """The configuration the session was created with (its snapshot), validated again."""
    return parse_config(session.config)


# --- loading -------------------------------------------------------------------------------------------------------


def _latest_derived(directory: Path, seat: int, sub: str) -> Path | None:
    base = f"seat{seat}_sub{sub}"
    best: tuple[int, Path] | None = None
    for p in directory.glob(f"{base}*.npz"):
        m = re.fullmatch(re.escape(base) + r"(?:_(\d+))?\.npz", p.name)
        if m:
            n = int(m.group(1)) if m.group(1) else 1
            if best is None or n > best[0]:
                best = (n, p)
    return best[1] if best else None


def load_round_responses(
    session: Session, round_number: int, subs: list[str], grid_hz: npt.NDArray[np.float64]
) -> npt.NDArray[np.complex128]:
    """H[sub, seat, f] on `grid_hz` for a round, from the latest derived file of each seat and sub.

    Seats are the round's seats (seat k is `rounds/<n>/ir/seat<k>_sub<L>.npz`). Raises SessionError naming the missing
    measurement or the range problem.
    """
    rnd = session.get_round(round_number)
    n_seats = len(rnd.seats)
    if n_seats < 1:
        raise SessionError(f"Round {round_number} has no seats; set them and measure first.")
    directory = session.round_dir(round_number) / "ir"
    h = np.empty((len(subs), n_seats, grid_hz.size), dtype=np.complex128)
    for si, sub in enumerate(subs):
        for p in range(n_seats):
            path = _latest_derived(directory, p + 1, sub)
            if path is None:
                raise SessionError(
                    f"Round {round_number} has no measurement for seat {p + 1} ({rnd.seats[p]}), sub {sub}. "
                    "Run measure first."
                )
            with np.load(path) as z:
                try:
                    resp = Response(np.asarray(z["frequencies"]), np.asarray(z["response"]))
                except (KeyError, ValueError) as e:
                    raise SessionError(f"{path.name} is not a usable derived response: {e}.") from e
            try:
                h[si, p] = resp.on_grid(grid_hz).values
            except ValueError:
                raise SessionError(
                    f"{path.name} covers {resp.frequencies[0]:g} to {resp.frequencies[-1]:g} Hz, "
                    f"which does not include the optimizer band {grid_hz[0]:g} to {grid_hz[-1]:g} Hz."
                ) from None
    return h


# --- the result file -----------------------------------------------------------------------------------------------


def _jsonable(x: Any) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _evaluation_dict(ev: optimizer.Evaluation) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(ev):
        if f.name == "state":
            out["state"] = ev.state.to_dict()
        elif f.name not in _SKIP:
            out[f.name] = _jsonable(getattr(ev, f.name))
    return out


def input_hash(
    h: npt.NDArray[np.complex128],
    grid_hz: npt.NDArray[np.float64],
    target_db: npt.NDArray[np.float64],
    subs: list[str],
    seats: list[str],
    settings: dict[str, Any],
) -> str:
    """SHA-256 over everything the optimizer reads: responses, grid, target, labels, config, and device limits."""
    sha = hashlib.sha256()
    sha.update(json.dumps({"subs": subs, "seats": seats, "settings": settings}, sort_keys=True).encode())
    for arr, dt in ((grid_hz, "<f8"), (target_db, "<f8"), (h, "<c16")):
        sha.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    return sha.hexdigest()


def read_result(session: Session, round_number: int) -> dict[str, Any] | None:
    """The round's `result.json`, or None when the round has not been optimized."""
    path = session.round_dir(round_number) / "result.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as e:
        raise SessionError(f"{path} is not valid JSON: {e}.") from e
    if not isinstance(data, dict):
        raise SessionError(f"{path} is not a result file.")
    return data


# --- the workflow --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizeSummary:
    """What `optimize_round` returns: numbers, text, and paths, never sample arrays."""

    round: int
    label: str
    input_hash: str
    result_path: Path
    summary_path: Path
    plots: tuple[Path, ...]
    text: str
    rank_score: float
    baseline_score: float
    max_seat_spread_db: float
    worst_null_db: float
    matches_previous: bool | None  # same inputs as the previous result: was the output identical? None: no comparison
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "label": self.label,
            "input_hash": self.input_hash,
            "result": str(self.result_path),
            "summary": str(self.summary_path),
            "plots": [str(p) for p in self.plots],
            "rank_score": self.rank_score,
            "baseline_score": self.baseline_score,
            "max_seat_spread_db": self.max_seat_spread_db,
            "worst_null_db": self.worst_null_db,
            "matches_previous": self.matches_previous,
            "warnings": list(self.warnings),
            "text": self.text,
        }


def _push(rew: RewClient | None, data: report.RoundData, unchanged: bool) -> list[str]:
    """Import the predictions and the house curve into REW; every failure is a warning."""
    if rew is None:
        return ["REW not connected; predictions were not pushed to REW"]
    if not rew.available():
        return [f"REW API not reachable at {rew.base_url}; predictions were not pushed to REW"]
    warnings: list[str] = []
    group = round_group_name(data.round)

    # Same inputs as the last run: the predictions already in REW are the same, so leave them (this tool never
    # deletes REW measurements, and importing again would only add copies).
    def titles() -> set[str]:
        return {str(m.get("title")) for m in rew.list_measurements()}

    existing, warning = push_or_warn(titles, "list measurements")
    if warning or existing is None:
        return [warning] if warning else []
    names = {
        predicted_name(data.round, p + 1): data.result.optimized.predicted[p] for p in range(len(data.seat_labels))
    }
    names[f"R{data.round} house curve"] = 10.0 ** ((data.target_db + report.level_offset_db(data)) / 20.0)
    for name, values in names.items():
        if unchanged and name in existing:
            continue
        resp = Response(data.grid_hz, np.asarray(values, dtype=np.complex128))

        def push(name: str = name, resp: Response = resp) -> str | None:
            return rew.import_frequency_response(name, resp, group=group)

        _, warning = push_or_warn(push, name)
        if warning:
            warnings.append(warning)
    return warnings


def optimize_round(
    session: Session,
    round_number: int,
    *,
    cfg: Config | None = None,
    limits: DeviceLimits | None = None,
    rew: RewClient | None = None,
) -> OptimizeSummary:
    """Optimize one round from its stored responses, write its result, text, and plots, and push to REW if it is up.

    `cfg` defaults to the session's config snapshot (so every round of a session is scored the same way); `limits` to
    `DeviceLimits()` (what the miniDSP 2x4 HD is expected to accept; unverified on hardware).
    """
    rnd = session.get_round(round_number)
    cfg = cfg if cfg is not None else config_of(session)
    limits = limits if limits is not None else DeviceLimits()
    o = cfg.optimize
    subs = sub_labels(cfg)
    grid = log_grid(o.band_hz, o.grid_points_per_octave)
    h = load_round_responses(session, round_number, subs, grid)
    target = target_for(cfg, grid)
    weights = optimizer.seat_weights(h.shape[1], o)
    settings = {"optimize": dataclasses.asdict(o), "max_delay_ms": cfg.dsp.max_delay_ms, "limits": limits.to_dict()}
    settings = json.loads(json.dumps(settings))
    digest = input_hash(h, grid, target, subs, list(rnd.seats), settings)

    result = optimizer.optimize(h, grid, subs, weights, o, limits, target, max_delay_ms=cfg.dsp.max_delay_ms)
    data = report.RoundData(
        round=round_number,
        label=rnd.label,
        session=session.name,
        sub_labels=tuple(subs),
        seat_labels=tuple(rnd.seats),
        grid_hz=grid,
        target_db=target,
        weights=weights,
        band_hz=o.band_hz,
        house_curve=o.house_curve,
        avr_volume=rnd.avr_volume,
        result=result,
    )

    def dev(items: list[report.SeatDeviation]) -> list[dict[str, Any]]:
        return [_jsonable(d) for d in items]

    doc: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA,
        "round": round_number,
        "label": rnd.label,
        "input_hash": digest,
        "subs": subs,
        "seats": list(rnd.seats),
        "avr_volume": rnd.avr_volume,
        "band_hz": list(o.band_hz),
        "shared_eq": result.shared_eq,
        "config": settings,
        "optimized": _evaluation_dict(result.optimized),
        "baseline": _evaluation_dict(result.baseline),
        "house_curve_deviation": {
            "level_offset_db": report.level_offset_db(data),
            "optimized": dev(report.deviations(data)),
            "baseline": dev(report.deviations(data, result.baseline)),
        },
    }
    for f in dataclasses.fields(result):
        if f.name not in ("optimized", "baseline"):
            doc[f.name] = _jsonable(getattr(result, f.name))
    doc = json.loads(json.dumps(doc))  # exactly what a reader will see

    previous = read_result(session, round_number)
    matches: bool | None = None
    if previous is not None and previous.get("input_hash") == digest:
        matches = previous == doc
    warnings: list[str] = []
    if matches is False:
        warnings.append(
            "Same inputs as the previous run but a different result: the optimizer should be deterministic."
        )

    result_path = session.write_result(round_number, doc)
    text = report.summary_text(data)
    summary_path = session.round_dir(round_number) / "summary.txt"
    atomic_write_text(summary_path, text)
    plots = report.write_plots(data, session.round_dir(round_number) / "plots")
    warnings.extend(_push(rew, data, unchanged=bool(matches)))
    return OptimizeSummary(
        round=round_number,
        label=rnd.label,
        input_hash=digest,
        result_path=result_path,
        summary_path=summary_path,
        plots=tuple(plots),
        text=text,
        rank_score=result.optimized.rank_score,
        baseline_score=result.baseline.rank_score,
        max_seat_spread_db=result.optimized.max_seat_spread_db,
        worst_null_db=result.optimized.worst_null_db,
        matches_previous=matches,
        warnings=tuple(warnings),
    )
