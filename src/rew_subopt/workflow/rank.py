"""`rank`: list optimized rounds by ranking score, and refuse to compare rounds that are not comparable.

Rounds are comparable when `Session.comparable` finds no reason (same seats, same AVR volume note) and their results
were scored the same way (same shared EQ mode and band). On any reason, nothing is ranked and the error names every
reason. A round with no `result.json` is listed as not optimized, not ranked.

Rows are built from the stored `result.json`. Numeric measures on the optimized evaluation beyond the known ones are
carried as extra columns, so a new one (for example output lost to cancellation) appears without a change here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rew_subopt.errors import RewSubOptError
from rew_subopt.session import Session
from rew_subopt.workflow.optimize import read_result

_KNOWN = {"rank_score", "max_seat_spread_db", "worst_null_db"}


class RankRefused(RewSubOptError):
    """The rounds cannot be compared. `reasons` lists every reason."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = list(reasons)
        super().__init__("Cannot rank these rounds: " + " ".join(self.reasons))


@dataclass(frozen=True)
class RankRow:
    rank: int
    round: int
    label: str
    rank_score: float
    baseline_score: float
    max_seat_spread_db: float
    worst_null_db: float
    headroom_cut_db: float  # largest mean cut over the band on any sub
    extras: dict[str, float] = field(default_factory=dict)  # other numeric measures, by field name

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "round": self.round,
            "label": self.label,
            "rank_score": self.rank_score,
            "baseline_score": self.baseline_score,
            "max_seat_spread_db": self.max_seat_spread_db,
            "worst_null_db": self.worst_null_db,
            "headroom_cut_db": self.headroom_cut_db,
            **self.extras,
        }


@dataclass(frozen=True)
class Ranking:
    rows: tuple[RankRow, ...]
    not_optimized: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"rows": [r.to_dict() for r in self.rows], "not_optimized": list(self.not_optimized)}

    def text(self) -> str:
        if not self.rows:
            return "No optimized rounds yet. Run: rew-subopt optimize\n"
        extra_names = sorted({k for r in self.rows for k in r.extras})
        head = ["Rank", "Round", "Score", "Baseline", "Spread dB", "Null dB", "Cut dB", *extra_names, "Layout"]
        table = [head]
        for r in self.rows:
            table.append(
                [
                    str(r.rank),
                    str(r.round),
                    f"{r.rank_score:.3f}",
                    f"{r.baseline_score:.3f}",
                    f"{r.max_seat_spread_db:.1f}",
                    f"{r.worst_null_db:.1f}",
                    f"{r.headroom_cut_db:.1f}",
                    *(f"{r.extras[k]:.3g}" if k in r.extras else "-" for k in extra_names),
                    r.label,
                ]
            )
        widths = [max(len(row[i]) for row in table) for i in range(len(head) - 1)]
        lines = ["  ".join(c.ljust(w) for c, w in zip(row[:-1], widths, strict=True)) + "  " + row[-1] for row in table]
        out = "\n".join(lines) + "\n"
        out += "Score is lower-is-better; Cut is the largest mean cut on any sub (headroom given up).\n"
        if self.not_optimized:
            out += "Not optimized yet: " + ", ".join(str(n) for n in self.not_optimized) + "\n"
        return out


def _number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _row(n: int, label: str, result: dict[str, Any]) -> RankRow:
    opt, base = result["optimized"], result["baseline"]
    cut = max((float(h["mean_cut_db"]) for h in opt.get("headroom", [])), default=0.0)
    extras = {k: float(v) for k, v in opt.items() if k not in _KNOWN and _number(v)}
    return RankRow(
        rank=0,
        round=n,
        label=label,
        rank_score=float(opt["rank_score"]),
        baseline_score=float(base["rank_score"]),
        max_seat_spread_db=float(opt["max_seat_spread_db"]),
        worst_null_db=float(opt["worst_null_db"]),
        headroom_cut_db=cut,
        extras=extras,
    )


def rank_rounds(session: Session) -> Ranking:
    """Rank the session's optimized rounds, best first (ties by round number). Raises RankRefused if two of them are
    not comparable."""
    results: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for r in session.rounds:
        res = read_result(session, r.number)
        if res is None:
            missing.append(r.number)
        else:
            results[r.number] = res
    numbers = sorted(results)
    reasons: list[str] = []
    if numbers:
        ref = numbers[0]
        for n in numbers[1:]:
            reasons.extend(session.comparable(ref, n))
            for key in ("shared_eq", "band_hz"):
                if results[n].get(key) != results[ref].get(key):
                    reasons.append(
                        f"Rounds {ref} and {n} were scored differently ({key} {results[ref].get(key)!r} "
                        f"vs {results[n].get(key)!r}); optimize them again with the same settings."
                    )
    if reasons:
        raise RankRefused(reasons)
    rows = sorted(
        (_row(n, session.get_round(n).label, results[n]) for n in numbers), key=lambda r: (r.rank_score, r.round)
    )
    ranked = tuple(RankRow(**{**r.__dict__, "rank": i}) for i, r in enumerate(rows, start=1))
    return Ranking(ranked, tuple(missing))
