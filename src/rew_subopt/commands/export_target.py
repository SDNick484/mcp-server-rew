"""`rew-subopt export-target`: write a target curve as frequency and dB text. EXPERIMENTAL."""

from __future__ import annotations

import argparse
from pathlib import Path

from rew_subopt.config import load_config
from rew_subopt.curves import curve_db
from rew_subopt.grid import log_grid

EXPORT_BAND_HZ = (10.0, 20000.0)
EXPORT_POINTS_PER_OCTAVE = 12

HELP = (
    "EXPERIMENTAL: write the target curve as frequency and dB text for Dirac's target curve editor. "
    "Dirac's import format has not been checked against real Dirac software."
)


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser("export-target", help=HELP, description=HELP)
    p.add_argument(
        "--curve",
        default=None,
        help="harman, flat, or the path of a REW house curve file (default: house_curve from the config)",
    )
    p.add_argument("file", type=Path, help="output file")
    p.set_defaults(run=run)


def render(curve: str, harman_gain_db: float, harman_corner_hz: float) -> str:
    """The export text: a comment header, then `frequency dB` lines on a 1/12 octave grid, 10 Hz to 20 kHz."""
    freqs = log_grid(EXPORT_BAND_HZ, EXPORT_POINTS_PER_OCTAVE)
    db = curve_db(curve, freqs, harman_gain_db=harman_gain_db, harman_corner_hz=harman_corner_hz)
    name = curve if curve in ("harman", "flat") else Path(curve).name
    lines = [f"* rew-subopt target curve: {name} (experimental export, format unverified)", "* frequency_hz dB"]
    lines += [f"{f:.2f} {d:.2f}" for f, d in zip(freqs.tolist(), db.tolist(), strict=True)]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    cfg = load_config()
    curve = args.curve if args.curve is not None else cfg.optimize.house_curve
    text = render(curve, cfg.optimize.harman_gain_db, cfg.optimize.harman_corner_hz)
    args.file.write_text(text, encoding="utf-8")
    print(f"Wrote {args.file} ({curve} curve). EXPERIMENTAL: check the import in Dirac before relying on it.")
    return 0
