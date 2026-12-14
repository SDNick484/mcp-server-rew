# mcp-server-rew

Automated multi-sub measurement and optimization. It prompts for mic and sub moves, plays its own sweeps and records them
with a calibrated USB mic, computes per-sub delay, gain, polarity, and PEQ, writes them to a miniDSP, verifies the result,
and ranks sub placements. REW is the viewer: measurements and predictions are pushed into it when it is running.

Two front ends share one engine: a CLI (`rew-subopt`) and an MCP server (`mcp-server-rew`, stdio only) so Claude can drive
a session and explain results. The design is in
[docs/superpowers/specs/2026-12-14-mcp-server-rew-design.md](docs/superpowers/specs/2026-12-14-mcp-server-rew-design.md).

**Status: in development.** Nothing here has run on hardware yet. Linux only for v1.

## Commands

| Command | What it does |
| --- | --- |
| `rew-subopt round new "<label>" [--notes ...]`, `round list` | Start a placement round (one sub layout) or list the rounds in the current session. |
| `rew-subopt init` | Writes a default config if none exists, lists audio devices, and checks the mic calibration file path. |
| `rew-subopt export-target [--curve harman\|flat\|<file>] <file>` | **Experimental.** Writes the target curve as frequency and dB text for Dirac's target curve editor; the import format is unchecked against real Dirac software. |
| `rew-subopt optimize [--round N]` | Optimize a measured round (the latest by default): writes `result.json`, plots, and a text summary with the per-seat deviation from the house curve and the Dirac hand-off note, and pushes predictions to REW when it is running. |
| `rew-subopt rank` | Rank the optimized rounds by score, with the baseline score, max seat spread, worst null, and headroom; refuses rounds whose seats or AVR volume differ. |
| `rew-subopt restore <backup> [--yes] [--record-only]` | Put a saved miniDSP state back after showing the diff and asking; `--record-only` records a backup (or `neutral`) as what the device holds, writing nothing |
| `rew-subopt check [--drift-seconds S]` | Checks the audio devices, the mic calibration file, the REW API (a warning only), the miniDSP, and clock drift between playback and capture. |
| `rew-subopt level [--volume V] [--seconds S]` | Plays pink noise on the LFE channel and the timing click and reports each against a green range (it never changes a level), then records the AVR volume in the session. |
| `rew-subopt measure [--seats N] [--round N]` | Captures each sub alone at each seat, prompting for the mic moves; the miniDSP is set to neutral during captures and always restored, even after an error or Ctrl-C. |
| `rew-subopt apply [--round N] [--yes]` | Shows what an optimized round changes on the miniDSP and asks; then saves a backup, writes every owned setting, checks the read-back, and logs the write. Refuses a result whose config or device limits have changed since it was optimized. |
| `rew-subopt verify [--round N]` | Re-measures both subs together at every seat (nothing muted or changed) and compares with the prediction: pass within 2 dB median and 4 dB at every point. On a fail it names the seats and frequencies and prints the restore command; it never restores by itself. |

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest && python scripts/sync_shared.py --check
```

See [CLAUDE.md](CLAUDE.md) for the layout and rules, and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
