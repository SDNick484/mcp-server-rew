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

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest && python scripts/sync_shared.py --check
```

See [CLAUDE.md](CLAUDE.md) for the layout and rules, and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
