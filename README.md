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

## MCP server

`mcp-server-rew` is a stdio MCP server over the same workflows, so Claude can run a session while you move the mic. It
exposes no network port. Add it to a client, for example Claude Desktop or Claude Code:

```json
{
  "mcpServers": {
    "rew": {
      "command": "/path/to/venv/bin/mcp-server-rew"
    }
  }
}
```

It reads the same config as the CLI (`~/.config/rew-subopt/config.toml`; run `rew-subopt init` first) and keeps its data
under `~/.local/share/rew-subopt`. Set `REW_SUBOPT_CONFIG` or `XDG_DATA_HOME` in the entry's `env` to change either.

| Tool | What it does |
| --- | --- |
| `status` | Config, audio devices, whether the DSP answers and its state is on record, whether REW answers, and the current session. Call it first. |
| `start_round(label, notes, seats)` | Start a round (one sub layout). The first round of a session needs the seat list. |
| `measure_seat(seat, round)` | Capture every sub at one seat. The result says which seat to move the mic to next. |
| `optimize(round)` | Optimize a measured round: scores against the baseline, settings per sub, efficiency (`efficiency_db`, `efficiency_drop_db`), and plot paths. |
| `rank_rounds()` | Rank the optimized rounds; refuses rounds that are not comparable, with the reasons. |
| `propose_apply(round)` | Show what applying a round would change on the DSP, without writing. |
| `apply(round, confirm)` | Write a round to the DSP. Refused unless `confirm=true`; a backup is saved first and the write is logged. |
| `verify(seat, round)` | Re-measure one seat per call after an apply; the last seat's result is the pass or fail, with the plot. Never restores by itself. |
| `restore(backup, confirm)` | Put a saved backup back. Refused unless `confirm=true`; accepts only backups inside the tool's own data directory. |

Results are numbers, short text, and absolute paths to PNG plots, never sample arrays. The one-time step of recording
what the miniDSP holds (`rew-subopt restore --record-only`) is deliberately not a tool: a tool result tells you to run
it in a terminal.

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest && python scripts/sync_shared.py --check
```

See [CLAUDE.md](CLAUDE.md) for the layout and rules, and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
