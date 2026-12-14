# mcp-server-rew

Automated multi-sub measurement and optimization. It prompts for mic and sub moves, plays its own sweeps and records them
with a calibrated USB mic, computes per-sub delay, gain, polarity, and PEQ, writes them to a miniDSP, verifies the result,
and ranks sub placements. REW is the viewer: measurements and predictions are pushed into it when it is running.

Two front ends share one engine: a CLI (`rew-subopt`) and an MCP server (`mcp-server-rew`, stdio only) so Claude can drive
a session and explain results. The design is in
[docs/superpowers/specs/2026-12-14-mcp-server-rew-design.md](docs/superpowers/specs/2026-12-14-mcp-server-rew-design.md).

**Status: in development.** Nothing here has run on hardware yet. Linux only for v1. Before you trust a result on your own
system, walk the numbered checklist in [HARDWARE_VALIDATION.md](HARDWARE_VALIDATION.md).

## Install

Python 3.11 or later, Linux only. The examples are for Gentoo first; the Python steps work on any distribution.

### Gentoo

Audio needs PortAudio. `init`, `check`, `level`, and `measure` list the audio devices through it, so install it first:

```sh
emerge media-libs/portaudio
```

The miniDSP is driven by the `minidsp` command from [minidsp-rs](https://github.com/mrene/minidsp-rs), which this package
does not install. Check the Gentoo tree and GURU for an ebuild first. Otherwise build it from the repository with the
build steps in its README, install its udev rules so your user can open the USB device, and either put `minidsp` on
`PATH` or set `[dsp] minidsp_binary` in the config to its full path. Reload the rules with
`udevadm control --reload-rules && udevadm trigger`, then unplug and replug the miniDSP.

### pip and uvx

From a checkout (until a release is published):

```sh
python -m venv ~/venvs/rew
~/venvs/rew/bin/pip install .
~/venvs/rew/bin/rew-subopt --help
```

With `uvx`, from a checkout: `uvx --from . rew-subopt --help`. Once a release is on PyPI, the same commands take the
package name: `uvx --from mcp-server-rew rew-subopt init` for the CLI, and `uvx mcp-server-rew` for the MCP server.

Then run `rew-subopt init`. It writes the default config (once; it never overwrites one), lists the audio devices, and
checks the mic calibration file. Edit the config to match your devices, your miniDSP outputs, and your mic.

## Workflow

A worked session with two sub layouts. The labels are placeholders; use your own. Run `init` and `check` first.

```sh
rew-subopt check                          # devices, cal file, REW, miniDSP, drift
rew-subopt restore --record-only neutral  # once: first use, after setting the miniDSP's owned settings to neutral
rew-subopt round new "Layout 1: Sub A front corner, Sub B rear wall" --notes "Sub A front left corner"
rew-subopt level --volume "-25 dB"        # adjust the AVR volume until both readings are ok, then pass it here
rew-subopt measure --seats 3              # moves the mic when asked; the miniDSP is restored at the end
rew-subopt optimize                       # writes result.json, plots, and the summary
rew-subopt round new "Layout 2: Sub A rear corner, Sub B front wall"
rew-subopt measure                        # later rounds reuse the seat list
rew-subopt optimize
rew-subopt rank                           # refuses rounds whose seats or AVR volume differ
rew-subopt apply --round 1                # shows the diff and asks; saves a backup first
rew-subopt verify --round 1               # re-measures both subs together; pass or fail
```

`rank` only compares rounds. Choose the round you want with `apply --round N`. Run `verify` after each apply, with
nothing moved and nothing muted. A pass is a median difference within 2 dB and a worst point within 4 dB at every seat.

## Where things live

- **Config**: `~/.config/rew-subopt/config.toml`, written by `init`. `REW_SUBOPT_CONFIG` names another file, and
  `XDG_CONFIG_HOME` moves the directory.
- **Data**: `~/.local/share/rew-subopt/`, or `$XDG_DATA_HOME/rew-subopt`. Each session has a directory under
  `sessions/<session>/`: `session.json`, the raw takes (never overwritten), derived responses, round results, plots,
  `dsp_backups/`, and `dsp_writes.jsonl` (every write to the miniDSP).
- **miniDSP ledger**: `minidsp_state.json` in the data directory. It records the owned settings the tool last wrote,
  because minidsp-rs cannot read them back. `restore --record-only` rewrites it.
- **Mic calibration**: the file named by `[mic] cal_file`. It is per serial number, so keep it out of any repository.

Config and session data hold your device names and calibration. Do not commit them.

## Safety

- The miniDSP is written only through a path that saves a backup first. Only the owned settings change: per-sub gain,
  delay, invert, mute, and PEQ, plus the input PEQ. Routing, crossovers, compressors, input gain, master volume and mute,
  source, and preset are never written.
- Measurement sets the owned settings to neutral during captures, mutes the other sub while one plays, and restores
  them afterwards. Ctrl-C and a failed capture both restore them.
- A write that fails part way leaves the ledger marked uncertain. Before you measure or apply again, restore the backup
  taken before that write (in `dsp_backups/`) and check the miniDSP plugin against it.
- The tool never raises a level. Gains stay at or below 0 dB, and PEQ boosts are capped (`max_boost_db`).
- `apply` and `restore` ask first. `verify` on a fail names the seats and frequencies and prints the restore command; it
  never restores on its own.
- The ledger shows what this tool last sent, not what the device holds. If you change a setting in the miniDSP plugin,
  the tool does not see it. Record the device state again with `restore --record-only` before the next write.
- REW is optional. When its API is not reachable, every step still runs and REW pushes are skipped with a warning. The
  tool only ever talks to REW on loopback, and it never deletes REW measurements.

## Dirac hand-off

The default `shared_eq = "light"` leaves the house curve off the miniDSP. On the reference system the Harman curve (or your
REW house curve file) goes into Dirac's target instead, because Dirac runs last and would correct a curve applied
earlier. The miniDSP stays in `light` mode there. The optimizer's summary gives the per-seat deviation from the house curve, which shows how much
correction Dirac will have to apply, and the Dirac note repeats that hand-off.

`rew-subopt export-target` writes the curve as frequency and dB text for Dirac's target curve editor. **Experimental**:
Dirac's import format has not been checked against real Dirac software. Step 21 of HARDWARE_VALIDATION.md is that check.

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
