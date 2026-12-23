# CLAUDE.md

## What this is

`mcp-server-rew`: automated multi-sub measurement and optimization. A deterministic engine (`rew_subopt`) with two thin
front ends: the `rew-subopt` CLI and the `mcp-server-rew` MCP server (`rew_mcp`). The contract for the whole project is
`docs/superpowers/specs/2026-12-14-mcp-server-rew-design.md`. Sibling of the other `mcp-server-*` repos.

## Layout

One bullet per module; append yours as a new line, never reflow or reorder the others.

- `src/rew_subopt/__init__.py`: the engine package and `__version__`, the single source of the version (`pyproject.toml` and `rew_mcp` read it from here)
- `src/rew_subopt/cli.py`: the `rew-subopt` entry point; subcommands come from `commands.COMMANDS`
- `src/rew_subopt/commands/__init__.py`: `COMMANDS`, one module name per line; each `commands/<name>.py` exposes `register(subparsers)` (which calls `set_defaults(run=run)`) and `run(args) -> int`. Command modules only handle arguments and printing; engine logic lives in engine modules so the MCP server calls the same functions
- `src/rew_subopt/config.py`: load and validate `~/.config/rew-subopt/config.toml` into frozen dataclasses (`REW_SUBOPT_CONFIG` overrides the path, `XDG_CONFIG_HOME` and `XDG_DATA_HOME` are honoured); every problem is reported at once; `default_config_text()`, `data_dir()`
- `src/rew_subopt/grid.py`: the log frequency grid (default 1/48 octave) and the complex `Response`
- `src/rew_subopt/dsp/base.py`: `PeqBand`, `OutputSettings`, `DspState`, `DeviceLimits`, `neutral()`, and the abstract `DspBackend` (no implementation here)
- `src/rew_subopt/errors.py`: `RewSubOptError` and `ConfigError`, `CaptureRejected`, `DspError`, `RewUnavailable`
- `src/rew_mcp/__init__.py`: the MCP server package; `__version__` is re-exported from `rew_subopt`
- `src/rew_mcp/cli.py`: the `mcp-server-rew` entry point (`serve`, stdio only; logs to stderr through logsafe)
- `src/rew_mcp/{logsafe,tasks,ratelimit,registry,lookup,tools,feedback}.py`: synced from mcp-server-shared; never edit (see below)
- `scripts/sync_shared.py`, `shared.lock`: the sync script and its pin
- `src/rew_subopt/session.py`: `Session`, `Round`, `Seat` and the on-disk store under `data_dir()` (atomic writes, raw takes never overwritten, seats and AVR volume owned by the session, `comparable()`, `dsp_backup_dir()`)
- `src/rew_subopt/commands/round.py`: `round new "<label>"` and `round list`
- `src/rew_subopt/sim/room.py`: deterministic modal room simulator for tests and a future demo mode: `Room`, `Source`, `Scenario`, `response`/`impulse`/`h_matrix`, and the `small`/`medium` presets (`sim/__init__.py` re-exports them)
- `src/rew_subopt/rew.py`: `RewClient` for the free REW API on loopback (list, impulse-response and frequency-response import, groups; no delete method), name helpers, and `push_or_warn`
- `src/rew_subopt/audio.py`: device discovery and play-and-record across separate output and input devices; `AudioBackend` (PortAudio seam) and `AudioIO` (for fakes) protocols, `PortAudioIO`; `sounddevice` imported lazily
- `src/rew_subopt/commands/init.py`: `rew-subopt init`, writes a default config (never overwrites), lists devices, checks the cal file
- `src/rew_subopt/filters.py`: RBJ peaking and low-shelf biquad responses at the DSP rate (96 kHz), PEQ cascade, gain, delay and polarity factors, and `quantize` to `DeviceLimits`; all vectorised over the frequency grid
- `src/rew_subopt/curves.py`: target curves in dB on the grid: `harman` low shelf, `flat`, REW house curve files (log-frequency interpolation, held flat outside), and `target_for(cfg, grid)`
- `src/rew_subopt/commands/export_target.py`: `export-target`, writes a curve as frequency and dB text for Dirac (experimental)
- `src/rew_subopt/capture.py`: one capture's signal processing: `build_stimulus` (click, gap, sweep), `analyse` (reference-aligned IR and response, raising `CaptureRejected`), `combine_takes`, `estimate_drift`, `pink_noise`
- `src/rew_subopt/cal.py`: mic calibration files (`load_cal`, `parse_cal`): magnitude correction on the grid and the SPL scale from the sensitivity line
- `src/rew_subopt/optimize.py`: the two-stage optimizer (`optimize`, `evaluate`, `seat_weights`, `boost_into_null`): seeded differential evolution plus a polish, hard limits enforced in the parameter space, quantized results scored with `filters`; pure, no I/O
- `src/rew_subopt/workflow/__init__.py`: the package for engine workflows shared by the CLI and the MCP server
- `src/rew_subopt/workflow/optimize.py`: `optimize_round` (load a round's derived responses, optimize, write `result.json`, summary and plots, push predictions to REW or warn), `load_round_responses`, `read_result`
- `src/rew_subopt/workflow/rank.py`: `rank_rounds`, listing optimized rounds by ranking score and raising `RankRefused` when `Session.comparable` or the scoring settings differ
- `src/rew_subopt/report.py`: `RoundData`, the text summary with per-seat deviation from the house curve and the hand-off note, and the matplotlib plots (Agg backend, imported lazily)
- `src/rew_subopt/commands/optimize.py`: `optimize [--round N]`, prints the summary, file paths, and REW warnings
- `src/rew_subopt/commands/rank.py`: `rank`, prints the ranking table
- `src/rew_subopt/optimize.py`: the two-stage optimizer (`optimize`, `evaluate`, `seat_weights`, `boost_into_null`): seeded differential evolution plus a polish, hard limits enforced in the parameter space, quantized results scored with `filters`; reports and penalises output lost to cancellation between subs (efficiency against the coherent sum); pure, no I/O
- `src/rew_subopt/dsp/minidsp.py`: `MinidspBackend` (miniDSP 2x4 HD over the minidsp-rs `minidsp` CLI, run by argv with a timeout), its ledger of owned settings, `backup`, `restore`, `record_current_state`, `muted_except`, `neutral_for_measurement`, `describe_diff`; the only write path backs up first and refuses non-owned commands
- `src/rew_subopt/commands/restore.py`: `rew-subopt restore <backup>`: show the diff, confirm (`--yes` skips), restore; `--record-only` records a backup or `neutral` as the device's state without writing
- `src/rew_subopt/workflow/__init__.py`: what the workflows share: device lookup, one play-and-record, `open_dsp`, and the neutral and mute guards dispatched on the `DspBackend`
- `src/rew_subopt/workflow/check.py`: `run_check`: devices, cal file, REW (warning only), miniDSP limits and state, drift test; a `CheckReport` of ok, warn, and fail items
- `src/rew_subopt/workflow/level.py`: `measure_levels` (pink noise SPL and click peak against green ranges; never changes a level) and `record_volume`
- `src/rew_subopt/workflow/measure.py`: `measure_seat` (neutral miniDSP, each sub alone, repeat takes, raw and derived files, REW push) and `measure_round` (seat loop with a `prompt` callback); summaries only, never arrays
- `src/rew_subopt/commands/check.py`: `rew-subopt check [--drift-seconds S]` over `workflow.check`
- `src/rew_subopt/commands/level.py`: `rew-subopt level [--volume V]` over `workflow.level`; asks for the AVR volume when the levels are in range
- `src/rew_subopt/commands/measure.py`: `rew-subopt measure [--seats N] [--round N]` over `workflow.measure`, with `input()` as the mic-move prompt
- `src/rew_subopt/workflow/apply.py`: `propose_apply` (current against proposed owned settings, as text and structured, and every reason to refuse) and `apply` (needs `confirm=True`; refuses a changed config snapshot or device limits; backed-up write, read-back check against the backend's `read_state()`, and the session's `dsp_writes.jsonl` log)
- `src/rew_subopt/workflow/verify.py`: `verify_seat` (one seat per call for the MCP server, continuing the open `verify/<n>/` run; the report comes with the last seat) and `verify_round` (both subs together at every seat, no muting and no writes; measured against predicted per seat with the `verify_*` limits; plot, `verify.json`, REW push; on a fail the seats, frequency ranges, and the apply's backup to restore, never restored automatically) and `compare_seat`
- `src/rew_subopt/commands/apply.py`: `rew-subopt apply [--round N] [--yes]`: show the diff, confirm, apply
- `src/rew_subopt/commands/verify.py`: `rew-subopt verify [--round N]` over `workflow.verify`; exit code 1 on a fail
- `src/rew_mcp/server.py`: the MCP tools (`status`, `start_round`, `measure_seat`, `optimize`, `rank_rounds`, `propose_apply`, `apply`, `verify`, `restore`), each over one engine workflow function; summaries and absolute plot paths only; `apply` and `restore` need `confirm=true`; one hardware operation at a time; hardware reached through four factories the tests replace
- `scripts/smoke_stdio.py`: launches the installed server over stdio like a client and checks initialize, tools/list, and one tool call (CI runs it against the built wheel)

## Verification gate

CI runs exactly this; run it before every commit:

```sh
ruff check . && ruff format --check . && mypy && pytest && python scripts/sync_shared.py --check
```

Tests marked `integration` (live REW) and `hardware` are deselected by default.

## Rules

- The engine (`src/rew_subopt`) never imports `mcp`. A test checks it.
- `sounddevice` needs the PortAudio shared library at import time, and CI has none. It is imported lazily, only inside
  `rew_subopt/audio.py` functions, never at module level. A test imports every engine module with it blocked.
- The language model never does the math and never receives sample arrays. The MCP layer calls the engine and returns
  summaries and paths to plots.
- Same data must give the same settings: seeded, no wall-clock or dict-order dependence.
- Gains never go above 0 dB, and PEQ boosts are capped (`max_boost_db`).
- Never touch the miniDSP without a saved backup.
- Raw captures are never overwritten; reprocessing creates new derived files.
- REW is optional at runtime: if its API is not reachable, everything still works and REW pushes are skipped with a
  warning. Never delete REW measurements this tool did not create.
- No household names, IPs, hostnames, or serial numbers in tracked files (this is a public repo). Use placeholders such
  as "Seat 1" and "Sub A". The mic serial and calibration path live in user config.
- OpenRC and Gentoo first, no systemd assumptions. Linux only for v1, with nothing that makes a later port hard.
- Stdio only: no network exposure. That is why the shared `remote` and `deploy` modules are excluded.
- Do not add or change dependencies in `pyproject.toml` without a reason that is written down in the PR.

## Shared files

The files listed in `shared.lock`'s manifest are byte-for-byte copies from SDNick484/mcp-server-shared:
`src/rew_mcp/{logsafe,tasks,ratelimit,registry,lookup,tools,feedback}.py`, their tests, and `scripts/sync_shared.py`.
Never hand-edit them. Change them in mcp-server-shared and run `python scripts/sync_shared.py --update` here. `remote`
and `deploy` are excluded in `shared.lock` (stdio only, no installer).

## Changes together

Each feature ships with one bullet in `CHANGELOG.md` `[Unreleased]`, one bullet per new module in the layout list above,
and, for a command, one line in `commands/__init__.py` `COMMANDS` and one row in the README command table.

## Releases

Version lives only in `src/rew_subopt/__init__.py` (`rew_mcp` re-exports it; `pyproject.toml` reads it). Bump it and add
a CHANGELOG.md section for every release: pip treats a same-version install as already satisfied. Pushing tag `vX.Y.Z`
runs `.github/workflows/release.yml` (PyPI trusted publishing, then a GitHub release). CONTRIBUTING.md has the steps and
the one-time PyPI setup.
