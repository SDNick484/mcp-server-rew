# Changelog

## [Unreleased]

### Added

- Project scaffold: installable package `mcp-server-rew` with the `rew-subopt` and `mcp-server-rew` entry points, the verification gate, CI (Python 3.11 to 3.14), Dependabot, and the shared-module sync from mcp-server-shared (`remote` and `deploy` excluded).
- Core contracts: TOML config loader (`config.py`), log frequency grid and `Response` (`grid.py`), DSP state types and abstract backend (`dsp/base.py`), error types (`errors.py`), and the CLI command registry (`commands/__init__.py`).
- Session store (`session.py`): sessions, rounds, and seats on disk with atomic writes, raw captures never overwritten, a `dsp_backup_dir()` for the miniDSP backups, and `rew-subopt round new` and `round list`.
- Synthetic modal room simulator (`rew_subopt.sim`): analytic room modes, per-mode damping, direct-path delay, per-sub sensitivity and roll-off, `response` and a consistent `impulse`, and shared small and medium presets for optimizer and verify tests.
- REW API client (`rew.py`): loopback-only, no delete method, imports impulse responses and predictions with round groups, `push_or_warn` for the workflows.
- Audio I/O (`audio.py`): device discovery by name substring and play-and-record across separate output and input devices behind a fakeable `AudioIO`, with underrun and overflow detection, plus `rew-subopt init` (default config, device list, cal file check).
- RBJ biquad filter math and quantization (`filters.py`), Harman and REW house curves (`curves.py`), and the experimental `rew-subopt export-target` command.
- Capture pipeline (`capture.py`): click, gap, and log sweep play buffer; reference-aligned deconvolution onto the grid; rejection on a weak or doubled click, clipping, and low SNR; repeat-take consistency with outlier drop; clock drift estimate; pink noise and click peak for level setup. UMIK-1 calibration file parsing, magnitude correction, and SPL scale (`cal.py`).
- Optimizer (`optimize.py`): seeded two-stage solver for per-sub gain, delay, polarity, and PEQ, then shared PEQ (`light`, `target`, or `off`), with hard limits in the parameter space, no boosts into nulls, quantized final scoring, a baseline for comparison, headroom, seat spread, and null depth; `[optimize] solver_popsize` and `solver_maxiter` size the search.

### Fixed

- Room simulator: the modal sum now carries the missing c^2 factor, so room modes have their physical strength relative to the direct sound (previously about 1e-5 of it); the `small` and `medium` presets now show real modal peaks and seat-to-seat differences.
- `optimize` and `rank` workflows and reports: `optimize` loads a round's derived responses, runs the optimizer, writes `result.json` (with a hash of the inputs so a rerun is shown identical), PNG plots and a text summary (per-seat deviation from the house curve and the Dirac hand-off note), and pushes `R<n> S<seat> predicted` to REW when it is up; `rank` lists rounds by ranking score and refuses rounds whose seats, AVR volume, or scoring differ.
- Optimizer efficiency: each result reports `efficiency_db`, the band level of the summed subs against their coherent sum, and `efficiency_drop_db` against the baseline, and stage 1 penalises output lost to cancellation between the subs beyond an allowance in every `shared_eq` mode (`[optimize] efficiency_penalty_per_db = 5`, `efficiency_allowance_db = 1`), so delays and polarity that flatten the seats by cancelling no longer win.
- miniDSP 2x4 HD backend over the minidsp-rs `minidsp` CLI (`dsp/minidsp.py`): a backup before every write, a ledger of the owned settings (minidsp-rs cannot read them back), a mute guard and a neutral-for-measurement context that always restore, and `rew-subopt restore <backup>` (with `--record-only` to record what the device holds). Adds `[dsp] minidsp_binary` and `[dsp] input` to the config.
- Measurement workflow (`workflow/`): `rew-subopt check` (devices, cal file, REW, miniDSP, clock drift), `rew-subopt level` (pink noise SPL and click peak against green ranges, AVR volume recorded), and `rew-subopt measure` (each sub alone at each seat, two takes and a third on disagreement, raw WAVs and derived responses saved, IRs pushed to REW when it runs, the miniDSP always restored). `init` now parses the cal file.
