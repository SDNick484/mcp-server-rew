# mcp-server-rew: automated multi-sub measurement and optimization

Status: draft for review, 2026-12-14

## Intent

Measuring, tuning, and re-placing two subwoofers is a slow manual loop today:
move a sub, sweep each sub at each seat in REW, export, fiddle with delay,
gain, polarity, and PEQ in the miniDSP, re-measure, repeat. The goal is a tool
that does everything in that loop except physically carrying the subs: it
prompts for mic and sub moves, takes the measurements, computes the best
settings, writes them to the miniDSP, verifies the result, and ranks sub
placements against each other.

It should be repeatable: rerunning it after furniture or subs move should be
a single command, and the same measurements must always produce the same
settings.

### Reference system (the first user; everything else is configuration)

- AVR: Onkyo TX-NR7100. Its sub pre-out (LFE plus redirected bass) feeds the
  miniDSP.
- DSP: miniDSP 2x4 HD. One input in use, output 1 to sub A, output 2 to sub B.
- Subs: RSL Speedwoofer 12S (sub A) and RSL 10S MkII (sub B). Different
  drivers, so different responses, sensitivities, and roll-offs.
- Mic: miniDSP UMIK-1 with its per-serial calibration file.
- Measurement host: a Gentoo Linux laptop. HDMI out to the AVR for playback,
  UMIK-1 on USB for capture. REW (free edition) runs on the same laptop.

## Goals

1. Guided measurement: per seat, per sub, with prompts only when a human has
   to move something (mic or sub).
2. Free capture: no REW Pro license. The tool plays its own sweep and records
   the UMIK-1 itself.
3. Accurate relative timing between subs, so delay and polarity results are
   real, not artifacts of USB and HDMI latency.
4. Deterministic optimizer for per-sub delay, gain, polarity, and PEQ, plus
   shared PEQ, scored on seat-to-seat consistency and closeness to a target.
5. Writes settings to the miniDSP and re-measures to verify, with a before
   and after comparison.
6. Placement rounds: each sub layout is a "round"; rounds are optimized
   independently and ranked, so the best physical layout is obvious.
7. REW as the viewer: every measurement and predicted result is pushed into
   REW (when it is running) so the user can inspect it with familiar graphs.
8. Two front ends on one engine: a CLI (`rew-subopt`) and an MCP server
   (`mcp-server-rew`) so Claude can drive a session and explain results.

## Non-goals (v1)

- Moving subs or the mic. The tool prompts; the human moves.
- Controlling the AVR. The user sets the input, listening mode, and master
  volume by hand (or via their remote hub activity). No eISCP in v1.
- AVR room correction. Dirac Live runs after this tool on the reference
  system, on the already-aligned pair, and stays manual. The tool's final
  output includes a short hand-off note: the AVR volume used, and a
  reminder to rerun Dirac whenever miniDSP settings change.
- Main speaker EQ and sub-to-mains crossover integration. v1 tunes the subs
  as a pair below the crossover. Sub-to-mains timing is a likely v2.
- REW Pro sweep triggering. Designed for (pluggable backend), not built.
- Windows or macOS. Linux only for v1; nothing should make a later port hard.
- Any network exposure. Local stdio MCP only.

## Anti-goals (failure even if it "works")

- Settings that change run to run on the same data.
- Boosting into a null, or any setting that can push a sub past safe levels.
  Optimizer gains and PEQ are cut-biased with hard limits.
- Touching the miniDSP without a saved restore point.
- The language model doing the math. The MCP layer calls the engine; it never
  computes delays or filters itself, and never receives raw sample arrays.
- Silent timing errors. If the timing reference is not found cleanly, the
  measurement is rejected, not guessed.

## Constraints

- Free REW API: GETs always work; POST and PUT work for most endpoints
  without Pro; `/measure/command` (sweep) needs Pro. Used here: measurement
  list, import of impulse response data (`/import/impulse-response-data`,
  base64 big-endian float32), frequency response read-back, and blocking mode.
  REW is optional at runtime: if the API is not reachable, everything still
  works and REW pushes are skipped with a warning.
- REW API is localhost only (port 4735), so REW, the engine, and the MCP
  server all run on the measurement laptop.
- Playback (HDMI) and capture (UMIK-1 USB) are separate clocks and separate
  ALSA devices. Stream start offsets vary per run by milliseconds. Hence an
  acoustic timing reference (below).
- miniDSP 2x4 HD control from Linux via `minidsp-rs` (the `minidsp` CLI over
  USB, or its `minidspd` HTTP daemon). Per-output gain, delay, invert, mute,
  and 10 PEQ bands per output; input PEQ bands shared. Exact limits (max delay,
  band count) are read from the device or configured, not hard-coded.
- The user's projects use OpenRC, Gentoo first. No systemd assumptions. No
  daemon is needed for v1 anyway.
- Python, published to PyPI as `mcp-server-rew` (name is free). Shared MCP
  scaffolding comes from SDNick484/mcp-server-shared via
  `scripts/sync_shared.py` and `shared.lock`; synced files are never edited
  here.
- Public repo: no household names, IPs, hostnames, or serial numbers in
  tracked files. UMIK-1 serial and cal file path live in user config.

## Approaches considered

1. Python engine plus CLI only. Deterministic, scriptable, no AI dependency.
2. Engine plus CLI, with a thin MCP server on top. Same engine; the MCP
   server exposes a few session-level tools so Claude can run the workflow
   and explain results. **Chosen.**
3. Use KevinMeinon/rew-mcp-server as-is and let the model drive REW. Fast to
   try, but it is a thin per-endpoint wrapper with no multi-seat workflow,
   optimizer, or DSP control; the model would be doing numeric optimization
   over base64 arrays, which is slow and not repeatable. It also triggers
   sweeps via `/measure/command`, which needs Pro. Kept as a reference for
   REW API usage only.

Measurement backend, decided: free capture now (below), REW Pro backend
later behind the same interface.

## Design

### Components

```
rew_subopt/            engine, no MCP imports
  config.py            TOML config load/validate
  audio.py             device discovery, play+record (sounddevice/PortAudio)
  capture.py           sweep generation, deconvolution, timing reference
  cal.py               UMIK-1 cal file parsing and application
  session.py           session/round/seat data model, on-disk store
  rew.py               REW API client (optional)
  dsp/minidsp.py       miniDSP backend via minidsp-rs
  dsp/base.py          DSP backend interface (allows other DSPs later)
  optimize.py          objective, parameter space, solver
  report.py            plots (PNG) and text summaries
cli.py                 rew-subopt command
mcp_server/            mcp-server-rew entry point, shared/ synced code
```

### Configuration

`~/.config/rew-subopt/config.toml` (XDG). Example:

```toml
[audio]
output_device = "HDMI"          # substring match against PortAudio names
output_channels = 8             # 7.1 PCM over HDMI
sub_channel = 4                 # LFE index (1-based) in the HDMI layout
reference_channel = 1           # front left, for the timing click
input_device = "UMIK-1"
sample_rate = 48000

[mic]
cal_file = "~/.config/rew-subopt/umik1_90deg.txt"

[sweep]
start_hz = 10
end_hz = 250
length_s = 6
level_dbfs = -20                # starting level, user adjusts

[dsp]
backend = "minidsp"
outputs = { A = 1, B = 2 }      # miniDSP output per sub
max_delay_ms = 20               # optimizer search range, capped by device

[optimize]
band_hz = [20, 120]
shared_eq = "light"             # light | target | off
house_curve = "harman"          # harman | flat | path to REW house curve file
harman_gain_db = 5
harman_corner_hz = 105
max_cut_db = 12
max_boost_db = 3
per_sub_peq_bands = 3
shared_peq_bands = 5
seed = 1
```

### Signal path and how one sub is isolated

The sweep plays on the LFE channel of 7.1 PCM over HDMI. The AVR sends it to
the sub pre-out, so it goes through the AVR's LFE low-pass and level exactly
as movie bass would. The tool isolates a sub by muting the other miniDSP
output (`minidsp` CLI), measures, and unmutes. Muting and restoring are
wrapped so an interrupted run always restores the prior mute state.

### Capture and timing reference (the key piece)

Each capture is one play+record stream:

1. A short band-limited click (2 to 4 kHz burst) on the reference channel
   (front left main speaker).
2. A gap long enough for the room to decay (configurable, default 500 ms).
3. A log sine sweep on the sub channel (Farina method).

The recording is deconvolved with the inverse sweep to get the sub's impulse
response, and separately cross-correlated with the click to find the
reference arrival. The sub IR's time axis is expressed relative to the
reference arrival. Because the mic and the main speaker don't move between
the sub A and sub B captures at a seat, the reference path is constant, and
the difference between the two subs' timings is real. Stream start jitter
and clock offset cancel out.

Validation per capture, rejecting the capture on failure:
- Reference peak must exceed the noise floor by a set margin (default 20 dB)
  and be unambiguous (second peak at least 6 dB down).
- Input must not clip; peak below -1 dBFS.
- Sweep SNR in the band above a threshold (default 30 dB).
- Repeat-capture consistency: each sub is captured twice per seat; timing
  must agree within 0.1 ms and magnitude within 0.5 dB across the band, else
  a third capture is taken and the outlier dropped.

Clock drift between USB and HDMI over a 6 s sweep is a few parts per
million, which is negligible below 250 Hz. The implementation should measure
it once at setup (long capture of the click at both ends) and warn if it is
unexpectedly large.

The UMIK-1 cal file is magnitude only; it is applied to the frequency
response, and its sensitivity line sets the absolute SPL scale.

### Level setup

`rew-subopt level` plays pink noise band-limited to the sub band on the LFE
channel and reports SPL at the mic, then plays the click and reports its
peak. The user adjusts AVR volume until both are in the green range. The
chosen AVR volume is recorded in the session so later rounds are comparable.
The tool never raises levels on its own.

### miniDSP state during measurement, and what the tool owns

The tool owns these settings and nothing else:
- On each sub output: gain, delay, invert, mute, and its PEQ bands.
- The input PEQ bands used for shared EQ.

Routing, the crossover blocks, input gain, and master volume are never
changed. Because they stay put, they're simply part of the measured response
H, and the predictions stay consistent with them.

Before a round's captures, `measure` takes a backup. It then sets the owned
settings to neutral: 0 dB, 0 ms, no invert, PEQ bypassed. When the round is
done, or if it's interrupted, the backup is restored. So H is always the
room plus the fixed parts of the chain, and rounds can be compared.
`apply` writes all the owned settings, including setting unused owned PEQ
slots to bypass, so nothing left over from an earlier run survives.
(Builder-check call.)

### Data model and storage

`~/.local/share/rew-subopt/sessions/<session>/`

- `session.json`: config snapshot, AVR volume note, seat list, rounds.
- Round: a physical sub layout with a user label (for example "A front left
  corner, B rear wall center") and optional free-text notes.
- Seat: a label and an index; seat 1 is the main listening position
  (weighted higher in the objective, weight configurable). Seats belong to
  the session, not to a round: every round uses the same seats and the same
  recorded AVR volume. `measure` on a later round prompts for the same seat
  list, and `rank` refuses to compare rounds whose seats or volume differ.
  (Builder-check call.)
- `rounds/<n>/seat<k>_sub<A|B>_take<t>.wav`: raw captures, kept.
- `rounds/<n>/ir/*.npz`: derived IRs and complex frequency responses.
- `rounds/<n>/result.json`: optimizer output and scores.
- `dsp_backups/<timestamp>.json`: miniDSP state before each write.

Raw data is never overwritten; reprocessing creates new derived files.

### Optimizer

Inputs: complex responses H[s, p, f] for each sub s at each seat p, on a
log frequency grid across the band (1/48 octave), reference-time aligned.

Predicted response at seat p:

```
Y[p, f] = sum over s of  pol_s * 10^(g_s/20) * exp(-j 2 pi f tau_s)
                         * PEQ_s(f) * H[s, p, f]
          then * PEQ_shared(f)
```

Parameters: per sub gain g_s (dB), delay tau_s (ms, one sub fixed at 0),
polarity pol_s (+1 or -1, one sub fixed), up to `per_sub_peq_bands`
parametric bands per sub; then `shared_peq_bands` bands on the miniDSP input.

Objective (lower is better), in dB on the grid within the band:
- Seat variance: weighted mean over f of the variance across seats of
  |Y[p, f]|. This is the main term, as in MSO.
- Target deviation: weighted RMS of (seat-weighted mean |Y| minus target),
  after an optimal overall level offset.
- Penalties: total boost, gains above 0 dB relative to the louder sub, and
  very high Q.

Default weights (in config): seat variance 1.0, target deviation 0.5,
boost penalty 0.2 per dB, Q penalty above Q 10. Headroom is not part of the
score. It's reported separately as the total cut applied to each sub, so a
layout that wins only by throwing away output is visible in the ranking.
(Builder-check call.)

Solving, in two stages, fully seeded:
1. Alignment stage: gains, delays, polarity, and per-sub PEQ. Polarity is
   enumerated (two cases); the rest uses scipy differential evolution with a
   fixed seed, then a local polish.
2. Shared EQ stage: with stage 1 fixed, shared PEQ on the miniDSP input,
   same seeded method. Controlled by `optimize.shared_eq`:
   - `light` (default): cuts only, on peaks in the seat-weighted mean
     response that stand more than 3 dB above a smoothed trend, up to 3
     bands, with no attempt to reach a target. This is for systems where
     Dirac Live (or another AVR room correction) runs afterwards: it trims
     peaks that would eat Dirac's headroom and leaves the tonal balance to
     Dirac, so the two EQs don't fight.
   - `target`: fit to the configured target or house curve with up to
     `shared_peq_bands` bands, cut-biased. For systems with no room
     correction after this tool.
   - `off`.

Stage 1 minimizes seat variance, because only per-sub differences can make
seats more alike; shared EQ cannot, and neither can Dirac, which sees the
pair as one sub. That makes stage 1 the part only this tool can do. With
`shared_eq = "light"` the target-deviation term is dropped from the stage 1
objective, and placement ranking uses the stage 1 score alone. With
`target` it is kept and ranking uses the full score. (Decided: Dirac runs
afterwards on the reference system, so `light` is the default.)

Output: the parameter set, predicted responses per seat, the score broken
into its terms, and the same for the unoptimized baseline (both subs, no
delay, equal gain) for comparison.

Filter math uses RBJ biquads at the miniDSP's sample rate (96 kHz for the
2x4 HD), so predicted and real responses match. Parameters are quantized to
what the device accepts before final scoring.

### House curve (Harman) and where it lives

Decided: on the reference system, the Harman house curve is applied in
Dirac's target, not on the miniDSP. Dirac runs last, so a curve applied
earlier would be corrected back out. Putting it in Dirac also blends the
bass shelf through the crossover with the mains. The miniDSP stays in
`light` mode.

The tool supports house curves in three ways:
- A built-in `harman` preset: a low shelf with configurable gain (default
  +5 dB) and corner frequency (default 105 Hz). Alternatively, a REW-format
  house curve file (lines of frequency and dB, `*` comments).
- Overlays: optimized predictions are pushed to REW alongside the house
  curve, and the text report gives the deviation from the curve per seat.
  That shows how much correction Dirac will have to apply.
- `rew-subopt export-target`: writes the curve as a text file for Dirac's
  target curve editor. Dirac's import format must be checked against real
  Dirac software before this is called done; until then it's marked
  experimental.

`shared_eq = "target"` stays available for systems with no room correction
afterwards. In that mode it fits the miniDSP to the same curve.

### Applying and verifying

`rew-subopt apply` shows a diff of current versus proposed miniDSP settings,
asks for confirmation (CLI) or requires `confirm=true` (MCP), saves a
backup, writes the settings, and reads them back to check. `rew-subopt
verify` re-measures both subs together at every seat (no muting) and plots
measured against predicted. `rew-subopt restore <backup>` puts a saved state
back.

Verify passes when the measured response tracks the predicted one at every
seat within 2 dB (median absolute difference across the band) and within
4 dB at every point. On a fail, the tool reports which seats and frequencies
are off, and offers a restore. It never restores on its own, because a fail
is usually something that moved (a seat, a door) rather than bad settings.
The MCP `verify` tool returns pass/fail with that detail. (Builder-check
call.)

### Placement rounds and ranking

`rew-subopt round new "<label>"` starts a round; the user places the subs and
runs `measure`. Each round is optimized on its own. `rew-subopt rank` lists
rounds by optimized score, also showing the baseline score, max seat spread
in dB, and the depth of the worst remaining null. The ranking is the answer
to "where should the subs go".

### REW integration

After each capture and optimization, when REW is reachable:
- Import each IR via `/import/impulse-response-data`, named
  `R<n> S<seat> sub<A|B>`.
- Import predicted results as frequency response data, named
  `R<n> S<seat> predicted`.
- Use REW groups to keep one round together.

REW is read-only in spirit: the tool never deletes REW measurements it did
not create, and never calls `DELETE /measurements`.

### CLI

```
rew-subopt init                 # write config, list audio devices, check cal file
rew-subopt check                # devices, REW API, minidsp, drift test
rew-subopt level                # level setup
rew-subopt round new "<label>"
rew-subopt measure [--seats N]  # prompts for mic moves, captures A and B per seat
rew-subopt optimize [--round N]
rew-subopt apply [--round N]
rew-subopt verify
rew-subopt rank
rew-subopt restore <backup>
rew-subopt export-target [--curve harman] <file>
```

### MCP server (mcp-server-rew)

Thin layer over the engine, stdio only. Tools are session-level, not
per-endpoint:

- `status`: devices, REW reachable, miniDSP reachable, current session.
- `start_round(label)`, `measure_seat(seat)` (one seat at a time, so the
  model can tell the user to move the mic between calls), `optimize(round)`,
  `rank_rounds()`, `propose_apply(round)` (returns the diff),
  `apply(round, confirm)`, `verify()`, `restore(backup)`.
- Results return summaries and paths to PNG plots, never sample arrays.
- Writes to the miniDSP require `confirm=true` and are logged.
- Instructions stay generic, with no specific household AV chain encoded.

### Safety

- Sweep level starts at the configured value and is never raised by the
  tool. Sweep starts at 10 Hz with a fade-in; a high-pass on the sweep
  itself protects sealed and ported subs from content below their range
  (configurable per sub).
- PEQ boosts capped at `max_boost_db`; gains never above 0 dB.
- Any exception during measurement restores miniDSP mute state.
- miniDSP backup before every write.

### Testing

- Synthetic room: a modal room simulator generates H[s, p, f] and IRs for
  known sub positions; tests check the optimizer finds known-good delays and
  that results are identical on reruns.
- Capture pipeline tested with synthetic recordings: known IR, injected
  stream offset, clock drift, noise, clipping, and missing reference.
- miniDSP backend tested against a fake `minidsp` binary; one manual
  hardware checklist for real runs.
- REW client tested against a recorded fixture; one optional live test
  marked `integration`.
- CI on GitHub Actions: lint, type check, unit tests.

## Left to the builder

- Exact sweep length, click shape, and thresholds above, tuned on hardware.
- Solver tuning (population, iterations) within the determinism rule.
- Plot style.
- Whether `minidsp-rs` is called as a CLI or through `minidspd` HTTP; the
  backend interface hides it.
- How the REW Pro backend plugs in later; only the interface is required now.
