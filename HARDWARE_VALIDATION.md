# Hardware validation checklist

Nothing in this project has run on real hardware yet. This checklist walks the real AVR, miniDSP 2x4 HD, subwoofers,
UMIK-1 and REW, one numbered step at a time. Each step says what to run, what to expect, and what to record. A step
that does not pass is a finding: record it, stop that phase, and do not go on to the next phase.

Run the steps in order. Phases 1 and 2 touch no room settings. Phase 3 writes the miniDSP's owned settings to neutral
during captures and always puts them back. Phase 4 is the first time the tool writes a round's proposed settings, so do
not start it until steps 6 to 8 pass.

## Before you start

- Install the tools (see the README's install section). On Gentoo, `media-libs/portaudio` must be installed before
  `rew-subopt` can list audio devices. The `minidsp` CLI from minidsp-rs must be on `PATH` (or set `[dsp] minidsp_binary`).
  Its USB access rules must be installed too, or `minidsp probe` will fail without root.
- Plug in the miniDSP over USB and check that it is the only miniDSP connected. The tool refuses more than one.
- Keep a notes file outside the repository. Write each step's result there as `pass`, `fail`, or `not run`, plus the
  values the step asks you to record. Do not commit those values: they include your device names and calibration data.
- Work from one session per validation run (`rew-subopt round new "<label>"`). Session data lives under
  `~/.local/share/rew-subopt/sessions/<session>/`. The miniDSP ledger lives at `~/.local/share/rew-subopt/minidsp_state.json`.
- Keep the miniDSP plugin open on screen for the whole run. Several steps compare what the plugin shows with what the
  tool reports.

Placeholders used below: `Sub A` and `Sub B` are the two subwoofers, with miniDSP outputs 1 and 2 by default
(`[dsp] outputs`). `Seat 1` to `Seat 3` are listening and measurement positions. Use your own labels in your notes.

---

## Phase 1: devices, levels, and the test signals

### Step 1: `init` and device names

Run `rew-subopt init`, then run it a second time.

- Expect the first run to write a default config (or say it was left unchanged), list the audio devices, and report the
  calibration file as found and parsed. The second run must say the config already exists and leave it unchanged.
- Expect the output device match (`[audio] output_device`, default `HDMI`) and the input match (`input_device`, default
  `UMIK-1`) to each match exactly one device. If a match is zero or several, change the substring in the config and run
  `init` again.
- Expect the HDMI output to offer at least 8 channels (`output_channels = 8`).

Record: the matched device names with any serial numbers removed, the output channel count, the calibration file's
sensitivity value, and whether the second `init` run left the config alone.

### Step 2: stream open at the configured rate

Run `rew-subopt check` and read only the audio device lines.

- Expect the output and input streams to open at `sample_rate = 48000` with no error from PortAudio. An error that
  mentions the rate or channel count means the ALSA or PortAudio settings do not match the config.

Record: any message that names a rate, channel count, or PortAudio error, verbatim, with the PortAudio version line if
one is printed.

### Step 3: HDMI LFE channel order on the AVR

The default config sends the sub sweep to HDMI channel 4 (`sub_channel = 4`) and the timing click to channel 1 (front
left). Many AVRs use front left, front right, centre, LFE, which puts LFE at channel 4, but check yours.

Run `rew-subopt level --seconds 10` and listen with the AVR's usual speaker layout. Pink noise must come only from the
subwoofer. The click must come only from the front left speaker.

- If the noise comes from a main speaker or the click from another speaker, change `sub_channel` or
  `reference_channel` (both 1-based) and repeat this step.
- Check the AVR's own setup page for the HDMI channel order it uses. If it differs from the default, record the order,
  because the default LFE index is the claim under test.

Record: the speaker that played the noise, the speaker that played the click, the final `sub_channel` and
`reference_channel` values, and the AVR's channel order.

### Step 4: `check` and the drift test

Run `rew-subopt check` three times with the default 30 s drift test. Then run `rew-subopt check --drift-seconds 60`
once.

- Expect each item to be `ok` or `warn`. A REW warning is acceptable when REW is closed. A miniDSP `fail` is not.
- The drift line reports a value in parts per million (ppm). The tool warns above 100 ppm.
- The three default runs should agree within a few ppm. The 60 s run should give the same value within the same margin.

Record: the three drift values and the 60 s value, the REW state, and the miniDSP line.

### Step 5: `level` and the SPL scale

Run `rew-subopt level`. The tool plays pink noise (10 s) on the subwoofer channel and the click on the reference channel,
then reports each against its green range:

- Pink noise SPL at the mic: 70 to 85 dB.
- Click peak: -40 to -6 dBFS.
- Noise peak at least 6 dB below the clip limit.

Adjust the AVR volume until both readings are `ok`, then run `rew-subopt level --volume "<value>"` with the value you
chose, so the tool records it in the session. Nothing else should change the level.

Then check the SPL scale. Put a calibrator on the mic, or use REW's SPL meter at the same spot with the same noise.
The two readings should agree within 2 dB. If you have no calibrator, say so: the SPL scale stays unverified.

Record: the AVR volume you used, both readings, the calibrator or REW reading, and the difference.

---

## Phase 2: the miniDSP, before any measurement

### Step 6: the `minidsp` CLI, read-back, and rejected writes

This step tests the claim that minidsp-rs cannot read the owned settings back. The tool depends on that claim: it keeps
a ledger because the device cannot be read. Confirm it, do not assume it.

1. `minidsp probe`. Expect a line `Found 2x4HD with serial ...`. Record only the product name, never the serial number.
2. `minidsp -o json`. Expect a `master` object with an integer `preset` (0-based) and a `source`. Record the preset and
   source values.
3. `minidsp --help`, then `minidsp output --help` and `minidsp input --help`. List every subcommand that reads state
   rather than writing it. For each one, run it for output 1 and input 1 and record what it prints.

Expected: none of the reads returns output gain, delay, invert, mute, or PEQ values. Only the master status and level
meters come back.

- If any read returns one of those per-output or per-input values, the claim is wrong. Stop the validation run and
  open an issue before going on. The ledger design may need to change, and apply must not run on a claim that is false.
- If none does, the claim holds. Record the minidsp-rs version (`minidsp --version`) and the help text you checked.

Also check that a rejected write fails loudly. Run `minidsp output 0 gain -- -200`. The device must refuse it and the
CLI must exit non-zero (`echo $?`). Do not test a positive gain: nothing above 0 dB is ever sent.

Record: the probe line (product name only), the preset and source, the list of read subcommands and what each returned,
the minidsp-rs version, and the exit status of the `-200` write.

### Step 7: first-use record of the device state

Before the tool can measure or apply, it needs a record of what the miniDSP holds. Without one, `measure` and `apply`
refuse, and `check` reports the miniDSP as `fail` with the reason.

1. In the miniDSP plugin, set every owned setting to neutral: gain 0 dB, delay 0 ms, invert off, mute off, and every
   PEQ band on each sub output and on the input bypassed. Plugin settings you do not own (routing, crossovers,
   compressors, input gain, master volume, master mute, source, preset) must stay as they are.
2. Run `rew-subopt restore --record-only neutral`. Expect it to say it recorded the state and wrote nothing.
3. Check that `~/.local/share/rew-subopt/minidsp_state.json` now exists.
4. Run `rew-subopt check`. The miniDSP line must be `ok`.

Then check the refusal path. Move the ledger file aside (`mv minidsp_state.json minidsp_state.json.aside`), run
`rew-subopt check`, and record its miniDSP line. Expect `fail` naming the missing record and the
`--record-only` command. Move the file back and run `check` again.

Record: the plugin values you set, the ledger path, the `check` miniDSP line with the ledger present and absent.

### Step 8: isolation, restore on Ctrl-C, and restoring a backup

The measurement puts the miniDSP into neutral for each capture, mutes the other sub while one sub plays, and restores
the owned settings at the end, even after an error. A backup file only exists after the first write, so this step is
the first place to test `restore` against a real backup.

1. Run `rew-subopt measure --seats 1`. Watch the plugin while the first sub's capture runs. Only the sub being measured
   should be unmuted; the other sub must show muted. Record which outputs are muted in each capture.
2. On the next run, press Ctrl-C during the first capture.
   - Expect the tool to print `Stopped. The miniDSP is back as it was`.
   - Expect the plugin to show the same owned values it showed before the run (step 7's neutral values), with both subs
     unmuted.
   - Expect a backup file in `sessions/<session>/dsp_backups/`.
3. Run `rew-subopt restore <that backup file> --yes`. The device is already neutral, so expect
   `The miniDSP already holds these settings`.
4. Run `rew-subopt check` and confirm the miniDSP line is still `ok`.

Record: the mute pattern in each capture, the message on Ctrl-C, whether the plugin matched the pre-run values, the backup
file's name, the `restore` message, and the check line.

---

## Phase 3: measurement (writes neutral during captures, always restores)

### Step 9: timing reference robustness

Move nothing between the two runs. Run `rew-subopt round new "Timing repeat A"`, then `rew-subopt measure --round <N>`
for one seat. Then create `Timing repeat B` and measure one seat again the same way.

- Compare the per-sub timing the tool prints for both runs. The reference click's timing should agree within the repeat
  tolerance (`repeat_timing_ms = 0.1`).
- Any `CaptureRejected` message is a finding. Record the message verbatim.

Record: the two timing values for each sub, the difference, and any rejection text.

### Step 10: full measurement, all seats

Run `rew-subopt measure` for every seat in your seat list, moving the mic when the tool asks. Note how long each step
takes: the neutral write, each mute change, and the restore.

- Expect every seat to finish with a `Round N: ... seat(s) measured. The miniDSP is back as it was.` line.
- Count the capture rejections and their messages. A rejection for ambiguity can mean early reflections tripped the 6 dB
  check; record that as a finding, not a bug.
- Check whether the sweep starts cleanly after each mute change. If the first 100 ms of a sweep sounds clipped or
  stepped, record it. The tool adds no settle time, so this is the test.
- If the tool prints the sweep SNR for each capture, record the values.

Record: seats measured, rejections and their messages, per-seat wall time with the breakdown, SNR values if printed, and
any clipping or stepping you heard.

### Step 11: the impulse-response window and the noise floor

Open one impulse response for each sub in REW (step 20 covers the import). Check the window the tool keeps: 100 ms
before the peak and 500 ms after it. Check that the noise floor window ends before the earliest sweep arrival.

- The response should decay inside the 500 ms window with no truncation visible in REW's impulse view.
- Compare the window with REW's sub measurement window. If REW shows more usable tail, record how much.

Record: the peak time, how much tail is cut, and whether the early reflections of the main speakers fall inside the
100 ms pre-peak window.

### Step 12: microphone repeatability above 80 Hz

The repeat takes and the mic placement decide how far the verify limits can be trusted above about 80 Hz. Use the two
rounds from step 9 and compare them in REW.

- Compare the magnitude of the same sub at the same seat in both rounds (the tool's `repeat_magnitude_db` tolerance is
  0.5 dB).
- Note the magnitude difference by band: below 80 Hz, and from 80 Hz to 250 Hz.

Record: the magnitude difference by band, and whether any band exceeds 2 dB.

---

## Phase 4: optimize, apply, and verify (writes the miniDSP)

Do not start this phase until steps 6 to 8 passed.

### Step 13: `optimize`

Run `rew-subopt optimize --round <N>`. Read the summary, then open the plots it writes.

- Expect the summary to list per-seat deviation from the house curve and the Dirac hand-off note.
- Time the run. The design expects about 10 to 15 s for two subs on simulated data; real data may take longer. Record
  the time and the `[optimize] solver_popsize` and `solver_maxiter` in use.
- Run `rew-subopt optimize --round <N>` a second time. The `result.json` must be identical: the tool stores a hash of the
  inputs and reports a rerun as identical.

Record: the runtime, the plot paths, the per-seat deviation values, and whether the rerun was identical.

### Step 14: `DeviceLimits` against the 2x4 HD

The tool's defaults for the device limits are unverified: max delay 20 ms, delay step one sample at 96 kHz, gain step
0.1 dB, gain range from -127 to +12 dB (with gains kept at or below 0 by the optimizer), Q from 0.4 to 128, frequency
from 10 Hz to 20 kHz, and 10 PEQ bands per output and 10 on the input.

Compare these with the plugin:

- Set one output's gain to -3.04 dB in the plugin and see what it stores. The stored value should be -3.0 dB. Then set
  it back to 0 dB.
- Check the plugin's maximum output delay, its PEQ Q range, and its PEQ frequency range.
- Count the PEQ bands on one output and on the input.

Any difference from the defaults is a finding. The tool refuses an apply whose device limits changed since the round
was optimized, so record the difference and stop before step 15. Do not edit the defaults to make the device match
without opening an issue.

Record: each limit as the plugin shows it, and whether each matches the default.

### Step 15: the apply diff, the write, and the read-back

1. Run `rew-subopt apply --round <N>` without `--yes`. Read the diff. Answer `n` at the prompt. Confirm nothing changed
   in the plugin.
2. Run it again and answer `y`.
3. Expect a backup file in `dsp_backups/` before the first write, and a line in `dsp_writes.jsonl` for the write.
4. Expect the read-back check to pass. Note that the read-back compares the tool's ledger with what it sent. It does not
   read the device.
5. Check the plugin. It must show the values the diff listed, on both subs and on the input PEQ. This checks the other
   half of the claim: that CLI writes land in the active preset and show in the plugin.
6. Time the write. Record how long the batch took (the CLI allows 15 s plus 1 s per command).

Record: the diff lines, the backup name, the time, the plugin values you compared, and any mismatch between the plugin
and the diff.

### Step 16: restore the pre-apply backup, then apply again

1. Run `rew-subopt restore <pre-apply backup>`. Read the diff. Confirm it.
2. Check the plugin. It must show the pre-apply values again.
3. Run `rew-subopt apply --round <N> --yes` again to put the round back.

Record: the restore diff, the plugin values after the restore, and the plugin values after the second apply.

### Step 17: a plugin edit the tool cannot see

After the apply, change one value in the plugin by hand (for example, Sub B gain by -1 dB). Then run
`rew-subopt apply --round <N>` and read the proposal.

- The tool works from its ledger, so it should show no change for that setting, even though the device differs.
- Record what it showed. This confirms the staleness the design accepts. Put the plugin value back afterwards and
  confirm the plugin matches the diff again.

Record: the proposal output and the value you changed and restored.

### Step 18: `verify` on an unchanged room

With the round applied and nothing moved, run `rew-subopt verify --round <N>`. Both subs play together at every seat, with
nothing muted and nothing written.

- Expect a pass: median difference within 2 dB and the worst point within 4 dB at every seat.
- On a fail, the tool names the seats and frequencies and prints the restore command. Do not restore by hand until
  you have recorded the failure. The tool never restores by itself.

Record: the median and worst values per seat, the pass or fail, and the frequency ranges of any failure.

### Step 19: the PEQ sign

The biquad coefficients are the RBJ peaking filter with a1 and a2 negated for the miniDSP's convention. A wrong sign gives a
stable filter that does the opposite of what was intended.

Look at the apply diff for a round with a boost band. Note its centre frequency. After the apply, the verify's measured
response at that frequency must go up, not down, compared with the prediction. If the response moves the other way, the
sign is wrong: stop, and record which band and by how much.

Record: the band (frequency, gain, Q), the predicted change, and the measured change at that frequency.

---

## Phase 5: REW, Dirac, and the MCP server

### Step 20: REW imports

With REW running and its API enabled, run `rew-subopt measure --round <N>` on a round you have not measured before, then
open REW.

- Expect each measurement named `R<n> S<seat> sub<label>`, grouped under a round group named `R<n>`.
- Expect the predicted response from `optimize` named `R<n> S<seat> predicted`, in the same round group.
- Expect the impulse responses to sit at the reference-relative start time the tool gives them. Check that the peak
  lines up with the reference, not at zero.
- Note how long each import takes. The client gives up on a blocking import after 10 s; a long import that times out is
  a finding.

Then close REW and run `rew-subopt check`. The REW line must be a warning, and `measure` must still run with its REW pushes
skipped and a warning printed.

Record: the names and groups as REW shows them, the peak position, the import times, and the REW-closed behaviour.

### Step 21: the Dirac hand-off (experimental)

The export is marked experimental until its import works in Dirac. Export the house curve with
`rew-subopt export-target --curve harman <file>`. Import it into Dirac's target curve editor.

- Record whether Dirac accepts the file, the frequency and dB values it shows after the import, and whether the curve
  matches the shape the tool wrote.
- If Dirac rejects the file or reads the units differently, record the exact error and the units Dirac expects. The
  export stays marked experimental until this step passes, so do not remove that label from the README.

Record: Dirac's version, whether it imported, and the values it shows against the file.

### Step 22: audio under load and a stream glitch

1. Run `rew-subopt measure` while the CPU is loaded by another job on the other cores. Record any underrun or overflow
   messages the tool prints.
2. In a later seat, unplug the UMIK-1 during one capture. Expect the run to stop with an audio error, and the miniDSP to
   come back to its pre-run state (check the plugin, as in step 8).

Record: the underrun or overflow messages, the error text, and the plugin state after the unplug.

### Step 23: the MCP server with a real client

Connect a real MCP client (Claude Desktop or Claude Code) to `mcp-server-rew` as the README describes. Then:

1. Call `status`. Compare its audio device list and its miniDSP answer with the CLI's.
2. Call `measure_seat` for one seat. Time the call. Record whether the client waited the whole time or gave up.
3. Check how the client shows the `next` prompt the tool returns.

Record: the client name and version, the `status` answer, the `measure_seat` duration, and whether the client timed out.

---

## Claims covered by these steps

Each item below came from an earlier PR's "Unverified on hardware" section. The step column says where it is checked.

| Claim or unknown | From | Step |
| --- | --- | --- |
| HDMI LFE channel order on a real AVR | #20, #25 | 3 |
| PortAudio callback status under load; `check_*_settings` against ALSA; the real `sounddevice` wrapper | #20 | 2, 22 |
| Latency and start offset between HDMI and USB clocks; the 100 ppm drift threshold; the drift test length | #20, #22, #25 | 4 |
| Pink noise and click reach only the sub pre-out and the mic at the green ranges; the SPL scale against a calibrator | #25, #22 | 3, 5 |
| `init` device matching and the cal file | #20 | 1 |
| Click shape, length, and the 1.5 ms ambiguity exclusion; early reflections tripping the 6 dB check | #22 | 10 |
| The SNR noise window and the 500 ms gap | #22 | 10 |
| The 100 ms pre-peak and 500 ms post-peak IR window against REW's sub window | #22 | 11 |
| The repeat-take tolerances and mic placement repeatability | #32 | 9, 12 |
| A stream glitch mid-seat restores as cleanly as the interrupt path | #25 | 22 |
| Mute changes need no settle time before the sweep | #25 | 10 |
| Real miniDSP timing for the neutral write, mute changes, and restore | #25 | 8, 10 |
| miniDSP command shapes, `--` before negative and positive values, `-f -` from stdin | #23, #32 | 6, 15 |
| NAK exit codes from the CLI | #23, #32 | 6 |
| `minidsp -o json` includes `master.preset` and `master.source` on the 2x4 HD | #23, #32 | 6 |
| `minidsp probe` line format and the `2x4HD` product name | #23 | 6 |
| PEQ coefficient order and signs (a1 and a2 negated) | #23, #32, #21 | 19 |
| PEQ index 0 is the first band the plugin shows | #23 | 14, 19 |
| Output gain step 0.1 dB; delay cap of 20 ms; device gain and delay ranges | #23, #21 | 14 |
| RBJ biquads match at 96 kHz; default `DeviceLimits` match the device | #21, #26 | 14, 18 |
| CLI writes land in the active preset and show in the plugin (the claim in #23 is that they do not) | #23, #32 | 15 |
| The ledger goes stale after a plugin change, and the read-back checks only what was sent | #23, #32 | 15, 17 |
| The claim that minidsp-rs cannot read per-output settings back | #23 | 6 |
| A 68-command batch over USB and the 15 s plus 1 s per command timeout | #23 | 15 |
| The first-use record and the refusal without it | #23 | 7 |
| The `apply` diff, backed-up write, read-back, and restore path | #32 | 8, 15, 16 |
| `verify` on an unchanged room passes within 2 dB median and 4 dB worst point | #32, #26 | 18 |
| Predicted and measured responses agree after quantization | #26, #32 | 18 |
| The efficiency allowance (1 dB) and weight on real layouts | #31 | 18 |
| Default solver runtime on real data | #26 | 13 |
| `optimize` plots on a real measurement | #30 | 13 |
| REW import of predictions and house curve: names, groups, payload, ppo | #30, #19 | 20 |
| The REW API payload fields, `startTime` units, the `phase` field, the blocking timeout, import size, and group calls | #19 | 20 |
| The derived file layout as the measure step writes it | #30 | 10, 20 |
| Dirac's target curve import format (export is experimental) | #21 | 21 |
| `status` with PortAudio and a real device list | #33 | 23 |
| How a real client renders `next` prompts and handles a long `measure_seat` call | #33 | 23 |
| `measure` and `verify` against a real AVR and mic (the one-seat-at-a-time flow) | #33 | 10, 18, 23 |

If a step reveals a missing CLI flag or a wrong message, record it in the notes and open an issue. Do not change code
as part of the validation run.
