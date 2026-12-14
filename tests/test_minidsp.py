from __future__ import annotations

import cmath
import json
import math
import os
import re
import signal
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from fake_minidsp import FakeDevice
from rew_subopt.config import parse_config
from rew_subopt.dsp.base import DeviceLimits, DspState, OutputSettings, PeqBand, neutral
from rew_subopt.dsp.minidsp import (
    DspStateUnknown,
    MinidspBackend,
    backup,
    describe_diff,
    load_backup,
    muted_except,
    neutral_for_measurement,
    peaking_coefficients,
    record_current_state,
    restore,
)
from rew_subopt.errors import DspError

LIMITS = DeviceLimits()


@pytest.fixture
def fake(tmp_path: Path) -> FakeDevice:
    return FakeDevice(tmp_path)


def make_backend(fake: FakeDevice, tmp_path: Path, outputs: dict[str, int] | None = None) -> MinidspBackend:
    return MinidspBackend(
        outputs=outputs or {"A": 1, "B": 2},
        backup_dir=tmp_path / "dsp_backups",
        binary=str(fake.binary),
        input_number=1,
        ledger_path=tmp_path / "ledger.json",
        timeout_s=10,
    )


@pytest.fixture
def backend(fake: FakeDevice, tmp_path: Path) -> MinidspBackend:
    """A backend with a recorded neutral state, as after `restore --record-only neutral`."""
    b = make_backend(fake, tmp_path)
    record_current_state(b, neutral(b.labels, LIMITS))
    fake.clear_log()
    return b


def tuned() -> DspState:
    return DspState(
        outputs={
            "A": OutputSettings(-3.0, 2.5, False, False, (PeqBand(45.0, 4.0, -6.0), PeqBand(80.0, 2.0, 2.0))),
            "B": OutputSettings(-1.5, 0.0, True, False, (PeqBand(60.0, 5.0, -4.0),)),
        },
        input_peq=(PeqBand(35.0, 3.0, -2.5),),
    )


def owned_argv(a: Sequence[str], outputs: set[str], inp: str) -> bool:
    """Every command the backend may send: status, probe, and owned settings on owned channels."""
    num = r"-?\d+(\.\d+)?(e[-+]?\d+)?"
    s = " ".join(a)
    if list(a) in (["-o", "json"], ["probe"], ["-f", "-"]):
        return True
    peq = rf"peq \d (bypass (on|off)|set -- {num} {num} {num} {num} {num})"
    if re.fullmatch(
        rf"output ({'|'.join(outputs)}) (gain -- {num}|delay -- {num}|invert (on|off)|mute (on|off)|{peq})", s
    ):
        return True
    return bool(re.fullmatch(rf"input {inp} {peq}", s))


def ledger(tmp_path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((tmp_path / "ledger.json").read_text())
    return data


# --- argv shapes -----------------------------------------------------------------------------------------------


def test_write_sends_the_documented_argv_shapes(backend: MinidspBackend, fake: FakeDevice) -> None:
    backend.write_owned(tuned())
    w = fake.writes()
    assert ["output", "0", "gain", "--", "-3"] in w
    assert ["output", "0", "delay", "--", "2.500000"] in w
    assert ["output", "0", "invert", "off"] in w
    assert ["output", "1", "invert", "on"] in w
    assert ["output", "1", "gain", "--", "-1.5"] in w
    assert ["output", "0", "mute", "off"] in w and ["output", "1", "mute", "off"] in w
    sets = [a for a in w if a[:4] == ["output", "0", "peq", "0"] and a[4] == "set"]
    assert len(sets) == 1 and sets[0][5] == "--" and len(sets[0]) == 11
    assert w.index(sets[0]) < w.index(["output", "0", "peq", "0", "bypass", "off"])
    assert ["input", "0", "peq", "0", "bypass", "off"] in w
    # Every output and input command is whole and owned; status/probe use the documented global flags.
    assert all(owned_argv(a, {"0", "1"}, "0") for a in fake.log())
    assert ["-o", "json"] in fake.log() and ["probe"] in fake.log()


def test_device_state_matches_what_was_written(backend: MinidspBackend, fake: FakeDevice) -> None:
    backend.write_owned(tuned())
    st = fake.load()
    a, b = st["outputs"][0], st["outputs"][1]
    assert (a["gain"], a["delay_ms"], a["invert"], a["mute"]) == (-3.0, 2.5, False, False)
    assert (b["gain"], b["invert"]) == (-1.5, True)
    want = peaking_coefficients(PeqBand(45.0, 4.0, -6.0), 96000)
    assert a["peq"][0]["coeffs"] == pytest.approx(list(want), rel=1e-8)
    assert a["peq"][0]["bypass"] is False


def test_mute_on_goes_first_and_unmute_goes_last(backend: MinidspBackend, fake: FakeDevice) -> None:
    s = tuned()
    s = DspState({"A": OutputSettings(mute=True), "B": s.outputs["B"]}, s.input_peq)
    backend.write_owned(s)
    a_cmds = [w for w in fake.writes() if w[:2] == ["output", "0"]]
    b_cmds = [w for w in fake.writes() if w[:2] == ["output", "1"]]
    assert a_cmds[0] == ["output", "0", "mute", "on"]
    assert b_cmds[-1] == ["output", "1", "mute", "off"]


# --- backups ---------------------------------------------------------------------------------------------------


def test_backup_always_precedes_the_first_write(
    backend: MinidspBackend, fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, int]] = []
    real = backend._invoke

    def spy(args: Sequence[str], stdin: str | None = None, timeout_s: float | None = None) -> str:
        if list(args) == ["-f", "-"]:
            seen.append((stdin or "", len(list((tmp_path / "dsp_backups").glob("*.json")))))
        return real(args, stdin, timeout_s)

    monkeypatch.setattr(backend, "_invoke", spy)
    backend.write_owned(tuned())
    backend.set_mute("A", True)
    assert [n for _, n in seen] == [1, 2]  # each write had its own backup on disk before anything was sent
    assert seen[1][0] == "output 0 mute on\n"


def test_backup_holds_the_state_before_the_write(backend: MinidspBackend, tmp_path: Path) -> None:
    first = backend.write_owned(tuned())
    second = backend.write_owned(neutral(backend.labels, LIMITS))
    assert load_backup(first).state == neutral(backend.labels, LIMITS)
    assert load_backup(second).state == backend.prepare(tuned())
    b = load_backup(second)
    assert (b.preset, b.outputs, b.input, b.uncertain) == (0, {"A": 1, "B": 2}, 1, False)
    assert first.parent == tmp_path / "dsp_backups" and re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z(-\d+)?\.json", first.name)


def test_backup_to_an_explicit_directory_never_overwrites(backend: MinidspBackend, tmp_path: Path) -> None:
    d = tmp_path / "sessions" / "s1" / "dsp_backups"
    paths = {backup(backend, d) for _ in range(3)}
    assert len(paths) == 3 and all(p.parent == d for p in paths)


def test_write_is_structurally_impossible_without_a_backup(backend: MinidspBackend, fake: FakeDevice) -> None:
    with pytest.raises(DspError, match="without a saved backup"):
        backend._write([["output", "0", "mute", "on"]])
    assert fake.writes() == []


def test_no_record_means_no_write_and_no_backup(fake: FakeDevice, tmp_path: Path) -> None:
    b = make_backend(fake, tmp_path)
    with pytest.raises(DspStateUnknown, match="record-only"):
        b.write_owned(tuned())
    with pytest.raises(DspStateUnknown):
        b.read_state()
    assert fake.writes() == []
    assert not (tmp_path / "dsp_backups").exists()


def test_owned_check_refuses_everything_else(backend: MinidspBackend) -> None:
    for bad in (
        ["gain", "--", "-10"],
        ["mute", "on"],
        ["config", "1"],
        ["source", "usb"],
        ["output", "2", "gain", "--", "-3"],  # output 3 is not a configured sub
        ["output", "0", "crossover", "0", "all", "bypass", "on"],
        ["output", "0", "compressor", "-b", "on"],
        ["output", "0", "fir", "bypass", "on"],
        ["output", "0", "peq", "all", "bypass", "on"],
        ["output", "0", "peq", "10", "bypass", "on"],
        ["output", "0", "gain", "-3"],
        ["input", "0", "gain", "--", "-3"],
        ["input", "0", "routing", "0", "enable", "off"],
        ["input", "1", "peq", "0", "bypass", "on"],  # input 2 is not the configured input
    ):
        with pytest.raises(DspError, match="does not own"):
            backend._check_owned(bad)


def test_a_non_owned_command_in_a_write_stops_it_before_anything_happens(
    backend: MinidspBackend, fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = backend._commands
    monkeypatch.setattr(
        backend, "_commands", lambda s: [*real(s), ["output", "0", "crossover", "0", "all", "bypass", "on"]]
    )
    with pytest.raises(DspError, match="does not own"):
        backend.write_owned(tuned())
    assert fake.writes() == []
    assert not (tmp_path / "dsp_backups").exists()
    assert ledger(tmp_path)["uncertain"] is False


# --- read-back and failures ------------------------------------------------------------------------------------


def test_master_status_changing_during_a_write_raises_and_leaves_the_record_uncertain(
    backend: MinidspBackend, fake: FakeDevice
) -> None:
    fake.set(after_write_master={"source": "Usb"})
    with pytest.raises(DspError, match="source changed during the write"):
        backend.write_owned(tuned())
    fake.set(after_write_master=None)
    fake.set(master={**fake.load()["master"], "source": "Toslink"})
    with pytest.raises(DspStateUnknown, match="did not finish"):
        backend.read_state()


def test_failed_command_names_the_backup_and_restore_recovers(
    backend: MinidspBackend, fake: FakeDevice, tmp_path: Path
) -> None:
    before = backend.read_state()
    fake.set(fail_on="output 1 delay")
    with pytest.raises(DspError, match=r"part-written; the state before is in .*dsp_backups") as e:
        backend.write_owned(tuned())
    assert "did not acknowledge" in str(e.value)
    assert ledger(tmp_path)["uncertain"] is True
    fake.set(fail_on=None)
    taken = sorted((tmp_path / "dsp_backups").glob("*.json"))
    assert len(taken) == 1 and load_backup(taken[0]).state == before
    new = restore(backend, taken[0])
    assert load_backup(new).uncertain is True  # the backup of the part-written device says so
    assert load_backup(new).pending == backend.prepare(tuned())
    assert backend.read_state() == before
    assert fake.load()["outputs"][0]["gain"] == 0.0


def test_timeout_is_a_dsp_error(backend: MinidspBackend, fake: FakeDevice) -> None:
    backend.timeout_s = 0.5
    fake.set(hang_on="probe")
    with pytest.raises(DspError, match="did not finish within"):
        backend.read_limits()


def test_missing_binary_is_a_dsp_error(tmp_path: Path) -> None:
    b = MinidspBackend(outputs={"A": 1}, backup_dir=tmp_path, binary=str(tmp_path / "nope"), ledger_path=tmp_path / "l")
    with pytest.raises(DspError, match="was not found"):
        b.read_state()


@pytest.mark.parametrize(
    ("devices", "message"),
    [([], "No devices found"), (["2x4HD", "2x4HD"], "2 miniDSP devices"), (["Flex"], "'Flex'")],
)
def test_probe_refuses_the_wrong_device(
    backend: MinidspBackend, fake: FakeDevice, devices: list[str], message: str
) -> None:
    fake.set(devices=devices)
    with pytest.raises(DspError, match=message):
        backend.write_owned(tuned())
    assert fake.writes() == []


def test_another_preset_is_unknown(backend: MinidspBackend, fake: FakeDevice) -> None:
    fake.set(master={**fake.load()["master"], "preset": 2})
    with pytest.raises(DspStateUnknown, match="preset 3"):
        backend.read_state()
    with pytest.raises(DspStateUnknown):
        backend.write_owned(tuned())
    assert fake.writes() == []


def test_a_changed_output_mapping_is_unknown(fake: FakeDevice, tmp_path: Path, backend: MinidspBackend) -> None:
    other = make_backend(fake, tmp_path, {"A": 1, "B": 3})
    with pytest.raises(DspStateUnknown, match="config"):
        other.read_state()


def test_read_limits_come_from_configuration(backend: MinidspBackend) -> None:
    assert backend.read_limits() == DeviceLimits()


# --- validation and quantization -------------------------------------------------------------------------------


def test_prepare_quantizes_to_the_device(backend: MinidspBackend) -> None:
    s = DspState({"A": OutputSettings(-3.04, 1.0, False, False), "B": OutputSettings(-0.0, 0.004)})
    p = backend.prepare(s)
    assert p.outputs["A"].gain_db == -3.0
    assert p.outputs["A"].delay_ms == pytest.approx(96 / 96)
    assert p.outputs["B"].delay_ms == 0.0 and math.copysign(1, p.outputs["B"].gain_db) == 1
    assert len(p.outputs["A"].peq) == LIMITS.peq_bands_per_output and all(b.bypass for b in p.outputs["A"].peq)
    assert len(p.input_peq) == LIMITS.input_peq_bands
    s2 = DspState({"A": OutputSettings(delay_ms=1.0 + 0.4 / 96), "B": OutputSettings()})
    assert backend.prepare(s2).outputs["A"].delay_ms == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (DspState({"A": OutputSettings(gain_db=0.5), "B": OutputSettings()}), "gain"),
        (DspState({"A": OutputSettings(delay_ms=25.0), "B": OutputSettings()}), "delay"),
        (DspState({"A": OutputSettings(delay_ms=-1.0), "B": OutputSettings()}), "delay"),
        (DspState({"A": OutputSettings(gain_db=math.nan), "B": OutputSettings()}), "gain"),
        (DspState({"A": OutputSettings()}), "subs"),
        (DspState({"A": OutputSettings(peq=(PeqBand(5.0, 1.0, -3.0),)), "B": OutputSettings()}), "Hz"),
        (DspState({"A": OutputSettings(peq=(PeqBand(50.0, 0.1, -3.0),)), "B": OutputSettings()}), "Q"),
        (DspState({"A": OutputSettings(peq=(PeqBand(50.0, 1.0, -3.0),) * 11), "B": OutputSettings()}), "11 bands"),
    ],
)
def test_prepare_refuses_what_the_device_cannot_hold(
    backend: MinidspBackend, fake: FakeDevice, state: DspState, message: str
) -> None:
    with pytest.raises(DspError, match=message):
        backend.write_owned(state)
    assert fake.writes() == []


# --- unused PEQ slots ------------------------------------------------------------------------------------------


def test_unused_peq_slots_are_bypassed(backend: MinidspBackend, fake: FakeDevice) -> None:
    # Something from an earlier run (or the plugin) is active in slot 6 of output 1 and slot 9 of the input.
    st = fake.load()
    st["outputs"][0]["peq"][5] = {"coeffs": [1.1, -1.9, 0.9, 1.9, -0.9], "bypass": False}
    st["inputs"][0]["peq"][8] = {"coeffs": [1.1, -1.9, 0.9, 1.9, -0.9], "bypass": False}
    fake.save(st)
    backend.write_owned(tuned())
    st = fake.load()
    a = st["outputs"][0]["peq"]
    assert [p["bypass"] for p in a] == [False, False] + [True] * 8
    assert [p["bypass"] for p in st["outputs"][1]["peq"]] == [False] + [True] * 9
    assert [p["bypass"] for p in st["inputs"][0]["peq"]] == [False] + [True] * 9
    assert backend.read_state() == backend.prepare(tuned())


# --- mute guard ------------------------------------------------------------------------------------------------


def three_subs(fake: FakeDevice, tmp_path: Path) -> MinidspBackend:
    b = make_backend(fake, tmp_path, {"A": 1, "B": 2, "C": 3})
    s = neutral(b.labels, LIMITS)
    s = DspState({**s.outputs, "C": OutputSettings(mute=True, peq=s.outputs["C"].peq)}, s.input_peq)
    record_current_state(b, s)
    st = fake.load()
    st["outputs"][2]["mute"] = True
    fake.save(st)
    return b


def mutes(fake: FakeDevice) -> list[bool]:
    return [o["mute"] for o in fake.load()["outputs"]]


def test_mute_guard_mutes_others_and_restores_on_normal_exit(fake: FakeDevice, tmp_path: Path) -> None:
    b = three_subs(fake, tmp_path)
    with muted_except(b, "B"):
        assert mutes(fake)[:3] == [True, False, True]
        assert {k: o.mute for k, o in b.read_state().outputs.items()} == {"A": True, "B": False, "C": True}
    assert mutes(fake) == [False, False, True, False]
    assert {k: o.mute for k, o in b.read_state().outputs.items()} == {"A": False, "B": False, "C": True}


def test_mute_guard_restores_on_exception(fake: FakeDevice, tmp_path: Path) -> None:
    b = three_subs(fake, tmp_path)
    with pytest.raises(RuntimeError, match="capture failed"), muted_except(b, "A"):
        assert mutes(fake)[:3] == [False, True, True]
        raise RuntimeError("capture failed")
    assert mutes(fake) == [False, False, True, False]


def test_mute_guard_restores_on_keyboard_interrupt(fake: FakeDevice, tmp_path: Path) -> None:
    b = three_subs(fake, tmp_path)
    with pytest.raises(KeyboardInterrupt), muted_except(b, "C"):
        assert mutes(fake)[:3] == [True, True, False]
        raise KeyboardInterrupt
    assert mutes(fake) == [False, False, True, False]
    assert b.read_state().outputs["C"].mute is True


def test_mute_guard_restores_when_entry_fails_part_way(fake: FakeDevice, tmp_path: Path) -> None:
    b = three_subs(fake, tmp_path)
    fake.set(fail_on="output 1 mute on")  # keeping C: A is muted, then muting B fails
    with pytest.raises(DspError), muted_except(b, "C"):
        pytest.fail("the block must not run")
    fake.set(fail_on=None)
    assert mutes(fake) == [False, False, True, False]


def test_mute_guard_restore_failure_does_not_hide_the_original_error(fake: FakeDevice, tmp_path: Path) -> None:
    b = three_subs(fake, tmp_path)
    with pytest.raises(RuntimeError) as e, muted_except(b, "A"):
        fake.set(fail_on="mute off")
        raise RuntimeError("capture failed")
    assert any("restoring the miniDSP also failed" in n for n in getattr(e.value, "__notes__", []))


def test_mute_guard_sends_only_mute_commands(fake: FakeDevice, tmp_path: Path) -> None:
    b = three_subs(fake, tmp_path)
    fake.clear_log()
    with muted_except(b, "B"):
        pass
    assert {w[2] for w in fake.writes()} == {"mute"}


def test_ctrl_c_during_a_write_waits_for_the_write_to_finish(
    backend: MinidspBackend, fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = backend._invoke

    def interrupting(args: Sequence[str], stdin: str | None = None, timeout_s: float | None = None) -> str:
        if list(args) == ["-f", "-"]:
            os.kill(os.getpid(), signal.SIGINT)
        return real(args, stdin, timeout_s)

    monkeypatch.setattr(backend, "_invoke", interrupting)
    with pytest.raises(KeyboardInterrupt):
        backend.write_owned(tuned())
    assert len(fake.writes()) == len(backend._commands(backend.prepare(tuned())))
    assert ledger(tmp_path)["uncertain"] is False
    assert backend.read_state() == backend.prepare(tuned())


# --- neutral for measurement -----------------------------------------------------------------------------------


def test_neutral_context_sets_neutral_and_restores(backend: MinidspBackend, fake: FakeDevice, tmp_path: Path) -> None:
    backend.write_owned(tuned())
    tuned_device = fake.load()["outputs"][:2]
    d = tmp_path / "sessions" / "s1" / "dsp_backups"
    with neutral_for_measurement(backend, d) as point:
        assert point.parent == d and load_backup(point).state == backend.prepare(tuned())
        assert backend.read_state() == neutral(backend.labels, LIMITS)
        o = fake.load()["outputs"][0]
        assert (o["gain"], o["delay_ms"], o["invert"]) == (0.0, 0.0, False)
        assert all(p["bypass"] for p in o["peq"])
    assert backend.read_state() == backend.prepare(tuned())
    assert fake.load()["outputs"][:2] == tuned_device


def test_neutral_context_restores_the_backup_when_interrupted(backend: MinidspBackend, fake: FakeDevice) -> None:
    backend.write_owned(tuned())
    tuned_device = fake.load()["outputs"][:2]
    with pytest.raises(KeyboardInterrupt), neutral_for_measurement(backend, backend.backup_dir):
        raise KeyboardInterrupt
    assert fake.load()["outputs"][:2] == tuned_device
    assert backend.read_state() == backend.prepare(tuned())


def test_neutral_context_restores_when_the_neutral_write_fails(backend: MinidspBackend, fake: FakeDevice) -> None:
    backend.write_owned(tuned())
    tuned_device = fake.load()["outputs"][:2]
    fake.set(fail_on="output 1 gain")  # sub A went neutral, sub B's write fails
    with pytest.raises(DspError), neutral_for_measurement(backend, backend.backup_dir):
        pytest.fail("the block must not run")
    # The restore on exit failed too (sub B's gain still fails); the restore point is still there to use.
    fake.set(fail_on=None)
    taken = sorted(backend.backup_dir.glob("*.json"))
    restore(backend, taken[1])  # the restore point the context took
    assert fake.load()["outputs"][:2] == tuned_device


def test_neutral_context_restores_after_a_part_written_neutral(backend: MinidspBackend, fake: FakeDevice) -> None:
    backend.write_owned(tuned())
    tuned_device = fake.load()["outputs"][:2]
    fake.set(fail_on="output 1 gain -- 0")  # sub B's neutral gain fails; the restore (-1.5 dB) goes through
    with pytest.raises(DspError), neutral_for_measurement(backend, backend.backup_dir):
        pytest.fail("the block must not run")
    fake.set(fail_on=None)
    assert fake.load()["outputs"][:2] == tuned_device
    assert backend.read_state() == backend.prepare(tuned())


# --- non-owned settings ----------------------------------------------------------------------------------------


def test_a_whole_workflow_never_sends_a_non_owned_command(
    backend: MinidspBackend, fake: FakeDevice, tmp_path: Path
) -> None:
    initial = fake.load()
    point = backend.write_owned(tuned())
    with neutral_for_measurement(backend, tmp_path / "s"), muted_except(backend, "A"):
        pass
    with muted_except(backend, "B"):
        pass
    restore(backend, point)
    assert all(owned_argv(a, {"0", "1"}, "0") for a in fake.log())
    final = fake.load()
    assert final["master"] == initial["master"]
    assert final["outputs"][2:] == initial["outputs"][2:]  # outputs 3 and 4 untouched
    assert final["inputs"][1] == initial["inputs"][1]
    assert final["inputs"][0]["gain"] == initial["inputs"][0]["gain"]
    assert all(o["other"] == [] for o in final["outputs"] + final["inputs"])


# --- helpers ---------------------------------------------------------------------------------------------------


def test_peaking_coefficients_match_the_band() -> None:
    assert peaking_coefficients(PeqBand(50.0, 2.0, 0.0), 96000) == pytest.approx((1, -2, 1, 2, -1), abs=0.01)
    band = PeqBand(50.0, 4.0, -6.0)
    b0, b1, b2, a1, a2 = peaking_coefficients(band, 96000)
    z = cmath.exp(-1j * 2 * math.pi * 50.0 / 96000)
    h = (b0 + b1 * z + b2 * z * z) / (1 - a1 * z - a2 * z * z)  # miniDSP signs: a1, a2 negated
    assert 20 * math.log10(abs(h)) == pytest.approx(-6.0, abs=1e-6)


def test_describe_diff() -> None:
    n = neutral(["A", "B"], LIMITS)
    assert describe_diff(n, n) == []
    t = MinidspBackend(outputs={"A": 1, "B": 2}, backup_dir=Path("x"), ledger_path=Path("l")).prepare(tuned())
    lines = describe_diff(n, t)
    assert "Sub A gain: 0 dB -> -3 dB" in lines
    assert "Sub B invert: off -> on" in lines
    assert "Sub A PEQ 1: bypassed -> 45 Hz, Q 4, -6 dB" in lines
    assert "Input PEQ 1: bypassed -> 35 Hz, Q 3, -2.5 dB" in lines
    unknown = describe_diff(None, t)
    assert "Sub A gain: ? -> -3 dB" in unknown and len(unknown) == 2 * (4 + 10) + 10


def test_load_backup_rejects_bad_files(tmp_path: Path) -> None:
    with pytest.raises(DspError, match="no backup file"):
        load_backup(tmp_path / "missing.json")
    p = tmp_path / "x.json"
    p.write_text("{}")
    with pytest.raises(DspError, match="not a rew-subopt"):
        load_backup(p)
    p.write_text(json.dumps({"format": "rew-subopt-dsp-backup", "version": 1}))
    with pytest.raises(DspError, match="damaged"):
        load_backup(p)


def test_from_config(tmp_path: Path) -> None:
    cfg = parse_config({"dsp": {"minidsp_binary": "/opt/minidsp", "input": 2, "outputs": {"A": 3}}})
    b = MinidspBackend.from_config(cfg, tmp_path, tmp_path / "l")
    assert (b.binary, b.input_number, b.outputs) == ("/opt/minidsp", 2, {"A": 3})


@pytest.mark.parametrize(("outputs", "inp"), [({"A": 5}, 1), ({"A": 1, "B": 1}, 1), ({}, 1), ({"A": 1}, 3)])
def test_constructor_refuses_impossible_channels(outputs: dict[str, int], inp: int, tmp_path: Path) -> None:
    with pytest.raises(DspError):
        MinidspBackend(outputs=outputs, backup_dir=tmp_path, input_number=inp)


def test_config_dsp_keys() -> None:
    from rew_subopt.config import Config
    from rew_subopt.errors import ConfigError

    assert (Config().dsp.minidsp_binary, Config().dsp.input) == ("minidsp", 1)
    with pytest.raises(ConfigError, match="input must be greater than 0"):
        parse_config({"dsp": {"input": 0}})
    with pytest.raises(ConfigError, match="minidsp_binary must be a non-empty string"):
        parse_config({"dsp": {"minidsp_binary": ""}})
