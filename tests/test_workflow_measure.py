"""The measure workflow end to end: a fake room behind a fake AudioIO, the fake `minidsp` CLI, and a fake REW."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import wavfile

from fake_minidsp import FakeDevice
from fake_room import FakeRew, RoomIO, config_toml, make_backend, make_cfg
from rew_subopt import audio, config
from rew_subopt.cal import load_cal
from rew_subopt.cli import main
from rew_subopt.commands import measure as measure_cmd
from rew_subopt.dsp.base import DeviceLimits, DspState, OutputSettings, PeqBand, neutral
from rew_subopt.dsp.minidsp import DspStateUnknown, MinidspBackend, record_current_state
from rew_subopt.errors import CaptureRejected
from rew_subopt.session import Session, SessionError, create_session, open_session
from rew_subopt.workflow.measure import measure_round, measure_seat

CFG = make_cfg()
CAL = load_cal(make_cfg().mic.cal_file)


def tuned() -> DspState:
    """The state the device holds before measuring: A tuned, B muted, a shared PEQ band."""
    n = neutral(["A", "B"], DeviceLimits())
    a = OutputSettings(-3.0, 1.5, False, False, (PeqBand(45.0, 4.0, -6.0),))
    b = OutputSettings(-1.0, 0.0, True, True, n.outputs["B"].peq)
    return DspState({"A": a, "B": b}, (PeqBand(35.0, 3.0, -2.5),))


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture
def fake(tmp_path: Path) -> FakeDevice:
    return FakeDevice(tmp_path)


@pytest.fixture
def session(data: Path) -> Session:
    s = create_session("test", CFG)
    s.new_round("A front left, B rear center")
    s.set_seats(["Seat 1", "Seat 2"])
    return s


@pytest.fixture
def dsp(fake: FakeDevice, tmp_path: Path, session: Session) -> MinidspBackend:
    """A backend whose device holds `tuned()`, written through the backend so the ledger and device agree."""
    b = make_backend(fake, tmp_path, session.dsp_backup_dir())
    record_current_state(b, neutral(b.labels, b.limits))
    b.write_owned(tuned(), tmp_path / "setup_backups")
    fake.clear_log()
    return b


def device_owned(fake: FakeDevice) -> list[dict[str, Any]]:
    """The owned settings of every output on the fake device, and the input PEQ."""
    st = fake.load()
    outs = [{k: o[k] for k in ("gain", "delay_ms", "invert", "mute", "peq")} for o in st["outputs"]]
    return [*outs, {"input_peq": st["inputs"][0]["peq"]}]


def ledger_state(b: MinidspBackend) -> dict[str, Any]:
    return b.read_state().to_dict()


def raw_files(session: Session) -> list[str]:
    return sorted(p.name for p in session.round_dir(1).glob("*.wav"))


# --- one seat ----------------------------------------------------------------------------------------------------


def test_measure_seat_end_to_end(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    before_dev, before_ledger = device_owned(fake), ledger_state(dsp)
    io = RoomIO(fake)
    summary = measure_seat(session, 1, 1, io, dsp, None, cfg=CFG, cal=CAL)

    # Each sub was captured twice, alone: the other output was muted, and the measured sub was unmuted even though
    # it started muted (B).
    assert io.audible == [("A",), ("A",), ("B",), ("B",)]
    assert [s.sub for s in summary.subs] == ["A", "B"]
    for s in summary.subs:
        assert s.takes == (f"seat1_sub{s.sub}_take1.wav", f"seat1_sub{s.sub}_take2.wav")
        assert s.kept == 2 and s.dropped == ()
        assert s.snr_db > 30 and s.reference_margin_db > 20
        assert s.derived == f"seat1_sub{s.sub}.npz"
    # The timing is relative to the reference click, so the stream offset (different every call) cancels.
    diff = summary.sub("B").arrival_ms - summary.sub("A").arrival_ms
    assert diff == pytest.approx(io.delay_ms("B") - io.delay_ms("A"), abs=0.1)

    # The miniDSP is back exactly as it was, on the device and on record.
    assert device_owned(fake) == before_dev
    assert ledger_state(dsp) == before_ledger
    assert Path(summary.dsp_backup).parent == session.dsp_backup_dir()
    assert ("REW not connected" in summary.warnings[0]) and len(summary.warnings) == 1

    # Files: raw WAVs at the capture rate, derived npz with the response on the grid.
    assert raw_files(session) == [f"seat1_sub{s}_take{t}.wav" for s in "AB" for t in (1, 2)]
    fs, wav = wavfile.read(session.round_dir(1) / "seat1_subA_take1.wav")
    assert fs == 16000 and wav.dtype == np.float32 and wav.size > 16000
    with np.load(session.round_dir(1) / "ir" / "seat1_subA.npz") as npz:
        assert set(npz.files) >= {"ir", "ir_start_s", "sample_rate", "frequencies", "response", "takes"}
        assert np.iscomplexobj(npz["response"]) and npz["frequencies"][0] == pytest.approx(20.0)
        assert bool(npz["calibrated"])

    # The summary is plain data: it serializes without arrays.
    text = json.dumps(summary.to_dict())
    assert "seat1_subA_take1.wav" in text and len(text) < 4000


def test_third_take_when_two_disagree(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    io = RoomIO(fake)
    io.extra_delay_ms = {1: 0.5}  # the second take of A arrives 0.5 ms late
    summary = measure_seat(session, 1, 1, io, dsp, None, cfg=CFG, cal=CAL)
    a = summary.sub("A")
    assert a.takes == ("seat1_subA_take1.wav", "seat1_subA_take2.wav", "seat1_subA_take3.wav")
    assert a.dropped == ("seat1_subA_take2.wav",) and a.kept == 2
    assert summary.sub("B").kept == 2 and len(summary.sub("B").takes) == 2
    assert io.audible == [("A",), ("A",), ("A",), ("B",), ("B",)]


def test_capture_rejected_restores_the_minidsp(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    before_dev, before_ledger = device_owned(fake), ledger_state(dsp)
    io = RoomIO(fake)
    io.silent_click_on = {2}  # B's first take has no timing click
    with pytest.raises(CaptureRejected, match="click"):
        measure_seat(session, 1, 1, io, dsp, None, cfg=CFG, cal=CAL)
    assert io.audible == [("A",), ("A",), ("B",)]
    assert device_owned(fake) == before_dev
    assert ledger_state(dsp) == before_ledger
    assert "seat1_subB_take1.wav" in raw_files(session)  # the rejected take is kept for diagnosis
    assert not list((session.round_dir(1) / "ir").glob("*.npz"))


def test_keyboard_interrupt_mid_seat_restores_the_minidsp(
    session: Session, fake: FakeDevice, dsp: MinidspBackend
) -> None:
    before_dev, before_ledger = device_owned(fake), ledger_state(dsp)
    io = RoomIO(fake)
    io.interrupt_on = {3}  # Ctrl-C during B's second take
    with pytest.raises(KeyboardInterrupt):
        measure_seat(session, 1, 1, io, dsp, None, cfg=CFG, cal=CAL)
    assert device_owned(fake) == before_dev
    assert ledger_state(dsp) == before_ledger
    assert raw_files(session) == ["seat1_subA_take1.wav", "seat1_subA_take2.wav", "seat1_subB_take1.wav"]


def test_rew_down_is_a_warning_only(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    rew = FakeRew(down=True)
    summary = measure_seat(session, 1, 1, RoomIO(fake), dsp, rew.client(), cfg=CFG, cal=CAL)
    assert len(summary.subs) == 2
    assert len(summary.warnings) == 1 and "REW API not reachable" in summary.warnings[0]


def test_rew_import_failures_are_warnings(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    rew = FakeRew(fail_imports=True)
    summary = measure_seat(session, 1, 1, RoomIO(fake), dsp, rew.client(), cfg=CFG, cal=CAL)
    assert len(summary.subs) == 2
    assert [w.split(":")[0] for w in summary.warnings] == [
        "REW push skipped (R1 S1 subA)",
        "REW push skipped (R1 S1 subB)",
    ]


def test_rew_up_gets_each_ir_in_the_round_group(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    rew = FakeRew()
    summary = measure_seat(session, 1, 2, RoomIO(fake), dsp, rew.client(), cfg=CFG, cal=CAL)
    assert summary.warnings == ()
    assert [m["title"] for m in rew.measurements] == ["R1 S2 subA", "R1 S2 subB"]
    assert [g["name"] for g in rew.groups] == ["R1"]
    assert rew.grouped == [("g1", "m1"), ("g1", "m2")]
    assert rew.imports[0]["sampleRate"] == 16000.0


def test_a_rerun_never_overwrites_raw_files(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    measure_seat(session, 1, 1, RoomIO(fake), dsp, None, cfg=CFG, cal=CAL)
    first = {p.name: p.read_bytes() for p in session.round_dir(1).glob("*.wav")}
    io = RoomIO(fake)
    io.noise_rms = 2e-5  # a different recording
    again = measure_seat(session, 1, 1, io, dsp, None, cfg=CFG, cal=CAL)
    assert again.sub("A").takes == ("seat1_subA_take3.wav", "seat1_subA_take4.wav")
    assert again.sub("A").derived == "seat1_subA_2.npz"
    for name, content in first.items():
        assert (session.round_dir(1) / name).read_bytes() == content
    assert len(raw_files(session)) == 8


def test_unknown_minidsp_state_refuses_before_any_sound(session: Session, fake: FakeDevice, tmp_path: Path) -> None:
    b = make_backend(fake, tmp_path, session.dsp_backup_dir())  # no record of the device's settings
    io = RoomIO(fake)
    with pytest.raises(DspStateUnknown, match="rew-subopt restore --record-only"):
        measure_seat(session, 1, 1, io, b, None, cfg=CFG, cal=CAL)
    assert io.audible == []
    assert fake.writes() == []
    assert raw_files(session) == []


def test_seat_must_be_in_the_seat_list(session: Session, fake: FakeDevice, dsp: MinidspBackend) -> None:
    with pytest.raises(SessionError, match="Seat 3"):
        measure_seat(session, 1, 3, RoomIO(fake), dsp, None, cfg=CFG, cal=CAL)
    assert fake.writes() == []


# --- a round -----------------------------------------------------------------------------------------------------


def test_measure_round_prompts_for_each_seat(data: Path, fake: FakeDevice, tmp_path: Path) -> None:
    session = create_session("rounds", CFG)
    session.new_round("layout 1")
    dsp = make_backend(fake, tmp_path, session.dsp_backup_dir())
    record_current_state(dsp, neutral(dsp.labels, dsp.limits))
    io = RoomIO(fake)
    prompts: list[str] = []

    def prompt(message: str) -> None:
        prompts.append(message)
        io.seat = len(prompts)  # the user moved the mic

    seen: list[int] = []
    summary = measure_round(
        session,
        1,
        io,
        dsp,
        None,
        cfg=CFG,
        cal=CAL,
        prompt=prompt,
        seats=["Sofa middle", "Sofa left"],
        on_seat=lambda s: seen.append(s.seat),
    )
    assert [s.label for s in open_session("rounds").seats] == ["Sofa middle", "Sofa left"]
    assert prompts[0].startswith("Put the mic at seat 1 (Sofa middle)")
    assert prompts[1].startswith("Put the mic at seat 2 (Sofa left)")
    assert seen == [1, 2] and [s.seat for s in summary.seats] == [1, 2]
    for s in summary.seats:
        diff = s.sub("B").arrival_ms - s.sub("A").arrival_ms
        assert diff == pytest.approx(io.delay_ms("B", s.seat) - io.delay_ms("A", s.seat), abs=0.1)
    # Seat 2 is further back: both subs arrive later there.
    assert summary.seats[1].sub("A").arrival_ms > summary.seats[0].sub("A").arrival_ms + 0.5

    # A later round reuses the seats; a different list is refused once measurements exist.
    session.new_round("layout 2")
    io.seat = 0
    again = measure_round(session, 2, io, dsp, None, cfg=CFG, cal=CAL, prompt=prompt)
    assert [s.seat_label for s in again.seats] == ["Sofa middle", "Sofa left"]
    session.new_round("layout 3")
    with pytest.raises(SessionError, match="locked"):
        measure_round(session, 3, io, dsp, None, cfg=CFG, cal=CAL, prompt=prompt, seats=["Floor"])


def test_measure_round_needs_seats(data: Path, fake: FakeDevice, tmp_path: Path) -> None:
    session = create_session("noseats", CFG)
    session.new_round("layout 1")
    dsp = make_backend(fake, tmp_path, session.dsp_backup_dir())
    with pytest.raises(SessionError, match="No seats"):
        measure_round(session, 1, RoomIO(fake), dsp, None, cfg=CFG, cal=CAL, prompt=print)


# --- the CLI -----------------------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(tmp_path: Path, data: Path, fake: FakeDevice, monkeypatch: pytest.MonkeyPatch) -> tuple[RoomIO, FakeRew]:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(config_toml(fake.binary))
    monkeypatch.setenv(config.CONFIG_ENV, str(cfg_path))
    io = RoomIO(fake)
    rew = FakeRew(down=True)
    monkeypatch.setattr(audio, "PortAudioIO", lambda: io)
    monkeypatch.setattr(measure_cmd, "RewClient", rew.client)
    s = create_session("cli", config.load_config())
    s.new_round("layout 1")
    return io, rew


def test_cli_first_use_names_record_only(cli_env: tuple[RoomIO, FakeRew], capsys: pytest.CaptureFixture[str]) -> None:
    io, _ = cli_env
    assert main(["measure", "--seats", "1"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "rew-subopt restore --record-only" in err
    assert io.audible == []


def test_cli_measures_every_seat(
    cli_env: tuple[RoomIO, FakeRew], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    io, _ = cli_env
    cfg = config.load_config()
    b = MinidspBackend.from_config(cfg, Path("unused"))
    record_current_state(b, neutral(b.labels, b.limits))
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda msg="": asked.append(msg) or "")
    assert main(["measure", "--seats", "2"]) == 0
    out = capsys.readouterr().out
    assert len(asked) == 2 and "seat 2 (Seat 2)" in asked[1]
    assert "Seat 1 (Seat 1):" in out and "sub B: arrival" in out and "REW API not reachable" in out
    assert "Round 1: 2 seat(s) measured" in out
    assert io.audible == [("A",), ("A",), ("B",), ("B",)] * 2


def test_cli_without_seats_on_the_first_round(
    cli_env: tuple[RoomIO, FakeRew], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["measure"]) == 1
    assert "give --seats N" in capsys.readouterr().err


def test_cli_ctrl_c_at_the_prompt_stops_cleanly(
    cli_env: tuple[RoomIO, FakeRew], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = config.load_config()
    b = MinidspBackend.from_config(cfg, Path("unused"))
    record_current_state(b, neutral(b.labels, b.limits))

    def interrupt(msg: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    assert main(["measure", "--seats", "1"]) == 130
    assert "Stopped" in capsys.readouterr().out
