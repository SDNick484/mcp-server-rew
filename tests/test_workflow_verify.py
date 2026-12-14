"""The verify workflow and the `verify` command, end to end: measure a fake room through the fake `minidsp`, optimize,
apply, and verify. The fake room here also plays each sub through the settings the fake device holds (gain, delay,
polarity, and the PEQ biquads it was sent), so it equals the model the optimizer predicts with."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy import fft as sfft

from fake_minidsp import FakeDevice
from fake_room import FS, FakeRew, RoomIO, config_dict, config_toml, make_backend, sub_response
from rew_subopt import audio, config
from rew_subopt.cal import load_cal
from rew_subopt.cli import main
from rew_subopt.commands import verify as verify_cmd
from rew_subopt.config import Config, parse_config
from rew_subopt.dsp.base import neutral
from rew_subopt.dsp.minidsp import MinidspBackend, record_current_state
from rew_subopt.grid import log_grid
from rew_subopt.session import Session, SessionError, create_session
from rew_subopt.workflow.apply import apply, last_applied
from rew_subopt.workflow.measure import measure_round
from rew_subopt.workflow.optimize import optimize_round
from rew_subopt.workflow.verify import VerifyRefused, compare_seat, default_round, verify_round

TINY = {"solver_popsize": 4, "solver_maxiter": 12, "per_sub_peq_bands": 2}
TINY_TOML = "[optimize]\nsolver_popsize = 4\nsolver_maxiter = 12\nper_sub_peq_bands = 2\n"
DSP_RATE = 96000


def make_config(binary: Path | str) -> Config:
    raw = config_dict(binary)
    raw["optimize"] = TINY
    return parse_config(raw)


def _biquads(peqs: list[dict[str, Any]], f: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
    """The PEQ chain as the fake device holds it: b0, b1, b2, a1, a2 with a1 and a2 negated (miniDSP's sign)."""
    z1 = np.exp(-2j * np.pi * f / DSP_RATE)
    h = np.ones(f.size, dtype=np.complex128)
    for p in peqs:
        if p["bypass"]:
            continue
        b0, b1, b2, c1, c2 = p["coeffs"]
        h *= (b0 + b1 * z1 + b2 * z1**2) / (1.0 - c1 * z1 - c2 * z1**2)
    return h


class ChainRoomIO(RoomIO):
    """RoomIO whose subs play through the fake device's owned settings. `moved[seat][sub]` is (extra delay in ms,
    level change in dB) for that sub at that seat: the seat, or the sub, moved since the round was measured."""

    def __init__(self, fake: FakeDevice) -> None:
        super().__init__(fake)
        self.moved: dict[int, dict[str, tuple[float, float]]] = {}

    def play_record(
        self,
        play_buffer: npt.NDArray[np.float32],
        out_dev: int,
        out_channels: int,
        in_dev: int,
        sample_rate: int,
        tail_s: float,
    ) -> npt.NDArray[np.float32]:
        call = len(self.audible)
        subs = self._unmuted()
        self.audible.append(subs)
        assert self.fake is not None and sample_rate == FS
        state = self.fake.load()
        buf = np.asarray(play_buffer, dtype=np.float64)
        n = buf.shape[0] + int(round(tail_s * FS))
        nfft = sfft.next_fast_len(2 * n)
        f = sfft.rfftfreq(nfft, 1 / FS)
        latency = 0.010 + 0.0037 * (call % 5)
        y = sfft.rfft(buf[:, 0], nfft) * self.ref_gain * np.exp(-2j * np.pi * f * (latency + self.ref_delay_s))
        fz = np.maximum(f, 1e-6)
        sub_in = sfft.rfft(buf[:, 2], nfft) * _biquads(state["inputs"][0]["peq"], f)
        for s in subs:
            o = state["outputs"][self.outputs[s] - 1]
            chain = 10.0 ** (o["gain"] / 20.0) * (-1.0 if o["invert"] else 1.0) * _biquads(o["peq"], f)
            extra_ms, extra_db = self.moved.get(self.seat, {}).get(s, (0.0, 0.0))
            d = (self.delay_ms(s) + o["delay_ms"] + extra_ms) / 1000.0
            chain = chain * 10.0 ** (extra_db / 20.0)
            y += sub_in * chain * sub_response(fz, self.sub_gain[s]) * np.exp(-2j * np.pi * f * (latency + d))
        rec = sfft.irfft(y, nfft)[:n] + np.random.default_rng(1000 + call).standard_normal(n) * self.noise_rms
        return rec.astype(np.float32)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture
def fake(tmp_path: Path) -> FakeDevice:
    return FakeDevice(tmp_path)


class Rig:
    def __init__(self, session: Session, io: ChainRoomIO, dsp: MinidspBackend, cfg: Config) -> None:
        self.session, self.io, self.dsp, self.cfg = session, io, dsp, cfg
        self.prompts: list[str] = []

    def prompt(self, message: str) -> None:
        self.prompts.append(message)
        self.io.seat = len(self.prompts)

    def verify(self, rew: Any = None) -> Any:
        self.prompts.clear()
        cal = load_cal(self.cfg.mic.cal_file)
        return verify_round(self.session, 1, self.io, self.dsp, rew, cfg=self.cfg, cal=cal, prompt=self.prompt)


def build_rig(
    session: Session, fake: FakeDevice, tmp_path: Path, cfg: Config, dsp: MinidspBackend | None = None
) -> Rig:
    """Measure round 1 (two seats) through the neutral device, then optimize it. Nothing is applied yet."""
    if dsp is None:
        dsp = make_backend(fake, tmp_path, tmp_path / "default_backups")
        record_current_state(dsp, neutral(dsp.labels, dsp.limits))
    io = ChainRoomIO(fake)
    io.sub_gain = {"A": 0.3, "B": 0.25}
    io.base_delay_ms = {"A": 6.0, "B": 8.5}
    io.seat_delay_ms = 0.0
    rig = Rig(session, io, dsp, cfg)
    cal = load_cal(cfg.mic.cal_file)
    seats = None if session.seats else ["Seat 1", "Seat 2"]
    measure_round(session, 1, io, dsp, None, cfg=cfg, cal=cal, prompt=rig.prompt, seats=seats)
    optimize_round(session, 1)
    fake.clear_log()
    return rig


@pytest.fixture
def rig(data: Path, fake: FakeDevice, tmp_path: Path) -> Rig:
    cfg = make_config(fake.binary)
    session = create_session("v", cfg)
    session.new_round("A front left, B rear")
    return build_rig(session, fake, tmp_path, cfg)


def applied(rig: Rig) -> Path:
    summary = apply(rig.session, 1, rig.dsp, cfg=rig.cfg, confirm=True)
    return summary.backup


# --- comparing ---------------------------------------------------------------------------------------------------


def test_compare_seat_thresholds() -> None:
    grid = log_grid((20.0, 120.0), 12)
    pred = np.ones(grid.size, dtype=np.complex128)
    ok = compare_seat(1, "Seat 1", grid, pred * 10 ** (1.5 / 20), pred, 2.0, 4.0)
    assert ok.passed and ok.off_ranges_hz == () and ok.level_offset_db == pytest.approx(1.5)

    shifted = compare_seat(1, "Seat 1", grid, pred * 10 ** (2.5 / 20), pred, 2.0, 4.0)  # every point within 4 dB
    assert not shifted.passed and shifted.median_abs_db == pytest.approx(2.5)
    assert shifted.off_ranges_hz == ((grid[0], grid[-1]),)

    dip = pred.copy()
    dip[(grid > 40) & (grid < 50)] *= 10 ** (-6 / 20)  # a 6 dB dip between 40 and 50 Hz
    bad = compare_seat(2, "Seat 2", grid, dip, pred, 2.0, 4.0)
    assert not bad.passed and bad.median_abs_db == pytest.approx(0.0)
    ((lo, hi),) = bad.off_ranges_hz
    assert 40 < lo <= hi < 50 and 40 < bad.worst_hz < 50 and bad.max_abs_db == pytest.approx(6.0)


# --- verify ------------------------------------------------------------------------------------------------------


def test_verify_passes_when_the_room_equals_the_model(rig: Rig, fake: FakeDevice) -> None:
    backup = applied(rig)
    held = rig.dsp.read_state()
    fake.clear_log()
    report = rig.verify()
    assert report.passed, report.text()
    assert [s.seat for s in report.seats] == [1, 2] and report.failing == ()
    for s in report.seats:
        assert s.median_abs_db < 0.5 and s.max_abs_db < 1.5
    # Both subs played together at every seat; nothing was muted or written.
    assert rig.io.audible[-4:] == [("A", "B")] * 4
    assert fake.writes() == [] and rig.dsp.read_state() == held
    assert len(rig.prompts) == 2 and "seat 2 (Seat 2)" in rig.prompts[1]
    # Files: a new run directory with the raw takes, the report, and the plot.
    run = rig.session.round_dir(1) / "verify" / "1"
    assert report.directory == run and report.plot == run / "measured_vs_predicted.png" and report.plot.exists()
    assert sorted(p.name for p in run.glob("*.wav")) == [f"seat{k}_take{t}.wav" for k in (1, 2) for t in (1, 2)]
    saved = json.loads(report.report_path.read_text())
    assert saved["passed"] is True and saved["backup"] == str(backup)
    assert "PASS" in report.text() and "restore" not in report.text()
    assert "REW not connected" in report.warnings[0]
    # A second run never overwrites the first.
    assert rig.verify().directory == rig.session.round_dir(1) / "verify" / "2"


def test_verify_fails_on_the_moved_seat_and_does_not_restore(rig: Rig, fake: FakeDevice) -> None:
    backup = applied(rig)
    held = rig.dsp.read_state()
    device = fake.load()["outputs"]
    fake.clear_log()
    rig.io.moved = {2: {"A": (-1.0, 6.0)}}  # seat 2 is now much nearer sub A than when the round was measured
    report = rig.verify()
    assert not report.passed
    assert [s.seat for s in report.failing] == [2]
    seat2 = report.seats[1]
    assert seat2.off_ranges_hz and all(20.0 <= lo <= hi <= 120.0 for lo, hi in seat2.off_ranges_hz)
    assert report.seats[0].passed
    # The restore is offered with the apply's backup, never done.
    assert report.backup == str(backup) and report.restore_command == f"rew-subopt restore {backup}"
    text = report.text()
    assert "FAIL" in text and "Seat 2 (Seat 2): OFF" in text and "Nothing was restored" in text
    assert f"rew-subopt restore {backup}" in text
    assert fake.writes() == [] and fake.load()["outputs"] == device and rig.dsp.read_state() == held
    d = json.loads(report.report_path.read_text())
    assert d["failing_seats"] == [2] and d["restore_command"] == f"rew-subopt restore {backup}"


def test_verify_refuses_before_apply(rig: Rig, fake: FakeDevice) -> None:
    n = len(rig.io.audible)
    with pytest.raises(VerifyRefused, match="does not hold round 1's settings; apply them first"):
        rig.verify()
    assert len(rig.io.audible) == n and rig.prompts == [] and fake.writes() == []


def test_verify_refuses_an_unoptimized_round_and_unknown_state(rig: Rig, fake: FakeDevice, tmp_path: Path) -> None:
    rig.session.new_round("later")
    cal = load_cal(rig.cfg.mic.cal_file)
    with pytest.raises(VerifyRefused, match="Round 2 has not been optimized"):
        verify_round(rig.session, 2, rig.io, rig.dsp, None, cfg=rig.cfg, cal=cal, prompt=rig.prompt)
    unknown = make_backend(fake, tmp_path, tmp_path / "x")
    unknown.ledger_path = tmp_path / "no_ledger.json"
    with pytest.raises(VerifyRefused, match="unknown"):
        verify_round(rig.session, 1, rig.io, unknown, None, cfg=rig.cfg, cal=cal, prompt=rig.prompt)


def test_verify_pushes_to_rew(rig: Rig) -> None:
    applied(rig)
    rew = FakeRewFr()
    report = rig.verify(rew.client())
    assert report.warnings == ()
    assert [p["identifier"] for p in rew.fr_imports] == ["R1 S1 verify", "R1 S2 verify"]


class FakeRewFr(FakeRew):
    """FakeRew that also takes frequency response imports."""

    def __init__(self) -> None:
        super().__init__()
        self.fr_imports: list[dict[str, Any]] = []

    def handler(self, request: Any) -> Any:
        import httpx

        if request.url.path == "/import/frequency-response-data":
            payload = json.loads(request.content)
            self.fr_imports.append(payload)
            self.measurements.append({"uuid": f"m{len(self.measurements) + 1}", "title": payload["identifier"]})
            return httpx.Response(200, json={"message": "imported"})
        return super().handler(request)


def test_default_round(rig: Rig) -> None:
    assert default_round(rig.session) == 1  # optimized, not applied yet
    applied(rig)
    assert last_applied(rig.session) is not None and default_round(rig.session) == 1
    empty = create_session("empty", rig.cfg, make_current=False)
    with pytest.raises(SessionError, match="No round has been optimized"):
        default_round(empty)


# --- the command -------------------------------------------------------------------------------------------------


@pytest.fixture
def cli_rig(data: Path, fake: FakeDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    path = tmp_path / "config.toml"
    path.write_text(config_toml(fake.binary) + TINY_TOML)
    monkeypatch.setenv(config.CONFIG_ENV, str(path))
    cfg = config.load_config()
    session = create_session("cli", cfg)
    session.new_round("layout 1")
    dsp = MinidspBackend.from_config(cfg, session.dsp_backup_dir())
    record_current_state(dsp, neutral(dsp.labels, dsp.limits))
    r = build_rig(session, fake, tmp_path, cfg, dsp)
    monkeypatch.setattr(audio, "PortAudioIO", lambda: r.io)
    monkeypatch.setattr(verify_cmd, "RewClient", FakeRew(down=True).client)
    monkeypatch.setattr("builtins.input", lambda msg="": r.prompt(msg) or "")
    return r


def test_cli_verify_pass_and_fail(cli_rig: Rig, fake: FakeDevice, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["apply", "--yes"]) == 0
    entry = last_applied(cli_rig.session)
    assert entry is not None
    backup = entry["backup"]
    capsys.readouterr()
    fake.clear_log()
    cli_rig.prompts.clear()
    assert main(["verify"]) == 0
    out = capsys.readouterr()
    assert "PASS" in out.out and "measured_vs_predicted.png" in out.out and "REW API not reachable" in out.err

    cli_rig.prompts.clear()
    cli_rig.io.moved = {1: {"A": (0.0, -6.0)}}
    assert main(["verify", "--round", "1"]) == 1
    out = capsys.readouterr()
    assert "Seat 1 (Seat 1): OFF" in out.out and f"rew-subopt restore {backup}" in out.out
    assert fake.writes() == []


def test_cli_verify_before_apply_is_an_error(cli_rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["verify"]) == 1
    assert "apply them first" in capsys.readouterr().err
