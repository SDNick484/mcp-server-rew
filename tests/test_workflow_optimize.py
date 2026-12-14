"""The optimize workflow, the report, and the `optimize` command, on responses from the room simulator stored the way
`measure` stores them (`Session.save_derived`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from rew_subopt import session as sess
from rew_subopt.cli import main
from rew_subopt.config import Config, OptimizeConfig
from rew_subopt.errors import RewUnavailable
from rew_subopt.grid import log_grid
from rew_subopt.rew import RewClient
from rew_subopt.session import Session, SessionError
from rew_subopt.sim import Room, Scenario, small_room
from rew_subopt.workflow.optimize import load_round_responses, optimize_round, read_result

TINY = OptimizeConfig(solver_popsize=4, solver_maxiter=12, per_sub_peq_bands=2)
WIDE = log_grid((10.0, 200.0))  # wider than the optimizer band, as a real capture is


@pytest.fixture(autouse=True)
def xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("REW_SUBOPT_CONFIG", str(tmp_path / "missing.toml"))


def modal_scenario(swap: bool = False) -> Scenario:
    base = small_room()
    a, b = base.subs["Sub A"], base.subs["Sub B"]
    subs = {"A": b, "B": a} if swap else {"A": a, "B": b}
    return Scenario(Room(base.room.dimensions, rt60_s=base.room.rt60_s, direct_path=False), subs, base.seats)


def store(s: Session, number: int, scenario: Scenario, skip: tuple[int, str] | None = None) -> None:
    """Save the derived responses `measure` would: seat<k>_sub<L>.npz with `frequencies` and `response`."""
    for k, seat in enumerate(scenario.seats, start=1):
        for sub in scenario.subs:
            if skip == (k, sub):
                continue
            r = scenario.response(sub, seat, WIDE)
            s.save_derived(number, f"seat{k}_sub{sub}", {"frequencies": r.frequencies, "response": r.values})


def make_session(scenario: Scenario | None = None, volume: str | None = "-25 dB") -> Session:
    scenario = scenario or modal_scenario()
    s = sess.create_session("s1", Config(optimize=TINY))
    s.set_seats(list(scenario.seats))
    s.new_round("A front left, B rear")
    if volume:
        s.record_avr_volume(volume)
    store(s, 1, scenario)
    return s


class FakeRew:
    """A scripted REW: records requests, lists what was imported, or refuses everything when `down`."""

    def __init__(self, down: bool = False) -> None:
        self.down = down
        self.requests: list[tuple[str, str, Any]] = []
        self.measurements: list[dict[str, Any]] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        body = json.loads(req.content) if req.content else None
        self.requests.append((req.method, req.url.path, body))
        path = req.url.path
        if req.method == "GET" and path == "/application/commands":
            return httpx.Response(200, json=[])
        if req.method == "GET" and path == "/measurements":
            return httpx.Response(200, json=self.measurements)
        if req.method == "GET" and path == "/groups":
            return httpx.Response(200, json=[])
        if req.method == "POST" and path == "/groups":
            return httpx.Response(200, json={"uuid": "g-1", "name": "R1"})
        if req.method == "POST" and path.startswith("/import/"):
            self.measurements.append({"uuid": f"m-{len(self.measurements)}", "title": body["identifier"]})
            return httpx.Response(200, json={"message": "ok"})
        return httpx.Response(200)

    def imported(self) -> list[str]:
        return [b["identifier"] for m, p, b in self.requests if m == "POST" and p.startswith("/import/")]

    def client(self) -> RewClient:
        return RewClient(transport=httpx.MockTransport(self))


def test_load_round_responses_resamples_onto_the_grid() -> None:
    s = make_session()
    grid = log_grid((20.0, 120.0))
    h = load_round_responses(s, 1, ["A", "B"], grid)
    sc = modal_scenario()
    assert h.shape == (2, 3, grid.size)
    expect = sc.h_matrix(grid)
    # Linear resampling of the real and imaginary parts is off near deep nulls, so judge the typical point.
    assert np.median(np.abs(h - expect) / np.abs(expect)) < 0.02
    exact = np.array([[sc.response(sub, seat, grid).values for seat in sc.seats] for sub in sc.subs])
    assert np.allclose(exact, expect)


def test_load_uses_the_latest_derived_file() -> None:
    s = make_session()
    grid = log_grid((20.0, 120.0))
    first = load_round_responses(s, 1, ["A", "B"], grid)
    r = modal_scenario().response("A", "Seat 1", WIDE)
    s.save_derived(1, "seatBAD", {"x": np.zeros(1)})  # unrelated names are ignored
    s.save_derived(1, "seat1_subA", {"frequencies": r.frequencies, "response": 2.0 * r.values})  # a reprocess: _2
    second = load_round_responses(s, 1, ["A", "B"], grid)
    assert np.allclose(second[0, 0], 2.0 * first[0, 0])
    assert np.allclose(second[1], first[1])


def test_missing_measurement_names_seat_and_sub() -> None:
    s = sess.create_session("s1", Config(optimize=TINY))
    sc = modal_scenario()
    s.set_seats(list(sc.seats))
    s.new_round("x")
    store(s, 1, sc, skip=(2, "B"))
    with pytest.raises(SessionError, match=r"seat 2 \(Seat 2\), sub B"):
        optimize_round(s, 1)


def test_response_range_must_cover_the_band() -> None:
    s = sess.create_session("s1", Config(optimize=TINY))
    sc = modal_scenario()
    s.set_seats(list(sc.seats))
    s.new_round("x")
    narrow = log_grid((30.0, 100.0))
    for k, seat in enumerate(sc.seats, start=1):
        for sub in sc.subs:
            r = sc.response(sub, seat, narrow)
            s.save_derived(1, f"seat{k}_sub{sub}", {"frequencies": r.frequencies, "response": r.values})
    with pytest.raises(SessionError, match="does not include the optimizer band"):
        optimize_round(s, 1)


def test_result_written_and_identical_on_rerun() -> None:
    s = make_session()
    first = optimize_round(s, 1)
    doc1 = read_result(s, 1)
    assert doc1 is not None
    assert first.matches_previous is None
    assert s.get_round(1).status == "optimized"
    for key in ("input_hash", "optimized", "baseline", "shared_eq", "config", "house_curve_deviation", "seats", "subs"):
        assert key in doc1
    opt = doc1["optimized"]
    for key in ("state", "terms", "headroom", "max_seat_spread_db", "worst_null_db", "rank_score"):
        assert key in opt
    assert "predicted" not in opt and "predicted" not in doc1["baseline"]
    assert set(opt["state"]["outputs"]) == {"A", "B"}
    assert doc1["optimized"]["rank_score"] <= doc1["baseline"]["rank_score"]

    text1 = first.result_path.read_text()
    second = optimize_round(s, 1)
    assert second.matches_previous is True
    assert second.input_hash == first.input_hash
    assert second.result_path.read_text() == text1
    assert not second.warnings or all("REW" in w for w in second.warnings)


def test_changed_input_changes_the_hash() -> None:
    s = make_session()
    first = optimize_round(s, 1)
    r = modal_scenario().response("A", "Seat 3", WIDE)
    s.save_derived(1, "seat3_subA", {"frequencies": r.frequencies, "response": 1.5 * r.values})
    second = optimize_round(s, 1)
    assert second.input_hash != first.input_hash
    assert second.matches_previous is None


def test_report_files_and_text() -> None:
    s = make_session(volume="-25 dB")
    out = optimize_round(s, 1)
    assert out.summary_path.read_text() == out.text
    assert len(out.plots) == 2
    for p in (out.result_path, out.summary_path, *out.plots):
        assert p.exists() and p.stat().st_size > 0
    for p in out.plots:
        assert p.suffix == ".png" and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    t = out.text
    assert "Hand-off: AVR volume used: -25 dB." in t
    assert "Rerun Dirac whenever miniDSP settings change." in t
    for seat in ("Seat 1", "Seat 2", "Seat 3"):
        assert f"  {seat}: " in t
    assert "Deviation from the house curve (harman) per seat" in t
    assert "Max seat spread" in t and "Worst null" in t and "Shared PEQ" in t


def test_hand_off_note_without_a_recorded_volume() -> None:
    s = make_session(volume=None)
    assert "AVR volume used: not recorded." in optimize_round(s, 1).text


def test_deviation_from_house_curve_in_result() -> None:
    s = make_session()
    optimize_round(s, 1)
    doc = read_result(s, 1)
    assert doc is not None
    dev = doc["house_curve_deviation"]["optimized"]
    assert [d["seat"] for d in dev] == ["Seat 1", "Seat 2", "Seat 3"]
    assert all(d["max_abs_db"] >= d["rms_db"] >= 0 for d in dev)


def test_plots_use_the_agg_backend_and_load_lazily() -> None:
    import subprocess
    import sys

    code = (
        "import sys, rew_subopt.report, rew_subopt.workflow.optimize, rew_subopt.workflow.rank;"
        "assert 'matplotlib' not in sys.modules, 'imported at module level'"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    s = make_session()
    optimize_round(s, 1)
    import matplotlib

    assert matplotlib.get_backend().lower() == "agg"


def test_pushes_predictions_and_house_curve_to_rew() -> None:
    s = make_session()
    fake = FakeRew()
    with fake.client() as rew:
        out = optimize_round(s, 1, rew=rew)
    assert out.warnings == ()
    assert fake.imported() == ["R1 S1 predicted", "R1 S2 predicted", "R1 S3 predicted", "R1 house curve"]
    assert all(m != "DELETE" for m, _, _ in fake.requests)
    freq = next(b for m, p, b in fake.requests if p == "/import/frequency-response-data")
    assert freq["startFreq"] == pytest.approx(20.0)


def test_rerun_with_same_inputs_does_not_push_copies() -> None:
    s = make_session()
    fake = FakeRew()
    with fake.client() as rew:
        optimize_round(s, 1, rew=rew)
        n = len(fake.imported())
        again = optimize_round(s, 1, rew=rew)
    assert again.matches_previous is True
    assert len(fake.imported()) == n


def test_rew_down_is_a_warning_only() -> None:
    s = make_session()
    with FakeRew(down=True).client() as rew:
        out = optimize_round(s, 1, rew=rew)
    assert any("REW" in w and "not reachable" in w for w in out.warnings)
    assert out.result_path.exists() and len(out.plots) == 2


def test_rew_without_a_client_is_a_warning_only() -> None:
    out = optimize_round(make_session(), 1)
    assert any("REW not connected" in w for w in out.warnings)


def test_rew_failing_midway_is_a_warning_only(monkeypatch: pytest.MonkeyPatch) -> None:
    s = make_session()

    def boom(*a: Any, **k: Any) -> None:
        raise RewUnavailable("REW answered 500")

    with FakeRew().client() as rew:
        monkeypatch.setattr(rew, "import_frequency_response", boom)
        out = optimize_round(s, 1, rew=rew)
    assert len([w for w in out.warnings if "REW answered 500" in w]) == 4
    assert out.result_path.exists()


def test_unknown_round_is_refused() -> None:
    with pytest.raises(SessionError, match="no round 9"):
        optimize_round(make_session(), 9)


def test_optimize_command(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    make_session()
    # The command always builds a real RewClient; nothing listens on loopback in the test, which is the "down" case.
    assert main(["optimize"]) == 0
    cap = capsys.readouterr()
    assert "Round 1: A front left, B rear" in cap.out
    assert "Rerun Dirac whenever miniDSP settings change." in cap.out
    assert "result.json" in cap.out and "seat_responses.png" in cap.out
    assert "warning:" in cap.err
    assert main(["optimize", "--round", "1"]) == 0
    assert "identical to" in capsys.readouterr().out


def test_optimize_command_without_rounds(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["optimize"]) == 1
    assert "No rounds yet" in capsys.readouterr().err
