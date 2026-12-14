"""The MCP server through a real in-process MCP client, with the engine's fakes behind it: the fake `minidsp`, a
synthetic room, and a fake REW. Tests the contract the model sees: the tool list and annotations, every tool, the
confirmation refusals, readable errors, and that no result carries sample arrays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fake_minidsp import FakeDevice
from fake_room import FakeRew, make_backend
from rew_mcp import server
from rew_subopt.config import Config
from rew_subopt.dsp.base import neutral
from rew_subopt.dsp.minidsp import MinidspBackend, record_current_state
from test_workflow_verify import ChainRoomIO, make_config

pytestmark = pytest.mark.anyio

TOOLS = {
    "status",
    "start_round",
    "measure_seat",
    "optimize",
    "rank_rounds",
    "propose_apply",
    "apply",
    "verify",
    "restore",
}
READ_ONLY = {"status", "rank_rounds", "propose_apply"}
DESTRUCTIVE = {"apply", "restore"}
NUMERIC_LIST_MAX = 8  # a range or a pair; a sample array is far longer
LIST_MAX = 100


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Rig:
    def __init__(self, tmp_path: Path, fake: FakeDevice, cfg: Config) -> None:
        self.tmp_path, self.fake, self.cfg = tmp_path, fake, cfg
        self.io = ChainRoomIO(fake)
        self.io.sub_gain = {"A": 0.3, "B": 0.25}
        self.io.base_delay_ms = {"A": 6.0, "B": 8.5}
        self.io.seat_delay_ms = 0.0
        self.rew = FakeRew(down=True)
        self.results: list[Any] = []  # every successful structured result, for the walker

    def backend(self, backup_dir: Path) -> MinidspBackend:
        return make_backend(self.fake, self.tmp_path, backup_dir)

    def record_neutral(self) -> None:
        b = self.backend(self.tmp_path / "default_backups")
        record_current_state(b, neutral(b.labels, b.limits))


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("REW_SUBOPT_CONFIG", raising=False)
    fake = FakeDevice(tmp_path)
    r = Rig(tmp_path, fake, make_config(fake.binary))
    monkeypatch.setattr(server, "load_cfg", lambda: r.cfg)
    monkeypatch.setattr(server, "audio_io", lambda: r.io)
    monkeypatch.setattr(server, "open_dsp", lambda cfg, backup_dir: r.backend(backup_dir))
    monkeypatch.setattr(server, "rew_client", lambda: r.rew.client())
    return r


async def call(rig: Rig, c: Client, name: str, **args: Any) -> dict[str, Any]:
    result = await c.call_tool(name, args)
    assert not result.is_error, result.content
    body = result.structured_content
    assert body is not None
    rig.results.append(body)
    return body


async def refused(c: Client, name: str, **args: Any) -> str:
    result = await c.call_tool(name, args)
    assert result.is_error
    return " ".join(getattr(part, "text", "") for part in result.content)


def walk(value: Any, where: str = "result") -> None:
    """Fail on anything that looks like sample data: a long list of numbers, or any very long list."""
    if isinstance(value, dict):
        for k, v in value.items():
            walk(v, f"{where}.{k}")
    elif isinstance(value, list):
        assert len(value) <= LIST_MAX, f"{where} is a list of {len(value)} items"
        if value and all(isinstance(x, int | float) and not isinstance(x, bool) for x in value):
            assert len(value) <= NUMERIC_LIST_MAX, f"{where} is {len(value)} numbers"
        for i, v in enumerate(value):
            walk(v, f"{where}[{i}]")


# --- the tool list ---------------------------------------------------------------------------------------------------


async def test_tool_list_and_annotations() -> None:
    async with Client(server.mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == TOOLS
    for name, t in tools.items():
        a = t.annotations
        assert a is not None and a.open_world_hint is False, name
        assert a.read_only_hint is (name in READ_ONLY), name
        if name in DESTRUCTIVE:
            assert a.destructive_hint is True, name
        assert t.description, name
    for name in DESTRUCTIVE:
        assert tools[name].input_schema["properties"]["confirm"]["type"] == "boolean"
        assert "confirm" not in tools[name].input_schema.get(
            "required", []
        )  # a missing confirm is a refusal, not a schema error


async def test_instructions_are_generic() -> None:
    async with Client(server.mcp) as c:
        assert c.instructions == server.INSTRUCTIONS
    text = server.INSTRUCTIONS.lower()
    for word in ("denon", "marantz", "yamaha", "onkyo", "anthem", "arcam", "trinnov", "sony", "lg ", "living room"):
        assert word not in text
    for word in ("http", "192.", "localhost"):
        assert word not in text


# --- status ----------------------------------------------------------------------------------------------------------


async def test_status_with_nothing_configured_gives_a_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("REW_SUBOPT_CONFIG", raising=False)
    async with Client(server.mcp) as c:
        r = await c.call_tool("status", {})
    assert not r.is_error and r.structured_content is not None
    body = r.structured_content
    assert body["config_file"]["found"] is False and "rew-subopt init" in body["hint"]
    assert body["session"] is None
    walk(body)


async def test_status_reports_each_part(rig: Rig) -> None:
    rig.record_neutral()
    async with Client(server.mcp) as c:
        body = await call(rig, c, "status")
        assert body["audio"]["ok"] and "UMIK-1" in body["audio"]["input"]
        assert body["dsp"]["reachable"] and body["dsp"]["state_known"] is True
        assert body["rew"]["reachable"] is False  # the fake REW is down: optional, not an error
        assert body["session"] is None and "start_round" in body["hint"]
        await call(rig, c, "start_round", label="A front left", seats=["Seat 1", "Seat 2"])
        body = await call(rig, c, "status")
        assert [s["label"] for s in body["session"]["seats"]] == ["Seat 1", "Seat 2"]
        assert body["session"]["rounds"] == [{"round": 1, "label": "A front left", "status": "new"}]


async def test_status_says_when_the_dsp_state_is_not_on_record(rig: Rig) -> None:
    async with Client(server.mcp) as c:
        body = await call(rig, c, "status")
    assert body["dsp"]["reachable"] is True and body["dsp"]["state_known"] is False
    assert "restore --record-only" in body["dsp"]["detail"] and "terminal" in body["dsp"]["detail"]


# --- the whole workflow ----------------------------------------------------------------------------------------------


async def test_full_workflow(rig: Rig) -> None:
    rig.record_neutral()
    async with Client(server.mcp) as c:
        # No seats yet: refused with the fix, and no round is created.
        assert "seats=[" in await refused(c, "start_round", label="A front left")

        r = await call(rig, c, "start_round", label="A front left, B rear", seats=["Seat 1", "Seat 2"])
        assert r["round"] == 1 and "seat 1" in r["next"] and "measure_seat(seat=1)" in r["next"]

        nexts = []
        for seat in (1, 2):
            rig.io.seat = seat  # the user moves the mic
            m = await call(rig, c, "measure_seat", seat=seat)
            assert m["seat"] == seat and [s["sub"] for s in m["subs"]] == ["A", "B"]
            assert all(s["snr_db"] > 20 for s in m["subs"])
            nexts.append(m["next"])
        assert "seat 2" in nexts[0] and "measure_seat(seat=2)" in nexts[0]  # the first result says what to move
        assert "optimize" in nexts[1]  # the last seat points on to optimize

        o = await call(rig, c, "optimize")
        assert o["round"] == 1
        for key in ("rank_score", "efficiency_db", "efficiency_drop_db", "max_seat_spread_db", "worst_null_db"):
            assert isinstance(o["optimized"][key], float), key
            assert isinstance(o["baseline"][key], float), key
        assert set(o["subs"]) == {"A", "B"} and set(o["subs"]["A"]) == {"gain_db", "delay_ms", "invert"}
        assert o["plots"] and all(Path(p).is_absolute() and p.endswith(".png") and Path(p).exists() for p in o["plots"])

        rk = await call(rig, c, "rank_rounds")
        assert [row["round"] for row in rk["rows"]] == [1] and "efficiency_db" in rk["rows"][0]

        rig.fake.clear_log()  # measuring wrote and restored the neutral settings; from here a write is news
        p = await call(rig, c, "propose_apply")
        assert p["applicable"] and p["lines"] and "apply(round=1, confirm=true)" in p["next"]
        assert rig.fake.writes() == []

        # Writes are refused without confirm, with nothing written.
        before = rig.fake.writes()
        msg = await refused(c, "apply", round=1)
        assert "confirm" in msg and rig.fake.writes() == before
        msg = await refused(c, "apply", round=1, confirm=False)
        assert "confirm" in msg and rig.fake.writes() == before

        a = await call(rig, c, "apply", round=1, confirm=True)
        backup = a["backup"]
        assert Path(backup).is_absolute() and Path(backup).exists() and rig.fake.writes()
        assert Path(a["log"]).exists() and "restore(backup=" in a["next"]

        # verify, one seat per call; the first result says what to move for the second.
        rig.io.seat = 1
        v1 = await call(rig, c, "verify")
        assert v1["seat"] == 1 and v1["remaining"] == [2] and "passed" not in v1
        assert "seat 2" in v1["next"] and "verify(seat=2" in v1["next"]
        rig.io.seat = 2
        v2 = await call(rig, c, "verify")
        assert v2["seat"] == 2 and v2["remaining"] == [] and v2["passed"] is True
        assert [s["seat"] for s in v2["seats"]] == [1, 2] and v2["failing_seats"] == []
        assert Path(v2["plot"]).exists() and Path(v2["report"]).exists() and v2["backup"] == backup

        # restore: refused without confirm (and says what it would change), then done.
        writes = len(rig.fake.writes())
        msg = await refused(c, "restore", backup=backup)
        assert "confirm" in msg and "would change" in msg.lower() and len(rig.fake.writes()) == writes
        done = await call(rig, c, "restore", backup=backup, confirm=True)
        assert Path(done["replaced_settings_saved_in"]).exists() and len(rig.fake.writes()) > writes
    for result in rig.results:
        walk(result)


async def test_a_verify_run_can_be_started_over_and_a_fail_offers_the_backup(rig: Rig) -> None:
    rig.record_neutral()
    async with Client(server.mcp) as c:
        await call(rig, c, "start_round", label="A", seats=["Seat 1", "Seat 2"])
        for seat in (1, 2):
            rig.io.seat = seat
            await call(rig, c, "measure_seat", seat=seat)
        await call(rig, c, "optimize")
        a = await call(rig, c, "apply", round=1, confirm=True)
        rig.io.moved = {1: {"A": (0.0, -6.0), "B": (0.0, -6.0)}, 2: {"A": (0.0, -6.0), "B": (0.0, -6.0)}}
        rig.io.seat = 1
        await call(rig, c, "verify", seat=1)
        rig.io.seat = 2
        v = await call(rig, c, "verify", seat=2)
        assert v["passed"] is False and v["failing_seats"]
        assert a["backup"] in v["next"] and "only if the user asks" in v["next"]
        # Naming seat 1 again after a finished run starts a new run rather than failing on the old files.
        rig.io.seat = 1
        again = await call(rig, c, "verify", seat=1)
        assert again["remaining"] == [2] and again["seat"] == 1


# --- errors and limits -----------------------------------------------------------------------------------------------


async def test_first_use_dsp_refusal_is_a_clear_message(rig: Rig) -> None:
    async with Client(server.mcp) as c:
        await call(rig, c, "start_round", label="A", seats=["Seat 1"])
        msg = await refused(c, "measure_seat", seat=1)
    assert "restore --record-only" in msg and "terminal" in msg
    assert "Traceback" not in msg and "DspStateUnknown" not in msg


async def test_engine_errors_come_back_as_messages(rig: Rig) -> None:
    rig.record_neutral()
    async with Client(server.mcp) as c:
        assert "no round" in (await refused(c, "optimize")).lower()
        assert "no round" in (await refused(c, "rank_rounds")).lower()
        await call(rig, c, "start_round", label="A", seats=["Seat 1"])
        assert "not in the session" in await refused(c, "measure_seat", seat=5)
        assert "no round has been optimized" in (await refused(c, "propose_apply")).lower()
        assert "not been optimized" in await refused(c, "apply", round=1, confirm=True)
        assert "Traceback" not in await refused(c, "verify")


async def test_restore_accepts_only_its_own_backups(rig: Rig, tmp_path: Path) -> None:
    rig.record_neutral()
    outside = tmp_path / "elsewhere.json"
    outside.write_text("{}")
    async with Client(server.mcp) as c:
        assert "outside" in await refused(c, "restore", backup=str(outside), confirm=True)
        assert "absolute" in await refused(c, "restore", backup="dsp_backups/x.json", confirm=True)


async def test_a_second_operation_is_refused_while_one_runs(rig: Rig) -> None:
    rig.record_neutral()
    async with Client(server.mcp) as c:
        await call(rig, c, "start_round", label="A", seats=["Seat 1"])
        assert server._busy.acquire(blocking=False)
        try:
            assert "still running" in await refused(c, "measure_seat", seat=1)
            body = await call(rig, c, "status")
            assert body["busy"] is True and "dsp" not in body
        finally:
            server._busy.release()


def test_the_walker_catches_arrays() -> None:
    walk({"a": [1.0, 2.0], "b": [{"x": [1, 2, 3]}], "c": ["text"] * 50})
    with pytest.raises(AssertionError):
        walk({"response": [0.1] * 200})
    with pytest.raises(AssertionError):
        walk({"nested": {"samples": [float(i) for i in range(20)]}})
    with pytest.raises(AssertionError):
        walk({"rows": [{"x": 1}] * 101})
