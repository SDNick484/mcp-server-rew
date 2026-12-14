from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from rew_subopt import rew
from rew_subopt.errors import RewUnavailable
from rew_subopt.grid import Response, log_grid
from rew_subopt.rew import RewClient

FIX = Path(__file__).parent / "fixtures" / "rew"


def fixture(name: str) -> Any:
    return json.loads((FIX / f"{name}.json").read_text())


class Fake:
    """A scripted REW: records every request, serves fixtures, and adds imported measurements to the list."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.measurements: list[dict[str, Any]] = fixture("measurements")
        self.groups: list[dict[str, Any]] = fixture("groups")

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        self.requests.append((req.method, req.url.path, body))
        path = req.url.path
        if req.method == "GET" and path == "/application/commands":
            return httpx.Response(200, json=[])
        if req.method == "GET" and path == "/measurements":
            return httpx.Response(200, json=self.measurements)
        if req.method == "GET" and path == "/groups":
            return httpx.Response(200, json=self.groups)
        if req.method == "POST" and path == "/groups":
            return httpx.Response(200, json=fixture("group_created"))
        if req.method == "POST" and path.startswith("/import/"):
            self.measurements.append({"uuid": "33333333-3333-3333-3333-333333333333", "title": body["identifier"]})
            return httpx.Response(200, json={"message": "ok"})
        if req.method == "POST":
            return httpx.Response(200)
        return httpx.Response(404, text="nope")


def client(fake: Fake) -> RewClient:
    return RewClient(transport=httpx.MockTransport(fake))


def test_float32_big_endian_round_trip() -> None:
    assert rew.encode_float32_be([0.125, 0.25, 0.375, 0.5]) == "PgAAAD6AAAA+wAAAPwAAAA=="  # example in REW's API help
    x = np.array([0.0, 1.5, -2.25, 1e-3])
    assert np.allclose(rew.decode_float32_be(rew.encode_float32_be(x)), x, rtol=1e-6)


@pytest.mark.parametrize("bad", [[], [1.0, float("nan")], [[1.0, 2.0]]])
def test_encode_rejects_bad_arrays(bad: Any) -> None:
    with pytest.raises(ValueError):
        rew.encode_float32_be(bad)


def test_names() -> None:
    assert rew.measurement_name(2, 3, "B") == "R2 S3 subB"
    assert rew.predicted_name(2, 3) == "R2 S3 predicted"
    assert rew.round_group_name(2) == "R2"
    with pytest.raises(ValueError):
        rew.measurement_name(1, 1, "C")


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:4735", "http://localhost:4735/", "http://[::1]:4735", "http://127.0.0.2:1"]
)
def test_loopback_accepted(url: str) -> None:
    RewClient(url).close()


@pytest.mark.parametrize(
    "url", ["http://192.0.2.10:4735", "http://example.com", "http://0.0.0.0:4735", "ftp://127.0.0.1", "127.0.0.1"]
)
def test_non_loopback_refused(url: str) -> None:
    with pytest.raises(ValueError):
        RewClient(url)


def test_available_true_and_list() -> None:
    fake = Fake()
    c = client(fake)
    assert c.available() is True
    assert [m["title"] for m in c.list_measurements()] == ["Example sweep", "R1 S1 subA"]


def test_unavailable_gives_false_and_warning() -> None:
    def refuse(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    c = RewClient(transport=httpx.MockTransport(refuse))
    assert c.available() is False
    with pytest.raises(RewUnavailable, match="not reachable"):
        c.list_measurements()
    result, warning = rew.push_or_warn(lambda: c.import_impulse_response("x", [0.0, 1.0], 48000), "R1 S1 subA")
    assert result is None
    assert warning is not None and "R1 S1 subA" in warning and "\n" not in warning


def test_http_error_becomes_rew_unavailable() -> None:
    c = RewClient(transport=httpx.MockTransport(lambda r: httpx.Response(400, text="Bad request\nin progress")))
    with pytest.raises(RewUnavailable, match="400"):
        c.list_measurements()
    assert c.available() is False


def test_push_or_warn_passes_result_through() -> None:
    assert rew.push_or_warn(lambda: 5, "x") == (5, None)


def test_import_impulse_response_payload_and_blocking() -> None:
    fake = Fake()
    c = client(fake)
    ir = np.array([0.0, 0.5, -0.25])
    assert c.import_impulse_response("R1 S1 subB", ir, 48000, start_time=-0.001) is None
    c.import_impulse_response("R1 S1 subA", ir, 48000)
    assert fake.requests[0] == ("POST", "/application/blocking", True)
    posts = [r for r in fake.requests if r[1] == "/import/impulse-response-data"]
    assert len(posts) == 2
    payload = posts[0][2]
    assert payload["identifier"] == "R1 S1 subB"
    assert payload["sampleRate"] == 48000.0 and payload["startTime"] == -0.001 and payload["applyCal"] is False
    assert np.allclose(rew.decode_float32_be(payload["data"]), ir)
    assert sum(1 for r in fake.requests if r[1] == "/application/blocking") == 1  # set once


def test_import_into_group_finds_new_measurement_and_reuses_group() -> None:
    fake = Fake()
    c = client(fake)
    uuid = c.import_impulse_response("R1 S1 subB", [0.0, 1.0], 48000, group="R1")
    assert uuid == "33333333-3333-3333-3333-333333333333"
    assert ("POST", "/groups/aaaaaaaa-0000-0000-0000-000000000001/measurements", {"uuid": uuid}) in fake.requests
    assert not any(r[:2] == ("POST", "/groups") for r in fake.requests)  # R1 existed


def test_import_into_new_group_creates_it() -> None:
    fake = Fake()
    c = client(fake)
    uuid = c.import_impulse_response("R2 S1 subA", [0.0, 1.0], 48000, group="R2")
    assert ("POST", "/groups", {"name": "R2", "notes": ""}) in fake.requests
    assert ("POST", "/groups/aaaaaaaa-0000-0000-0000-000000000002/measurements", {"uuid": uuid}) in fake.requests


def test_import_frequency_response_payload() -> None:
    fake = Fake()
    c = client(fake)
    f = log_grid((20.0, 200.0), 12)
    resp = Response(f, 0.5 * np.exp(-0.1j) * np.ones(len(f)))
    c.import_frequency_response("R1 S1 predicted", resp, ppo=24)
    payload = next(r[2] for r in fake.requests if r[1] == "/import/frequency-response-data")
    assert payload["identifier"] == "R1 S1 predicted" and payload["ppo"] == 24 and payload["startFreq"] == 20.0
    assert payload["isImpedance"] is False
    mag = rew.decode_float32_be(payload["magnitude"])
    phase = rew.decode_float32_be(payload["phase"])
    assert len(mag) == len(phase) == int(np.floor(np.log2(10) * 24 + 1e-9)) + 1
    assert np.allclose(mag, 20 * np.log10(0.5), atol=1e-4)
    assert np.allclose(phase, np.degrees(-0.1), atol=1e-3)


def test_bad_arguments() -> None:
    c = client(Fake())
    with pytest.raises(ValueError):
        c.import_impulse_response("x", [0.0], 0)
    with pytest.raises(ValueError):
        c.import_frequency_response("x", Response(np.array([20.0]), np.array([1.0 + 0j])))


def test_no_delete_anywhere() -> None:
    src = Path(rew.__file__).read_text()
    assert ".delete(" not in src and not re.search(r"""["']DELETE["']""", src)
    c = client(Fake())
    with pytest.raises(ValueError):
        c._request("DELETE", "/measurements")
    fake = Fake()
    c = client(fake)
    c.import_impulse_response("R1 S1 subA", [0.0, 1.0], 48000, group="R1")
    c.import_frequency_response("p", Response(log_grid((20, 200)), np.ones(len(log_grid((20, 200)))) + 0j))
    assert {m for m, _, _ in fake.requests} <= {"GET", "POST", "PUT"}


@pytest.mark.integration
def test_live_rew_lists_measurements() -> None:
    c = RewClient()
    if not c.available():
        pytest.skip("REW's API is not answering on localhost:4735")
    assert isinstance(c.list_measurements(), list)
