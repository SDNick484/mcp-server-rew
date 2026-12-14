"""Client for the free REW API (default http://127.0.0.1:4735). REW is optional at runtime.

Endpoint shapes come from REW's own API help page (the copy in KevinMeinon/rew-mcp-server, Docs/rew_api.md, commit
c6ffaac) and that project's calls: GET /measurements, POST /application/blocking, POST /import/impulse-response-data,
POST /import/frequency-response-data, GET and POST /groups, POST /groups/{uuid}/measurements. Not confirmed against a
running REW: see "Unverified" in the PR description.

Safety: the client can only GET, POST, and PUT. There is no delete anywhere, so it cannot remove a measurement or group
(a test checks this). It talks to loopback addresses only.
"""

from __future__ import annotations

import base64
import ipaddress
import math
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import urlsplit

import httpx
import numpy as np
import numpy.typing as npt

from rew_subopt.errors import RewUnavailable
from rew_subopt.grid import Response

DEFAULT_BASE_URL = "http://127.0.0.1:4735"
DEFAULT_TIMEOUT_S = 30.0
PROBE_TIMEOUT_S = 1.0
DEFAULT_FR_PPO = 48

_T = TypeVar("_T")


def encode_float32_be(values: npt.ArrayLike) -> str:
    """Base64 of the values as big-endian float32, the REW API's array encoding."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("expected a non-empty 1-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("array contains NaN or infinity")
    return base64.b64encode(arr.astype(">f4").tobytes()).decode("ascii")


def decode_float32_be(text: str) -> npt.NDArray[np.float32]:
    """Inverse of encode_float32_be (returns native-endian float32)."""
    out: npt.NDArray[np.float32] = np.frombuffer(base64.b64decode(text), dtype=">f4").astype(np.float32)
    return out


def measurement_name(round_n: int, seat: int, sub: str) -> str:
    """`R<n> S<seat> sub<A|B>`."""
    if sub not in ("A", "B"):
        raise ValueError(f"sub must be 'A' or 'B', got {sub!r}")
    return f"R{round_n} S{seat} sub{sub}"


def predicted_name(round_n: int, seat: int) -> str:
    """`R<n> S<seat> predicted`."""
    return f"R{round_n} S{seat} predicted"


def round_group_name(round_n: int) -> str:
    """The REW group that keeps one round together: `R<n>`."""
    return f"R{round_n}"


def _check_loopback(base_url: str) -> str:
    parts = urlsplit(base_url)
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError(f"not a usable REW URL: {base_url!r}")
    if host != "localhost":
        try:
            ok = ipaddress.ip_address(host).is_loopback
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"REW's API is localhost only; refusing host {host!r}")
    return base_url.rstrip("/")


class RewClient:
    """A small synchronous client. Every failure to reach or use REW becomes `RewUnavailable`."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_S,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = _check_loopback(base_url)
        self._http = httpx.Client(timeout=timeout, transport=transport)
        self._blocking_set = False

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> RewClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _request(self, method: str, path: str, *, json: Any = None, timeout: float | None = None) -> Any:
        if method not in ("GET", "POST", "PUT"):  # never DELETE: this tool must not remove REW measurements
            raise ValueError(f"method {method} is not allowed")
        url = f"{self.base_url}{path}"
        kwargs: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        try:
            resp = self._http.request(method, url, json=json, **kwargs)
        except httpx.HTTPError as exc:
            reason = str(exc) or type(exc).__name__
            raise RewUnavailable(f"REW API not reachable at {self.base_url} ({reason})") from exc
        if resp.status_code >= 400:
            detail = " ".join(resp.text.split())[:120]
            raise RewUnavailable(
                f"REW answered {resp.status_code} for {method} {path}" + (f": {detail}" if detail else "")
            )
        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:
            return resp.text

    def available(self) -> bool:
        """True if REW's API answers. Short timeout, never raises."""
        try:
            self._request("GET", "/application/commands", timeout=PROBE_TIMEOUT_S)
        except (RewUnavailable, ValueError):
            return False
        return True

    def list_measurements(self) -> list[dict[str, Any]]:
        """The measurement summaries (each has `uuid` and `title`)."""
        data = self._request("GET", "/measurements")
        if not isinstance(data, list):
            raise RewUnavailable("REW returned an unexpected answer for GET /measurements")
        return [m for m in data if isinstance(m, dict)]

    def _ensure_blocking(self) -> None:
        # With blocking on, an import returns only once the measurement exists, so a following list sees it.
        if not self._blocking_set:
            self._request("POST", "/application/blocking", json=True)
            self._blocking_set = True

    # -- groups -------------------------------------------------------------------------------------------------

    def ensure_group(self, name: str, notes: str = "") -> str:
        """The UUID of the group called `name`, creating it if absent (REW refuses duplicate group names)."""
        groups = self._request("GET", "/groups")
        for g in groups if isinstance(groups, list) else []:
            if isinstance(g, dict) and g.get("name") == name and g.get("uuid"):
                return str(g["uuid"])
        created = self._request("POST", "/groups", json={"name": name, "notes": notes})
        uuid = created.get("uuid") if isinstance(created, dict) else None
        if not uuid:
            raise RewUnavailable("REW did not return a group UUID")
        return str(uuid)

    def add_to_group(self, group_uuid: str, measurement_uuid: str) -> None:
        self._request("POST", f"/groups/{group_uuid}/measurements", json={"uuid": measurement_uuid})

    # -- imports ------------------------------------------------------------------------------------------------

    def _import(self, path: str, payload: dict[str, Any], name: str, group: str | None) -> str | None:
        self._ensure_blocking()
        before = {m.get("uuid") for m in self.list_measurements()} if group else set()
        self._request("POST", path, json=payload)
        if not group:
            return None
        new = [m for m in self.list_measurements() if m.get("title") == name and m.get("uuid") not in before]
        if not new:
            raise RewUnavailable(f"imported {name!r} but could not find it in REW to group it")
        uuid = str(new[-1]["uuid"])
        self.add_to_group(self.ensure_group(group), uuid)
        return uuid

    def import_impulse_response(
        self,
        name: str,
        ir: npt.ArrayLike,
        sample_rate: float,
        *,
        start_time: float = 0.0,
        spl_offset: float = 0.0,
        group: str | None = None,
    ) -> str | None:
        """Import an impulse response as a new REW measurement called `name`. Returns its UUID when `group` is given."""
        if not (math.isfinite(sample_rate) and sample_rate > 0):
            raise ValueError("sample_rate must be positive")
        payload = {
            "identifier": name,
            "startTime": float(start_time),
            "sampleRate": float(sample_rate),
            "splOffset": float(spl_offset),
            "applyCal": False,
            "data": encode_float32_be(ir),
        }
        return self._import("/import/impulse-response-data", payload, name, group)

    def import_frequency_response(
        self, name: str, response: Response, *, ppo: int = DEFAULT_FR_PPO, group: str | None = None
    ) -> str | None:
        """Import a response (for example a prediction) as magnitude dB and phase degrees on a log grid of `ppo`."""
        if response.frequencies.size < 2:
            raise ValueError("need at least two frequency points")
        f0 = float(response.frequencies[0])
        n = int(math.floor(math.log2(float(response.frequencies[-1]) / f0) * ppo + 1e-9)) + 1
        grid = f0 * 2.0 ** (np.arange(n) / ppo)
        grid[-1] = min(grid[-1], float(response.frequencies[-1]))
        res = response.on_grid(grid)
        payload = {
            "identifier": name,
            "isImpedance": False,
            "startFreq": f0,
            "ppo": ppo,
            "magnitude": encode_float32_be(res.magnitude_db()),
            "phase": encode_float32_be(np.degrees(res.phase_rad())),
        }
        return self._import("/import/frequency-response-data", payload, name, group)


def push_or_warn(action: Callable[[], _T], what: str) -> tuple[_T | None, str | None]:
    """Run a REW push. On RewUnavailable return (None, warning) instead of raising, for the workflows."""
    try:
        return action(), None
    except RewUnavailable as exc:
        return None, f"REW push skipped ({what}): {exc}"
