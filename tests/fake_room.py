"""Test helpers for the workflow tests: a fake `AudioIO` that "plays" into a synthetic room, a small config, a fake REW.

`RoomIO.play_record` builds the mic signal from the play buffer: the reference channel through a pure delay (the main
speaker), and the sub channel through every sub output the fake miniDSP has unmuted at that moment (read from the
fake device's state file), each a known response with a known delay that depends on the seat. A random stream latency
per call stands in for the HDMI and USB start offset. It logs which subs were audible on every call.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
from scipy import fft as sfft
from scipy import signal

from fake_minidsp import FakeDevice
from rew_subopt import audio
from rew_subopt.audio import DeviceInfo, Kind
from rew_subopt.config import Config, parse_config
from rew_subopt.dsp.minidsp import MinidspBackend
from rew_subopt.rew import RewClient

FS = 16000  # high enough for the 2 to 4 kHz click, low enough to keep the tests fast
CAL_FIXTURE = Path(__file__).parent / "fixtures" / "umik1_example_cal.txt"
DEVICES = [
    DeviceInfo(0, "Fake HDMI 0", 0, 3, float(FS)),
    DeviceInfo(1, "UMIK-1: USB Audio", 1, 0, float(FS)),
]
Array = npt.NDArray[np.float64]


def config_dict(binary: Path | str = "minidsp", cal_file: Path | str = CAL_FIXTURE) -> dict[str, Any]:
    return {
        "audio": {
            "sample_rate": FS,
            "output_channels": 3,
            "reference_channel": 1,
            "sub_channel": 3,
            "output_device": "HDMI",
            "input_device": "UMIK-1",
        },
        "sweep": {"length_s": 1.0, "click_gap_ms": 300},
        "dsp": {"outputs": {"A": 1, "B": 2}, "minidsp_binary": str(binary)},
        "mic": {"cal_file": str(cal_file)},
    }


def make_cfg(binary: Path | str = "minidsp", cal_file: Path | str = CAL_FIXTURE) -> Config:
    return parse_config(config_dict(binary, cal_file))


def config_toml(binary: Path | str, cal_file: Path | str = CAL_FIXTURE) -> str:
    return (
        f"[audio]\nsample_rate = {FS}\noutput_channels = 3\nreference_channel = 1\nsub_channel = 3\n"
        'output_device = "HDMI"\ninput_device = "UMIK-1"\n'
        "[sweep]\nlength_s = 1.0\nclick_gap_ms = 300\n"
        f'[dsp]\noutputs = {{ A = 1, B = 2 }}\nminidsp_binary = "{binary}"\n'
        f'[mic]\ncal_file = "{cal_file}"\n'
    )


def sub_response(f: Array, gain: float) -> npt.NDArray[np.complex128]:
    """A sub: 2nd-order high-pass at 25 Hz times 2nd-order low-pass at 90 Hz, times `gain`."""
    w = 2 * np.pi * f
    b_hp, a_hp = signal.butter(2, 2 * np.pi * 25, btype="highpass", analog=True)
    b_lp, a_lp = signal.butter(2, 2 * np.pi * 90, btype="lowpass", analog=True)
    _, h_hp = signal.freqs(b_hp, a_hp, w)
    _, h_lp = signal.freqs(b_lp, a_lp, w)
    out: npt.NDArray[np.complex128] = gain * h_hp * h_lp
    return out


class RoomIO:
    """A fake AudioIO over a synthetic room. Knobs are plain attributes; see the module docstring."""

    def __init__(self, fake: FakeDevice | None = None, outputs: dict[str, int] | None = None) -> None:
        self.fake = fake
        self.outputs = outputs or {"A": 1, "B": 2}
        self.seat = 1
        self.ref_delay_s = 0.004
        self.ref_gain = 0.5
        self.sub_gain = {"A": 0.3, "B": 0.2}
        self.sub_scale = 1.0  # multiplies every sub (level tests)
        self.base_delay_ms = {"A": 6.0, "B": 9.5}
        self.seat_delay_ms = 0.8  # each seat further back adds this to every sub
        self.noise_rms = 1e-5
        self.stretch_ppm = 0.0  # clock drift
        self.extra_delay_ms: dict[int, float] = {}  # call index -> extra sub delay (a take that disagrees)
        self.silent_click_on: set[int] = set()  # call indices with no reference click (a rejected capture)
        self.interrupt_on: set[int] = set()  # call indices that raise KeyboardInterrupt (Ctrl-C mid-capture)
        self.on_call: Callable[[int], None] | None = None
        self.audible: list[tuple[str, ...]] = []  # per call: the subs the miniDSP let through

    def delay_ms(self, sub: str, seat: int | None = None) -> float:
        return self.base_delay_ms[sub] + self.seat_delay_ms * ((self.seat if seat is None else seat) - 1)

    def list_devices(self) -> list[DeviceInfo]:
        return list(DEVICES)

    def find_device(self, substring: str, kind: Kind) -> DeviceInfo:
        return audio.match_device(DEVICES, substring, kind)

    def _unmuted(self) -> tuple[str, ...]:
        if self.fake is None:
            return tuple(sorted(self.outputs))
        state = self.fake.load()["outputs"]
        return tuple(sorted(label for label, n in self.outputs.items() if not state[n - 1]["mute"]))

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
        if self.on_call is not None:
            self.on_call(call)
        if call in self.interrupt_on:
            raise KeyboardInterrupt
        assert out_channels == play_buffer.shape[1] == 3 and sample_rate == FS
        buf = np.asarray(play_buffer, dtype=np.float64)
        n = buf.shape[0] + int(round(tail_s * FS))
        nfft = sfft.next_fast_len(2 * n)
        f = sfft.rfftfreq(nfft, 1 / FS)
        latency = 0.010 + 0.0037 * (call % 5)  # a different stream start offset every call
        y = np.zeros(f.size, dtype=np.complex128)
        if call not in self.silent_click_on:
            ref = sfft.rfft(buf[:, 0], nfft) * self.ref_gain
            y += ref * np.exp(-2j * np.pi * f * (latency + self.ref_delay_s))
        fz = np.maximum(f, 1e-6)
        sub_in = sfft.rfft(buf[:, 2], nfft)
        for s in subs:
            d = (self.delay_ms(s) + self.extra_delay_ms.get(call, 0.0)) / 1000.0
            y += sub_in * sub_response(fz, self.sub_gain[s] * self.sub_scale) * np.exp(-2j * np.pi * f * (latency + d))
        rec: Array = sfft.irfft(y, nfft)[:n]
        rec = rec + np.random.default_rng(1000 + call).standard_normal(n) * self.noise_rms
        if self.stretch_ppm:
            rec = signal.resample(rec, int(round(n * (1 + self.stretch_ppm * 1e-6))))[:n]
        return rec.astype(np.float32)


def make_backend(fake: FakeDevice, tmp_path: Path, backup_dir: Path) -> MinidspBackend:
    return MinidspBackend(
        outputs={"A": 1, "B": 2},
        backup_dir=backup_dir,
        binary=str(fake.binary),
        input_number=1,
        ledger_path=tmp_path / "ledger.json",
        timeout_s=10,
    )


class FakeRew:
    """A minimal REW API for httpx.MockTransport. `down` refuses connections; `fail_imports` answers 500."""

    def __init__(self, *, down: bool = False, fail_imports: bool = False) -> None:
        self.down = down
        self.fail_imports = fail_imports
        self.measurements: list[dict[str, Any]] = []
        self.groups: list[dict[str, Any]] = []
        self.grouped: list[tuple[str, str]] = []
        self.imports: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        path, method = request.url.path, request.method
        payload: Any = json.loads(request.content) if request.content else None
        if path == "/application/commands":
            return httpx.Response(200, json=["Measure"])
        if path == "/application/blocking":
            return httpx.Response(200, json={"message": "ok"})
        if path == "/measurements" and method == "GET":
            return httpx.Response(200, json=self.measurements)
        if path == "/import/impulse-response-data":
            if self.fail_imports:
                return httpx.Response(500, text="import failed")
            self.imports.append(payload)
            uuid = f"m{len(self.measurements) + 1}"
            self.measurements.append({"uuid": uuid, "title": payload["identifier"]})
            return httpx.Response(200, json={"message": "imported"})
        if path == "/groups" and method == "GET":
            return httpx.Response(200, json=self.groups)
        if path == "/groups" and method == "POST":
            group = {"uuid": f"g{len(self.groups) + 1}", "name": payload["name"]}
            self.groups.append(group)
            return httpx.Response(200, json=group)
        if path.startswith("/groups/") and path.endswith("/measurements"):
            self.grouped.append((path.split("/")[2], payload["uuid"]))
            return httpx.Response(200, json={"message": "ok"})
        return httpx.Response(404, text=f"no {method} {path}")

    def client(self) -> RewClient:
        return RewClient(transport=httpx.MockTransport(self.handler))
