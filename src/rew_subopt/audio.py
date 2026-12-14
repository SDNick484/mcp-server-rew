"""Audio device discovery and one play-and-record capture across two devices (HDMI out, USB mic in).

Playback and capture are separate clocks and separate devices, so the stream start offset varies from run to run. The
capture pipeline's acoustic timing reference makes that offset irrelevant; this module's job is to start both streams
together, never drop samples silently, and record long enough to cover the whole stimulus plus the decay tail.

`sounddevice` needs the PortAudio shared library at import time, so it is imported only inside `_load_backend`. Tests
inject a fake `AudioBackend`; the measure workflow can be tested end to end with a fake `AudioIO`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from rew_subopt.errors import RewSubOptError

Kind = Literal["input", "output"]
# A PortAudio stream callback: (data, frames, time_info, status). `status` is falsy when nothing went wrong.
StreamCallback = Callable[[Any, int, Any, Any], None]

STARTUP_GRACE_S = 5.0  # extra time to wait for the streams to finish beyond the expected duration


class AudioError(RewSubOptError):
    """Device lookup or audio I/O failed: no match, ambiguous match, unsupported rate, underrun, overflow."""


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float

    def channels(self, kind: Kind) -> int:
        return self.max_input_channels if kind == "input" else self.max_output_channels

    def describe(self) -> str:
        return (
            f"[{self.index}] {self.name} ({self.max_input_channels} in, {self.max_output_channels} out, "
            f"{self.default_samplerate:g} Hz)"
        )


class Stream(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class AudioBackend(Protocol):
    """The slice of PortAudio this module needs. The real one wraps sounddevice; tests fake it."""

    def query_devices(self) -> Sequence[Mapping[str, Any]]: ...

    def check_settings(self, device: int, kind: Kind, channels: int, sample_rate: int) -> None:
        """Raise (any exception) if the device cannot run `channels` at `sample_rate`."""
        ...

    def open_stream(
        self, device: int, kind: Kind, channels: int, sample_rate: int, callback: StreamCallback
    ) -> Stream: ...


class AudioIO(Protocol):
    """What the measure workflow needs. `PortAudioIO` is the real one; tests use a fake returning synthetic audio."""

    def list_devices(self) -> list[DeviceInfo]: ...

    def find_device(self, substring: str, kind: Kind) -> DeviceInfo: ...

    def play_record(
        self,
        play_buffer: NDArray[np.float32],
        out_dev: int,
        out_channels: int,
        in_dev: int,
        sample_rate: int,
        tail_s: float,
    ) -> NDArray[np.float32]: ...


# --- discovery -------------------------------------------------------------------------------------------------


def devices_from(backend: AudioBackend) -> list[DeviceInfo]:
    out: list[DeviceInfo] = []
    for i, d in enumerate(backend.query_devices()):
        out.append(
            DeviceInfo(
                index=i,
                name=str(d["name"]),
                max_input_channels=int(d["max_input_channels"]),
                max_output_channels=int(d["max_output_channels"]),
                default_samplerate=float(d["default_samplerate"]),
            )
        )
    return out


def match_device(devices: Sequence[DeviceInfo], substring: str, kind: Kind) -> DeviceInfo:
    """The one device whose name contains `substring` (case-insensitive) and that has channels of `kind`.

    Raises AudioError listing the candidates when there is no match or more than one.
    """
    needle = substring.strip().lower()
    capable = [d for d in devices if d.channels(kind) > 0]
    hits = [d for d in capable if needle and needle in d.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        listing = "; ".join(d.describe() for d in capable) or "none"
        raise AudioError(f"No {kind} device name contains {substring!r}. {kind.capitalize()} devices: {listing}.")
    listing = "; ".join(d.describe() for d in hits)
    raise AudioError(f"{substring!r} matches {len(hits)} {kind} devices: {listing}. Use a longer, unique substring.")


# --- play and record -------------------------------------------------------------------------------------------


def record_frames(n_play_frames: int, sample_rate: int, tail_s: float) -> int:
    """Frames to record: the whole stimulus plus the decay tail."""
    return n_play_frames + int(round(tail_s * sample_rate))


def run_play_record(
    backend: AudioBackend,
    play_buffer: NDArray[np.float32],
    out_dev: int,
    out_channels: int,
    in_dev: int,
    sample_rate: int,
    tail_s: float,
) -> NDArray[np.float32]:
    """Play `play_buffer` (frames x out_channels) on `out_dev` and record mono from `in_dev`.

    Channels of the buffer that are all zero stay silent, so the buffer decides which outputs carry signal. The
    recording covers the stimulus plus `tail_s`. Raises AudioError on an unsupported rate, an underrun, an overflow,
    or a stream that stalls; a damaged recording is never returned.
    """
    play = np.asarray(play_buffer, dtype=np.float32)
    if play.ndim != 2 or play.shape[1] != out_channels or play.shape[0] == 0:
        raise AudioError(f"play_buffer must be shaped (frames, {out_channels}), got {tuple(play.shape)}.")
    if tail_s < 0:
        raise AudioError(f"tail_s must be 0 or more, got {tail_s:g}.")
    checks: tuple[tuple[int, Kind, int], ...] = ((out_dev, "output", out_channels), (in_dev, "input", 1))
    for dev, kind, channels in checks:
        try:
            backend.check_settings(dev, kind, channels, sample_rate)
        except Exception as e:  # PortAudio raises its own error types; report them as ours
            raise AudioError(
                f"The {kind} device {dev} cannot run {channels} channel(s) at {sample_rate} Hz: {e}"
            ) from e

    total = record_frames(play.shape[0], sample_rate, tail_s)
    recording = np.zeros((total, 1), dtype=np.float32)
    problems: list[str] = []
    done = threading.Event()
    state = {"played": 0, "recorded": 0}

    def out_cb(outdata: Any, frames: int, time: Any, status: Any) -> None:
        if status:
            problems.append(f"output: {status}")
        start = state["played"]
        chunk = play[start : start + frames]
        outdata[: len(chunk)] = chunk
        outdata[len(chunk) :] = 0.0
        state["played"] = start + frames

    def in_cb(indata: Any, frames: int, time: Any, status: Any) -> None:
        if status:
            problems.append(f"input: {status}")
        start = state["recorded"]
        n = min(frames, total - start)
        if n > 0:
            recording[start : start + n] = np.asarray(indata, dtype=np.float32).reshape(frames, -1)[:n, :1]
            state["recorded"] = start + n
        if state["recorded"] >= total:
            done.set()

    streams: list[Stream] = []
    try:
        # The input starts first so the recording always covers the whole stimulus; the timing reference in the
        # capture absorbs the remaining offset between the two clocks.
        streams.append(backend.open_stream(in_dev, "input", 1, sample_rate, in_cb))
        streams.append(backend.open_stream(out_dev, "output", out_channels, sample_rate, out_cb))
        for s in streams:
            s.start()
        finished = done.wait(timeout=total / sample_rate + STARTUP_GRACE_S)
    except AudioError:
        raise
    except Exception as e:
        raise AudioError(f"Audio stream failed: {e}") from e
    finally:
        for s in streams:
            try:
                s.stop()
            finally:
                s.close()
    if problems:
        raise AudioError(
            f"Audio glitch, recording discarded ({len(problems)} report(s), first: {problems[0]}). "
            "Close other audio programs, raise the buffer size, or try again."
        )
    if not finished:
        raise AudioError(f"The input stream stalled after {state['recorded']} of {total} frames; recording discarded.")
    return recording[:, 0].copy()


# --- the real backend ------------------------------------------------------------------------------------------


class _SoundDeviceBackend:
    """AudioBackend over sounddevice. Constructed only through `_load_backend`, which imports it lazily."""

    def __init__(self, sd: Any) -> None:
        self._sd = sd

    def query_devices(self) -> Sequence[Mapping[str, Any]]:
        return list(self._sd.query_devices())

    def check_settings(self, device: int, kind: Kind, channels: int, sample_rate: int) -> None:
        check = self._sd.check_input_settings if kind == "input" else self._sd.check_output_settings
        check(device=device, channels=channels, dtype="float32", samplerate=sample_rate)

    def open_stream(self, device: int, kind: Kind, channels: int, sample_rate: int, callback: StreamCallback) -> Stream:
        cls = self._sd.InputStream if kind == "input" else self._sd.OutputStream
        stream: Stream = cls(
            device=device, channels=channels, samplerate=sample_rate, dtype="float32", callback=callback
        )
        return stream


def _load_backend() -> AudioBackend:
    try:
        import sounddevice  # lazily: it needs the PortAudio shared library at import time
    except (ImportError, OSError) as e:
        raise AudioError(f"sounddevice or the PortAudio library is not available: {e}") from e
    return _SoundDeviceBackend(sounddevice)


class PortAudioIO:
    """The real AudioIO. Pass a fake `backend` in tests; by default PortAudio is loaded on first use."""

    def __init__(self, backend: AudioBackend | None = None) -> None:
        self._backend = backend

    @property
    def backend(self) -> AudioBackend:
        if self._backend is None:
            self._backend = _load_backend()
        return self._backend

    def list_devices(self) -> list[DeviceInfo]:
        return devices_from(self.backend)

    def find_device(self, substring: str, kind: Kind) -> DeviceInfo:
        return match_device(self.list_devices(), substring, kind)

    def play_record(
        self,
        play_buffer: NDArray[np.float32],
        out_dev: int,
        out_channels: int,
        in_dev: int,
        sample_rate: int,
        tail_s: float,
    ) -> NDArray[np.float32]:
        return run_play_record(self.backend, play_buffer, out_dev, out_channels, in_dev, sample_rate, tail_s)


def list_devices(backend: AudioBackend | None = None) -> list[DeviceInfo]:
    return PortAudioIO(backend).list_devices()


def find_device(substring: str, kind: Kind, backend: AudioBackend | None = None) -> DeviceInfo:
    return PortAudioIO(backend).find_device(substring, kind)


def play_record(
    play_buffer: NDArray[np.float32],
    out_dev: int,
    out_channels: int,
    in_dev: int,
    sample_rate: int,
    tail_s: float,
    backend: AudioBackend | None = None,
) -> NDArray[np.float32]:
    return PortAudioIO(backend).play_record(play_buffer, out_dev, out_channels, in_dev, sample_rate, tail_s)
