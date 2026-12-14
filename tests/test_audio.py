from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from rew_subopt import audio
from rew_subopt.audio import AudioError, DeviceInfo, Kind

SR = 48000
RAW = [
    {
        "name": "HDA Intel PCH: HDMI 0 (hw:0,3)",
        "max_input_channels": 0,
        "max_output_channels": 8,
        "default_samplerate": 48000.0,
    },
    {
        "name": "HDA Intel PCH: HDMI 1 (hw:0,7)",
        "max_input_channels": 0,
        "max_output_channels": 8,
        "default_samplerate": 48000.0,
    },
    {
        "name": "UMIK-1: USB Audio (hw:2,0)",
        "max_input_channels": 2,
        "max_output_channels": 0,
        "default_samplerate": 48000.0,
    },
    {"name": "default", "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 44100.0},
]


class FakeStream:
    def __init__(self, backend: FakeBackend, kind: Kind, channels: int, callback: Any) -> None:
        self.backend, self.kind, self.channels, self.callback = backend, kind, channels, callback
        self.started = self.stopped = self.closed = False

    def start(self) -> None:
        self.started = True
        self.backend.started.append(self.kind)
        if self.kind == "output":  # drive both clocks once the output (the last to start) is running
            self.backend.drive()

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    """Drives the callbacks synchronously in blocks. `signal` is what the mic hears; flags inject glitches."""

    def __init__(self, signal: NDArray[np.float32] | None = None, block: int = 1024) -> None:
        self.streams: list[FakeStream] = []
        self.started: list[str] = []
        self.played: list[NDArray[np.float32]] = []
        self.signal = signal
        self.block = block
        self.overflow_at: int | None = None
        self.underflow_at: int | None = None
        self.unsupported: set[str] = set()
        self.stall = False

    def query_devices(self) -> Sequence[Mapping[str, Any]]:
        return RAW

    def check_settings(self, device: int, kind: Kind, channels: int, sample_rate: int) -> None:
        if kind in self.unsupported:
            raise ValueError("Invalid sample rate")

    def open_stream(self, device: int, kind: Kind, channels: int, sample_rate: int, callback: Any) -> FakeStream:
        s = FakeStream(self, kind, channels, callback)
        self.streams.append(s)
        return s

    def stream(self, kind: str) -> FakeStream:
        return next(s for s in self.streams if s.kind == kind)

    def drive(self) -> None:
        out, inp = self.stream("output"), self.stream("input")
        n = 0
        while not (self.stall and n > 0):
            outdata = np.zeros((self.block, out.channels), dtype=np.float32)
            out.callback(outdata, self.block, None, "output underflow" if n == self.underflow_at else "")
            self.played.append(outdata)
            heard = np.zeros((self.block, 1), dtype=np.float32)
            if self.signal is not None:
                chunk = self.signal[n * self.block : (n + 1) * self.block]
                heard[: len(chunk), 0] = chunk
            inp.callback(heard, self.block, None, "input overflow" if n == self.overflow_at else "")
            n += 1
            if n * self.block >= 10 * SR:
                break


def make_buffer(frames: int = 3000, channels: int = 8, used: tuple[int, ...] = (3,)) -> NDArray[np.float32]:
    buf = np.zeros((frames, channels), dtype=np.float32)
    for c in used:
        buf[:, c] = np.linspace(-0.5, 0.5, frames, dtype=np.float32)
    return buf


# --- device matching -------------------------------------------------------------------------------------------


def test_list_devices_reads_the_backend() -> None:
    devices = audio.list_devices(FakeBackend())
    assert [d.index for d in devices] == [0, 1, 2, 3]
    assert devices[2].name.startswith("UMIK-1") and devices[2].max_input_channels == 2


def test_find_device_unique_match_is_case_insensitive() -> None:
    assert audio.find_device("umik-1", "input", FakeBackend()).index == 2


def test_find_device_only_considers_devices_of_that_kind() -> None:
    # "HDMI" would match nothing as an input even though two HDMI outputs exist.
    with pytest.raises(AudioError, match="No input device"):
        audio.find_device("HDMI", "input", FakeBackend())


def test_find_device_ambiguous_lists_candidates() -> None:
    with pytest.raises(AudioError) as e:
        audio.find_device("HDMI", "output", FakeBackend())
    msg = str(e.value)
    assert "matches 2 output devices" in msg and "[0]" in msg and "[1]" in msg and "[2]" not in msg


def test_find_device_missing_lists_available_devices() -> None:
    with pytest.raises(AudioError) as e:
        audio.find_device("Nonexistent", "output", FakeBackend())
    msg = str(e.value)
    assert "'Nonexistent'" in msg and "[0]" in msg and "[3]" in msg and "UMIK" not in msg


def test_empty_substring_never_matches() -> None:
    with pytest.raises(AudioError):
        audio.find_device("  ", "input", FakeBackend())


def test_device_info_describe() -> None:
    d = DeviceInfo(index=3, name="X", max_input_channels=1, max_output_channels=0, default_samplerate=48000.0)
    assert d.describe() == "[3] X (1 in, 0 out, 48000 Hz)"


# --- play_record -----------------------------------------------------------------------------------------------


def test_recording_covers_stimulus_plus_tail() -> None:
    fb = FakeBackend()
    rec = audio.play_record(make_buffer(3000), 0, 8, 2, SR, 0.5, backend=fb)
    assert rec.shape == (3000 + 24000,)
    assert rec.dtype == np.float32
    assert audio.record_frames(3000, SR, 0.5) == 27000


def test_recording_returns_what_the_mic_heard() -> None:
    heard = np.arange(100, dtype=np.float32) / 100
    rec = audio.play_record(make_buffer(500), 0, 8, 2, SR, 0.0, backend=FakeBackend(signal=heard))
    assert np.array_equal(rec[:100], heard)
    assert not rec[100:].any()


def test_signal_only_on_the_channels_the_buffer_uses() -> None:
    fb = FakeBackend()
    audio.play_record(make_buffer(3000, used=(3,)), 0, 8, 2, SR, 0.1, backend=fb)
    played = np.concatenate(fb.played)
    assert played.shape[1] == 8
    assert played[:, 3].any()
    assert not np.delete(played, 3, axis=1).any()


def test_playback_matches_the_buffer_then_silence() -> None:
    fb = FakeBackend(block=700)  # blocks that do not divide the buffer evenly
    buf = make_buffer(3000)
    audio.play_record(buf, 0, 8, 2, SR, 0.2, backend=fb)
    played = np.concatenate(fb.played)
    assert np.array_equal(played[:3000], buf)
    assert not played[3000:].any()


def test_input_starts_before_output_and_streams_are_closed() -> None:
    fb = FakeBackend()
    audio.play_record(make_buffer(), 0, 8, 2, SR, 0.1, backend=fb)
    assert fb.started == ["input", "output"]
    assert all(s.stopped and s.closed for s in fb.streams)
    assert fb.stream("input").channels == 1 and fb.stream("output").channels == 8


def test_input_overflow_raises_instead_of_returning_a_damaged_recording() -> None:
    fb = FakeBackend()
    fb.overflow_at = 2
    with pytest.raises(AudioError, match="input overflow"):
        audio.play_record(make_buffer(), 0, 8, 2, SR, 0.1, backend=fb)
    assert all(s.closed for s in fb.streams)


def test_output_underrun_raises() -> None:
    fb = FakeBackend()
    fb.underflow_at = 1
    with pytest.raises(AudioError, match="output underflow"):
        audio.play_record(make_buffer(), 0, 8, 2, SR, 0.1, backend=fb)


def test_unsupported_sample_rate_is_an_error_not_a_resample() -> None:
    fb = FakeBackend()
    fb.unsupported = {"input"}
    with pytest.raises(AudioError, match="input device 2 cannot run 1 channel"):
        audio.play_record(make_buffer(), 0, 8, 2, SR, 0.1, backend=fb)
    assert fb.streams == []  # nothing was opened


def test_stalled_input_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio, "STARTUP_GRACE_S", 0.0)
    fb = FakeBackend()
    fb.stall = True
    with pytest.raises(AudioError, match="stalled"):
        audio.play_record(make_buffer(3000), 0, 8, 2, SR, 0.0, backend=fb)


@pytest.mark.parametrize(
    "buf", [np.zeros(100, dtype=np.float32), np.zeros((100, 4), dtype=np.float32), np.zeros((0, 8), dtype=np.float32)]
)
def test_bad_buffer_shape_is_rejected(buf: NDArray[np.float32]) -> None:
    with pytest.raises(AudioError, match="play_buffer must be shaped"):
        audio.play_record(buf, 0, 8, 2, SR, 0.1, backend=FakeBackend())


def test_negative_tail_is_rejected() -> None:
    with pytest.raises(AudioError, match="tail_s"):
        audio.play_record(make_buffer(), 0, 8, 2, SR, -1.0, backend=FakeBackend())


def test_fake_io_satisfies_the_audioio_protocol() -> None:
    io: audio.AudioIO = audio.PortAudioIO(FakeBackend())
    assert io.find_device("UMIK", "input").index == 2
