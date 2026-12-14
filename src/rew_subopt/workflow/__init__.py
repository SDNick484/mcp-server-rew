"""The guided measurement workflow: `check`, `level`, and `measure`, as engine functions.

The CLI commands and the MCP server are thin layers over these. Every function takes its hardware as arguments: an
`audio.AudioIO` for playback and capture, a `DspBackend` for the miniDSP, and an optional `RewClient`, so tests run
end to end with fakes. Results are summaries (numbers, labels, and file paths), never sample arrays.

This module holds what the three workflows share: finding the audio devices, one play-and-record of a buffer, opening
the DSP backend named in the config, and the two miniDSP guards a measurement runs under.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rew_subopt import audio
from rew_subopt.cal import Calibration, load_cal
from rew_subopt.config import Config
from rew_subopt.dsp import minidsp
from rew_subopt.dsp.base import DspBackend
from rew_subopt.errors import DspError

RECORD_TAIL_S = 0.5  # recorded beyond the end of each play buffer, on top of the buffer's own silent tail


@dataclass(frozen=True)
class Devices:
    """The output (HDMI) and input (mic) devices the config names, resolved to PortAudio indices."""

    output: audio.DeviceInfo
    input: audio.DeviceInfo


def find_devices(io: audio.AudioIO, cfg: Config) -> Devices:
    """Resolve `[audio] output_device` and `input_device`. Raises AudioError naming the candidates."""
    return Devices(
        output=io.find_device(cfg.audio.output_device, "output"),
        input=io.find_device(cfg.audio.input_device, "input"),
    )


def play_record(
    io: audio.AudioIO, cfg: Config, devices: Devices, buffer: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Play `buffer` (samples x output channels) and return the mono recording as float64."""
    rec = io.play_record(
        np.ascontiguousarray(buffer, dtype=np.float32),
        devices.output.index,
        cfg.audio.output_channels,
        devices.input.index,
        cfg.audio.sample_rate,
        RECORD_TAIL_S,
    )
    out: npt.NDArray[np.float64] = np.asarray(rec, dtype=np.float64).reshape(-1)
    return out


def load_calibration(cfg: Config) -> Calibration:
    """The mic calibration from `[mic] cal_file`. Raises ConfigError if it is missing or invalid."""
    return load_cal(cfg.mic.cal_file)


def open_dsp(cfg: Config, backup_dir: Path) -> DspBackend:
    """The DSP backend `[dsp] backend` names, backing up into `backup_dir`."""
    if cfg.dsp.backend == "minidsp":
        return minidsp.MinidspBackend.from_config(cfg, backup_dir)
    raise DspError(f"unknown DSP backend {cfg.dsp.backend!r}")


def sub_labels(cfg: Config) -> list[str]:
    """The sub labels from `[dsp] outputs`, sorted, so captures always run in the same order."""
    return sorted(cfg.dsp.outputs)


# --- the miniDSP guards ----------------------------------------------------------------------------------------
#
# The guards live with the backend (`dsp/minidsp.py`), typed for it. These two dispatch on the backend so the
# workflow itself only knows `DspBackend`; a second backend adds its own branch here.


def neutral_guard(dsp: DspBackend, backup_dir: Path) -> AbstractContextManager[Path]:
    """Back up, set the owned settings to neutral, and restore the backup on exit (also on an error or Ctrl-C)."""
    if isinstance(dsp, minidsp.MinidspBackend):
        return minidsp.neutral_for_measurement(dsp, backup_dir)
    raise DspError(f"no measurement guard for the {type(dsp).__name__} backend")


def isolate_guard(dsp: DspBackend, keep: str, backup_dir: Path) -> AbstractContextManager[None]:
    """Mute every sub output but `keep` for the block, then put every mute back (also on an error or Ctrl-C)."""
    if isinstance(dsp, minidsp.MinidspBackend):
        return minidsp.muted_except(dsp, keep, backup_dir)
    raise DspError(f"no mute guard for the {type(dsp).__name__} backend")
