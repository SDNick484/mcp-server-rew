"""`check`: is everything the measurement needs in place? Devices, mic calibration, REW, miniDSP, and clock drift.

Each step is reported as ok, warn, or fail; one failure never stops the other steps. REW being down is a warning
only, because REW is optional. Nothing here writes to the miniDSP or changes any level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from rew_subopt import audio, capture
from rew_subopt.config import Config
from rew_subopt.dsp.base import DeviceLimits, DspBackend
from rew_subopt.errors import CaptureRejected, ConfigError, DspError
from rew_subopt.rew import RewClient
from rew_subopt.workflow import Devices, find_devices, load_calibration, play_record

Status = Literal["ok", "warn", "fail"]
DRIFT_TEST_S = 30.0


@dataclass(frozen=True)
class CheckItem:
    name: str
    status: Status
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass(frozen=True)
class CheckReport:
    items: tuple[CheckItem, ...]
    drift_ppm: float | None = None
    limits: DeviceLimits | None = None

    @property
    def ok(self) -> bool:
        """True when nothing failed (warnings allowed)."""
        return all(i.status != "fail" for i in self.items)

    def item(self, name: str) -> CheckItem:
        for i in self.items:
            if i.name == name:
                return i
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "items": [i.to_dict() for i in self.items],
            "drift_ppm": self.drift_ppm,
            "limits": self.limits.to_dict() if self.limits is not None else None,
        }


def run_check(
    cfg: Config,
    io: audio.AudioIO,
    dsp: DspBackend | None,
    rew: RewClient | None,
    *,
    drift_s: float = DRIFT_TEST_S,
    drift_warn_ppm: float = capture.DRIFT_WARN_PPM,
) -> CheckReport:
    """Run every check and return the report. `dsp` None reports the miniDSP as failed (it could not be opened)."""
    items: list[CheckItem] = []

    devices: Devices | None = None
    try:
        devices = find_devices(io, cfg)
        items.append(
            CheckItem(
                "devices",
                "ok",
                f"output {devices.output.describe()}; input {devices.input.describe()}",
            )
        )
    except audio.AudioError as e:
        items.append(CheckItem("devices", "fail", str(e)))

    try:
        cal = load_calibration(cfg)
        lo, hi = float(cal.frequencies[0]), float(cal.frequencies[-1])
        text = f"{cal.frequencies.size} points, {lo:g} to {hi:g} Hz"
        if cal.sensitivity_db is None:
            items.append(CheckItem("calibration", "warn", f"{text}; no sensitivity line, so SPL cannot be shown"))
        else:
            items.append(CheckItem("calibration", "ok", f"{text}, sensitivity {cal.sensitivity_db:g} dB"))
    except ConfigError as e:
        items.append(CheckItem("calibration", "fail", str(e)))

    if rew is None:
        items.append(CheckItem("rew", "warn", "no REW client; measurements will not be pushed to REW"))
    elif rew.available():
        items.append(CheckItem("rew", "ok", f"REW API answering at {rew.base_url}"))
    else:
        items.append(
            CheckItem("rew", "warn", f"REW API not reachable at {rew.base_url}; measurements will not be pushed")
        )

    limits: DeviceLimits | None = None
    if dsp is None:
        items.append(CheckItem("dsp", "fail", "the DSP backend could not be opened"))
    else:
        try:
            limits = dsp.read_limits()
            dsp.read_state()
            items.append(
                CheckItem(
                    "dsp",
                    "ok",
                    f"reachable; max delay {limits.max_delay_ms:g} ms, {limits.peq_bands_per_output} PEQ bands per "
                    f"output, {limits.input_peq_bands} on the input",
                )
            )
        except DspError as e:
            items.append(CheckItem("dsp", "fail", str(e)))

    drift_ppm: float | None = None
    if devices is None:
        items.append(CheckItem("drift", "fail", "skipped: the audio devices were not found"))
    else:
        try:
            stim = capture.build_drift_stimulus(cfg, drift_s)
            rec = play_record(io, cfg, devices, stim.buffer)
            est = capture.estimate_drift(rec, stim, cfg, warn_ppm=drift_warn_ppm)
            drift_ppm = est.ppm
            if est.warn:
                items.append(
                    CheckItem(
                        "drift",
                        "warn",
                        f"clock drift {est.ppm:+.1f} ppm is above {drift_warn_ppm:g} ppm; check the sample rates "
                        "of both devices",
                    )
                )
            else:
                items.append(CheckItem("drift", "ok", f"clock drift {est.ppm:+.1f} ppm"))
        except (audio.AudioError, CaptureRejected) as e:
            items.append(CheckItem("drift", "fail", str(e)))

    return CheckReport(items=tuple(items), drift_ppm=drift_ppm, limits=limits)
