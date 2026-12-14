"""DSP state types and the abstract backend. No implementation here: a backend (miniDSP) subclasses DspBackend.

Everything below round-trips to and from JSON-able dicts (`to_dict` / `from_dict`): backup files and the session
store use that form.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PeqBand:
    freq_hz: float
    q: float
    gain_db: float
    bypass: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"freq_hz": self.freq_hz, "q": self.q, "gain_db": self.gain_db, "bypass": self.bypass}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PeqBand:
        return cls(float(d["freq_hz"]), float(d["q"]), float(d["gain_db"]), bool(d.get("bypass", False)))


@dataclass(frozen=True)
class OutputSettings:
    """What the tool owns on one sub output."""

    gain_db: float = 0.0
    delay_ms: float = 0.0
    invert: bool = False
    mute: bool = False
    peq: tuple[PeqBand, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain_db": self.gain_db,
            "delay_ms": self.delay_ms,
            "invert": self.invert,
            "mute": self.mute,
            "peq": [b.to_dict() for b in self.peq],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OutputSettings:
        return cls(
            float(d["gain_db"]),
            float(d["delay_ms"]),
            bool(d["invert"]),
            bool(d["mute"]),
            tuple(PeqBand.from_dict(b) for b in d.get("peq", [])),
        )


@dataclass(frozen=True)
class DspState:
    """The owned settings: each sub output (keyed by sub label, e.g. "A") and the shared input PEQ."""

    outputs: dict[str, OutputSettings] = field(default_factory=dict)
    input_peq: tuple[PeqBand, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "outputs": {label: o.to_dict() for label, o in sorted(self.outputs.items())},
            "input_peq": [b.to_dict() for b in self.input_peq],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DspState:
        return cls(
            {label: OutputSettings.from_dict(o) for label, o in d["outputs"].items()},
            tuple(PeqBand.from_dict(b) for b in d.get("input_peq", [])),
        )


@dataclass(frozen=True)
class DeviceLimits:
    """What the device accepts. Read from the device or configured; the defaults are the 2x4 HD's expected shape and
    are unverified on hardware."""

    max_delay_ms: float = 20.0
    delay_step_ms: float = 1000.0 / 96000.0  # one sample at the DSP rate
    gain_step_db: float = 0.1
    gain_range_db: tuple[float, float] = (-127.0, 12.0)
    q_range: tuple[float, float] = (0.4, 128.0)
    freq_range_hz: tuple[float, float] = (10.0, 20000.0)
    peq_bands_per_output: int = 10
    input_peq_bands: int = 10
    dsp_sample_rate: int = 96000

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_delay_ms": self.max_delay_ms,
            "delay_step_ms": self.delay_step_ms,
            "gain_step_db": self.gain_step_db,
            "gain_range_db": list(self.gain_range_db),
            "q_range": list(self.q_range),
            "freq_range_hz": list(self.freq_range_hz),
            "peq_bands_per_output": self.peq_bands_per_output,
            "input_peq_bands": self.input_peq_bands,
            "dsp_sample_rate": self.dsp_sample_rate,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DeviceLimits:
        g = d["gain_range_db"]
        q = d["q_range"]
        f = d["freq_range_hz"]
        return cls(
            float(d["max_delay_ms"]),
            float(d["delay_step_ms"]),
            float(d["gain_step_db"]),
            (float(g[0]), float(g[1])),
            (float(q[0]), float(q[1])),
            (float(f[0]), float(f[1])),
            int(d["peq_bands_per_output"]),
            int(d["input_peq_bands"]),
            int(d["dsp_sample_rate"]),
        )


def bypassed_bands(count: int) -> tuple[PeqBand, ...]:
    """`count` unused PEQ slots: bypassed, 0 dB."""
    return tuple(PeqBand(freq_hz=1000.0, q=1.0, gain_db=0.0, bypass=True) for _ in range(count))


def neutral(labels: list[str], limits: DeviceLimits) -> DspState:
    """The owned state a measurement runs under: 0 dB, 0 ms, no invert, not muted, every PEQ slot bypassed."""
    return DspState(
        outputs={label: OutputSettings(peq=bypassed_bands(limits.peq_bands_per_output)) for label in sorted(labels)},
        input_peq=bypassed_bands(limits.input_peq_bands),
    )


class DspBackend(abc.ABC):
    """A DSP the tool can drive. Only the owned settings are read and written; routing, crossovers, input gain and
    master volume are never touched."""

    @abc.abstractmethod
    def read_state(self) -> DspState:
        """The device's current owned settings."""

    @abc.abstractmethod
    def write_state(self, state: DspState) -> None:
        """Write every owned setting, bypassing unused PEQ slots. Callers save a backup first."""

    @abc.abstractmethod
    def set_mute(self, label: str, mute: bool) -> None:
        """Mute or unmute one sub output."""

    @abc.abstractmethod
    def read_limits(self) -> DeviceLimits:
        """What the device accepts."""
