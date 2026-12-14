"""Exceptions the engine raises. Front ends (CLI, MCP) catch RewSubOptError and show its message."""

from __future__ import annotations


class RewSubOptError(Exception):
    """Base class for every error the engine raises on purpose."""


class ConfigError(RewSubOptError):
    """The config file is unreadable or invalid. `problems` lists every problem found, as plain sentences."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems) if self.problems else "invalid configuration")


class CaptureRejected(RewSubOptError):
    """A capture failed validation (no clean timing reference, clipping, low SNR, inconsistent repeats)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"capture rejected: {reason}")


class DspError(RewSubOptError):
    """The DSP backend failed, or refused a setting."""


class RewUnavailable(RewSubOptError):
    """The REW API is not reachable. REW is optional: callers skip REW pushes and warn."""
