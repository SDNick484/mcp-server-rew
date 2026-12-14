"""A deterministic modal room: complex responses and impulse responses for subs at known positions.

Model. A rectangular, rigid-walled room of Lx x Ly x Lz metres has modes cos(nx pi x / Lx) cos(ny pi y / Ly)
cos(nz pi z / Lz) at f = (c / 2) sqrt((nx / Lx)^2 + (ny / Ly)^2 + (nz / Lz)^2). With a volume-velocity source the
pressure at a receiver is

    P(w) = j w rho0 * [ e^(-j w r / c) * c^2 sum_n psi_n(s) psi_n(p) / (Lambda_n (wn^2 - w^2 + 2 j d_n w))
                        + e^(-j w r / c) / (4 pi r) ]

where r is the source to receiver distance, d_n = ln(1000) / RT60_n is the modal decay rate, Lambda_n = V / (ex ey ez)
with e = 1 for a zero index and 2 otherwise, and the last term is the direct path. The delay e^(-j w r / c) on the modal
sum makes the arrival time follow the distance (the reverberant field cannot start before the direct sound). The source
response is multiplied by a sensitivity and optional 2nd-order Butterworth high-pass (roll-off) and low-pass.

The impulse response is the inverse real FFT of the same function on the uniform grid k * fs / length, so the FFT of
`impulse` equals `response` at those frequencies by construction (up to the DC and Nyquist bins, which are real).
Choose `length` long enough that the decay and the arrival delay fit (circular wrap otherwise).

Everything is a pure function of its inputs: no random state, no clock.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from rew_subopt.grid import Response

SPEED_OF_SOUND = 343.0  # m/s
AIR_DENSITY = 1.204  # kg/m^3
_LN1000 = math.log(1000.0)

Position = tuple[float, float, float]


@dataclass(frozen=True)
class Mode:
    """One room mode: integer indices, frequency in Hz, and its kind."""

    nx: int
    ny: int
    nz: int
    frequency: float

    @property
    def kind(self) -> str:
        """axial (one non-zero index), tangential (two), or oblique (three)."""
        n = sum(1 for i in (self.nx, self.ny, self.nz) if i)
        return ("axial", "tangential", "oblique")[n - 1]


@dataclass(frozen=True)
class Source:
    """A subwoofer: where it is and how it differs from another one.

    sensitivity_db scales the output; highpass_hz and lowpass_hz are 2nd-order Butterworth corners (None for off).
    """

    position: Position
    sensitivity_db: float = 0.0
    highpass_hz: float | None = None
    lowpass_hz: float | None = None

    def transfer(self, f: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
        """The source's own complex response at frequencies f (Hz)."""
        h: npt.NDArray[np.complex128] = np.full(f.shape, 10.0 ** (self.sensitivity_db / 20.0), dtype=np.complex128)
        s = 1j * f
        if self.highpass_hz:
            w = s / self.highpass_hz
            h = h * (w * w) / (w * w + math.sqrt(2.0) * w + 1.0)
        if self.lowpass_hz:
            w = s / self.lowpass_hz
            h = h / (w * w + math.sqrt(2.0) * w + 1.0)
        return h


@dataclass(frozen=True)
class Room:
    """A rectangular room. rt60_s is one decay time for every mode, or rt60_of_hz maps a mode frequency to its RT60."""

    dimensions: tuple[float, float, float]
    rt60_s: float = 0.5
    rt60_of_hz: Callable[[float], float] | None = None
    max_mode_hz: float = 300.0
    direct_path: bool = True
    speed_of_sound: float = SPEED_OF_SOUND
    _modes: tuple[Mode, ...] = field(init=False, repr=False, compare=False, default=())

    def __post_init__(self) -> None:
        if len(self.dimensions) != 3 or min(self.dimensions) <= 0:
            raise ValueError("dimensions must be three positive lengths in metres")
        if self.rt60_s <= 0:
            raise ValueError("rt60_s must be positive")
        if self.max_mode_hz <= 0:
            raise ValueError("max_mode_hz must be positive")
        object.__setattr__(self, "_modes", self._enumerate_modes())

    @property
    def volume(self) -> float:
        lx, ly, lz = self.dimensions
        return lx * ly * lz

    def _enumerate_modes(self) -> tuple[Mode, ...]:
        c = self.speed_of_sound
        lx, ly, lz = self.dimensions
        limits = [int(2.0 * self.max_mode_hz * length / c) for length in (lx, ly, lz)]
        found = []
        for nx, ny, nz in itertools.product(*(range(m + 1) for m in limits)):
            if nx == ny == nz == 0:
                continue
            f = 0.5 * c * math.sqrt((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2)
            if f <= self.max_mode_hz:
                found.append(Mode(nx, ny, nz, f))
        found.sort(key=lambda m: (m.frequency, m.nx, m.ny, m.nz))
        return tuple(found)

    @property
    def modes(self) -> tuple[Mode, ...]:
        """Every mode up to max_mode_hz, sorted by frequency (ties by indices)."""
        return self._modes

    def _check_inside(self, position: Position) -> None:
        if len(position) != 3 or any(not (0.0 <= p <= d) for p, d in zip(position, self.dimensions, strict=True)):
            raise ValueError(f"position {position!r} is outside the room {self.dimensions!r}")

    def mode_shape(self, position: Position) -> npt.NDArray[np.float64]:
        """psi_n(position) for every mode, in `modes` order."""
        self._check_inside(position)
        x, y, z = position
        lx, ly, lz = self.dimensions
        return np.array(
            [
                math.cos(m.nx * math.pi * x / lx)
                * math.cos(m.ny * math.pi * y / ly)
                * math.cos(m.nz * math.pi * z / lz)
                for m in self._modes
            ],
            dtype=np.float64,
        )

    def excited_modes(self, position: Position, threshold: float = 0.1) -> list[Mode]:
        """Modes whose shape magnitude at position is at least threshold (1.0 is an antinode, 0 a node)."""
        psi = self.mode_shape(position)
        return [m for m, p in zip(self._modes, psi, strict=True) if abs(p) >= threshold]

    def distance(self, a: Position, b: Position) -> float:
        return math.dist(a, b)

    def _decay_rates(self) -> npt.NDArray[np.float64]:
        rt = [self.rt60_of_hz(m.frequency) if self.rt60_of_hz else self.rt60_s for m in self._modes]
        if any(t <= 0 for t in rt):
            raise ValueError("RT60 must be positive for every mode")
        return _LN1000 / np.array(rt, dtype=np.float64)

    def _transfer(self, source: Source, seat: Position, f: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
        r = max(self.distance(source.position, seat), 0.05)  # floor keeps the direct term finite when coincident
        w = 2.0 * np.pi * f
        tau = r / self.speed_of_sound
        psi = self.mode_shape(source.position) * self.mode_shape(seat)
        lam = np.array(
            [
                self.volume / ((1 if m.nx == 0 else 2) * (1 if m.ny == 0 else 2) * (1 if m.nz == 0 else 2))
                for m in self._modes
            ]
        )
        wn = 2.0 * np.pi * np.array([m.frequency for m in self._modes])
        delta = self._decay_rates()
        modal = np.zeros(f.shape, dtype=np.complex128)
        if len(self._modes):
            denom = wn[None, :] ** 2 - w[:, None] ** 2 + 2j * delta[None, :] * w[:, None]
            # Modal Green's function (Kuttruff, Room Acoustics, modal expansion): the modal sum carries c^2, so
            # with Lambda = V / (e_x e_y e_z) it has the strength of the free-field term 1 / (4 pi r).
            modal = self.speed_of_sound**2 * ((psi / lam)[None, :] / denom).sum(axis=1)
        total = modal
        if self.direct_path:
            total = total + 1.0 / (4.0 * np.pi * r)
        pressure: npt.NDArray[np.complex128] = 1j * w * AIR_DENSITY * np.exp(-1j * w * tau) * total
        out: npt.NDArray[np.complex128] = pressure * source.transfer(f)
        return out

    def response(self, sub: Source, seat: Position, grid: npt.NDArray[np.float64]) -> Response:
        """The complex response from sub to seat on the frequency grid (Hz, strictly increasing)."""
        self._check_inside(sub.position)
        self._check_inside(seat)
        f = np.asarray(grid, dtype=np.float64)
        return Response(f, self._transfer(sub, seat, f))

    def impulse(self, sub: Source, seat: Position, sample_rate: float, length: int) -> npt.NDArray[np.float64]:
        """The impulse response, `length` samples: the inverse real FFT of the response at k * fs / length."""
        if length < 2 or sample_rate <= 0:
            raise ValueError("length must be at least 2 and sample_rate positive")
        self._check_inside(sub.position)
        self._check_inside(seat)
        f = np.fft.rfftfreq(length, 1.0 / sample_rate).astype(np.float64)
        h = self._transfer(sub, seat, f)
        h[0] = h[0].real
        if length % 2 == 0:
            h[-1] = h[-1].real
        ir: npt.NDArray[np.float64] = np.fft.irfft(h, n=length)
        return ir


@dataclass(frozen=True)
class Scenario:
    """A room with named subs and seats, shared by tests."""

    room: Room
    subs: Mapping[str, Source]
    seats: Mapping[str, Position]

    def response(self, sub: str, seat: str, grid: npt.NDArray[np.float64]) -> Response:
        return self.room.response(self.subs[sub], self.seats[seat], grid)

    def impulse(self, sub: str, seat: str, sample_rate: float, length: int) -> npt.NDArray[np.float64]:
        return self.room.impulse(self.subs[sub], self.seats[seat], sample_rate, length)

    def h_matrix(self, grid: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
        """H[s, p, f] in the order of `subs` then `seats`."""
        h = np.empty((len(self.subs), len(self.seats), len(grid)), dtype=np.complex128)
        for i, sub in enumerate(self.subs.values()):
            for j, seat in enumerate(self.seats.values()):
                h[i, j] = self.room.response(sub, seat, grid).values
        return h


def small_room() -> Scenario:
    """A 4.5 x 3.6 x 2.5 m room, two different subs (Sub A and Sub B), three seats."""
    return Scenario(
        room=Room((4.5, 3.6, 2.5), rt60_s=0.45),
        subs={
            "Sub A": Source((0.3, 0.3, 0.2), sensitivity_db=0.0, highpass_hz=25.0, lowpass_hz=120.0),
            "Sub B": Source((4.2, 1.8, 0.2), sensitivity_db=-3.0, highpass_hz=30.0, lowpass_hz=100.0),
        },
        seats={"Seat 1": (2.2, 2.4, 1.1), "Seat 2": (2.9, 2.6, 1.1), "Seat 3": (2.6, 2.1, 1.1)},
    )


def medium_room() -> Scenario:
    """A 6.0 x 4.8 x 2.7 m room, two different subs (Sub A and Sub B), five seats."""
    return Scenario(
        room=Room((6.0, 4.8, 2.7), rt60_s=0.6),
        subs={
            "Sub A": Source((0.4, 0.4, 0.25), sensitivity_db=0.0, highpass_hz=22.0, lowpass_hz=120.0),
            "Sub B": Source((5.6, 2.4, 0.25), sensitivity_db=-2.0, highpass_hz=28.0, lowpass_hz=90.0),
        },
        seats={
            "Seat 1": (3.6, 1.8, 1.1),
            "Seat 2": (3.6, 2.4, 1.1),
            "Seat 3": (3.6, 3.0, 1.1),
            "Seat 4": (4.4, 2.1, 1.1),
            "Seat 5": (4.4, 2.7, 1.1),
        },
    )


PRESETS: dict[str, Callable[[], Scenario]] = {"small": small_room, "medium": medium_room}


def preset(name: str) -> Scenario:
    """A named preset scenario: "small" or "medium"."""
    try:
        return PRESETS[name]()
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None
