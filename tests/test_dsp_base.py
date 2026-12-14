from __future__ import annotations

import json

import pytest

from rew_subopt.dsp.base import (
    DeviceLimits,
    DspBackend,
    DspState,
    OutputSettings,
    PeqBand,
    neutral,
)


def test_neutral_state() -> None:
    limits = DeviceLimits()
    s = neutral(["B", "A"], limits)
    assert list(s.outputs) == ["A", "B"]
    for o in s.outputs.values():
        assert (o.gain_db, o.delay_ms, o.invert, o.mute) == (0.0, 0.0, False, False)
        assert len(o.peq) == limits.peq_bands_per_output
        assert all(b.bypass and b.gain_db == 0.0 for b in o.peq)
    assert len(s.input_peq) == limits.input_peq_bands and all(b.bypass for b in s.input_peq)


def test_state_round_trips_through_json() -> None:
    s = DspState(
        outputs={
            "A": OutputSettings(-2.5, 3.125, True, False, (PeqBand(45.0, 4.0, -3.0), PeqBand(90.0, 2.0, 0.0, True))),
            "B": OutputSettings(),
        },
        input_peq=(PeqBand(60.0, 5.0, -1.5),),
    )
    wire = json.loads(json.dumps(s.to_dict()))
    assert DspState.from_dict(wire) == s


def test_neutral_round_trips() -> None:
    s = neutral(["A", "B"], DeviceLimits())
    assert DspState.from_dict(json.loads(json.dumps(s.to_dict()))) == s


def test_limits_round_trip_and_defaults() -> None:
    lim = DeviceLimits()
    assert lim.dsp_sample_rate == 96000
    assert lim.delay_step_ms == pytest.approx(1000 / 96000)
    assert DeviceLimits.from_dict(json.loads(json.dumps(lim.to_dict()))) == lim


def test_peq_band_bypass_defaults_false() -> None:
    assert PeqBand.from_dict({"freq_hz": 50, "q": 2, "gain_db": -1}).bypass is False


def test_backend_is_abstract() -> None:
    with pytest.raises(TypeError):
        DspBackend()  # type: ignore[abstract]
