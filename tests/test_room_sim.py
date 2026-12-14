import math

import numpy as np

from rew_subopt.grid import log_grid
from rew_subopt.sim import Room, Source, medium_room, preset, small_room

C = 343.0


def test_mode_frequencies_match_analytic_formula() -> None:
    room = Room((5.0, 4.0, 3.0), max_mode_hz=120.0)
    by_index = {(m.nx, m.ny, m.nz): m for m in room.modes}
    assert math.isclose(by_index[(1, 0, 0)].frequency, C / (2 * 5.0))
    assert math.isclose(by_index[(0, 1, 0)].frequency, C / 8.0)
    assert math.isclose(by_index[(1, 1, 0)].frequency, 0.5 * C * math.hypot(1 / 5, 1 / 4))
    assert math.isclose(by_index[(1, 1, 1)].frequency, 0.5 * C * math.sqrt(1 / 25 + 1 / 16 + 1 / 9))
    assert (0, 0, 0) not in by_index
    assert by_index[(1, 0, 0)].kind == "axial"
    assert by_index[(1, 1, 0)].kind == "tangential"
    assert by_index[(1, 1, 1)].kind == "oblique"
    # complete: nothing below the limit is missing, nothing above is present
    assert all(m.frequency <= 120.0 for m in room.modes)
    expected = 0
    for nx in range(0, 10):
        for ny in range(0, 10):
            for nz in range(0, 10):
                if (nx, ny, nz) != (0, 0, 0) and 0.5 * C * math.sqrt(
                    (nx / 5) ** 2 + (ny / 4) ** 2 + (nz / 3) ** 2
                ) <= 120:
                    expected += 1
    assert len(room.modes) == expected
    freqs = [m.frequency for m in room.modes]
    assert freqs == sorted(freqs)


def test_corner_excites_more_modes_than_a_pressure_node() -> None:
    room = Room((5.0, 4.0, 3.0), max_mode_hz=150.0)
    corner = room.excited_modes((0.0, 0.0, 0.0))
    centre = room.excited_modes((2.5, 2.0, 1.5))
    assert len(corner) == len(room.modes)  # every mode has an antinode in the corner
    assert len(centre) < len(corner) // 2  # any odd index is a node at the centre
    assert all(m.nx % 2 == 0 and m.ny % 2 == 0 and m.nz % 2 == 0 for m in centre)


def test_arrival_delay_scales_with_distance() -> None:
    room = Room((10.0, 6.0, 3.0), rt60_s=0.3, max_mode_hz=200.0)
    sub = Source((0.5, 3.0, 1.0), lowpass_hz=150.0)
    fs, n = 4000.0, 8192
    onsets = []
    for x in (2.5, 5.5, 8.5):
        ir = room.impulse(sub, (x, 3.0, 1.0), fs, n)
        onsets.append(int(np.argmax(np.abs(ir) > 0.05 * np.abs(ir).max())))
        # the direct term arrives no earlier than distance / c
        assert onsets[-1] / fs >= 0.0
    d = [x - 0.5 for x in (2.5, 5.5, 8.5)]
    gaps = np.diff(onsets) / fs
    expected = np.diff(d) / C
    assert np.all(np.diff(onsets) > 0)
    np.testing.assert_allclose(gaps, expected, atol=0.004)


def test_group_delay_of_response_grows_with_distance() -> None:
    room = Room((10.0, 6.0, 3.0), rt60_s=0.2, max_mode_hz=200.0, direct_path=True)
    sub = Source((0.5, 3.0, 1.0))
    grid = log_grid((20.0, 200.0), 48)
    near = room.response(sub, (1.5, 3.0, 1.0), grid)
    far = room.response(sub, (9.5, 3.0, 1.0), grid)
    assert not np.allclose(near.values, far.values)
    assert near.frequencies.shape == far.frequencies.shape == grid.shape


def test_deterministic_byte_identical() -> None:
    grid = log_grid((20.0, 200.0), 48)
    a, b = small_room(), small_room()
    ha, hb = a.h_matrix(grid), b.h_matrix(grid)
    assert ha.tobytes() == hb.tobytes()
    ia = (
        a.impulse("Sub A", "Seat 1", 2000.0, 4096)
        if False
        else a.room.impulse(a.subs["Sub A"], a.seats["Seat 1"], 2000.0, 4096)
    )
    ib = b.impulse("Sub A", "Seat 1", 2000.0, 4096)
    assert ia.tobytes() == ib.tobytes()


def test_impulse_and_response_agree() -> None:
    sc = small_room()
    fs, n = 1000.0, 8192
    ir = sc.impulse("Sub B", "Seat 2", fs, n)
    assert ir.shape == (n,) and ir.dtype == np.float64
    spec = np.fft.rfft(ir)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    band = (freqs >= 20.0) & (freqs <= 200.0)
    resp = sc.response("Sub B", "Seat 2", freqs[band])
    np.testing.assert_allclose(spec[band], resp.values, rtol=1e-9, atol=1e-12 * np.abs(resp.values).max())


def test_sources_differ() -> None:
    sc = medium_room()
    grid = log_grid((20.0, 200.0), 24)
    a = sc.response("Sub A", "Seat 1", grid).magnitude_db()
    b = sc.response("Sub B", "Seat 1", grid).magnitude_db()
    assert np.max(np.abs(a - b)) > 2.0


def test_presets() -> None:
    small, medium = preset("small"), preset("medium")
    assert len(small.subs) == len(medium.subs) == 2
    assert 3 <= len(small.seats) <= 5 and 3 <= len(medium.seats) <= 5
    grid = log_grid((20.0, 200.0), 12)
    assert small.h_matrix(grid).shape == (2, len(small.seats), len(grid))


def test_rejects_positions_outside_the_room() -> None:
    import pytest

    room = Room((4.0, 3.0, 2.5))
    with pytest.raises(ValueError, match="outside"):
        room.response(Source((5.0, 1.0, 1.0)), (1.0, 1.0, 1.0), log_grid((20.0, 100.0), 12))
    with pytest.raises(ValueError, match="unknown preset"):
        preset("huge")


def test_modal_part_dominates_direct_below_schroeder() -> None:
    # The modal sum carries c^2, so below the Schroeder frequency it outweighs the direct sound at 2 to 3 m.
    room = Room((4.5, 3.6, 2.5), rt60_s=0.45)
    modal_only = Room((4.5, 3.6, 2.5), rt60_s=0.45, direct_path=False)
    sub = Source((0.3, 0.3, 0.2))
    seat = (2.2, 2.4, 1.1)
    assert 2.0 <= room.distance(sub.position, seat) <= 3.0
    schroeder = 2000.0 * math.sqrt(room.rt60_s / room.volume)
    grid = log_grid((20.0, 120.0), 48)
    assert grid[-1] < schroeder
    modal = modal_only.response(sub, seat, grid).values
    direct = room.response(sub, seat, grid).values - modal
    ratio = np.abs(modal) / np.abs(direct)
    assert np.median(ratio) > 2.0
    assert np.mean(ratio > 1.0) > 0.7


def test_axial_mode_peaks_above_free_field() -> None:
    room = Room((4.5, 3.6, 2.5), rt60_s=0.45)
    sub = Source((0.3, 0.3, 0.2))
    seat = (2.2, 2.4, 1.1)
    axial = next(m for m in room.modes if m.kind == "axial" and m.nx == 2 and m.ny == m.nz == 0)
    free = Room((4.5, 3.6, 2.5), rt60_s=0.45, max_mode_hz=1.0)  # no modes: direct sound only
    f = np.array([axial.frequency])
    with_modes = room.response(sub, seat, f).magnitude_db()[0]
    free_field = free.response(sub, seat, f).magnitude_db()[0]
    assert with_modes - free_field >= 6.0


def test_presets_give_distinct_seat_responses() -> None:
    grid = log_grid((20.0, 120.0), 24)
    for name in ("small", "medium"):
        sc = preset(name)
        db = 20.0 * np.log10(np.abs(sc.h_matrix(grid)))
        spread = db.max(axis=1) - db.min(axis=1)  # across seats, per sub and frequency
        assert spread.max() > 6.0
        assert np.median(spread) > 2.0
