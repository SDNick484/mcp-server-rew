from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from rew_subopt import session as sess
from rew_subopt.config import Config
from rew_subopt.session import SCHEMA_VERSION, SessionError


@pytest.fixture(autouse=True)
def xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path / "data" / "rew-subopt"


def make() -> sess.Session:
    s = sess.create_session("s1", Config())
    s.set_seats(["Seat 1", "Seat 2"])
    s.new_round("A front left, B rear")
    return s


def test_layout_and_reopen(xdg: Path) -> None:
    s = make()
    assert s.path == xdg / "sessions" / "s1" / "session.json"
    assert (xdg / "current").read_text().strip() == "s1"
    assert (xdg / "sessions" / "s1" / "rounds" / "1" / "ir").is_dir()
    again = sess.open_session("s1")
    assert [x.label for x in again.seats] == ["Seat 1", "Seat 2"]
    assert again.rounds[0].label == "A front left, B rear"
    assert again.config["optimize"]["band_hz"] == [20.0, 120.0]
    cur = sess.current_session()
    assert cur is not None and cur.name == "s1"


def test_round_numbers_and_snapshot() -> None:
    s = make()
    r2 = s.new_round("second", "notes")
    assert r2.number == 2 and r2.notes == "notes" and r2.seats == ["Seat 1", "Seat 2"]


def test_empty_label_refused() -> None:
    with pytest.raises(SessionError):
        make().new_round("  ")


def test_bad_session_name_and_duplicate() -> None:
    with pytest.raises(SessionError):
        sess.create_session("../x")
    make()
    with pytest.raises(SessionError, match="already exists"):
        sess.create_session("s1")


def test_take_numbers_increase_and_never_collide() -> None:
    s = make()
    p1 = s.raw_take_path(1, 1, "A")
    assert p1.name == "seat1_subA_take1.wav"
    with s.open_raw_for_write(p1) as f:
        f.write(b"x")
    p2 = s.raw_take_path(1, 1, "A")
    assert p2.name == "seat1_subA_take2.wav"
    assert s.raw_take_path(1, 1, "B").name == "seat1_subB_take1.wav"
    assert s.raw_take_path(1, 2, "A").name == "seat2_subA_take1.wav"


def test_raw_never_overwritten() -> None:
    s = make()
    p = s.raw_take_path(1, 1, "A")
    with s.open_raw_for_write(p) as f:
        f.write(b"original")
    with pytest.raises(SessionError, match="overwrite"):
        s.open_raw_for_write(p)
    assert p.read_bytes() == b"original"


def test_seat_validation() -> None:
    s = make()
    with pytest.raises(SessionError):
        s.raw_take_path(1, 3, "A")
    with pytest.raises(SessionError):
        s.set_seats(["Seat 1", "Seat 1"])
    with pytest.raises(SessionError):
        s.set_seats([])


def test_seats_locked_after_first_measurement() -> None:
    s = make()
    s.set_seats(["Seat 1", "Seat 2", "Seat 3"])  # fine before measuring
    assert s.new_round("later").seats == ["Seat 1", "Seat 2", "Seat 3"]
    assert s.get_round(1).seats == ["Seat 1", "Seat 2", "Seat 3"]
    with s.open_raw_for_write(s.raw_take_path(1, 1, "A")) as f:
        f.write(b"x")
    with pytest.raises(SessionError, match="locked"):
        s.set_seats(["Only"])
    assert [x.label for x in sess.open_session("s1").seats] == ["Seat 1", "Seat 2", "Seat 3"]


def test_comparable_reasons() -> None:
    s = make()
    s.record_avr_volume("-30 dB")
    s.new_round("second")  # inherits seats and volume
    assert s.comparable(1, 2) == []
    s.get_round(2).seats = ["Seat 1"]
    s.get_round(2).avr_volume = "-25 dB"
    reasons = s.comparable(1, 2)
    assert len(reasons) == 2
    assert "seats" in reasons[0] and "volume" in reasons[1]


def test_save_derived_and_result() -> None:
    s = make()
    a = s.save_derived(1, "seat1_subA", {"ir": np.arange(4.0)})
    b = s.save_derived(1, "seat1_subA", {"ir": np.arange(4.0) * 2})
    assert a.name == "seat1_subA.npz" and b.name == "seat1_subA_2.npz"
    assert np.load(a)["ir"].tolist() == [0, 1, 2, 3]
    assert np.load(b)["ir"].tolist() == [0, 2, 4, 6]
    assert sorted(p.name for p in a.parent.iterdir()) == ["seat1_subA.npz", "seat1_subA_2.npz"]
    path = s.write_result(1, {"score": 1.5})
    assert json.loads(path.read_text()) == {"score": 1.5}
    assert sess.open_session("s1").get_round(1).status == "optimized"


def test_dsp_backup_dir(xdg: Path) -> None:
    assert make().dsp_backup_dir() == xdg / "sessions" / "s1" / "dsp_backups"


def test_atomic_write_crash_leaves_no_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "x.json"
    sess.atomic_write_text(target, "old")

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("simulated crash")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        sess.atomic_write_text(target, "new")
    assert target.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_atomic_crash_on_first_write_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        sess.atomic_write_text(tmp_path / "d" / "y.json", "data")
    assert list((tmp_path / "d").iterdir()) == []


def test_newer_schema_refused(xdg: Path) -> None:
    s = make()
    raw = json.loads(s.path.read_text())
    assert raw["schema_version"] == SCHEMA_VERSION
    raw["schema_version"] = SCHEMA_VERSION + 1
    s.path.write_text(json.dumps(raw))
    with pytest.raises(SessionError, match="Upgrade"):
        sess.open_session("s1")


def test_missing_and_bad_files(xdg: Path) -> None:
    with pytest.raises(SessionError, match="No session"):
        sess.open_session("nope")
    s = make()
    s.path.write_text("{not json")
    with pytest.raises(SessionError, match="not valid JSON"):
        sess.open_session("s1")
    s.path.write_text("{}")
    with pytest.raises(SessionError, match="schema_version"):
        sess.open_session("s1")


def test_open_or_create_current() -> None:
    assert sess.current_session() is None
    s = sess.open_or_create_current()
    assert s.name == "default"
    assert sess.open_or_create_current().name == "default"
