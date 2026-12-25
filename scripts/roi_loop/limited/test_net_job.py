"""251 net_job.py(朝に点数を作る仕事)の単体テスト。実物の計算は replay251.py で確かめる。

  live/.venv/bin/python -m pytest scripts/roi_loop/limited/test_net_job.py -q
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import net_job as J  # noqa: E402

DAY = dt.date(2027, 1, 5)
AT = dt.datetime(2027, 1, 5, 8, 0, tzinfo=J.JST)


@pytest.fixture
def place(tmp_path, monkeypatch):
    monkeypatch.setattr(J.RN, "FORMS", {2027: "f"})
    monkeypatch.setattr(J.RN, "STOP", tmp_path / "stop.json")
    monkeypatch.setattr(J, "OUT", tmp_path / "limited")
    monkeypatch.setattr(J, "LOG", tmp_path / "log")
    monkeypatch.setattr(J, "ready", lambda day: True)
    monkeypatch.setattr(J, "bundle", lambda year: None)
    monkeypatch.setattr(J, "morning", lambda day, now: None)
    return tmp_path


def test_written_once(place, monkeypatch):
    monkeypatch.setattr(J, "races", lambda *a: {"r1": {"reason": None, "net": {"a": 0.0}}, "r2": {"reason": "X", "net": {}}})
    row = J.cycle(AT)
    assert row["races"] == 2 and row["without_score"] == 1
    doc = json.loads((place / "limited/2027-01-05/net.json").read_text())
    assert J.RN.note(place / "limited/2027-01-05", "2027-01-05", 2027) == (doc, None)
    assert J.cycle(AT) is None  # 2 回目は何もしない
    with pytest.raises(FileExistsError):
        J.write_once(place / "limited/2027-01-05/net.json", doc)
    assert [p.name for p in (place / "limited/2027-01-05").iterdir()] == ["net.json"]


def test_a_failure_writes_nothing_and_stops_after_three(place, monkeypatch):
    def broken(*a):
        raise ValueError("RACENET_INPUTS")
    monkeypatch.setattr(J, "races", broken)
    assert ["RACENET_INPUTS" in J.cycle(AT)["error"] for _ in range(3)] == [True] * 3
    assert J.cycle(AT) is None and not (place / "limited").exists()


@pytest.mark.parametrize("at", [AT.replace(hour=7, minute=30), AT.replace(hour=12, minute=1), AT.replace(year=2026)])
def test_only_in_the_morning_of_a_year_that_has_a_bundle(place, at):
    assert J.cycle(at) is None


def test_stopped(place):
    J.RN.STOP.write_text("{}")
    assert J.cycle(AT) is None


def test_waits_for_every_race_of_v56(tmp_path, monkeypatch):
    monkeypatch.setattr(J.s, "artifact_root", lambda _: tmp_path)
    a, b = (tmp_path / DAY.isoformat() / m for m in (J.B.PARENT_MODEL, J.B.MODEL))
    a.mkdir(parents=True)
    assert not J.ready(DAY)
    (a / "202706010101.json").write_text("{}")
    b.mkdir()
    assert not J.ready(DAY)
    (b / "202706010101.json").write_text("{}")
    assert J.ready(DAY)


def test_the_scratch_leaves_out_v56_and_what_stands_on_it(tmp_path, monkeypatch):
    day = tmp_path / DAY.isoformat()
    for name, parent in ((J.B.PARENT_MODEL, "x"), (J.B.MODEL, J.B.PARENT_MODEL), ("later-v58", J.B.MODEL), ("obstacle", "y")):
        (day / name / "inputs").mkdir(parents=True)
        (day / name / "inputs/a.json").write_text(json.dumps({"parent_model": parent}))
    (tmp_path / "releases").mkdir()
    (tmp_path / "activation.lock").write_text("")
    with J.scratch(tmp_path, DAY) as root:
        assert J.s.artifact_root(J.ROOT) == root
        assert {p.name for p in root.iterdir()} == {"releases", DAY.isoformat()}
        assert {p.name for p in (root / DAY.isoformat()).iterdir()} == {J.B.PARENT_MODEL, "obstacle"}
    assert not root.exists() and (day / J.B.MODEL).is_dir()


def test_nothing_outside_the_scratch_is_run(tmp_path, monkeypatch):
    (tmp_path / DAY.isoformat()).mkdir()
    monkeypatch.setattr(J.s, "artifact_root", lambda _: tmp_path)
    monkeypatch.setattr(J, "scorer", lambda real, own: None)

    def publish():
        assert J.s.artifact_root(None) != tmp_path  # 置き場は写し
        with pytest.raises(RuntimeError, match="no shadow"):
            J.forecast.import_module(".stable_dirt_season_shadow")
        raise J.Taken({"r": 1})

    assert J.races(DAY, None, publish) == {"r": 1} and J.s.artifact_root(None) == tmp_path
