"""251 racenet.py(期待値への足し方)の単体テスト。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_racenet.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import racenet as RN  # noqa: E402

DAY, YEAR, RACE = "2027-01-05", 2027, "202706010101"
W = {"net": 0.3, "power": 0.7, "scale": 0.75}
ODDS = np.array([2.0, 4.0, 8.0, 16.0])
LOGQ = np.log((1 / ODDS) / (1 / ODDS).sum())
F = np.array([0.1, -0.2, 0.3, 0.0])
IDS = ["a", "b", "c", "d"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "v1"
    (h / str(YEAR)).mkdir(parents=True)
    raw = json.dumps({"year": YEAR, "weights": W}).encode()
    (h / str(YEAR) / "form.json").write_bytes(raw)
    monkeypatch.setattr(RN, "FORMS", {YEAR: hashlib.sha256(raw).hexdigest()})
    monkeypatch.setattr(RN, "STOP", tmp_path / "stop.json")
    return h


def write(root, **over):
    race = {"reason": None, "net": {"a": 1.0, "b": 0.0, "c": -1.0, "d": 0.4}}
    body = {"version": RN.VERSION, "date": DAY, "form_sha256": RN.FORMS[YEAR], "races": {RACE: race}} | over
    root.mkdir(parents=True, exist_ok=True)
    (root / RN.FILE).write_text(json.dumps({**body, "sha256": RN.digest(body)}))


def test_the_form_and_the_record(home, tmp_path):
    write(tmp_path / "day")
    z, used = RN.mix(LOGQ, F, RACE, IDS, YEAR, RN.note(tmp_path / "day", DAY, YEAR), home)
    v = np.array([1.0, 0.0, -1.0, 0.4]) - 0.1  # レースの平均を引く
    assert np.allclose(z, 0.7 * LOGQ + 0.75 * F + 0.3 * v, atol=1e-15)
    assert used["reason"] is None and used["power"] == 0.7 and np.allclose(used["score"], v)


@pytest.mark.parametrize(("break_it", "why"), [
    (lambda p: None, "NOT_MADE"),
    (lambda p: (p.mkdir(), (p / RN.FILE).write_text("{")), "INVALID_FILE"),
    (lambda p: write(p, date="2027-01-06"), "INVALID_FILE"),
    (lambda p: write(p, form_sha256="x"), "INVALID_FILE"),
    (lambda p: write(p, races={}), "RACE_NOT_MADE"),
    (lambda p: write(p, races={RACE: {"reason": "NO_RUNS", "net": {k: 0.0 for k in IDS}}}), "NO_RUNS"),
    (lambda p: write(p, races={RACE: {"reason": None, "net": {"a": 0.0}}}), "HORSES_DIFFER"),
    (lambda p: write(p, races={RACE: {"reason": None, "net": {k: 0.1 for k in (*IDS, "scratched")}}}), "HORSES_DIFFER"),  # 取消のあるレースは採点と同じく今の形
    (lambda p: write(p, version="other"), "INVALID_FILE"),
])
def test_anything_missing_leaves_the_present_form(home, tmp_path, break_it, why):
    break_it(tmp_path / "day")
    z, used = RN.mix(LOGQ, F, RACE, IDS, YEAR, RN.note(tmp_path / "day", DAY, YEAR), home)
    assert np.array_equal(z, LOGQ + F) and used == {"reason": why}


def test_a_changed_file_is_not_used(home, tmp_path):
    write(tmp_path / "day")
    p = tmp_path / "day" / RN.FILE
    p.write_text(p.read_text().replace('"a": 1.0', '"a": 2.0'))
    assert RN.note(tmp_path / "day", DAY, YEAR) == (None, "INVALID_FILE")


def test_other_years_are_untouched(home, tmp_path):
    write(tmp_path / "day")
    z, used = RN.mix(LOGQ, F, RACE, IDS, 2026, RN.note(tmp_path / "day", DAY, 2026), home)
    assert used is None and np.array_equal(z, LOGQ + F)


def test_stop(home, tmp_path):
    write(tmp_path / "day")
    RN.STOP.write_text("{}")
    assert RN.note(tmp_path / "day", DAY, YEAR) == (None, "STOPPED")


def test_a_changed_form_stops(home, tmp_path):
    write(tmp_path / "day")
    (home / str(YEAR) / "form.json").write_text("{}")
    with pytest.raises(ValueError, match="RACENET_FORM_CHANGED"):
        RN.mix(LOGQ, F, RACE, IDS, YEAR, RN.note(tmp_path / "day", DAY, YEAR), home)


def test_strength_does_not_depend_on_the_odds(home, tmp_path):
    write(tmp_path / "day")
    rows = []
    for o in (ODDS, np.array([3.0, 3.5, 6.0, 40.0])):
        q = np.log((1 / o) / (1 / o).sum())
        z, used = RN.mix(q, F, RACE, IDS, YEAR, RN.note(tmp_path / "day", DAY, YEAR), home)
        p = np.exp(z) / np.exp(z).sum()
        rows.append({"odds": o.tolist(), "p": p.tolist(), "net": used})
    assert np.allclose(RN.strength(rows[0]), RN.strength(rows[1]), atol=1e-12)
