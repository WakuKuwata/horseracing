"""219 第 2 段 b の G3(scripts/rollover219/annual/g3.py): 採点・手順の結び付け・着順を読む前の止め方。合成のデータで確かめる。"""

from __future__ import annotations

import datetime as dt
import json
import math

import pytest

from scripts import validation_ledger as L
from scripts.rollover219.annual import complete as K
from scripts.rollover219.annual import g3 as G
from scripts.rollover219.annual import manifest as M
from scripts.tests.test_annual219_manifest import fake_run


def race(race_id, win26, win27, top2=(0.5, 0.5, 0.2), top3=(0.8, 0.7, 0.5), **extra):
    horses = {"1": "h1", "2": "h2", "3": "h3"}

    def version(win, top2, top3):
        return {
            "head": "winSK", "hidden_heads": {}, "identical_to_served": True, "prediction_rows_sha": "x",
            "values": {str(n): [w, a, b] for n, w, a, b in zip((1, 2, 3), win, top2, top3, strict=True)},
        }

    record = {"race_id": race_id, "horses": horses, "2026": version(win26, top2, top3), "2027": version(win27, top2, top3)}
    record.update(extra)
    return record


NOW = dt.datetime(2026, 12, 28, 15, tzinfo=dt.UTC)
RESULT = {"h1": ("finished", 1), "h2": ("finished", 2), "h3": ("finished", 3)}


def test_race_scores_follow_the_protocol_definitions():
    scores = G.race_scores(race("r", (0.5, 0.3, 0.2), (0.25, 0.5, 0.25)), {"r": RESULT})
    assert scores["winner_nll"] == pytest.approx((-math.log(0.5), -math.log(0.25)))
    expected = (-math.log(0.5) - math.log(0.5) - math.log(0.8)) / 3
    assert scores["top2_bce"] == pytest.approx((expected, expected))
    # unnormalized win values are normalized within the race
    scaled = G.race_scores(race("r", (1.0, 0.6, 0.4), (0.25, 0.5, 0.25)), {"r": RESULT})
    assert scaled["winner_nll"][0] == pytest.approx(-math.log(0.5))


@pytest.mark.parametrize("results, record, reason", [
    ({"r": {**RESULT, "h3": ("scratched", None)}}, race("r", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2)), "RESULT_INCOMPLETE"),
    ({"r": {**RESULT, "h2": ("finished", 1)}}, race("r", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2)), "NOT_ONE_WINNER"),
    ({"r": RESULT}, race("r", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2), refused="ValueError: x"), "PREDICTION_REFUSED"),
    ({}, race("r", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2)), "RESULT_INCOMPLETE"),
])
def test_races_that_cannot_be_scored_are_excluded_with_a_reason(results, record, reason):
    assert G.race_scores(record, results) == reason


def test_a_place_head_hidden_in_either_version_drops_that_target_for_both():
    record = race("r", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2))
    record["2027"]["values"]["2"][1] = None
    scores = G.race_scores(record, {"r": RESULT})
    assert "top2_bce" not in scores and "top3_bce" in scores and "winner_nll" in scores


def test_a_hidden_top2_is_compared_on_its_unshown_values():
    record = race("r", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2))
    for v, p in (("2026", 0.6), ("2027", 0.4)):
        for n in ("1", "2", "3"):
            record[v]["values"][n][1] = None
        record[v]["top2_unshown"] = {"1": p, "2": 0.5, "3": 0.2}
    scores = G.race_scores(record, {"r": RESULT})
    shown = (-math.log(0.5) - math.log(0.8)) / 3
    assert scores["top2_bce"] == pytest.approx((shown - math.log(0.6) / 3, shown - math.log(0.4) / 3))
    assert record["2026"]["values"]["1"][1] is None  # the record itself is not changed


def test_the_top2_capture_reads_the_rows_of_the_top3_head(monkeypatch):
    import pandas as pd
    from horseracing_training.source_exclusive180 import production as P

    top2, top3, win = ["t2"], ["t3"], ["w"]
    seen = []
    monkeypatch.setattr(P, "_mean", lambda seeds, rows: (seen.append(seeds[0]), [0.1 * len(seeds[0])] * len(rows))[1])
    production = type("Production", (), {"heads": {"top2": top2, "top3": top3, "winSK": win}})()
    store = {}
    original, mean = G._unshown_top2(production, store)
    rows = pd.DataFrame({"horse_number": [3, 1]})
    mean(win, rows)
    assert store == {} and seen == ["w"]
    mean(top3, rows)
    assert seen == ["w", "t3", "t2"] and store == {3: pytest.approx(0.2), 1: pytest.approx(0.2)}
    assert original is P._mean


def test_the_interval_is_race_weighted_and_reproducible():
    by_day = {"d1": [0.01, 0.03], "d2": [-0.02], "d3": []}
    first, second = G.interval(by_day), G.interval(by_day)
    assert first == second and first["point"] == pytest.approx(0.02 / 3)
    assert first["ci95_low"] <= first["point"] <= first["ci95_high"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    run, activation, evidence = fake_run(tmp_path)
    pending_path, pending = M.build(run, year=2027, evidence=evidence, activation_path=activation)
    protocol_path = tmp_path / "g3-protocol.json"
    monkeypatch.setattr(G, "LEDGER_ENTRY", "219-g3")
    G.protocol(pending_path, path=protocol_path)
    ledger = tmp_path / "ledger.json"
    L.write({"schema": L.SCHEMA, "reservations": [], "entries": []}, ledger)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    days = {}
    for day, races in {
        "2026-11-22": [race("a", (0.5, 0.3, 0.2), (0.45, 0.35, 0.2)), race("b", (0.2, 0.3, 0.5), (0.25, 0.3, 0.45))],
        "2026-11-23": [race("c", (0.6, 0.2, 0.2), (0.55, 0.25, 0.2)), race("d", (0.5, 0.3, 0.2), (0.5, 0.3, 0.2), refused="x")],
    }.items():
        path = predictions / f"day-{day}.json"
        path.write_text(json.dumps(G._seal({"kind": G.DAY_KIND, "day": day, "races": races}, "day_sha")))
        days[day] = {"path": str(path), "file_sha": M.sha(path)}
    index = G._seal({"kind": G.INDEX_KIND, "manifest": {"annual_sha": pending["annual_sha"]}, "window": K.WINDOW,
                     "days": days, "code_sha": G.code_sha()}, "index_sha")
    (predictions / "index.json").write_text(json.dumps(index))
    monkeypatch.setattr(G, "served_days", lambda window=None: sorted(days))
    results = {r: RESULT for r in "abcd"}
    read = []

    def outcomes(race_ids):
        read.append(sorted(race_ids))
        return results

    def register(recorded="2026-12-28"):
        L.register({
            "id": "219-g3", "recorded": recorded, "family": "native-win", "surfaces": ["flat"],
            "role": "diagnostic", "question": "2027 models clearly worse than 2026?",
            "periods": [{"from": "2026-11-09", "until": "2026-12-28"}], "comparisons": 1,
            "protocol": {"path": M.rel(protocol_path), "sha": M.sha(protocol_path)}, "frozen_before_scoring": True,
            "result": None, "decision": None, "source": "specs/219", "approximate": False, "note": None,
        }, ledger)

    return pending_path, protocol_path, ledger, predictions, outcomes, read, register, tmp_path


def test_nothing_is_read_before_the_protocol_is_registered(world):
    _, protocol_path, ledger, predictions, outcomes, read, register, tmp = world
    kwargs = dict(protocol_path=protocol_path, ledger_path=ledger, now=NOW, read_outcomes=outcomes)
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_NOT_IN_LEDGER"):
        G.score(predictions, tmp / "result.json", **kwargs)
    register(recorded="2026-12-29")  # recorded after the day it would be scored
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_NOT_PREREGISTERED"):
        G.score(predictions, tmp / "result.json", **kwargs)
    assert read == [] and not (tmp / "result.json").exists()


def test_a_changed_scorer_is_refused_before_reading(world, monkeypatch):
    _, protocol_path, ledger, predictions, outcomes, read, register, tmp = world
    register()
    monkeypatch.setattr(G, "code_sha", lambda: "0" * 64)
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_SCORER_CHANGED"):
        G.score(predictions, tmp / "result.json", protocol_path=protocol_path, ledger_path=ledger,
                now=NOW, read_outcomes=outcomes)
    assert read == []


def test_a_registered_score_completes_the_manifest(world):
    pending_path, protocol_path, ledger, predictions, outcomes, read, register, tmp = world
    register()
    result = G.score(predictions, tmp / "result.json", protocol_path=protocol_path, ledger_path=ledger,
                     now=NOW, read_outcomes=outcomes)
    assert result["races"] == 3 and result["excluded"] == {"PREDICTION_REFUSED": 1} and result["meeting_days"] == 2
    assert result["stops"] is False and read == [["a", "b", "c", "d"]]
    out, doc = K.complete(pending_path, tmp / "result.json", ledger_path=ledger)
    assert doc["status"] == "COMPLETE" and doc["g3"]["races"] == 3


def test_predictions_made_by_other_code_are_refused(world):
    _, protocol_path, ledger, predictions, outcomes, read, register, tmp = world
    register()
    index = json.loads((predictions / "index.json").read_text())
    index = G._seal({**{k: v for k, v in index.items() if k != "index_sha"}, "code_sha": "1" * 64}, "index_sha")
    (predictions / "index.json").write_text(json.dumps(index))
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_PREDICTIONS_NOT_FROM_FROZEN_CODE"):
        G.score(predictions, tmp / "result.json", protocol_path=protocol_path, ledger_path=ledger,
                now=NOW, read_outcomes=outcomes)
    assert read == []


def test_changed_predictions_are_refused(world):
    _, protocol_path, ledger, predictions, outcomes, read, register, tmp = world
    register()
    day = predictions / "day-2026-11-22.json"
    day.write_text(day.read_text() + " ")
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_PREDICTIONS_CHANGED"):
        G.score(predictions, tmp / "result.json", protocol_path=protocol_path, ledger_path=ledger,
                now=NOW, read_outcomes=outcomes)
