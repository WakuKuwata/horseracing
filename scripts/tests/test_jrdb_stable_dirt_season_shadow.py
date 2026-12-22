from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_dirt_residual_shadow as residual
from scripts.jrdb_archive200 import stable_dirt_season_release as production
from scripts.jrdb_archive200 import stable_dirt_season_shadow as shadow
from scripts.jrdb_archive200 import stable_slot_search as settlement
from scripts.jrdb_archive200 import stable_turf_identity_release as turf


def test_frozen_dirt_share_keeps_the_existing_specialist_distance_weights():
    incumbent = np.zeros((4, 3))
    base = np.zeros_like(incumbent)
    new = np.ones_like(incumbent)
    actual = shadow._blend(incumbent, base, new, [1400, 1401, 1800, 1801])
    np.testing.assert_array_equal(actual[:, 0], [0.03125, 0.0625, 0.0625, 0.0625])


def test_production_season_mix_does_not_require_a_dirt_projection_for_turf(monkeypatch):
    monkeypatch.setattr(production, "_release", lambda *_: (None, {}))
    rows = pd.DataFrame({"track_code": [1, 1, 1]})
    incumbent = np.tile([1 / 3, 2 / 3, 1], (3, 1))
    actual = production.mix(
        None, None, None, rows, np.array([3]), None, incumbent, None
    )
    np.testing.assert_array_equal(actual, incumbent)


def test_production_turf_identity_keeps_dirt_without_loading_turf_model(monkeypatch):
    monkeypatch.setattr(turf, "_release", lambda *_: (None, {}))
    rows = pd.DataFrame({"track_code": [2, 2, 2]})
    incumbent = np.tile([1 / 3, 2 / 3, 1], (3, 1))
    actual = turf.mix(None, None, None, None, rows, np.array([3]), None, incumbent)
    np.testing.assert_array_equal(actual, incumbent)


def test_capture_and_score_are_bound_to_the_saved_v5_snapshot(tmp_path, monkeypatch):
    serving = shadow.serving
    common = shadow.common
    monkeypatch.setattr(shadow, "ROOT", tmp_path)
    monkeypatch.setattr(shadow, "OUTPUT", tmp_path / "research")
    monkeypatch.setattr(residual, "ROOT", tmp_path)
    monkeypatch.setattr(residual, "OUTPUT", tmp_path / "residual")
    day, rid = date(2026, 12, 5), "202605050101"
    capture_at = datetime(2026, 12, 5, 8, 55, tzinfo=serving.JST)
    post = capture_at + timedelta(hours=2)
    plan = common.seal(
        {
            "code_sha": common.file_sha(shadow.__file__),
            "release_sha": "1" * 64,
            "registered_at": (capture_at - timedelta(days=4)).isoformat(),
            "effective_date": day.isoformat(),
            "rule": shadow.RULE,
            "replacement_share": shadow.SHARE,
        },
        "registry_sha",
    )
    shadow.ArtifactStore(shadow.OUTPUT).write_json("registry.json", plan)
    extra = common.seal(
        {
            "code_sha": common.file_sha(residual.__file__),
            "release_sha": plan["release_sha"],
            "registered_at": plan["registered_at"],
            "effective_date": plan["effective_date"],
            "rule": residual.RULE,
            "fixed_registry_sha": plan["registry_sha"],
            "teacher_model_sha": "3" * 64,
        },
        "registry_sha",
    )
    shadow.ArtifactStore(residual.OUTPUT).write_json("registry.json", extra)
    proof = common.seal(
        {
            "release_sha": plan["release_sha"],
            "as_of": capture_at.isoformat(),
            "target_market_prices_used": False,
        },
        "input_sha",
    )
    rows = pd.DataFrame(
        {
            "race_date": day.isoformat(),
            "race_id": rid,
            "horse_id": [f"2023{n:06d}" for n in range(1, 9)],
            "horse_number": np.arange(1, 9),
            "track_code": 2,
            "distance": 1600,
        }
    )
    p = np.tile([1 / 8, 2 / 8, 3 / 8], (8, 1))
    new = np.zeros_like(p)
    new[:3] = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
    original = common.seal(
        {
            "schema_version": serving.SCHEMA,
            "model_version": serving.DISTANCE_MODEL,
            "release_sha": plan["release_sha"],
            "input_sha": proof["input_sha"],
            "race_id": rid,
            "race_date": day.isoformat(),
            "input_as_of": proof["as_of"],
            "computed_at": capture_at.isoformat(),
            "post_at": post.isoformat(),
            "place_depth": 3,
            "declared_count": 8,
            "horses": rows[shadow.KEYS]
            .assign(**dict(zip(serving.PROBABILITIES, p.T, strict=True)))
            .to_dict("records"),
        },
        "forecast_sha",
    )
    path = serving.forecast_path(tmp_path, day, rid, model=serving.DISTANCE_MODEL)
    store = shadow.ArtifactStore(path.parent)
    store.write_json(path.name, original)
    store.write_json(f"inputs/{proof['input_sha']}.json", proof)
    monkeypatch.setattr(shadow, "_specialist", lambda *args, **kwargs: new)
    monkeypatch.setattr(
        residual, "_adjust", lambda *args, **kwargs: p + 0.25 * (new - p)
    )
    args = (plan, day, {rid}, (rows, np.array([8]), {}), p, p, rows)
    extra_projection = (
        rows,
        np.array([8]),
        {},
        np.zeros(8),
        p,
        extra["teacher_model_sha"],
    )
    extra_args = ((extra, plan), day, {rid}, extra_projection, p, p, rows, proof)
    assert (
        residual.capture(*extra_args, clock=lambda: capture_at)["no_fixed_forecast"]
        == 1
    )
    stale = common.seal(
        {**{k: v for k, v in proof.items() if k != "input_sha"}, "other_capture": True},
        "input_sha",
    )
    assert (
        shadow.capture(*args, stale, clock=lambda: capture_at)["different_snapshot"]
        == 1
    )
    assert shadow.capture(*args, proof, clock=lambda: post)["past_post"] == 1
    assert shadow.pending(plan, day, rows)[1] == {rid}
    assert shadow.capture(*args, proof, clock=lambda: capture_at)["captured"] == 1
    assert not shadow.pending(plan, day, rows)[1]
    assert residual.pending(plan, day, rows)[1] == {rid}
    assert residual.score(day, day, None, clock=lambda: post)["fixed_only_races"] == 1
    assert residual.capture(*extra_args, clock=lambda: post)["past_post"] == 1
    assert residual.capture(*extra_args, clock=lambda: capture_at)["captured"] == 1
    assert not residual.pending(plan, day, rows)[1]
    assert common.read(path) == original
    labels = rows[settlement.KEYS].assign(
        finish_order=np.arange(1, 9),
        win=np.arange(8) < 1,
        top2=np.arange(8) < 2,
        top3=np.arange(8) < 3,
        training_eligible=True,
        place=np.arange(8) < 3,
        place_training_eligible=True,
    )
    monkeypatch.setattr(
        settlement, "_settled_field", lambda *args: ((labels, "2" * 64), None)
    )
    report = shadow.score(day, day, None, clock=lambda: post + timedelta(hours=1))
    assert report["scored_races"] == 1
    assert all(v < 0 for v in report["metrics"]["delta"].values())
    candidate = shadow._blend(p, p, new, rows.distance.to_numpy())
    another_day = labels.assign(race_date="2026-12-06", race_id="202605060101")
    summary = shadow._summary([(labels, p, candidate), (another_day, p, candidate)])
    assert set(summary["paired_day95"]) == set(shadow.METRICS)
    three_way = residual.score(day, day, None, clock=lambda: post + timedelta(hours=1))
    assert three_way["fixed_only_races"] == 0
    assert three_way["scored_races"] == 1
    for comparison, metrics in three_way["metrics"].items():
        assert all(v < 0 for v in metrics["delta"].values())
        assert three_way["by_distance"]["middle"][comparison] == metrics
