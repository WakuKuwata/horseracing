import datetime as dt
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as saved

from scripts import jrdb_archive200
from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common


DAY = dt.date(2026, 12, 5)
NOW = dt.datetime.combine(DAY, dt.time(8, 30), saved.JST)
FLAT = "202605050101"
JUMP = "202605050105"
INCOMPLETE_JUMP = "202605050106"


@pytest.mark.parametrize("workout_available", [True, False])
def test_obstacle_publisher_keeps_flat_separate_and_writes_bound_forecast(monkeypatch, tmp_path, workout_available):
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    manifest = common.seal({"model": saved.OBSTACLE_MODEL, "model_year": DAY.year, "track_code": 3}, "release_sha")
    common.write(saved.obstacle_release_path(tmp_path), manifest)
    common.write(saved.obstacle_activation_path(tmp_path), common.seal({
        "model_version": saved.OBSTACLE_MODEL, "track_code": 3, "release_sha": manifest["release_sha"],
        "activated_at": (NOW - dt.timedelta(days=1)).isoformat(), "effective_date": DAY.isoformat(),
    }, "active_sha"))
    rows = pd.DataFrame([
        dict(race_date=DAY.isoformat(), race_id=rid, horse_id=str(number).zfill(10),
             horse_number=number, track_code=track, entry_status="started", field_size=starters)
        for rid, track, starters, observed in [(FLAT, 1, 3, 3), (JUMP, 3, 7, 7), (INCOMPLETE_JUMP, 3, 3, 2)]
        for number in range(1, observed + 1)
    ])
    kinds = publisher.KINDS if workout_available else publisher.morning.KINDS
    members = {kind: SimpleNamespace(raw=b"card") for kind in kinds}
    monkeypatch.setattr(publisher, "_member_subset", lambda *_, **__: members)
    monkeypatch.setattr(publisher.morning, "reference", lambda _: {"member_sha256": "a" * 64})
    monkeypatch.setattr(publisher, "_prepare", lambda *_: {
        FLAT: (SimpleNamespace(post_time=dt.time(10), track_code=1), []),
        JUMP: (SimpleNamespace(post_time=dt.time(11), track_code=3), []),
        INCOMPLETE_JUMP: (SimpleNamespace(post_time=dt.time(11, 30), track_code=3), []),
    })
    monkeypatch.setattr(publisher.morning, "build_features", lambda *_: rows)

    def flat(day, frame, *_args, **_kwargs):
        assert day == DAY and frame.race_id.unique().tolist() == [FLAT]
        return {"status": "STABLE_FORECAST_READY", "races_written": 1}

    monkeypatch.setattr(publisher, "_publish_flat", flat)

    calls = []

    def predict(root, release, frame, day, cutoff):
        assert root == tmp_path and release == manifest and day == DAY and cutoff == NOW
        assert frame.race_id.unique().tolist() == [JUMP] and frame.track_code.eq(3).all()
        calls.append(frame)
        return np.tile(np.arange(1, 4) / len(frame), (len(frame), 1)), {
            "recent_formal_sed": [], "previous_runs_sha": "b" * 64, "source_example": "pinned",
        }

    fake = SimpleNamespace(predict=predict)
    monkeypatch.setitem(sys.modules, "scripts.jrdb_archive200.stable_obstacle_model", fake)
    monkeypatch.setattr(jrdb_archive200, "stable_obstacle_model", fake, raising=False)

    result = publisher.publish(DAY, tmp_path, clock=lambda: NOW)
    assert result["races_written"] == int(workout_available)
    if not workout_available:
        assert result["reason"] == "STABLE_MORNING_SOURCES_INCOMPLETE"
    assert result["obstacle_forecast"].get("races_written") == 1, result
    assert result["obstacle_forecast"]["incomplete_fields"] == [INCOMPLETE_JUMP]
    path = saved.forecast_path(tmp_path, DAY, JUMP, model=saved.OBSTACLE_MODEL)
    forecast = saved.read_forecast(path, DAY, JUMP, now=NOW)
    assert forecast["track_code"] == 3 and forecast["place_depth"] is None
    assert [forecast["horses"][0][field] for field in saved.PROBABILITIES] == [1 / 7, 2 / 7, 3 / 7]
    proof = common.sealed(common.read(path.parent / "inputs" / f"{forecast['input_sha']}.json"), "input_sha")
    assert proof["track_code"] == 3 and proof["release_sha"] == forecast["release_sha"]
    assert proof["morning"].keys() == publisher.morning.KINDS
    assert not proof["target_market_prices_used"] and proof["predictor"] == {"source_example": "pinned"}
    assert not saved.forecast_path(tmp_path, DAY, FLAT, model=saved.OBSTACLE_MODEL).exists()
    repeated = publisher.publish(DAY, tmp_path, clock=lambda: NOW)
    assert repeated["obstacle_forecast"]["races_written"] == 0 and len(calls) == 1

    # A bad obstacle artifact cannot suppress flat publication.
    common.write(saved.obstacle_activation_path(tmp_path), {"activated_at": NOW.isoformat()})
    result = publisher.publish(DAY, tmp_path, clock=lambda: NOW)
    assert result["races_written"] == int(workout_available)
    assert result["obstacle_forecast"]["status"] == "STABLE_OBSTACLE_UNAVAILABLE"
