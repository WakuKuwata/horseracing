"""Obstacle v10 (specs/237): the bundle's bindings, the per-race fallback, the routes and the generator's order."""

import ast
import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.stable_obstacle_index import bundle, release, wiring_edits
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027

STAGED = c.ROOT / "artifacts/stable-obstacle-index/staging-v1"
DAY = dt.date(2026, 12, 27)
NOW = dt.datetime(2026, 12, 27, 0, tzinfo=dt.UTC)
V9 = {"model_version": s.OBSTACLE_FIELD_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
staged = pytest.mark.skipif(not STAGED.exists(), reason="the staged bundles are not on this machine")


@pytest.fixture
def wired():
    with release.wiring():
        yield


def _record(**changes):
    return {"model": bundle.MODEL, "anchor": "2026-07-01", "valid_until": "2027-01-01", "parent_model": bundle.PARENT_MODEL,
            "parent_release_sha": "a" * 64, "base_release_sha": "b" * 64, "release_sha": "c" * 64, **changes}


@staged
def test_the_bundle_opens_and_any_changed_byte_is_refused(tmp_path):
    folder = tmp_path / "bundle"
    r2027._copy(STAGED / "2026H2" / bundle.MODEL, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    model, spec = bundle._open(folder, record)
    assert len(spec["numeric"]) == 75 + 57 == model.num_feature() and record["valid_until"] == "2027-01-01"
    (folder / bundle.SPEC_FILE).write_text((folder / bundle.SPEC_FILE).read_text() + " ")
    with pytest.raises(c.AutomationNotReady, match="OBSTACLE_INDEX_BINDING"):
        bundle._open(folder, record)


@staged
def test_a_bundle_serves_only_its_own_half(tmp_path):
    folder = STAGED / "2026H2" / bundle.MODEL
    record = c.read(folder / "manifest.json")
    bundle.load(folder, record, DAY)
    for active, day in ((record, dt.date(2027, 1, 5)), ({**record, "parent_release_sha": "f" * 64}, DAY)):
        with pytest.raises(c.AutomationNotReady, match="OBSTACLE_INDEX_RECORD"):
            bundle.load(folder, active, day)


def test_the_index_needs_that_days_kyi_received_by_the_cutoff(monkeypatch):
    card = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"]})
    member = SimpleNamespace(kind="KYI", day=DAY, raw=b"")
    monkeypatch.setattr(bundle.morning, "available", lambda m: NOW)
    monkeypatch.setattr(bundle.sk_serving, "k_rows", lambda raw, day: pd.DataFrame({"race_id": ["r"], "horse_id": ["h"], **{k: [1.0] for k in bundle.K_COLUMNS}}))
    assert bundle.indices(card, DAY, NOW, member).shape == (1, 57)
    for other, cutoff in ((None, NOW), (SimpleNamespace(kind="KYI", day=DAY - dt.timedelta(days=1)), NOW), (member, NOW - dt.timedelta(minutes=1))):
        with pytest.raises(c.AutomationNotReady, match="OBSTACLE_INDEX_KYI"):
            bundle.indices(card, DAY, cutoff, other)


def _layer(monkeypatch, predict):
    rows = pd.DataFrame({"race_id": ["a"] * 4 + ["b"] * 4 + ["c"] * 3, "idm": 40.0, "joken_code": "A3", "field_size": [4] * 8 + [3] * 3})
    base = np.tile([0.25, 0.5, 0.75], (11, 1))
    monkeypatch.setattr(bundle.anchors, "features", lambda q, ledger: q.assign(two=1))
    monkeypatch.setattr(bundle.anchors, "anchor", lambda frame, raw, params: raw)
    monkeypatch.setattr(bundle.layer_model, "predict", predict)
    return bundle.layer(rows, base, {"params": None, "models": None}, None), base


def test_a_race_that_does_not_converge_keeps_the_values_below_the_layer(monkeypatch):
    moved = np.array([[0.4, 0.6, 0.8], [0.2, 0.4, 0.7], [0.2, 0.5, 0.75], [0.2, 0.5, 0.75]])

    def predict(frame, anchor, models):
        if frame.race_id.iloc[0] == "a":
            raise ValueError("HURDLE_FIELD_JOINT_CONVERGENCE")
        return moved

    (out, notes), base = _layer(monkeypatch, predict)
    assert np.array_equal(out[:4], base[:4]) and np.array_equal(out[4:8], moved) and np.array_equal(out[8:], base[8:])
    assert notes["field_not_converged"] == ["a"] and notes["field_held"] == ["c"] and notes["field_joint"] == ["b"]


def test_any_other_error_of_the_layer_stops_the_run(monkeypatch):
    def predict(*_):
        raise ValueError("HURDLE_FIELD_OFFSET")

    with pytest.raises(c.AutomationNotReady, match="HURDLE_FIELD_OFFSET"):
        _layer(monkeypatch, predict)


def test_v9_may_only_fail_by_not_converging():
    bundle.publish_parent(lambda: (_ for _ in ()).throw(ValueError("HURDLE_FIELD_JOINT_CONVERGENCE")))
    with pytest.raises(ValueError, match="HURDLE_FIELD_BINDING"):
        bundle.publish_parent(lambda: (_ for _ in ()).throw(ValueError("HURDLE_FIELD_BINDING")))


def test_the_route_is_v9_without_a_record_and_v10_only_over_the_v9_it_names(wired, tmp_path, monkeypatch):
    monkeypatch.setattr(s, "artifact_root", lambda root: tmp_path)
    monkeypatch.setattr(s, "obstacle_index_parent_for", lambda *a, **k: V9)
    assert s.obstacle_release_for(tmp_path, DAY, now=NOW) == V9
    path = s.obstacle_index_path(tmp_path, DAY, "active")
    path.parent.mkdir(parents=True)

    def write(**changes):
        path.write_text(json.dumps(chain.marker(_record(**changes), DAY, NOW - dt.timedelta(days=1), track_code=3)))

    write()
    assert s.obstacle_release_for(tmp_path, DAY, now=NOW)["model_version"] == bundle.MODEL
    assert s.obstacle_release_for(tmp_path, DAY - dt.timedelta(days=1), now=NOW) == V9
    write(parent_release_sha="d" * 64)
    with pytest.raises(ValueError, match="STABLE_OBSTACLE_INDEX_PARENT_CHANGED"):
        s.obstacle_release_for(tmp_path, DAY, now=NOW)


def test_the_stop_returns_to_v9(wired, tmp_path, monkeypatch):
    monkeypatch.setattr(s, "artifact_root", lambda root: tmp_path)
    monkeypatch.setattr(s, "obstacle_index_parent_for", lambda *a, **k: V9)
    path = s.obstacle_index_path(tmp_path, DAY, "active")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(chain.marker(_record(), DAY, NOW - dt.timedelta(days=1), track_code=3)))
    with pytest.raises(c.AutomationNotReady, match="STOP_DATE"):
        release._stop(DAY, NOW)
    assert release._stop(DAY + dt.timedelta(days=1), NOW) == bundle.MODEL
    assert s.obstacle_release_for(tmp_path, DAY + dt.timedelta(days=1), now=NOW) == V9
    assert s.obstacle_release_for(tmp_path, DAY, now=NOW)["model_version"] == bundle.MODEL


def _functions(source):
    return {n.name: ast.dump(n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}


@pytest.mark.skipif(release.tree() != "base", reason="already applied")
def test_the_patch_changes_only_the_obstacle_functions():
    for name, edits in (("eval/src/horseracing_eval/stable_forecast.py", wiring_edits.SERVING), ("scripts/jrdb_archive200/stable_forecast.py", wiring_edits.FORECAST)):
        old = (c.ROOT / name).read_text()
        before, after = _functions(old), _functions(r2027.wiring_edits.apply_edits(old, edits))
        changed = {n for n in after if after[n] != before.get(n)}
        assert changed <= {"obstacle_index_path", "obstacle_release_for", "obstacle_index_parent_for", "_publish_obstacle"} and before.keys() <= after.keys()


def test_the_generator_writes_v9_first_and_then_reads_the_mornings_kyi(wired, monkeypatch):
    seen = []
    monkeypatch.setattr(s, "obstacle_index_parent_for", lambda *a, **k: V9)
    monkeypatch.setattr(forecast, "_sealed", lambda path, field: {"model": bundle.MODEL, "release_sha": "c" * 64, "track_code": 3, "model_year": 2026})
    monkeypatch.setattr(s, "obstacle_index_path", lambda *a: "manifest")
    monkeypatch.setattr(s, "forecast_path", lambda *a, **k: SimpleNamespace(exists=lambda: False))
    monkeypatch.setattr(bundle, "publish_parent", lambda write: seen.append("v9"))
    monkeypatch.setattr(bundle, "predict", lambda *a, kyi_member: seen.append(kyi_member) or (np.zeros((3, 3)), {}))
    monkeypatch.setattr(forecast, "_write_obstacle_forecast", lambda day, rows, values, proof, item, *a: seen.append(item) or 1)
    rows = pd.DataFrame({"race_id": "202606050604", "horse_id": list("abc"), "field_size": 3})
    active = {"model_version": bundle.MODEL, "release_sha": "c" * 64, "parent_release_sha": "a" * 64}
    out = forecast._publish_obstacle(DAY, rows, {}, {}, {"KYI": "kyi"}, NOW, NOW, None, selected=active)
    assert seen == ["v9", "kyi", bundle.MODEL] and out["races_written"] == 1
