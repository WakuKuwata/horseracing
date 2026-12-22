"""X28 の書き方(`x28_release.publish`):X27 の書いた予測と段の点数から、作り直しても同じものを一度だけ書く。"""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as serving

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage, x28_release

HEADS = second_stage.HEADS
DAY = dt.date(2026, 12, 13)
CUTOFF = dt.datetime(2026, 12, 13, 8, 0, tzinfo=serving.JST)
NOW = dt.datetime(2026, 12, 13, 8, 30, tzinfo=serving.JST)
COLUMNS = ["x", *second_stage.CATEGORIES]
CODES = {"track_code": "1", "joken_code": "05", "grade_code": "5", "sex_code": "1"}
SHA = "a" * 64


def _material(races=400, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(races):
        x, base = rng.normal(size=8), rng.normal(size=8) * 0.3
        winner = int(np.argmax(x + base + rng.gumbel(size=8)))
        p = np.exp(base) / np.exp(base).sum()
        rows += [{"race_id": f"m{r:04d}", "x": x[i], "venue_code": f"0{r % 3 + 1}", **CODES, "log_p": np.log(p[i]),
                  "win": int(i == winner)} for i in range(8)]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def model():
    return second_stage.fit(_material(), COLUMNS, params={**second_stage.PARAMS, "min_data_in_leaf": 20})


@pytest.fixture
def world(tmp_path, monkeypatch, model):
    """A day with four X27 forecasts and the rows X27 gave its trees; `load` is replaced (its checks have their own test)."""
    root = tmp_path / "root"
    monkeypatch.setattr(serving, "artifact_root", lambda _: root)
    monkeypatch.setattr(serving, "VERSIONED_MODELS", {*serving.VERSIONED_MODELS, x28_release.MODEL, x28_release.PARENT_MODEL})
    record = {"release_sha": "b" * 64, "parent_release_sha": SHA, "columns": COLUMNS, "weights": x28_release.WEIGHTS,
              "valid_window": ["2026-07-01", "2027-01-01"], "stage": {"sha256": "c" * 64}}
    monkeypatch.setattr(x28_release, "load", lambda folder, parent=None, selected=None: (record, model))
    parent_folder = tmp_path / "x27"
    parent_folder.mkdir()
    (parent_folder / "manifest.json").write_text(json.dumps(c.seal({"model": x28_release.PARENT_MODEL}, "release_sha")))
    rng = np.random.default_rng(11)
    directory = root / DAY.isoformat() / x28_release.PARENT_MODEL
    (directory / "inputs").mkdir(parents=True)
    proof = c.seal({"as_of": CUTOFF.isoformat(), "release_sha": SHA, "previous_runs_sha": "d" * 64,
                    "target_market_prices_used": False, "annual_foundation": {"foundation_sha": "e" * 64}}, "input_sha")
    (directory / "inputs" / f"{proof['input_sha']}.json").write_text(json.dumps(proof))
    frames = []
    for r in range(4):
        race_id = f"2026060504{r + 1:02d}"
        size = 16 if r else 7
        strength = rng.normal(size=size)
        p = np.exp(strength) / np.exp(strength).sum()
        race = np.zeros(size)
        top2 = np.maximum(second_stage.keep_sum(np.clip(1.8 * p, 1e-6, 0.97), race, pd.Series({0.0: 2.0})), p)
        top3 = np.maximum(second_stage.keep_sum(np.clip(2.5 * p, 1e-6, 0.98), race, pd.Series({0.0: 3.0})), top2)
        top2, top3 = top2 * 2 / top2.sum(), top3 * 3 / top3.sum()
        horses = [{"horse_id": f"{2020000000 + r * 100 + i}", "horse_number": i + 1, HEADS[0]: float(p[i]),
                   HEADS[1]: float(max(top2[i], p[i])), HEADS[2]: float(max(top3[i], top2[i], p[i]))} for i in range(size)]
        value = c.seal({
            "schema_version": serving.SCHEMA, "model_version": x28_release.PARENT_MODEL, "release_sha": SHA,
            "input_sha": proof["input_sha"], "race_id": race_id, "race_date": DAY.isoformat(),
            "input_as_of": CUTOFF.isoformat(), "computed_at": CUTOFF.isoformat(),
            "post_at": dt.datetime(2026, 12, 13, 10 + r, 0, tzinfo=serving.JST).isoformat(),
            "place_depth": 3 if size >= 8 else None, "declared_count": size, "horses": horses,
        }, "forecast_sha")
        serving.validate_forecast(value, DAY, race_id, now=NOW)
        (directory / f"{race_id}.json").write_text(json.dumps(value))
        frames.append(pd.DataFrame({"race_id": race_id, "horse_id": [h["horse_id"] for h in horses][::-1],
                                    "x": rng.normal(size=size), "venue_code": "02", **CODES}))
    selected = {"model_version": x28_release.MODEL, "release_sha": record["release_sha"]}
    parent_activation = {"model_version": x28_release.PARENT_MODEL, "release_sha": SHA}

    def publish(given, **kwargs):
        return x28_release.publish(root, selected, parent_activation, DAY, kwargs.pop("cutoff", CUTOFF), given,
                                   clock=kwargs.pop("clock", lambda: NOW), folder=tmp_path / "x28",
                                   parent_folder=parent_folder)

    return root, directory, frames, publish


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_it_writes_one_valid_forecast_per_parent_forecast_and_leaves_the_parent_alone(world):
    root, parent, frames, publish = world
    before = _files(parent)
    assert publish(frames) == 4
    assert _files(parent) == before
    mine = root / DAY.isoformat() / x28_release.MODEL
    for source in parent.glob("*.json"):
        old = json.loads(source.read_text())
        new = serving.read_forecast(mine / source.name, DAY, source.stem, now=NOW)
        assert new["model_version"] == x28_release.MODEL and new["release_sha"] == "b" * 64
        assert [h["horse_id"] for h in new["horses"]] == [h["horse_id"] for h in old["horses"]]
        assert any(a[HEADS[0]] != b[HEADS[0]] for a, b in zip(new["horses"], old["horses"], strict=True))
        proof = json.loads((mine / "inputs" / f"{new['input_sha']}.json").read_text())
        assert proof["release_sha"] == new["release_sha"] and proof["as_of"] == new["input_as_of"]
        assert proof["target_market_prices_used"] is False and proof["parent_input_sha"] == old["input_sha"]
        applied = json.loads((mine / "applied" / source.name).read_text())
        assert applied["parent_forecast_sha"] == old["forecast_sha"] and applied["forecast_sha"] == new["forecast_sha"]


def test_a_second_run_writes_nothing_and_changes_nothing(world):
    root, _, frames, publish = world
    publish(frames)
    before = _files(root)
    assert publish([]) == 0 and publish(frames) == 0
    assert _files(root) == before


def test_a_run_that_stopped_after_the_scores_is_completed_by_the_next_run(world, monkeypatch):
    root, _, frames, publish = world
    real = x28_release.displayed
    monkeypatch.setattr(x28_release, "displayed", lambda *a: (_ for _ in ()).throw(ValueError("stopped")))
    with pytest.raises(ValueError, match="stopped"):
        publish(frames)
    mine = root / DAY.isoformat() / x28_release.MODEL
    assert len(list((mine / "stage").glob("*.json"))) == 4 and not list(mine.glob("*.json"))
    monkeypatch.setattr(x28_release, "displayed", real)
    assert publish([]) == 4
    first = {p.name: json.loads(p.read_text())["horses"] for p in mine.glob("*.json")}
    # the same values as a run that never stopped
    for path in mine.rglob("*.json"):
        path.unlink()
    assert publish(frames) == 4
    assert first == {p.name: json.loads(p.read_text())["horses"] for p in mine.glob("*.json")}


def test_without_the_scores_nothing_is_written_and_the_run_says_so(world):
    root, _, _, publish = world
    with pytest.raises(Exception, match="X28_STAGE_RECORD_MISSING"):
        publish([])
    assert not list((root / DAY.isoformat() / x28_release.MODEL).glob("*.json"))


def test_scores_of_another_cutoff_are_refused(world):
    _, _, frames, publish = world
    with pytest.raises(Exception, match="X28_STAGE_RECORD_DIFFERS_FROM_PARENT"):
        publish(frames, cutoff=CUTOFF - dt.timedelta(minutes=5))


def test_a_race_past_its_post_time_is_left_out(world):
    root, _, frames, publish = world
    late = dt.datetime(2026, 12, 13, 10, 30, tzinfo=serving.JST)
    assert publish(frames, clock=lambda: late) == 3
    assert not (root / DAY.isoformat() / x28_release.MODEL / "202606050401.json").exists()


def test_other_error_kinds_reach_the_scheduler_as_a_runtime_error(world, monkeypatch):
    _, _, frames, _ = world

    class Odd(Exception):
        pass

    monkeypatch.setattr(x28_release, "publish", lambda *a, **k: (_ for _ in ()).throw(Odd("x")))
    with pytest.raises(RuntimeError, match="X28_PUBLISH_FAILED: Odd"):
        x28_release.publish_through(lambda: {"status": "S", "races_written": 0}, None, None, None, DAY, CUTOFF,
                                    clock=None, folder=None, parent_folder=None)
