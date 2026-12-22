"""Rebuild the December 5–6 scoring features from signed pre-race inputs."""

import json
from datetime import date, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_eval import stable_slots
from horseracing_training.jrdb_feature_cycle179.model import design_matrix

from scripts.jrdb_archive200 import refine_stable_features as features
from scripts.jrdb_archive200 import refine_stable_search as refinement
from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common

ROOT = publisher.ROOT
ARTIFACTS = ROOT / "artifacts/jrdb-morning-dataset"
ROUND_TWO = ARTIFACTS / "single-win-expansion100-round2-20261211-v1"
OUTPUT = ARTIFACTS / "odds-abc-20261211-v1"
ARM = OUTPUT / "2026/A"
KEY = ["race_date", "race_id", "horse_id", "horse_number"]
PROBABILITIES = serving.PROBABILITIES
DAYS = (date(2026, 12, 5), date(2026, 12, 6))


def frozen_arm():
    live_path = serving.refined_release_path(ROOT)
    release = publisher._sealed(live_path, "release_sha")
    run = common.read(ARM / "run.json")
    assert run["arm"] == "A" and run["year"] == release["model_year"] == 2026
    assert run["training_last_day"] < run["calibration_last"] < "2026-01-01"
    for name in ("model.txt", "model-inputs.json"):
        assert common.file_sha(ARM / name) == run["hashes"][name]
        assert common.file_sha(live_path.with_name(name)) == release["files"][name]
    assert run["hashes"]["model.txt"] == release["files"]["model.txt"]
    spec = common.read(ARM / "model-inputs.json")
    live_spec = common.read(live_path.with_name("model-inputs.json"))
    for name in (
        "numeric",
        "categorical",
        "cat_maps",
        "reference_offset",
        "temperatures",
    ):
        assert spec[name] == live_spec[name], name
    assert len(spec["numeric"]) == 62 and len(spec["categorical"]) == 9
    return release, spec, lgb.Booster(model_file=str(ARM / "model.txt"))


def score_day(day, release, history, history_path, spec, booster, now):
    folder = serving.artifact_root(ROOT) / day.isoformat() / release["model"]
    saved = {
        path.stem: stable_slots._bound_probability(
            ROOT,
            day,
            path.stem,
            release["model"],
            release["release_sha"],
            now=now,
        )
        for path in sorted(folder.glob("2*.json"))
    }
    assert len(saved) == 35
    (input_sha,) = {record["input_sha"] for record in saved.values()}
    proof = publisher._sealed(folder / "inputs" / f"{input_sha}.json", "input_sha")
    cutoff = stable_slots.instant(proof["as_of"])
    first_prediction = min(
        stable_slots.instant(record["computed_at"]) for record in saved.values()
    )
    collector = (
        ROOT / "artifacts/jrdb-morning184/runs" / day.isoformat() / "morning/collector"
    )
    members = publisher._member_subset(collector, cutoff)
    posts = {
        race_id: stable_slots.instant(record["post_at"])
        for race_id, record in saved.items()
    }
    rows, _ = publisher._forecast_rows(
        day, members, cutoff, posts, first_prediction, (1, 2)
    )
    assert set(rows.race_id) == saved.keys()
    rows, references, previous_sha, _ = publisher._history_with_form(
        history, history_path, rows, day, cutoff
    )
    assert (
        publisher._input_metadata(
            release["release_sha"],
            cutoff,
            members,
            references,
            previous_sha,
            None,
        )
        == proof
    )

    projected = features._field_context(rows)
    sizes = publisher.odds.sizes_from_ids(projected.race_id.to_numpy())
    raw = booster.predict(design_matrix(projected, spec), raw_score=True, num_threads=1)
    predicted = refinement._marginals(
        raw + refinement._offset(projected), sizes, spec["temperatures"]
    )
    frozen = {
        (race_id, horse["horse_id"], horse["horse_number"]): tuple(
            horse[name] for name in PROBABILITIES
        )
        for race_id, record in saved.items()
        for horse in record["horses"]
    }
    ordered_keys = list(projected[KEY[1:]].itertuples(index=False, name=None))
    assert len(ordered_keys) == len(frozen) and set(ordered_keys) == frozen.keys()
    np.testing.assert_array_equal(predicted, [frozen[key] for key in ordered_keys])
    return projected[[*KEY, *spec["numeric"], *spec["categorical"]]], projected[
        KEY
    ].assign(
        **dict(zip(PROBABILITIES, predicted.T, strict=True)),
    )


def run():
    now = datetime.fromisoformat(
        json.loads((ROUND_TWO / "report.json").read_text())["cutoff"]
    )
    release, spec, booster = frozen_arm()
    history_path = serving.artifact_root(ROOT) / "release/manifest.json"
    history = publisher._sealed(history_path, "release_sha")
    assert history["release_sha"] == release["history_release_sha"]
    days = [
        score_day(day, release, history, history_path, spec, booster, now)
        for day in DAYS
    ]
    projected, predictions = [
        pd.concat(group, ignore_index=True) for group in zip(*days, strict=True)
    ]
    assert not projected.duplicated(KEY).any()
    expected = pd.read_parquet(
        ROUND_TWO / "paired-runner-evidence.parquet",
        filters=[
            ("day", ">=", DAYS[0].isoformat()),
            ("day", "<=", DAYS[-1].isoformat()),
            ("slot", "=", "t15"),
            ("market", "=", "win"),
            ("surface", "=", "flat"),
        ],
        columns=["day", *KEY[1:], "p_win", "p_top2", "p_top3"],
    ).rename(columns={"day": "race_date"})
    compared = expected.merge(predictions, on=KEY, validate="one_to_one")
    assert len(compared) == len(expected)
    assert compared[KEY[:2]].drop_duplicates().shape[0] == 59
    np.testing.assert_array_equal(
        compared[list(PROBABILITIES)].to_numpy(),
        compared[["p_win", "p_top2", "p_top3"]].to_numpy(),
    )
    assert projected.shape == (913, 75)
    path = OUTPUT / "december.parquet"
    projected.to_parquet(path, index=False)
    print(
        f"Wrote {len(projected)} runners. A matched all 70 signed races and the 59 compared T15 races."
    )


if __name__ == "__main__":
    run()
