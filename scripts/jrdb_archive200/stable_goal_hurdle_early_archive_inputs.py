"""Prepare signed, archive-only inputs for an early chronological hurdle replay."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_halfyear_archived as fixed
from . import stable_goal_hurdle_v7_algebra as graph
from . import stable_obstacle_idm_followup as cards

c, src, prior, study, ref = graph.c, graph.src, graph.prior, graph.study, graph.ref
KEYS, LABELS, HEADS = graph.KEYS, graph.LABELS, graph.HEADS
YEARS = tuple(range(2009, 2021))
TEST = (2019, 2020)
FIRST, LAST = f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31"
BASE, CANDIDATE = "annual_native_v1", "halfyear_full_canonical"
OUT = study.OUT.with_name("stable-goal-hurdle-early-archive-20261205-v1")


def _keys(left, right, *, labels=False):
    columns = [*KEYS, *LABELS] if labels else KEYS
    pd.testing.assert_frame_equal(
        left[columns].reset_index(drop=True),
        right[columns].reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )


def _sort(frame):
    return frame.sort_values([*KEYS[:2], "horse_number"], kind="stable").reset_index(
        drop=True
    )


def _archive_cards(dataset, pins):
    link = dataset["original_long_manifest"]
    path = cards.replay._hashed(Path(link["path"]), link["sha256"], pins)
    manifest = ref._read_input(path, "manifest_sha", pins)
    c.require(set(cards.KYI) <= set(manifest["comparison_only"]), "EARLY_HURDLE_KYI")
    parts = []
    for year in map(str, YEARS):
        declarations = manifest["years"][year]["files"]
        feature, comparison = (
            cards.replay._hashed(
                path.parent / declarations[name]["path"],
                declarations[name]["sha256"],
                pins,
            )
            for name in ("features", "comparison")
        )
        archive = pd.read_parquet(
            feature,
            columns=[*KEYS, "idm"],
            filters=[("track_code", "==", 3), ("entry_status", "==", "started")],
        )
        hint = pd.read_parquet(comparison, columns=[*KEYS, *cards.KYI])
        combined = cards.shared.attach(archive, hint)
        c.require(combined.race_date.str.startswith(year).all(), "EARLY_HURDLE_DATE")
        parts.append(combined)
    return pd.concat(parts, ignore_index=True)


def _load(pins):
    read, table = prior._read, prior._table
    registrations = read(fixed.OUT / "registration.json", "registration_sha", pins)
    proof = read(fixed.OUT / "report.json", "report_sha", pins)
    c.require(
        proof["registration_sha"] == registrations["registration_sha"]
        and proof["raw_only"]
        and proof["same_day_odds_mutation_bitwise"],
        "EARLY_HURDLE_ROOT_REGISTRATION",
    )
    target = table(
        fixed.OUT / "archived-raw-predictions.parquet",
        proof["prediction_file_sha"],
        pins,
    )
    target = _sort(target.loc[target.race_date.str[:4].isin(map(str, TEST))])
    c.require(
        set(target.race_id)
        == set(registrations["race_ids_by_panel"]["primary_2019_2020"])
        and target.race_id.nunique() == 244,
        "EARLY_HURDLE_FIXED_TEST_ROSTER",
    )
    for year in TEST:
        for family, months in (("native_v1", (1,)), ("full_canonical", (1, 7))):
            for month in months:
                anchor = date(year, month, 1)
                record = proof["models"][family][str(anchor)]
                c.require(
                    record["fold"]["fit_last"] < record["fold"]["calibration_first"]
                    and record["fold"]["calibration_last"]
                    <= (anchor - timedelta(days=8)).isoformat(),
                    "EARLY_HURDLE_SIGNED_ROOT_TIME",
                )
                for name, sha in record["files"].items():
                    cards.replay._hashed(fixed.OUT / name, sha, pins)
    data = read(ref.DATA / "manifest.json", "manifest_sha", pins)
    for name in ("features.parquet", "labels.parquet", "history.parquet"):
        path = graph.v1._manifest_file(ref.DATA, data, name)
        pins[str(path)] = data["files"][name]["sha256"]
    rows, _ = graph.v1._dataset_rows(ref.DATA, data)
    rows = _sort(rows.loc[rows.race_date.between(FIRST, LAST)])
    rows = cards.shared.attach(rows, _archive_cards(data, pins))
    _keys(rows.loc[rows.race_date.ge(f"{TEST[0]}-01-01")], target, labels=True)
    cache = read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    training = table(
        study.OUT / "archive-training.parquet",
        cache["files"]["archive-training.parquet"],
        pins,
    )
    training = _sort(training.loc[training.race_date.le(LAST)])
    _keys(rows, training.loc[training.race_date.ge(FIRST)], labels=True)
    recipe = registrations["common_recipe"]
    core = registrations["features_by_arm_family"]["native_v1"]
    c.require(
        recipe == cache["original_recipe"]
        and tuple(core) == tuple(src.FEATURES)
        and not set(core).intersection(LABELS)
        and not any("odds" in name for name in core),
        "EARLY_HURDLE_WARMUP_ROOT",
    )
    return rows, training, target, recipe, core, proof["report_sha"]


def _annual_root(training, rows, year, recipe, core, store):
    anchor = date(year, 1, 1)
    fold = study.window._fold(training, anchor, None)
    learn, tune = (
        training.loc[
            training.race_date.between(fold[f"{role}_first"], fold[f"{role}_last"])
        ]
        for role in ("fit", "calibration")
    )
    c.require(
        learn.race_id.nunique() == fold["fit_races"]
        and tune.race_id.nunique() == fold["calibration_races"]
        and learn.race_date.max() < tune.race_date.min()
        and tune.race_date.max() <= (anchor - timedelta(days=8)).isoformat(),
        "EARLY_HURDLE_ANNUAL_ROOT_TIME",
    )
    estimator, spec = fixed.training._model(learn, tune, recipe, core)
    selected = training.loc[training.race_date.str.startswith(str(year))]
    _keys(rows, selected, labels=True)
    prediction = study._predict(estimator, selected, spec)
    np.testing.assert_array_equal(
        prediction,
        study._predict(estimator, selected.assign(**graph.v7.PRICE_MUTATION), spec),
    )
    return prediction, {
        "fold": fold,
        "files": fixed.study.prior._persist_fit(
            store, "annual_native_warmup", anchor, estimator, spec
        ),
    }


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(module)
        for module in (__file__, fixed.__file__, graph.__file__, cards.__file__)
    }
    rows, training, target, recipe, core, primary = _load(pins)
    registration = c.seal(
        {
            "seasons": list(YEARS),
            "frozen_test_years": list(TEST),
            "saved_morning_used": False,
            "candidate_control": [BASE, CANDIDATE],
            "priors": "Fixed v1 annual foundations from preceding data. Keep the previously signed 2019–20 probability arrays for both arms.",
            "fixed_test_race_ids": sorted(set(target.race_id)),
            "source_pins": pins,
            "original_root_comparison_sha": primary,
        },
        "registration_sha",
    )
    store.write_json("input-registration.json", registration)
    base = []
    models = {}
    for year in YEARS:
        cohort = rows.loc[rows.race_date.str.startswith(str(year))]
        if year in TEST:
            held = target.loc[target.race_date.str.startswith(str(year))]
            _keys(cohort, held, labels=True)
            values = prior.replay.old._array(held, BASE)
        else:
            values, models[str(year)] = _annual_root(
                training, cohort, year, recipe, core, store
            )
        base.append(values)
        print(
            f"{year}: archive annual control ready, {cohort.race_id.nunique()} races",
            flush=True,
        )
    prepared = study._frame(rows, {BASE: np.concatenate(base)})
    target_frame = target[[*KEYS, *LABELS, *(f"{CANDIDATE}_{head}" for head in HEADS)]]
    files = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (
            ("archival-profile.parquet", rows),
            ("annual-roots.parquet", prepared),
            ("candidate-frozen-roots.parquet", target_frame),
        )
    }
    return store.write_json(
        "inputs.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "original_root_comparison_sha": primary,
                "warmup_annual_training_fits": models,
                "files": files,
                "saved_morning_used": False,
            },
            "inputs_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(prepare(parser.parse_args().output), flush=True)
