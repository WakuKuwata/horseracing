"""Fit JRDB-only top-three Plackett–Luce models and evaluate frozen predictions."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.baselines import harville_topk
from horseracing_eval.metrics import brier_label, ece_label, log_loss_label
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar

from scripts.jrdb_morning184.common import file_sha, seal
from scripts.jrdb_race_probe190 import objective as race

from .morning_dataset import KEYS, require

NUMERIC = [
    "distance",
    "frame",
    "carried_weight",
    "field_size",
    "idm",
    "age",
    "previous_finish_order",
    "previous_days_ago",
    "previous_top3_rate_last3_observed",
]
CATEGORICAL = [
    "venue_code",
    "track_code",
    "joken_code",
    "grade_code",
    "jockey_id",
    "trainer_id",
    "sex_code",
    "sire_line",
    "damsire_line",
]
FEATURES = [*NUMERIC, *CATEGORICAL]
LABELS = ["finish_order", "win", "top2", "top3", "training_eligible"]
PREDICTIONS = ["p_win", "p_top2", "p_top3"]
PARAMS = {
    "learning_rate": 0.055,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "lambda_l2": 8.0,
    "metric": "None",
    "verbosity": -1,
    "num_threads": 1,
    "seed": 20261130,
    "deterministic": True,
    "force_col_wise": True,
    "boost_from_average": False,
}
ROUNDS = 180


def _manifest(path, schema):
    obj = json.loads(path.read_bytes())
    body = {k: v for k, v in obj.items() if k != "manifest_sha"}
    require(
        seal(body, "manifest_sha") == obj
        and obj["schema_version"] == schema
        and obj["source"] == "jrdb",
        "UNVERIFIED_JRDB_DATASET",
    )
    return obj


def _read(path, record, columns):
    base = path.parent.resolve()
    file = base / record["path"]
    require(
        file.resolve() == file
        and file.is_relative_to(base)
        and ".." not in file.parts
        and file_sha(file) == record["sha256"],
        "DATASET_CONTENT_CHANGED",
    )
    return pd.read_parquet(file, columns=columns)


def _frame(path, records, *, observed=False):
    features = _read(
        path,
        records["features" + (".parquet" if observed else "")],
        KEYS + ["entry_status"] + FEATURES,
    )
    extra = [] if observed else ["place", "place_training_eligible"]
    labels = _read(
        path,
        records["labels" + (".parquet" if observed else "")],
        KEYS + LABELS + extra,
    )
    require(
        features[KEYS].equals(labels[KEYS]) and not features.duplicated(KEYS).any(),
        "TRAINING_FEATURE_AND_LABEL_KEYS_DIFFER",
    )
    rows = pd.concat([features, labels[LABELS + extra]], axis=1)
    if observed:
        selected = rows.entry_status.eq("started") & rows.track_code.isin([1, 2])
        rows = rows.loc[selected & rows.field_size.ge(3)]
    else:
        rows = rows.loc[rows.training_eligible]
    rows = rows.sort_values(["race_date", "race_id", "horse_number"]).reset_index(
        drop=True
    )
    race.group_profile(rows, labels=False)
    return rows


def read_observed(path):
    manifest = _manifest(path, "jrdb-morning-dataset-v1")
    require(
        manifest["history_min_days"] == 7
        and bool(manifest["verified_archive_history"]),
        "MATCHED_MORNING_HISTORY_REQUIRED",
    )
    for day, record in manifest["days"].items():
        cutoff = dt.datetime.fromisoformat(record["cutoff"])
        target = dt.date.fromisoformat(day)
        require(
            all(
                dt.datetime.fromisoformat(ref["available_at"]) <= cutoff
                and (target - dt.date.fromisoformat(ref["data_date"])).days >= 7
                for ref in record["history_sources"]
            ),
            "MORNING_HISTORY_NOT_AVAILABLE",
        )
    return _frame(path, manifest["files"], observed=True)


def _stage_layout(rows):
    sizes = race.sizes_from_ids(rows.race_id.to_numpy())
    ranks = np.minimum(rows.finish_order.to_numpy(float, na_value=4.0), 4).astype(
        np.int8
    )
    counts, starts = race.layout(sizes, len(ranks))
    stages = [(ranks >= step, ranks == step) for step in (1, 2, 3)]
    require(
        np.isin(ranks, [1, 2, 3, 4]).all()
        and all((np.add.reduceat(winner, starts) == 1).all() for _, winner in stages),
        "UNIQUE_TOP_THREE_REQUIRED",
    )
    return ranks, counts, starts, stages


def _stage_prob(scores, risk, counts, starts):
    at_risk = np.where(risk, scores, -np.inf)
    center = np.repeat(np.maximum.reduceat(at_risk, starts), counts)
    exp = np.exp(at_risk - center)
    total = np.repeat(np.add.reduceat(exp, starts), counts)
    return exp / total


def top_three_objective(rows):
    ranks, counts, starts, stages = _stage_layout(rows)

    def objective(scores, dataset):
        require(
            np.array_equal(dataset.get_label(), ranks), "OBJECTIVE_LABEL_ORDER_CHANGED"
        )
        grad = np.zeros_like(scores)
        hess = np.zeros_like(scores)
        for risk, winner in stages:
            chance = _stage_prob(scores, risk, counts, starts)
            grad += chance - winner
            hess += chance * (1 - chance)
        return grad / 3, np.maximum(hess / 3, race.PROFILE["hessian_floor"])

    return ranks, objective


def _calibrate(scores, rows):
    _, counts, starts, stages = _stage_layout(rows)

    def loss(log_temp):
        scaled = scores / np.exp(log_temp)
        return float(
            np.mean(
                [
                    -np.log(
                        np.maximum(
                            _stage_prob(scaled, risk, counts, starts)[winner], 1e-15
                        )
                    ).mean()
                    for risk, winner in stages
                ]
            )
        )

    fit = minimize_scalar(loss, bounds=(-0.7, 0.7), method="bounded")
    require(fit.success and np.isfinite(fit.fun), "CALIBRATION_FAILED")
    return float(np.exp(fit.x)), {"before": loss(0), "after": float(fit.fun)}


def _predict(booster, spec, rows):
    x = design_matrix(rows, spec)
    scores = booster.predict(x, raw_score=True, num_threads=1)
    sizes = race.sizes_from_ids(rows.race_id.to_numpy())
    win = race.probabilities(scores / spec["temperature"], sizes)
    win = np.maximum(win, 1e-12)
    out = np.empty((len(win), 3))
    start = 0
    for size in sizes:
        stop = start + size
        p = win[start:stop] / win[start:stop].sum()
        top2, top3 = harville_topk(p.tolist())
        out[start:stop] = np.column_stack((p, top2, top3))
        start = stop
    _, starts = race.layout(sizes, len(out))
    require(
        np.isfinite(out).all()
        and (out >= 0).all()
        and (out <= 1).all()
        and (np.diff(out, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(out, starts, axis=0), [1, 2, 3], atol=1e-10, rtol=0
        ),
        "RANK_PROBABILITIES_INVALID",
    )
    return out


def _metric(p, actual):
    return {
        "brier": brier_label(p, actual),
        "log_loss": log_loss_label(p, actual),
        "ece": ece_label(p, actual),
    }


def evaluate(rows, predictions, *, observed):
    scored = pd.concat([rows[KEYS + LABELS], predictions[PREDICTIONS]], axis=1)
    scored = scored.loc[scored.training_eligible]
    require(not scored.empty, "EVALUATION_LABELS_REQUIRED")
    grouped = scored.groupby("race_id", sort=False)
    metrics = {
        "rows": len(scored),
        "races": grouped.ngroups,
        "first_day": scored.race_date.min(),
        "last_day": scored.race_date.max(),
        "winner_nll": float(-np.log(scored.loc[scored.win, "p_win"]).mean()),
        "first_choice_hit_rate": float(
            scored.loc[grouped.p_win.idxmax(), "win"].mean()
        ),
    }
    for label, key in zip(["win", "top2", "top3"], PREDICTIONS, strict=True):
        metrics[label] = _metric(
            scored[key].to_numpy(float), scored[label].to_numpy(bool)
        )
    if observed:
        metrics["place"] = {"status": "NO_VERIFIED_PAYOUT_LABELS_IN_OBSERVED_SET"}
        return metrics
    paid = rows.loc[rows.place_training_eligible, KEYS + ["place", "top2", "top3"]]
    paid = paid.join(predictions[["p_top2", "p_top3"]])
    matches_two = paid.place.eq(paid.top2).groupby(paid.race_id).transform("all")
    matches_three = paid.place.eq(paid.top3).groupby(paid.race_id).transform("all")
    require((matches_two ^ matches_three).all(), "HJC_PAYOUT_DEPTH_AMBIGUOUS")
    price = np.where(matches_two, paid.p_top2, paid.p_top3)
    metrics["place"] = {
        **_metric(price, paid.place.to_numpy(bool)),
        "races": int(paid.race_id.nunique()),
        "two_place_races": int(paid.loc[matches_two, "race_id"].nunique()),
        "three_place_races": int(paid.loc[matches_three, "race_id"].nunique()),
        "depth_source": "verified HJC at settlement, evaluation only",
    }
    return metrics


def _fit(train, calibration, held, morning, output, identities):
    store = ArtifactStore(output.absolute())
    cat_maps, observed_categories = category_maps(train, CATEGORICAL)
    spec = {
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "features": FEATURES,
        "cat_maps": cat_maps,
        "observed_categories": observed_categories,
        "training_rows": len(train),
        "training_races": int(train.race_id.nunique()),
        "training_range": [train.race_date.min(), train.race_date.max()],
        "calibration_range": [calibration.race_date.min(), calibration.race_date.max()],
        "objective": "shared Plackett-Luce top-three likelihood, diagonal Hessian",
        "params": PARAMS,
        "rounds": ROUNDS,
        "lightgbm_version": lgb.__version__,
        "source": "jrdb",
        "input_manifests": identities,
        "place_rule": "Use p_top2 or p_top3 only when the launch-time payout depth is known.",
        "deployment": "research_only",
    }
    x = design_matrix(train, spec)
    y, objective = top_three_objective(train)
    data = lgb.Dataset(
        x,
        label=y,
        feature_name=FEATURES,
        categorical_feature=CATEGORICAL,
        free_raw_data=True,
    )
    booster = lgb.train(
        {**PARAMS, "objective": objective}, data, num_boost_round=ROUNDS
    )
    x_cal = design_matrix(calibration, spec)
    score_cal = booster.predict(x_cal, raw_score=True, num_threads=1)
    spec["temperature"], spec["calibration_ordered_nll"] = _calibrate(
        score_cal, calibration
    )

    serialized = booster.model_to_string()
    reloaded = lgb.Booster(model_str=serialized)
    spec["model_file_sha256"] = file_sha(
        store.write_bytes("model.txt", serialized.encode())
    )
    reports = {}
    for name, rows in (("historical", held), ("observed_morning", morning)):
        values = _predict(booster, spec, rows)
        require(
            np.array_equal(values, _predict(reloaded, spec, rows)),
            "MODEL_REPLAY_DIFFERED",
        )
        predictions = pd.concat(
            [rows[KEYS], pd.DataFrame(values, columns=PREDICTIONS)], axis=1
        )
        reports[name] = evaluate(rows, predictions, observed=name == "observed_morning")
        spec[name + "_predictions_sha256"] = file_sha(
            store.write_parquet(name + "-predictions.parquet", predictions)
        )
    spec["evaluation"] = reports
    store.write_json("manifest.json", seal(spec, "manifest_sha"))
    return reports


def train(long_path, morning_path, output, *, calibration_year, recent_from):
    manifest = _manifest(long_path, "jrdb-long-dataset-v1")
    require(
        set(FEATURES)
        <= set(manifest["features"]) - set(manifest["excluded_from_predictors"])
        and not set(FEATURES) & set(manifest["comparison_only"]),
        "MODEL_INPUT_NOT_ALLOWLISTED",
    )
    rows = {
        int(year): _frame(long_path, record["files"])
        for year, record in manifest["years"].items()
    }
    first, last = min(rows), max(rows)
    require(
        first < recent_from < calibration_year < last and calibration_year in rows,
        "INVALID_CHRONOLOGICAL_SPLIT",
    )
    calibration = rows[calibration_year]
    held = pd.concat(
        [rows[y] for y in sorted(rows) if y > calibration_year], ignore_index=True
    )
    morning = read_observed(morning_path)
    require(
        held.race_date.max() < morning.race_date.min(),
        "OBSERVED_AND_HISTORICAL_OVERLAP",
    )
    identities = {
        "long": file_sha(long_path),
        "observed": file_sha(morning_path),
        "trainer": file_sha(Path(__file__)),
    }
    reports = {}
    store = ArtifactStore(output.absolute())
    for start in (first, recent_from):
        candidate = pd.concat(
            [rows[y] for y in sorted(rows) if start <= y < calibration_year],
            ignore_index=True,
        )
        directory = f"from-{start}"
        print(f"Fitting {directory}, {len(candidate)} training rows", flush=True)
        reports[directory] = _fit(
            candidate, calibration, held, morning, store.path(directory), identities
        )
    return store.write_json(
        "report.json",
        seal(
            {
                "schema_version": "jrdb-morning-rank-training-v1",
                "calibration_year": calibration_year,
                "manifests": {
                    name: file_sha(store.path(f"{name}/manifest.json"))
                    for name in reports
                },
                "reports": reports,
                "rules": {
                    "market": "no odds or popularity in predictors",
                    "production_activation_allowed": False,
                },
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--morning", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-year", type=int, default=2025)
    parser.add_argument("--recent-from", type=int, default=2016)
    args = parser.parse_args()
    print(
        train(
            args.long,
            args.morning,
            args.output,
            calibration_year=args.calibration_year,
            recent_from=args.recent_from,
        )
    )


if __name__ == "__main__":
    main()
