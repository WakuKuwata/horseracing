"""Replay odds-free obstacle training recipes against the sealed v1 release."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_obstacle_model as v1

common = v1.common
OLDER = (2018, 2019, 2020)


def feature_sets():
    columns = v1.inputs.FEATURES
    return {
        "all": columns,
        "no_flat": [c for c in columns if not c.startswith("flat_")],
        "no_people": [c for c in columns if "jockey" not in c and "trainer" not in c],
        "no_completion": [c for c in columns if "finish_rate" not in c],
        "no_venue": [c for c in columns if "venue" not in c],
        "no_race_context": [c for c in columns if c not in
                            ("venue", "distance", "open_race", "grade_code", "field_size")],
        "horse_only": [c for c in columns if c in v1.inputs.CARD or c.startswith(("jump_", "flat_"))],
    }


def recipes(base):
    configs = [("calibration", {})]
    configs += [("recency", {"years": n}) for n in (6, 9, 12, 15)]
    configs += [("recency", {"half_life": n}) for n in (3, 5, 9, 14)]
    configs += [("capacity", {"leaves": leaves, "trees": trees}) for leaves, trees in
                ((5, 55), (7, 75), (9, 80), (9, 125), (13, 60),
                 (13, 140), (17, 75), (17, 120), (23, 100))]
    configs += [("capacity", dict(minimum=n, penalty=p)) for n, p in
                ((35, 5.0), (35, 20.0), (80, 10.0), (100, 20.0), (55, 30.0))]
    configs += [("features", {"features": key}) for key in feature_sets() if key != "all"]
    configs += [("objective", {"stage_weights": list(w)}) for w in
                ((1.65, 1., .7), (1., 1.65, 1.), (1., 1., 1.7), (.75, 1.2, 1.5), (1.35, 1., 1.35))]
    configs += [("interaction", {"half_life": half_life, "leaves": leaves, "trees": 80, "features": key})
                for half_life, leaves, key in ((5, 9, "all"), (9, 9, "no_flat"), (5, 9, "no_people"),
                                              (9, 7, "all"), (5, 13, "no_venue"), (9, 13, "horse_only"))]
    return [dict(base, family=f, minimum=55, penalty=10.0, years=None, half_life=None,
                 features="all") | changes for f, changes in configs]


def fit(rows, target_year, cutoff, recipe):
    train, tune = v1._training(rows, target_year, cutoff, recipe["window"])
    if recipe["years"]:
        start = str(target_year - 1 - recipe["years"])
        train = train.loc[train.race_date.ge(start)].reset_index(drop=True)
    columns = feature_sets()[recipe["features"]]
    common.require(len(train) > 0 and len(tune) > 0 and train.race_date.max() < tune.race_date.min(),
                   "OBSTACLE_PROBE_CHRONOLOGY")
    if recipe["half_life"] is None and recipe["minimum"] == 55 and recipe["penalty"] == 10.0:
        model, spec = v1._model(train, tune, recipe, columns)
        return model, spec, tune

    ranks, sizes, starts, stages = v1.ranking._stage_layout(train)
    weights = np.asarray(recipe["stage_weights"], dtype=float)
    weights /= weights.sum()
    row_weight = 1.0
    if recipe["half_life"]:
        ages = target_year - 2 - train.race_date.str[:4].astype(int).to_numpy()
        row_weight = np.exp2(-ages / recipe["half_life"])
        row_weight /= row_weight.mean()

    def objective(scores, dataset):
        common.require(np.array_equal(dataset.get_label(), ranks), "OBSTACLE_PROBE_LABEL_ORDER")
        gradient, hessian = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, observed), weight in zip(stages, weights, strict=True):
            p = v1.ranking._stage_prob(scores, risk, sizes, starts)
            gradient += weight * (p - observed)
            hessian += weight * p * (1 - p)
        return gradient * row_weight, np.maximum(hessian * row_weight, v1.ranking.race.PROFILE["hessian_floor"])

    model = lgb.train(
        dict(v1.ranking.PARAMS, objective=objective, num_leaves=recipe["leaves"],
             min_data_in_leaf=recipe["minimum"], lambda_l2=recipe["penalty"]),
        lgb.Dataset(v1._matrix(train, columns), label=ranks, feature_name=columns),
        num_boost_round=recipe["trees"],
    )
    raw = model.predict(v1._matrix(tune, columns), raw_score=True, num_threads=1)
    return model, {"numeric": columns, "temperatures": v1.v7._temperatures(raw, tune, "shared")}, tune


def outputs(rows, year, cutoff, test, recipe, calibrations):
    model, spec, tune = fit(rows, year, cutoff, recipe)
    temperatures = {"shared": spec["temperatures"]}
    if set(calibrations) - temperatures.keys():
        raw = model.predict(v1._matrix(tune, spec["numeric"]), raw_score=True, num_threads=1)
        staged = v1.v7._temperatures(raw, tune, "staged")
        temperatures.update(staged=staged, shrunk=np.sqrt(np.multiply(staged, temperatures["shared"])))
    return {key: v1._probabilities(model, test, dict(spec, temperatures=temperatures[key]))
            for key in calibrations}


def predict_set(rows, test, year, cutoff, configs, baseline):
    groups = {}
    for key, config in configs.items():
        groups.setdefault(common.digest(config["recipe"]), {})[key] = config
    for group in groups.values():
        recipe = next(iter(group.values()))["recipe"]
        options = outputs(rows, year, cutoff, test, recipe, sorted({c["calibration"] for c in group.values()}))
        for key, config in group.items():
            share = config["share"]
            yield key, (1 - share) * baseline + share * options[config["calibration"]]


def delta(candidate, baseline):
    return {metric: candidate[metric] - baseline[metric] for metric in v1.METRICS}


def run(dataset, settlement, output):
    store = ArtifactStore(output.resolve())
    manifest = v1._read(dataset / "manifest.json", "manifest_sha")
    rows, _ = v1._dataset_rows(dataset, manifest)
    release = v1._read(v1.serving.obstacle_release_path(v1.ROOT), "release_sha")
    folder = v1._verified_release(v1.ROOT, release)
    common.require(release["data_sha"] == manifest["manifest_sha"], "OBSTACLE_PROBE_RELEASE_DATA")
    original_report = v1._read(v1._manifest_file(folder, release, "evaluation.json"), "evaluation_sha")
    final_date = date.fromisoformat(original_report["deployment_requested_date"])
    configs = {}
    for recipe, mode, share in product(recipes(release["recipe"]), ("shared", "shrunk", "staged"), (.25, .5, .75, 1.)):
        if recipe["family"] == "calibration" and mode == "shared":
            continue
        config = {"recipe": recipe, "calibration": mode, "share": share}
        configs[common.digest(config)] = config
    registration = common.seal({
        "code_sha": common.file_sha(Path(__file__)), "release_sha": release["release_sha"],
        "data_sha": manifest["manifest_sha"], "odds_features": [], "feature_sets": feature_sets(),
        "development": list(v1.DEVELOPMENT), "holdout": list(v1.CONFIRMATION), "older": list(OLDER),
        "selection": "Per family, retain one minimax and one minimum-mean relative-loss candidate across development years; use holdouts only to assess them.",
        "configs": configs,
    }, "registration_sha")
    store.write_json("registration.json", registration)
    board = {key: {} for key in configs}
    dev_base = {}
    for year in v1.DEVELOPMENT:
        print(f"development {year}", flush=True)
        _, test, baseline, _ = v1._stage(rows, year, release["recipe"])
        layout = v1.labels._fast_layout(test)
        dev_base[str(year)] = v1.labels._scores(baseline, layout)
        cutoff = date.fromisoformat(test.race_date.min())
        for key, p in predict_set(rows, test, year, cutoff, configs, baseline):
            board[key][str(year)] = v1.labels._scores(p, layout)

    def relative(key):
        return [metrics[m] / dev_base[year][m] - 1 for year, metrics in board[key].items() for m in v1.METRICS]

    selected = {}
    for family in sorted({c["recipe"]["family"] for c in configs.values()}):
        group = [k for k, c in configs.items() if c["recipe"]["family"] == family]
        minimax = min(group, key=lambda k: (max(relative(k)), np.mean(relative(k)), k))
        average = min(group, key=lambda k: (np.mean(relative(k)), max(relative(k)), k))
        selected[family] = {"minimax": minimax, "mean": average}
    store.write_json("development.json", {"baseline": dev_base, "losses": board})
    selection = common.seal({"registration_sha": registration["registration_sha"], "families": selected}, "selection_sha")
    store.write_json("selection.json", selection)
    frozen = {key: configs[key] for group in selected.values() for key in group.values()}

    reports, predictions = {}, {}
    for year in (*v1.CONFIRMATION, *OLDER):
        print(f"frozen {year}", flush=True)
        report, test, baseline, _ = v1._stage(rows, year, release["recipe"])
        if year in v1.CONFIRMATION:
            saved = original_report["holdouts"][str(year)]["metrics"]["candidate"]
            common.require(all(abs(saved[m] - report["metrics"]["candidate"][m]) < 1e-12 for m in v1.METRICS),
                           "OBSTACLE_PROBE_BASELINE_CHANGED")
        cutoff = date.fromisoformat(test.race_date.min())
        alternatives = dict(predict_set(rows, test, year, cutoff, frozen, baseline))
        predictions[year] = test, baseline, alternatives
        reports[str(year)] = {key: v1._quality(test, p, {"v1": baseline}) for key, p in alternatives.items()}

    for name, years in (("holdout_pooled", v1.CONFIRMATION), ("older_pooled", OLDER)):
        test = pd.concat([predictions[y][0] for y in years], ignore_index=True)
        baseline = np.concatenate([predictions[y][1] for y in years])
        reports[name] = {key: v1._quality(test, np.concatenate([predictions[y][2][key] for y in years]),
                                          {"v1": baseline}) for key in frozen}

    print("saved morning", flush=True)
    _, original = v1._dataset_rows(dataset, manifest, morning=True)
    original = original.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    extra = v1._read(settlement / "manifest.json", "manifest_sha")
    common.require(extra["parent_manifest_sha"] == manifest["manifest_sha"], "OBSTACLE_PROBE_SETTLEMENT_PARENT")
    paid = pd.read_parquet(v1._manifest_file(settlement, extra, "morning-labels.parquet"))
    morning = original.merge(paid, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(len(morning) == len(original) == len(paid) and morning.training_eligible.all()
                   and original_report["calibration_last_day"] < morning.race_date.min(),
                   "OBSTACLE_PROBE_MORNING_FIELDS")
    exact = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    baseline = v1._probabilities(exact, morning, spec)
    common.require(hashlib.sha256(baseline.tobytes()).hexdigest() ==
                   original_report["morning"]["original_morning"]["output_sha256"], "OBSTACLE_PROBE_MORNING_V1_CHANGED")
    reports["original_morning"] = {
        key: v1._quality(morning, p, {"v1": baseline}) for key, p in
        predict_set(rows, morning, final_date.year + 1, final_date, frozen, baseline)
    }
    summary = {key: {name: delta(group[key]["metrics"]["candidate"], group[key]["metrics"]["v1"])
                     for name, group in reports.items()} for key in frozen}
    return store.write_json("evaluation.json", common.seal({
        "selection_sha": selection["selection_sha"], "settlement_sha": extra["manifest_sha"],
        "candidates_evaluated": len(configs), "frozen_count": len(frozen),
        "baseline_historical_and_morning_verified": True,
        "delta_candidate_minus_v1": summary, "reports": reports,
    }, "evaluation_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "settlement", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    print(run(**vars(parser.parse_args())))
