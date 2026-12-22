"""Check the existing JRDB CHA/CYB workout projection on the obstacle route."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import no_current_odds_search as workouts
from . import stable_cross_surface_feature_transfer as review
from . import stable_obstacle_reliability_morning_replay as replay

ref, v1, common = replay.frozen, replay.baseline, replay.common
GROUPS = ("workout", "workout_and_form", "workout_and_people")


def design(panel, columns):
    x = columns[workouts.WORKOUT].to_numpy(float, na_value=np.nan)
    valid = np.isfinite(x)
    normalized = review.centered(panel, x)
    base = np.column_stack((normalized, review.centered(panel, valid.astype(float))))
    pace = panel.rows[["jump_top3_rate3", "flat_top3_rate3", "jump_days"]].to_numpy(float, na_value=np.nan)
    people = panel.rows[["jockey_jump_top3_rate50", "trainer_jump_top3_rate50"]].to_numpy(float, na_value=np.nan)
    return {"workout": base,
            "workout_and_form": np.column_stack((base, review.centered(panel, pace) * normalized[:, :1])),
            "workout_and_people": np.column_stack((base, review.centered(panel, people) * normalized[:, 1:2]))}


def keyed(rows, source):
    matched = rows[v1.KEYS].merge(source, on=v1.KEYS, how="left", validate="one_to_one")
    common.require(np.array_equal(rows[v1.KEYS].to_numpy(object), matched[v1.KEYS].to_numpy(object)),
                   "OBSTACLE_WORKOUT_ROSTER")
    return matched


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, data = ref._paths(pins)
    previous, anchor_rule, slopes = replay._recipe(pins)
    full, _ = v1._dataset_rows(ref.DATA, data)
    rows = full.loc[full.race_date.ge("2018")].reset_index(drop=True)
    long = v1._read(v1.inputs.LONG / "manifest.json", "manifest_sha")
    _, inventory = v1.inputs.long_dataset._inventory(v1.ROOT, v1.inputs.ARCHIVE_START, v1.inputs.ARCHIVE_END)
    common.require(long["source_inventory"] == inventory, "OBSTACLE_WORKOUT_KYI_PROOF")
    columns, receipts = workouts._workouts(rows[v1.KEYS], v1.ROOT / inventory["path"])
    common.require(all(columns[k].notna().any() for k in workouts.WORKOUT), "OBSTACLE_WORKOUT_HISTORY_MISSING")
    raw_proof = store.write_json("historical-workout-members.json", receipts)
    cases = [dict(family=f, penalty=p, share=s) for f, p, s in product(GROUPS, (.05, .20), (.25, .50))]
    rules = {common.digest(case): case for case in cases}
    registration = common.seal({"rules": rules, "data_sha": data["manifest_sha"], "release_sha": release["release_sha"],
                                "historical_workout_proof_sha": common.file_sha(raw_proof), "anchor": anchor_rule["id"],
                                "no_current_odds": True, "fit": list(ref.FIT_YEARS), "select": 2023,
                                "scope": "Historical CHA/CYB is retrospective. Original acquisition cutoff verified for saved morning only.",
                                "pins": pins}, "registration_sha")
    store.write_json("registration.json", registration)

    fit_parts = [ref._historical(full, release, evidence, y)[:2] for y in ref.FIT_YEARS]
    frame = pd.concat([part[0] for part in fit_parts], ignore_index=True)
    train = ref._panel(frame, np.concatenate([part[1] for part in fit_parts]))
    x = design(train, keyed(frame, columns))
    weights = 1 / train.sizes[train.races]
    fits = {(f, p): ref.adjustment._fit(train, x[f], weights, p) for f, p in product(GROUPS, (.05, .20))}

    def predict(frame, base, source, options):
        panel = ref._panel(frame, base)
        anchor = replay.apply_frozen_overlay(frame, base, slopes, anchor_rule["share"], anchor_rule["family"])
        anchored = ref.adjustment._anchor(panel, anchor)
        matrices = design(panel, keyed(frame, source))
        result = {}
        for key, rule in options.items():
            name = rule["family"]
            p = anchored._balanced(matrices[name] @ fits[name, rule["penalty"]])
            result[key] = anchor + rule["share"] * (p - anchor)
            panel.check(result[key])
        return anchor, result

    dev, p, _ = ref._historical(full, release, evidence, 2023)
    anchor, out = predict(dev, p, columns, rules)
    layout = v1.labels._fast_layout(dev)
    base = v1.labels._scores(anchor, layout)
    development = {key: v1.labels._scores(p, layout) for key, p in out.items()}

    def score(key):
        delta = [development[key][m] / base[m] - 1 for m in v1.METRICS]
        return max(delta), sum(delta), key

    selected = {min((k for k, rule in rules.items() if rule["family"] == f), key=score) for f in GROUPS}
    locked = {key: rules[key] for key in sorted(selected)}
    selection = common.seal({"registration_sha": registration["registration_sha"], "locked": locked,
                             "development": development}, "selection_sha")
    store.write_json("selection.json", selection)
    reports, samples = {}, []
    for y in ref.HOLDOUT_YEARS:
        frame, base, _ = ref._historical(full, release, evidence, y)
        anchor, out = predict(frame, base, columns, locked)
        common.require(ref._score(ref._panel(frame, base), anchor)["prediction_sha"] ==
                       previous["results"][str(y)]["trials"][anchor_rule["id"]]["prediction_sha"],
                       "OBSTACLE_WORKOUT_ANCHOR_DRIFT")
        controls = {"v1": base, "c7": anchor}
        reports[str(y)] = {k: v1._quality(frame, p, controls) for k, p in out.items()}
        samples.append((frame, controls, out))
    pooled = pd.concat([x[0] for x in samples], ignore_index=True)
    control = {k: np.concatenate([x[1][k] for x in samples]) for k in ("v1", "c7")}
    reports["pooled"] = {k: v1._quality(pooled, np.concatenate([x[2][k] for x in samples]), control) for k in locked}
    original = pd.read_parquet(v1._manifest_file(ref.DATA, data, "morning-features.parquet"))
    original = original.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    morning_manifest = v1._read(v1.inputs.MORNING / "manifest.json", "manifest_sha")
    files = morning_manifest["files"]
    cards = v1.inputs._read(v1.inputs.MORNING, files["features.parquet"])[[*v1.KEYS, *workouts.WORKOUT]]
    common.require(common.file_sha(v1.inputs.MORNING / "manifest.json") == data["original_morning_manifest"]["sha256"],
                   "OBSTACLE_WORKOUT_ORIGINAL_MORNING")
    model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    base = v1._probabilities(model, original, spec)
    official, settlement = replay._outcomes(data, pins)
    morning = original.merge(official, on=v1.KEYS, validate="one_to_one", sort=False)
    anchor, out = predict(morning, base, cards, locked)
    reports["morning"] = {k: v1._quality(morning, p, {"v1": base, "c7": anchor}) for k, p in out.items()}
    return store.write_json("report.json", common.seal({"selection_sha": selection["selection_sha"],
        "trials": len(rules), "reports": reports, "settlement_sha": settlement["manifest_sha"],
        "historical_coverage": {str(y): {k: int(v) for k, v in x[workouts.WORKOUT].count().items()}
                                for y, x in columns.groupby(columns.race_date.str[:4])},
        "morning_coverage": {k: int(v) for k, v in keyed(original, cards)[workouts.WORKOUT].count().items()},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
