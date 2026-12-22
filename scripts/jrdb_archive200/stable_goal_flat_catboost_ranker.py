"""Fit an independent graded CatBoost race ranker from the JRDB predictors."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import catboost
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_oof_rank_residual as data

c, flat, fitting, parent = data.c, data.flat, data.fitting, data.direct.parent
KEYS, HEADS, LABELS = data.KEYS, data.HEADS, data.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-catboost-ranker-20261205-v1")
ARMS = ("current", "independent_catboost", "catboost25")
RUNTIME = c.ROOT / "artifacts/catboost-runtime-20261107/runtime.json"
DOC = "https://catboost.ai/docs/en/concepts/loss-functions-ranking"
GRADE = (1, 0.55, 0.30)
SHARE = 0.25
OPTIONS = {
    "loss_function": "QuerySoftMax",
    "iterations": 360,
    "depth": 6,
    "learning_rate": 0.065,
    "l2_leaf_reg": 8.0,
    "one_hot_max_size": 1024,
    "has_time": True,
    "boosting_type": "Plain",
    "bootstrap_type": "No",
    "thread_count": 1,
    "random_seed": 246017,
    "allow_writing_files": False,
    "verbose": False,
}


def _design(rows, spec):
    numbers = rows[spec["numeric"]].astype(float)
    cats = rows[spec["categorical"]].astype("string").fillna("<missing>").astype(str)
    return pd.concat([numbers, cats], axis=1)


def _offset(rows):
    return flat.refinement._offset(rows).astype(np.float32)


def _pool(rows, spec, *, learn=False):
    extras = {}
    if learn:
        raw = flat.refinement.rank._stage_layout(rows)[0]
        extras.update(
            label=np.asarray([*GRADE, 0])[raw - 1],
            baseline=_offset(rows),
        )
    return catboost.Pool(
        _design(rows, spec),
        group_id=rows.race_id.to_numpy(),
        cat_features=spec["categorical"],
        thread_count=1,
        **extras,
    )


def _raw(model, rows, spec):
    raw = model.predict(_pool(rows, spec), thread_count=1)
    return raw + _offset(rows)


def _fit(learn, tune, spec):
    distinct = {
        name: int(learn[name].nunique(dropna=False)) for name in spec["categorical"]
    }
    c.require(
        max(distinct.values()) <= OPTIONS["one_hot_max_size"], "GOAL_CATBOOST_CTR_RISK"
    )
    model = catboost.CatBoostRanker(**OPTIONS).fit(_pool(learn, spec, learn=True))
    c.require(model.tree_count_ == OPTIONS["iterations"], "GOAL_CATBOOST_TREE_COUNT")
    calibration = flat.refinement._temperatures(_raw(model, tune, spec), tune, "stage")
    return model, calibration, distinct


def _store_model(store, stem, model):
    with TemporaryDirectory(prefix="jrdb-catboost-private-") as temp:
        path = Path(temp).resolve()
        model.save_model(path / "model.json", format="json")
        structure = c.read(path / "model.json")
        c.require(
            not structure["features_info"].get("ctrs")
            and all(
                split["split_type"] in ("FloatFeature", "OneHotFeature")
                for tree in structure["oblivious_trees"]
                for split in (tree["splits"] or [])
            ),
            "GOAL_CATBOOST_USED_TARGET_STATISTICS",
        )
        model.save_model(path / "model.cbm")
        return store.write_bytes(f"{stem}/model.cbm", (path / "model.cbm").read_bytes())


def _forecast(rows, model, temperature, spec):
    baseline = rows[[f"current_{key}" for key in HEADS]].to_numpy(float)
    cohort = parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, baseline.T, strict=True)))
    )
    probability = flat.refinement._marginals(
        _raw(model, rows, spec), cohort.sizes, temperature
    )
    combined = (1 - SHARE) * baseline + SHARE * probability
    flat.p.Panel.check(cohort, probability)
    flat.p.Panel.check(cohort, combined)
    return rows[[*KEYS, *LABELS]].assign(
        **{
            f"{name}_{head}": values[:, i]
            for name, values in zip(
                ARMS, (baseline, probability, combined), strict=True
            )
            for i, head in enumerate(HEADS)
        }
    )


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    runtime = c.read(RUNTIME)
    pins[str(RUNTIME)] = c.file_sha(RUNTIME)
    c.require(
        catboost.__version__ == runtime["catboost"]
        and Path(catboost._catboost.__file__).resolve() == Path(runtime["native_path"]),
        "GOAL_CATBOOST_PINNED_RUNTIME",
    )
    flat._checked_file(Path(runtime["native_path"]), runtime["native_sha256"], pins)
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    spec = {name: contract[name] for name in ("numeric", "categorical")}
    fold_bounds = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    archives, morning, source_history = data._cohorts(pins)
    store.write_json("original-sources.json", c.seal(source_history, "receipt_sha"))
    plan = c.seal(
        {
            "hypothesis": "An independently structured symmetric-tree race model and graded race-wise loss may bring orthogonal signals to both actual adopted foundations while keeping relative probability constraints.",
            "catboost_version": runtime["catboost"],
            "options": OPTIONS,
            "training_labels_by_official_rank": {
                str(i): rate for i, rate in enumerate(GRADE, 1)
            },
            "training_only_ordered_groups": True,
            "categorical_target_statistics_disallowed": True,
            "jrdb_fixed_reference_offset": "Pool baseline when training; same numeric prior added once after uninitialized raw prediction.",
            "reporting_primary_share": SHARE,
            "training_fold_bounds": fold_bounds,
            "features": spec,
            "source_pins": pins,
            "same_day_jra_odds": False,
            "doc": DOC,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    file = "training_full.parquet"
    rows = table(fitting.OUT / file, source["files"][file], pins)
    blocks, truth, fits = {"turf": [], "dirt": []}, {}, {}
    for window in fold_bounds:
        stamp = window["anchor"]
        learn, tune = parent.train._split(
            rows, "flat", window, config, rows.race_date.max()
        )
        model, calibration, cardinality = _fit(learn, tune, spec)
        fits[stamp] = {
            "fit_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "categorical_cardinality": cardinality,
            "model_sha": c.file_sha(_store_model(store, f"fits/{stamp}", model)),
            "temperature_sha": c.file_sha(
                store.write_json(
                    f"fits/{stamp}/calibration.json", {"temperatures": calibration}
                )
            ),
        }
        for surface in archives:
            case = fitting._rows_for_fold(archives[surface], window)
            blocks[surface].append(_forecast(case, model, calibration, spec))
            if window == fold_bounds[-1]:
                authentic = morning[surface]
                truth[surface] = _forecast(authentic, model, calibration, spec)
                pd.testing.assert_frame_equal(
                    truth[surface],
                    _forecast(
                        authentic.assign(**parent.ODDS_PROBES), model, calibration, spec
                    ),
                    check_exact=True,
                )
        print(
            stamp,
            "graded CatBoost race model fitted and no target CTR confirmed",
            flush=True,
        )
    outputs, scores = {}, {}
    for surface, parts in blocks.items():
        archive = flat._order(pd.concat(parts, ignore_index=True))
        pd.testing.assert_frame_equal(
            archive[KEYS], archives[surface][KEYS], check_dtype=False
        )
        for role, frame in (("archive", archive), ("morning", truth[surface])):
            name = f"{surface}-{role}.parquet"
            outputs[name] = c.file_sha(store.write_parquet(name, frame))
            scores[name] = fitting.measure(frame, arms=ARMS)
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "files": outputs,
                "fits": fits,
                "scores": scores,
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    targets = []
    for name, code in fitting.SURFACES.items():
        file = f"{name}-morning.parquet"
        targets.append(
            flat.production._table(store.root / file, raw["files"][file], pins).assign(
                track_code=code
            )
        )
    runners = flat._order(pd.concat(targets, ignore_index=True))
    values, score = replay.run(runners, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": score,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", values)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.command](args.output), flush=True)
