"""Test stronger second-place supervision in the fixed JRDB CatBoost ranker."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_catboost_ranker as base

c, flat, fitting, parent = base.c, base.flat, base.fitting, base.parent
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-catboost-top2-grade-20261205-v1")
ARMS = ("current", "catboost25", "top2_grade25")
RELATIVE_GRADES = (1.0, 0.85, 0.30)
GRADES = tuple(
    value * sum(base.GRADE) / sum(RELATIVE_GRADES) for value in RELATIVE_GRADES
)
FIRST = "2024-07-01"


def _attach(replay_rows, pinned):
    compare = [f"current_{head}" for head in HEADS]
    old = [f"catboost25_{head}" for head in HEADS]
    paired = flat._join(replay_rows, pinned, compare + old)
    raw = [f"current_{head}_x" for head in HEADS]
    stored = [f"current_{head}_y" for head in HEADS]
    pd.testing.assert_frame_equal(
        paired[raw].set_axis(HEADS, axis=1),
        paired[stored].set_axis(HEADS, axis=1),
        check_exact=True,
    )
    return paired.drop(columns=stored).rename(
        columns=dict(zip(raw, compare, strict=True))
    )


def _predict(rows, model, calibration, spec):
    candidate = base._forecast(rows, model, calibration, spec)
    names = [f"catboost25_{head}" for head in HEADS]
    return rows[
        [*KEYS, *LABELS, *[f"{arm}_{head}" for arm in ARMS[:2] for head in HEADS]]
    ].assign(
        **{
            f"top2_grade25_{head}": candidate[name].to_numpy()
            for head, name in zip(HEADS, names, strict=True)
        }
    )


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(module)
        for module in (__file__, base.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    original = read(base.OUT / "registration.json", "registration_sha", pins)
    raw = read(base.OUT / "raw-report.json", "report_sha", pins)
    c.require(
        raw["registration_sha"] == original["registration_sha"]
        and original["options"] == base.OPTIONS
        and original["reporting_primary_share"] == base.SHARE,
        "GOAL_TOP2_CATBOOST_ORIGINAL_METHOD",
    )
    binary = c.read(base.RUNTIME)
    c.require(
        base.catboost.__version__ == binary["catboost"],
        "GOAL_TOP2_CATBOOST_RUNTIME_VERSION",
    )
    native_binary = Path(base.catboost._catboost.__file__).resolve()
    c.require(
        native_binary == Path(binary["native_path"]), "GOAL_TOP2_CATBOOST_BINARY_PATH"
    )
    flat._checked_file(native_binary, binary["native_sha256"], pins)
    rows_all, originals, historical = base.data._cohorts(pins)
    config = parent.train.policy()
    spec = original["features"]
    folds = [
        fold for fold in original["training_fold_bounds"] if fold["anchor"] >= FIRST
    ]
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    plan = c.seal(
        {
            "hypothesis": "CatBoost relevance pooling improved the three archived measures, while the actual morning top-two score was weaker. Emphasizing second rank during grouped training may improve the relative ranking around that boundary.",
            "fixed_match": "Both graded rankers share 360 trees, categories, ratio, JRDB offsets, date folds, calibration and total relevance mass per race. The second-place relevance increases relative to both other positions.",
            "relative_grades": list(RELATIVE_GRADES),
            "new_grades": list(GRADES),
            "earlier_grades": original["training_labels_by_official_rank"],
            "fixed_blend": base.SHARE,
            "reused_dates_exploratory_only": True,
            "folds": folds,
            "sources": pins,
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    store.write_json("original-sources.json", c.seal(historical, "receipt_sha"))
    train_path = "training_full.parquet"
    history = table(fitting.OUT / train_path, source["files"][train_path], pins)
    targets = {}
    for track, cards in rows_all.items():
        for group, rows in (
            ("archive", cards.loc[cards.race_date.ge(FIRST)]),
            ("morning", originals[track]),
        ):
            name = f"{track}-{group}.parquet"
            prior = table(base.OUT / name, raw["files"][name], pins)
            targets[name] = _attach(flat._order(rows), prior)
    archives, saved, model_files = {"turf": [], "dirt": []}, {}, {}
    for bounds in folds:
        stamp = bounds["anchor"]
        learn, tune = parent.train._split(
            history, "flat", bounds, config, history.race_date.max()
        )
        with patch.object(base, "GRADE", GRADES):
            model, temperature, counts = base._fit(learn, tune, spec)
        prefix = f"fits/{stamp}"
        model_files[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "categories": counts,
            "model_sha": c.file_sha(base._store_model(store, prefix, model)),
            "inputs_sha": c.file_sha(
                store.write_json(
                    f"{prefix}/calibration.json", {"temperatures": temperature}
                )
            ),
        }
        for surface in archives:
            held = fitting._rows_for_fold(targets[f"{surface}-archive.parquet"], bounds)
            archives[surface].append(_predict(held, model, temperature, spec))
            if bounds == folds[-1]:
                field = targets[f"{surface}-morning.parquet"]
                result = _predict(field, model, temperature, spec)
                pd.testing.assert_frame_equal(
                    result,
                    _predict(
                        field.assign(**parent.ODDS_PROBES), model, temperature, spec
                    ),
                    check_exact=True,
                )
                saved[surface] = result
        print(stamp, "CatBoost stronger second-place grade refit complete", flush=True)
    results, scores = {}, {}
    for track, blocks in archives.items():
        for group, rows in (
            ("archive", flat._order(pd.concat(blocks, ignore_index=True))),
            ("morning", saved[track]),
        ):
            name = f"{track}-{group}.parquet"
            results[name] = c.file_sha(store.write_parquet(name, rows))
            scores[name] = {
                ref: fitting.measure(rows, reference=ref, arms=ARMS) for ref in ARMS[:2]
            }
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "scores": scores,
                "files": results,
                "fits": model_files,
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    tables = []
    for surface, track in fitting.SURFACES.items():
        name = f"{surface}-morning.parquet"
        table = flat.production._table(store.root / name, raw["files"][name], pins)
        tables.append(table.assign(track_code=track))
    rows = flat._order(pd.concat(tables, ignore_index=True))
    forecasts, scores = replay.run(rows, ARMS, ARMS[:2], pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": scores,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", forecasts)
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
