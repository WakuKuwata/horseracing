"""Refit the existing flat model with complete JRDB fields omitted from training."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_inputs as projection
from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, LABELS = fitting.KEYS, fitting.LABELS
OUT = projection.OUT.with_name("stable-goal-flat-recovered-training-fields-20261205-v1")
ARMS = ("current", "recovered_fields")


def _missing(train, targets, official):
    archive = flat._order(
        pd.concat(
            [targets[f"{side}_archive_full"] for side in fitting.SURFACES],
            ignore_index=True,
        )
    )
    scope = archive.loc[
        archive.race_date.le(train.race_date.max())
        & ~archive.race_id.isin(train.race_id)
    ]
    group = scope.groupby("race_id", sort=False)
    sizes = group.size()
    official = official.set_index("race_id").reindex(sizes.index)
    c.require(
        official.settlement_status.eq("SETTLED").all()
        and sizes.eq(official.started_count).all()
        and sizes.ge(3).all(),
        "GOAL_RECOVERED_FIELDS_CERTIFIED_ROSTER",
    )
    ranks = pd.crosstab(scope.race_id, scope.finish_order).reindex(
        index=sizes.index, columns=[1, 2, 3], fill_value=0
    )
    unique = ranks.eq(1).all(axis=1)
    reusable = set(ranks.index[unique])
    valid = scope.loc[scope.race_id.isin(reusable), train.columns]
    candidate = flat._order(pd.concat([train, valid], ignore_index=True))
    c.require(
        bool(reusable)
        and not candidate.duplicated(KEYS).any()
        and not set(valid.race_id).intersection(train.race_id),
        "GOAL_RECOVERED_FIELDS_OVERLAP",
    )
    flat.refinement.rank._stage_layout(flat._order(valid))
    return candidate, valid, scope.loc[~scope.race_id.isin(reusable), KEYS]


def _proof(rows, boundaries):
    before_cal = rows.race_date.lt(boundaries["calibration_from"])
    calibration = rows.race_date.between(
        boundaries["calibration_from"], boundaries["results_through"]
    )
    return {
        "added_fit_races": int(rows.loc[before_cal].race_id.nunique()),
        "added_calibration_races": int(rows.loc[calibration].race_id.nunique()),
        "added_fit_and_calibration_last_day": (
            rows.loc[before_cal | calibration].race_date.max()
            if (before_cal | calibration).any()
            else None
        ),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, projection.__file__, replay.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(projection.OUT / "inputs.json", "inputs_sha", pins)
    official = read(projection.LEDGER / "report.json", "report_sha", pins)
    official_races = table(
        projection.LEDGER / "races.parquet", official["files"]["races.parquet"], pins
    )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    teacher_seal = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, teacher_seal["files"][teacher.name], pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    incumbent = parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]

    def data(label):
        filename = f"{label}.parquet"
        return flat._order(
            table(projection.OUT / filename, source["files"][filename], pins)
        )

    train = data("training_full")
    targets = {
        f"{side}_{view}": data(f"{side}_{view}")
        for side in fitting.SURFACES
        for view in fitting.VIEWS
    }
    expanded, added, declined = _missing(train, targets, official_races)
    recovered = store.write_parquet("new-training-fields.parquet", added)
    added_by_fold = {window["anchor"]: _proof(added, window) for window in windows}
    plan = c.seal(
        {
            "hypothesis": "The historical rank model omits entire settled fields. Adding legally reconstructed complete, uniquely ranked JRDB fields may reduce selection bias in the learned distribution of runners.",
            "comparison": "Same fit and calibration recipe, same data length, additional verified complete fields only; existing labels and predictors are preserved.",
            "reconstructed_training_rows_sha": c.file_sha(recovered),
            "rejected_nonunique_fields": sorted(set(declined.race_id)),
            "added_witnessed_fields": sorted(set(added.race_id)),
            "added_races_by_fold": added_by_fold,
            "same_day_jra_odds_in_predictors": False,
            "folds": windows,
            "input_scope": "Reconstructed archive for new fits and prospective historical comparisons; actual original mornings used only for prediction.",
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    reports, completed = {}, 0
    for anchor, window in zip(parent.ANCHORS, windows, strict=True):
        stamp = anchor.isoformat()
        eligibility = added_by_fold[stamp]
        if eligibility["added_fit_races"] or eligibility["added_calibration_races"]:
            models, info = fitting._fit(
                expanded, window, contract, config, anchor, pins
            )
            info["model_files"] = parent._weights_files(
                store,
                stamp,
                "recovered_fields",
                {name: ([model], spec) for name, (model, spec) in models.items()},
            )
            completed += len(models)
        else:
            models, info = (
                incumbent[stamp],
                {
                    "reuse_reason": "No recovered fields predate this evaluation vintage."
                },
            )
        reports[stamp] = fitting._predictions(
            store,
            stamp,
            window,
            targets,
            {"current": incumbent[stamp], "recovered_fields": models},
            plan,
            {"recovered_fields": {**info, **eligibility}},
        )
        store.write_json(f"folds/{stamp}/receipt.json", reports[stamp])
        print(stamp, eligibility, "scored full fields", flush=True)

    saved, raw_scores, files = [], {}, {}
    for label, original in targets.items():
        paths = [
            row["outputs"][label] for row in reports.values() if label in row["outputs"]
        ]
        rows = flat._order(
            pd.concat(
                [
                    table(store.root / item["path"], item["sha256"], pins)
                    for item in paths
                ],
                ignore_index=True,
            )
        )
        pd.testing.assert_frame_equal(rows[KEYS], original[KEYS], check_dtype=False)
        raw_scores[label] = fitting.measure(rows, arms=ARMS)
        files[label] = c.file_sha(store.write_parquet(f"{label}.parquet", rows))
        if label.endswith("original_morning"):
            saved.append(rows.assign(track_code=fitting.SURFACES[label.split("_")[0]]))
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "scores": raw_scores,
                "prediction_files": files,
                "actual_halfyear_rank_model_fits": completed,
                "added_fields_by_track": {
                    str(track): int(count)
                    for track, count in added.groupby("track_code")
                    .race_id.nunique()
                    .items()
                },
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    output_rows, native = replay.run(
        flat._order(pd.concat(saved, ignore_index=True)), ARMS, ("current",), pins
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "raw_report_sha": c.file_sha(raw),
                "native_report": native,
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", output_rows)
                ),
                "same_day_odds_mutation_bitwise": True,
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
