"""Refit and score fixed odds-free flat availability arms by semiannual vintage."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_context_factorial as rating
from . import stable_goal_availability_inputs as projection

parent, c, flat = projection.parent, projection.c, projection.flat
KEYS, HEADS, LABELS = projection.KEYS, projection.HEADS, projection.LABELS
ARMS, OUT = projection.ARMS, projection.OUT
FIT_REGISTRATION = "fit-registration-verified.json"
SURFACES = {"turf": 1, "dirt": 2}
VIEWS = ("archive_full", "archive_rank_only", "original_morning")


def _fit(training, rules, contract, config, anchor, pins):
    learn, tune = parent.train._split(
        training, "flat", rules, config, training.race_date.max()
    )
    teacher = parent.margin._join_teacher(learn, pins)
    models = {
        parent.adopted.CONTROL: parent.train._fit_flat(learn, tune, contract, anchor),
        parent.adopted.MARGIN: parent.train._fit_flat(
            learn,
            tune,
            contract,
            anchor,
            objective=parent.margin._objective(
                teacher, parent.margin.ARMS[parent.adopted.MARGIN]
            ),
        ),
    }
    return models, {
        "train_through": learn.race_date.max(),
        "calibration_through": tune.race_date.max(),
        "training_rows": len(learn),
        "calibration_rows": len(tune),
    }


def _predict(rows, models, surface):
    if surface == "dirt":
        return parent.adopted._predict_blend(rows, models, SURFACES[surface])
    model, spec = models[parent.adopted.CONTROL]
    return flat._predict(model, rows, spec)


def _rows_for_fold(rows, rules):
    return rows.loc[
        rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])
    ].reset_index(drop=True)


def _predictions(
    store, anchor, rules, targets, models, registration, training_evidence
):
    outputs = {}
    for surface in SURFACES:
        for view in VIEWS:
            label = f"{surface}_{view}"
            target = _rows_for_fold(targets[label], rules)
            if target.empty:
                continue
            frame = target[[*KEYS, *LABELS]]
            for arm, fitted in models.items():
                pred = _predict(target, fitted, surface)
                pd.testing.assert_frame_equal(
                    pred[KEYS], target[KEYS], check_dtype=False
                )
                if view == "original_morning":
                    changed = _predict(
                        target.assign(**parent.ODDS_PROBES), fitted, surface
                    )
                    pd.testing.assert_frame_equal(pred, changed, check_exact=True)
                frame = frame.assign(
                    **{f"{arm}_{name}": pred[name].to_numpy() for name in HEADS}
                )
            key = f"folds/{anchor}/{label}.parquet"
            outputs[label] = {
                "path": key,
                "sha256": c.file_sha(store.write_parquet(key, frame)),
            }
    return c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "anchor": anchor,
            "rules": rules,
            "train_evidence": training_evidence,
            "outputs": outputs,
            "original_morning_price_invariance_verified": any(
                label.endswith("original_morning") for label in outputs
            ),
        },
        "fold_sha",
    )


def measure(rows, *, reference="current", arms=ARMS):
    def values(name):
        return rows[[f"{name}_{head}" for head in HEADS]].to_numpy(float)

    base = values(reference)
    cohort = parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, base.T, strict=True)))
    )
    return {
        "races": int(rows.race_id.nunique()),
        "racing_days": int(rows.race_date.nunique()),
        "runners": len(rows),
        "against": reference,
        "arms": {
            arm: rating._readout(cohort, base, values(arm))
            for arm in arms
            if arm != reference
        },
    }


def _turf_v4_history(pins):
    from . import stable_turf_three_year_cycles as turf

    doc = flat.production._doc(turf.OUT / "report.json", "report_sha", pins)
    frame = flat.production._table(
        turf.OUT / "frozen-candidate.parquet", doc["forecast_sha"], pins
    )
    aliases = {f"candidate_{head}": f"v4_{head}" for head in HEADS}
    c.require(
        set(KEYS + list(aliases)) <= set(frame), "GOAL_AVAILABILITY_TURF_V4_SCHEMA"
    )
    return frame[[*KEYS, *aliases]].rename(columns=aliases)


def _registered(store, collected_pins):
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read = flat.production._doc
    source = read(store.root / "inputs.json", "inputs_sha", pins)
    parent_reg = read(store.root / "registration.json", "registration_sha", pins)
    c.require(
        source["registration_sha"] == parent_reg["registration_sha"]
        and tuple(parent_reg["comparison_arms"]) == ARMS,
        "GOAL_AVAILABILITY_PROGRAM_CHANGED",
    )
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    incumbent = parent.earlier._models(pins)
    v4 = _turf_v4_history(pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    teacher_release = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, teacher_release["files"][teacher.name], pins)
    registration = c.seal(
        {
            "sources": pins,
            "candidate_sha": parent_reg["registration_sha"],
            "inputs_sha": source["inputs_sha"],
            "arms": list(ARMS),
            "folds": parent_reg["training"]["folds"],
            "fixed_comparison_recipe": {
                "turf": "small-leaves-v1 plus separate v4 comparison on complete matching fields",
                "dirt": "small-leaves-v1 and finish-margin, equal weight",
                "calibration": "exact existing preceding-12-month temperature fit",
            },
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    path = store.root / FIT_REGISTRATION
    if path.exists():
        c.require(c.read(path) == registration, "GOAL_AVAILABILITY_CHANGED_FIT")
    else:
        store.write_json(path.name, registration)
    collected_pins.update(pins)
    return source, registration, config, contract, incumbent, v4


def _collect(store, records, v4, source):
    frames, scores = {}, {}
    for side in SURFACES:
        for view in VIEWS:
            label = f"{side}_{view}"
            blocks = [
                record["outputs"][label]
                for record in records.values()
                if label in record["outputs"]
            ]
            data = [
                flat.production._table(store.root / book["path"], book["sha256"], {})
                for book in blocks
            ]
            frame = flat._order(pd.concat(data, ignore_index=True))
            c.require(
                frame.race_id.nunique() == source["counts"][label]["races"]
                and not frame.duplicated(KEYS).any(),
                "GOAL_AVAILABILITY_INCOMPLETE_SCORE",
            )
            scores[label] = {"overall": measure(frame), "by_fold": {}}
            for stamp, piece in zip(
                (
                    record["anchor"]
                    for record in records.values()
                    if label in record["outputs"]
                ),
                data,
                strict=True,
            ):
                scores[label]["by_fold"][stamp] = measure(piece)
            if side == "turf" and view == "archive_full":
                both = frame.merge(v4, on=KEYS, validate="one_to_one")
                actual, observed = (
                    frame.groupby("race_id").size(),
                    both.groupby("race_id").size(),
                )
                matches = observed.index[observed.eq(actual.reindex(observed.index))]
                both = flat._order(both.loc[both.race_id.isin(matches)])
                if not both.empty:
                    scores[label]["against_turf_v4"] = measure(both, reference="v4")
                    scores[label]["against_turf_v4"]["input"] = (
                        "matched historical fields from v4's registered archive projection"
                    )
            full_name = f"predictions/{label}.parquet"
            result = store.write_parquet(full_name, frame)
            frames[label] = {"path": full_name, "sha256": c.file_sha(result)}
    return frames, scores


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    source, registration, config, contract, incumbent, v4 = _registered(store, pins)

    def table(name):
        return flat._order(
            projection._checked(store.root, name, source["files"][name], pins)
        )

    targets = {
        f"{side}_{view}": table(f"{side}_{view}.parquet")
        for side in SURFACES
        for view in VIEWS
    }
    full, rank_only = (
        table(f"training_{kind}.parquet") for kind in ("full", "rank_only")
    )
    use_rank = projection._week(full.race_date).mod(projection.MIX_PERIOD_WEEKS).eq(0)
    mixed = flat._order(
        pd.concat([full.loc[~use_rank], rank_only.loc[use_rank]], ignore_index=True)
    )
    for data in (rank_only, mixed):
        pd.testing.assert_frame_equal(
            full[KEYS + ["finish_order"]],
            data[KEYS + ["finish_order"]],
            check_dtype=False,
        )

    records = {}
    folds = registration["folds"]
    for rules in (folds[-1], *folds[:-1]):
        stamp = rules["anchor"]
        receipt = store.root / "folds" / stamp / "receipt.json"
        if receipt.exists():
            record = flat.production._doc(receipt, "fold_sha", pins)
            c.require(
                record["registration_sha"] == registration["registration_sha"],
                "GOAL_AVAILABILITY_FOLD_CHANGED",
            )
            for evidence in record["train_evidence"].values():
                for name, digest in evidence["model_files"].items():
                    flat._checked_file(store.root / name, digest, pins)
        else:
            models, evidence = {"current": incumbent[stamp]}, {}
            for arm, training in (
                ("rank_only_train", rank_only),
                ("mixed_train", mixed),
            ):
                print(stamp, arm, "training", flush=True)
                fits, result = _fit(
                    training, rules, contract, config, date.fromisoformat(stamp), pins
                )
                models[arm] = fits
                result["model_files"] = parent._weights_files(
                    store,
                    stamp,
                    arm,
                    {key: ([model], spec) for key, (model, spec) in fits.items()},
                )
                evidence[arm] = result
            record = _predictions(
                store, stamp, rules, targets, models, registration, evidence
            )
            store.write_json(str(receipt.relative_to(store.root)), record)
        records[stamp] = record
        print(stamp, "locked comparison scored", len(record["outputs"]), flush=True)
    records = dict(sorted(records.items()))
    files, scores = _collect(store, records, v4, source)
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "matchup": scores,
                "predictions": files,
                "folds": {key: report["fold_sha"] for key, report in records.items()},
                "test_cohort_reused": True,
                "native_replay_needed_before_promotion": True,
                "same_day_odds_mutation_verified": records[folds[-1]["anchor"]][
                    "original_morning_price_invariance_verified"
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
