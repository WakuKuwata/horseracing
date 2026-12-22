"""Refit the dated dirt v24 root with signed KYI stable preparation features."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.layout.kyi import LAYOUT as LEGACY_KYI
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_exposure_2021 as witness

c, flat, peer, frozen = witness.c, witness.flat, witness.peer, witness.frozen
parent, fitting = frozen.parent, witness.fitting
KEYS, LABELS, HEADS = witness.KEYS, witness.LABELS, witness.HEADS
preparation = witness.shared.preparation
FEATURES = witness.shared.FEATURES
RELATIVE = "stable_preparation_fraction_minus_field_median"
WORKOUT_FIELDS = ("chokyo_index", "chokyo_arrow")
INDEX_RELATIVE = "kyi_workout_index_minus_field_median"
ARROWS = tuple(f"kyi_workout_arrow_code_{code}" for code in range(1, 6))
CONTROL, ABSOLUTE, RELATIVE_ARM = ARMS = (
    "control",
    "kyi_preparation",
    "kyi_preparation_plus_workout",
)
ARM_FEATURES = {
    CONTROL: (),
    ABSOLUTE: FEATURES,
    RELATIVE_ARM: (*FEATURES, RELATIVE, INDEX_RELATIVE, *ARROWS),
}
OUT = witness.OUT.with_name("step23-market-dirt-v1")


def _preparation_projection(training, held, pins):
    records = pd.concat(
        [training.loc[training.track_code.eq(2)], held], ignore_index=True
    )[[*KEYS, "previous_days_ago"]]
    c.require(
        records.groupby(KEYS, sort=False).previous_days_ago.nunique(dropna=False).le(1).all(),
        "DIRT_STEP23_INCONSISTENT_PRIOR_GAP",
    )
    records = flat._order(records.drop_duplicates(KEYS))
    source_fields = {field.name: field for field in LEGACY_KYI.fields if field.name in WORKOUT_FIELDS}
    c.require(set(source_fields) == set(WORKOUT_FIELDS), "DIRT_STEP23_KYI_WORKOUT_FIELDS")
    with patch.multiple(
        preparation,
        DATED=(*preparation.DATED, *WORKOUT_FIELDS),
        FIELDS={**preparation.FIELDS, **source_fields},
    ):
        sourced, references, missing_days = preparation._attach_archival(records, pins)
    projection, census, prior_sha = witness.shared._attached_prior(sourced, pins)
    fraction = projection[FEATURES[1]]
    valid_by_race = fraction.groupby(projection.race_id, sort=False)
    projection[RELATIVE] = (fraction - valid_by_race.transform("median")).where(
        valid_by_race.transform("count").ge(2)
    )
    index = pd.to_numeric(projection.chokyo_index, errors="coerce")
    index = index.where(index.abs().lt(100))
    field_index = index.groupby(projection.race_id, sort=False)
    projection[INDEX_RELATIVE] = (index - field_index.transform("median")).where(
        field_index.transform("count").ge(2)
    )
    arrow = pd.to_numeric(projection.chokyo_arrow, errors="coerce")
    valid_arrow = arrow.isin(range(1, 6))
    for code, feature in enumerate(ARROWS, 1):
        projection[feature] = arrow.eq(code).astype(float).where(valid_arrow)
    values = projection[[*KEYS, *ARM_FEATURES[RELATIVE_ARM]]]
    joined = [flat._order(frame.merge(values, on=KEYS, how="left", validate="one_to_one"))
              for frame in (training, held)]
    return joined, {
        "archived_kyi_member_sha_by_day": references,
        "missing_kyi_days": missing_days,
        "signed_prior_runs_sha": prior_sha,
        "combined_dirt_input_census": census,
        "target_covariate_rows": int(joined[1][FEATURES[0]].notna().sum()),
        "target_relative_rows": int(joined[1][RELATIVE].notna().sum()),
        "target_kyi_workout_index_relative_rows": int(joined[1][INDEX_RELATIVE].notna().sum()),
        "target_kyi_workout_arrow_counts": {
            name: int(joined[1][name].eq(1).sum()) for name in ARROWS
        },
        "training_eligible_dirt_kyi_workout_arrow_counts": {
            str(value): int(count)
            for value, count in projection.chokyo_arrow.value_counts(dropna=False).items()
        },
        "training_and_target_dirt_kyi_workout_index": {
            "total_rows": len(projection),
            "known_parser_values": int(projection.chokyo_index.notna().sum()),
            "numeric_valid_values": int(index.notna().sum()),
            "minimum_accepted": float(index.min()),
            "maximum_accepted": float(index.max()),
        },
    }


def _fixed_exposure(stamp, receipt_sha, pins):
    root = witness.OUT
    read = flat.production._doc
    receipt = read(root / "fits" / stamp / "receipt.json", "fit_sha", pins)
    c.require(receipt["fit_sha"] == receipt_sha, "DIRT_STEP23_FIXED_EXPOSURE_PROOF")
    fits = {}
    for role in parent.adopted.COMPONENTS:
        prefix = f"fits/{stamp}/{witness.CANDIDATE}/{role}"
        tree, metadata = (
            flat._checked_file(root / f"{prefix}/{name}", receipt["weights"][f"{prefix}/{name}"], pins)
            for name in ("stage-1.txt", "model-inputs.json")
        )
        fits[role] = tree, c.read(metadata)
    return witness.latest_check.latest._models(fits)


def _probability(rows, root, direction, exposure):
    return witness._mix(rows, root, direction, exposure)[
        [f"{witness.CANDIDATE}_{head}" for head in HEADS]
    ].to_numpy(float)


def _predict(rows, roots, direction, exposure):
    frame = rows[[*KEYS, *LABELS]].copy()
    for arm, root in roots.items():
        for head, values in zip(HEADS, _probability(rows, root, direction, exposure).T, strict=True):
            frame[f"{arm}_{head}"] = values
    return frame


def _incumbent_parity(current, prior):
    keys = [*KEYS, *LABELS]
    pd.testing.assert_frame_equal(current[keys], prior[keys], check_exact=True, check_dtype=False)
    np.testing.assert_array_equal(
        current[[f"{CONTROL}_{head}" for head in HEADS]].to_numpy(float),
        prior[[f"{witness.CANDIDATE}_{head}" for head in HEADS]].to_numpy(float),
    )


def _scope(frame):
    result = {"fields": frame.race_id.nunique(), "runners": len(frame)}
    for feature in ARM_FEATURES[RELATIVE_ARM]:
        usable = frame.loc[frame[feature].notna()]
        result[feature] = {"fields": usable.race_id.nunique(), "runners": len(usable)}
    return result


def _run_folds(store, plan, context, specialists, provenance):
    _, training, held, people, history, geometry, _, config, spec, pins = context
    (training, held), source = _preparation_projection(training, held, pins)
    c.require(source["target_covariate_rows"] > 0, "DIRT_STEP23_NO_AUTHENTIC_COVARIATES")
    store.write_json("source-projection.json", c.seal(source, "source_sha"))
    training, held = (frozen._project(rows, people, history, geometry) for rows in (training, held))
    parts, receipts = [], {}
    for bounds in plan["chronological_windows"]:
        stamp = bounds["anchor"]
        learn, tune = parent.train._split(training, "flat", bounds, config, training.race_date.max())
        rows = fitting._rows_for_fold(held, bounds)
        c.require(
            learn.race_date.max() < tune.race_date.min() <= tune.race_date.max()
            <= bounds["results_through"] < rows.race_date.min(),
            "DIRT_STEP23_TIME_CUTOFF",
        )
        for frame in (learn, tune, rows):
            c.require(frame[RELATIVE].notna().any(), "DIRT_STEP23_FOLD_SOURCE_COVERAGE")
        direction = witness.latest_check.latest._models(specialists[stamp][frozen.CANDIDATE])
        exposure = _fixed_exposure(stamp, provenance["fit_receipts"][stamp], pins)
        roots, files, split_counts = {}, {}, {}
        for arm, columns in ARM_FEATURES.items():
            arm_spec = {**spec, "numeric": [*spec["numeric"], *columns]}
            fits = peer._fit_components(learn, tune, arm_spec, date.fromisoformat(stamp), pins)
            reference = roots.get(CONTROL, fits)
            for role, (tree, layout) in fits.items():
                original, contract = reference[role]
                c.require(
                    tree.num_trees() == original.num_trees()
                    and layout["numeric"] == arm_spec["numeric"]
                    and all(layout[key] == contract[key] for key in ("categorical", "cat_maps", "reference_offset")),
                    "DIRT_STEP23_CONTROL_SETTINGS_CHANGED",
                )
            roots[arm] = fits
            files[arm] = parent._weights_files(
                store, stamp, arm, {role: ([model], meta) for role, (model, meta) in fits.items()}
            )
            split_counts[arm] = {
                role: {
                    name: int(count)
                    for name, count in zip(tree.feature_name(), tree.feature_importance(), strict=True)
                    if name in columns
                }
                for role, (tree, _) in fits.items()
            }
            print(stamp, arm, "fit", flush=True)
        forecast = _predict(rows, roots, direction, exposure)
        pd.testing.assert_frame_equal(
            forecast, _predict(rows.assign(**parent.ODDS_PROBES), roots, direction, exposure), check_exact=True
        )
        receipts[stamp] = c.seal({
            "registration_sha": plan["registration_sha"],
            "period": bounds,
            "maximum_learn_race_date": learn.race_date.max(),
            "maximum_calibration_race_date": tune.race_date.max(),
            "minimum_forecast_race_date": rows.race_date.min(),
            "learn": _scope(learn),
            "calibration": _scope(tune),
            "scored": _scope(rows),
            "actual_new_tree_fits": sum(map(len, roots.values())),
            "new_feature_split_counts": split_counts,
            "files": files,
        }, "fit_sha")
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(forecast)
    prep = held[KEYS].copy()
    prep["has_kyi_preparation"] = held[FEATURES[0]].notna()
    prep["has_field_relative_preparation"] = held[RELATIVE].notna()
    prep["has_kyi_workout_index"] = held[INDEX_RELATIVE].notna()
    return flat._order(pd.concat(parts, ignore_index=True)), prep, receipts


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    plan = c.seal({
        "registered_before_new_projection_fits_and_new_score_reads": True,
        "period_inclusive_exclusive": [frozen.START, frozen.STOP],
        "chronological_windows": [
            parent.train.period(date(frozen.YEAR, month, 1), parent.train.policy()) for month in (1, 7)
        ],
        "baseline": "Refit both incumbent v24 root branches; retain both dated v24 specialist pairs with their original routing and 25% share; require bitwise equivalence to stored exact 2021 v24 replay before and after corrections.",
        "features_by_arm": {arm: list(columns) for arm, columns in ARM_FEATURES.items()},
        "primary": [CONTROL, ABSOLUTE],
        "secondary_fixed_contrast": [ABSOLUTE, RELATIVE_ARM],
        "source_gate": "Dated KYI 11a forecast-day archive, first start since documented prior stable entry and valid date after the official known prior start through D-7. No original historical acquisition timestamps. All uncertainty stays missing.",
        "relative_definition": "Subtract whole-field median among entrants with documented preparation or a valid numeric workout index only when two or more entries in that field are valid. The extended arm retains absolute preparation predictors and adds this adjustment plus the same-race-median KYI workout index at byte 145 and unordered workout arrow codes 1 through 5 at byte 155. Missing or unrecognized codes stay missing. The bounded numerical contract matches the earlier KYI workout screen. New numeric columns are missing in turf training inputs.",
        "positive_rule": "Require lower pooled full-field win NLL, top2 Brier and actual paid-place Brier both raw and after the same frozen chronologically estimated correction chain; report by semester, active fields, and paired day uncertainty.",
        "prior_use": "Different period from STEP1 2022 and 2025-11/2026-11. 2021 previously used to replay dated incumbent; no claim of a globally untouched calendar. Two-feature recipe previously explored in distinct 2025-11 to 2026-11 v23 study.",
        "target_day_jra_odds_predictors": False,
        "cha_cyb_excluded": "No signed historical long-window CHA/CYB archive. Verified timely originals too sparse for a comparable paired cohort.",
        "code_sha": c.file_sha(Path(__file__)),
    }, "registration_sha")
    registered = store.root / "registration.json"
    if registered.exists():
        c.require(c.read(registered) == plan, "DIRT_STEP23_PREREGISTRATION_CHANGED")
    else:
        store.write_json("registration.json", plan)
    print("registered", plan["registration_sha"], flush=True)
    with TemporaryDirectory(prefix="step23-v24-2021-reference-") as temp:
        reference_plan, context, _, specialists = witness._register(ArtifactStore(Path(temp)))
    pins = context[-1]
    c.require(reference_plan["windows"] == plan["chronological_windows"], "DIRT_STEP23_FOLD_MISMATCH")
    read, table = flat.production._doc, flat.production._table
    evidence = read(witness.OUT / "report.json", "report_sha", pins)
    for module in (witness, witness.shared, preparation):
        path = Path(module.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    raw, activity, receipts = _run_folds(store, plan, context, specialists, evidence)
    all_fields = sorted(raw.race_id.unique())
    with patch.multiple(frozen, ARMS=ARMS, CONTROL=CONTROL):
        corrected = frozen._correct(raw, {"fixed_2021_gated_fields": all_fields}, context[6])
    files, scores = {}, {}
    has_inputs = set(activity.loc[activity.has_kyi_preparation, "race_id"])
    for stage, rows in (("raw", raw), ("corrected", corrected)):
        old = table(witness.OUT / f"{stage}.parquet", evidence["files"][f"{stage}.parquet"], pins)
        _incumbent_parity(rows, old)
        rows = rows.merge(activity, on=KEYS, how="left", validate="one_to_one")
        path = store.write_parquet(f"{stage}.parquet", rows)
        files[path.name] = c.file_sha(path)
        reports = {
            "pooled": rows,
            "preparation_supported_fields": rows.loc[rows.race_id.isin(has_inputs)],
            **{
                period["anchor"]: fitting._rows_for_fold(rows, period)
                for period in plan["chronological_windows"]
            },
        }
        scores[stage] = {
            name: fitting.measure(panel, reference=CONTROL, arms=ARMS)
            for name, panel in reports.items()
        }
        scores[stage]["increment_from_kyi_workout_and_field_relative"] = fitting.measure(
            rows, reference=ABSOLUTE, arms=(ABSOLUTE, RELATIVE_ARM)
        )
    qualifies = {
        arm: all(max(report["pooled"]["arms"][arm]["delta"].values()) < 0 for report in scores.values())
        for arm in (ABSOLUTE, RELATIVE_ARM)
    }
    report = c.seal({
        "registration_sha": plan["registration_sha"],
        "matched_rows": len(raw),
        "matched_fields": len(all_fields),
        "archived_dated_v24_witness_sha": evidence["report_sha"],
        "control_exact_witness_bitwise_raw_corrected": True,
        "same_day_jra_quote_mutations_bitwise_raw_and_corrected": True,
        "place_label": "Official paid-place using the established whole-field score and paid-depth eligibility, distinct from unconditional top-three.",
        "point_improvement_all_three_raw_corrected": qualifies,
        "scores": scores,
        "fit_receipts": {stamp: row["fit_sha"] for stamp, row in receipts.items()},
        "new_actual_tree_fits": sum(row["actual_new_tree_fits"] for row in receipts.values()),
        "source_receipt_file_sha": c.file_sha(store.root / "source-projection.json"),
        "source_pins": pins,
        "files": files,
        "production_changed": False,
        "original_morning_scored": False,
    }, "report_sha")
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output), flush=True)
