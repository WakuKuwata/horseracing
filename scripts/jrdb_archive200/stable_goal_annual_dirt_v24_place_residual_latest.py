"""Refit the v24 always-on dirt core with one pre-race JRDB place residual."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v23_documented_exposure_fit as exposure
from . import stable_goal_annual_dirt_v23_preparation_latest as retained
from . import stable_goal_dirt_reference_place_residual as source


c, flat, latest, peer = retained.c, retained.flat, retained.latest, retained.peer
gate, fitting = exposure.gate, retained.fitting
KEYS, LABELS, HEADS = retained.KEYS, retained.LABELS, retained.HEADS
CONTROL, CANDIDATE = ARMS = ("frozen_v24", "v24_core_jrdb_pl_place_residual")
OUT = retained.OUT.with_name(
    "stable-goal-annual-dirt-v24-place-residual-latest-20261205-v2"
)
CURRENT_SHA = "0d80f6fe38d0f996ce9efbebac95eb0e13bf24c0d73cdf01234515b8f1cb2960"


def _weights(period, current_report, blueprint, reference, pins):
    stamp = period["anchor"]
    src = gate.OUT / stamp / "fit-receipt.json"
    record = flat.production._doc(src, "fit_sha", pins)
    c.require(
        record["fit_sha"] == current_report["fit_receipts"][stamp]
        and record["implementation_sha"] == blueprint["implementation_sha"]
        and record["exact_v23_original_fit"] == reference["fit_sha"]
        and record["actual_true_fits"] == 2
        and record["existing_raw_v23_bitwise"]
        and record["quote_invariant"],
        "DIRT_V24_JRDB_PLACE_FIXED_EXPOSURE_FITS",
    )
    links = {}
    for role in peer.parent.adopted.COMPONENTS:
        prefix = f"fits/{stamp}/{exposure.CANDIDATE}/{role}"
        path, inputs = (
            flat._checked_file(gate.OUT / key, record["model_files"][key], pins)
            for key in (f"{prefix}/stage-1.txt", f"{prefix}/model-inputs.json")
        )
        links[role] = path, c.read(inputs)
    return links


def _register(store):
    with TemporaryDirectory(prefix="jrdb-v24-place-residual-") as scratch:
        context = latest._register(ArtifactStore(Path(scratch)))
    old, eligible, _, _, standard, baseline, pins = context
    for item in (
        __file__,
        source.__file__,
        retained.__file__,
        gate.__file__,
        exposure.__file__,
    ):
        file = Path(item).resolve()
        pins[str(file)] = c.file_sha(file)
    read, table = flat.production._doc, flat.production._table
    v23 = read(latest.OUT / "report.json", "report_sha", pins)
    v24 = read(gate.OUT / "report.json", "report_sha", pins)
    exposure_plan = read(gate.OUT / "registration.json", "registration_sha", pins)
    built = read(gate.OUT / "implementation.json", "implementation_sha", pins)
    audited = read(source.OUT / "report.json", "audit_sha", pins)
    c.require(
        v23["report_sha"] == retained.BASELINE_SHA
        and v24["report_sha"] == CURRENT_SHA
        and v24["implementation_sha"] == built["implementation_sha"]
        and v24["registration_sha"]
        == built["registration_sha"]
        == exposure_plan["registration_sha"]
        and v24["exact_v23_comparator"] == v23["report_sha"]
        and v24["same_day_jra_quote_mutations_bitwise_raw_and_corrected"]
        and not v24["saved_morning_used"]
        and tuple(exposure_plan["candidate_specific_holdout"]) == latest.SCOPE
        and v24["v23_direction_expert_preserved"]
        and v24["both_raw_and_corrected_v23_control_bitwise"]
        and audited["source_pins"][str(Path(source.__file__).resolve())]
        == c.file_sha(source.__file__)
        and audited["same_day_jra_quote_mutation_bitwise"]
        and audited["raw_KYI_reference_values_reconstructed_both"]
        and not (audited["actual_fits"] or audited["losses_or_target_outcomes_read"])
        and eligible.race_id.nunique() == 1517
        and len(eligible) == 21522,
        "DIRT_V24_JRDB_PLACE_PREREGISTER_EXACT_REFERENCE_AND_SCOPE",
    )
    control = {
        mode: table(gate.OUT / f"{mode}.parquet", v24["files"][f"{mode}.parquet"], pins)
        for mode in ("raw", "corrected")
    }
    active = table(
        gate.OUT / "activated-field-keys.parquet",
        v24["files"]["activated-field-keys.parquet"],
        pins,
    )
    for data in control.values():
        pd.testing.assert_frame_equal(
            eligible, data[KEYS], check_exact=True, check_dtype=False
        )
    direction = retained._fixed_specialists(old["windows"], v23, pins)
    exposure_models = {
        period["anchor"]: _weights(
            period, v24, built, baseline[period["anchor"]][0], pins
        )
        for period in old["windows"]
    }
    c.require(
        standard["numeric"].count("ref_place") == 1
        and "ref_win" in standard["numeric"]
        and source.FEATURE not in standard["numeric"]
        and "reference_win_place_gap" not in standard["numeric"],
        "DIRT_V24_JRDB_PLACE_EXACT_OLD_PREDICTOR",
    )
    spec = {
        **standard,
        "numeric": [
            source.FEATURE if name == "ref_place" else name
            for name in standard["numeric"]
        ],
    }
    plan = c.seal(
        {
            "scope": list(latest.SCOPE),
            "official_fields": sorted(eligible.race_id.unique()),
            "source_audit_sha": audited["audit_sha"],
            "prior_unscored_input_failure": "v1 c4fbefa5676e8bfced3cd740f5db508a2711a36cbcab58b94f2c6d53ddb513e1 stopped before fit at ambiguous BAC on dates containing duplicate editions. Exact full KYI race-set matching now mirrors the archive builder; scope, depth and comparator unchanged.",
            "frozen_v24_annual_control_sha": CURRENT_SHA,
            "fixed_v23_direction_receipt": v23["report_sha"],
            "fixed_v24_exposure_receipts": v24["fit_receipts"],
            "official_roster_sha": old["frozen_cohort_sha"],
            "fixed_stock_correction_sha": old[
                "same_annual_rosters_and_stock_coefficients"
            ],
            "prior_use": "Latest full year previously used for other v24 candidates. This choice uses only 2024 declared source coverage and no heldout outcomes or selection across alternatives.",
            "comparison": list(ARMS),
            "chronological_windows": old["windows"],
            "new_field": source.FEATURE,
            "replaces_only_core_dirt": "ref_place",
            "untouched_offset_and_predictors": "ref_win and fixed 0.65 score offset, older odds features, turf pooled training's original ref_place representation. Only dirt core sees a transformed place column.",
            "deployment_stage": "Fixed v24 directional/limited-exposure experts and disjoint gates take their usual 25% mixtures in both arms. Full native-equivalent dated correction remains unchanged.",
            "source_neutral": "NaN on unknown, mismatched or incomplete fields, or if pre-race cancellation could change declared depth.",
            "uses_actual_paid_depth_in_predictors": False,
            "same_day_jra_quote_inputs_in_predictors": False,
            "saved_morning_scores_used": False,
            "qualification": "Pooled whole official year requires all three point losses lower before and after production-equivalent correction.",
            "files": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, context, spec, control, active, direction, exposure_models


def _inputs(store, plan, context):
    before, eligible, schedule, foundation, _, _, pins = context
    base, through, train_rows, target, inherited = latest._inputs(
        before, eligible, schedule, foundation, pins
    )
    cols = [*KEYS, "field_size", *source.REFERENCES]
    dirt = pd.concat(
        [train_rows.loc[train_rows.track_code.eq(2), cols], target[cols]],
        ignore_index=True,
    )
    c.require(
        dirt.groupby(KEYS, sort=False)[cols[len(KEYS) :]]
        .nunique(dropna=False)
        .le(1)
        .all()
        .all(),
        "DIRT_V24_JRDB_PLACE_CHRONOLOGICAL_ROW_IDENTITY",
    )
    dirt = flat._order(dirt.drop_duplicates(KEYS))
    fields, _, files, missing = source.inputs(dirt, pins)
    features, counts = source.project(dirt, fields)
    dtype = train_rows.ref_place.dtype
    learning = flat._order(
        train_rows.merge(features, on=KEYS, how="left", validate="one_to_one")
    )
    turf = learning.track_code.eq(1)
    learning[source.FEATURE] = (
        learning[source.FEATURE].where(~turf, learning.ref_place).astype(dtype)
    )
    target = flat._join(target, features, (source.FEATURE,))
    present = target[source.FEATURE].notna()
    c.require(
        target.loc[present, "race_id"].nunique() >= 1000 and present.any(),
        "DIRT_V24_JRDB_PLACE_HELDOUT_SOURCE_COVERAGE",
    )
    snap = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "sealed_archive_member_hashes": files,
            "missing_dates": missing,
            "combined_input_coverage": counts,
            "target_eligible_root_fields": target.loc[present, "race_id"].nunique(),
            "target_eligible_root_runners": int(present.sum()),
            "unchanged_directional_gate_source": inherited["target_gate"],
            "source_pins": dict(pins),
            "before_candidate_training_or_scoring": True,
        },
        "projection_sha",
    )
    store.write_json("source-projection.json", snap)
    return base, through, learning, target, fields, snap


def _mix(rows, old, candidate, direction, exposure_models):
    baseline, alternative = (
        retained._proba(rows, fitted).copy() for fitted in (old, candidate)
    )
    two_gates = latest.frozen._gate(rows), gate.applies(rows)
    c.require(
        not (two_gates[0] & two_gates[1]).any(), "DIRT_V24_JRDB_PLACE_EXPERT_PRECEDENCE"
    )
    for flags, models in zip(two_gates, (direction, exposure_models), strict=True):
        if flags.any():
            subset = flat._order(rows.loc[flags])
            experts = retained._proba(subset, models)
            mask = flags.to_numpy(bool)
            for root in (baseline, alternative):
                root[mask] = (1 - gate.MIX) * root[mask] + gate.MIX * experts
    return rows[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": values[:, index]
            for arm, values in zip(ARMS, (baseline, alternative), strict=True)
            for index, head in enumerate(HEADS)
        }
    )


def _fit(store, prepared):
    plan, context, spec, known, fixed_gate_rows, direction, exposure_models = prepared
    before, eligible, schedule, _, _, baseline, pins = context
    base, through, learning, target, fields, projection = _inputs(store, plan, context)
    features = [
        *peer.FEATURES,
        *retained.v20.NEW,
        *retained.paired.july.AGE,
        source.FEATURE,
    ]
    all_forecasts, receipts = [], {}
    raw_control = known["raw"].rename(
        columns={f"{exposure.CANDIDATE}_{h}": f"{CONTROL}_{h}" for h in HEADS}
    )
    columns = [*KEYS, *LABELS, *[f"{CONTROL}_{head}" for head in HEADS]]
    for period in before["windows"]:
        stamp = period["anchor"]
        history, paths = baseline[stamp]
        learn, tune = (
            flat._join(block, learning, features)
            for block in retained.train._split(base, "flat", period, schedule, through)
        )
        c.require(
            len(learn) == history["train_rows"]
            and len(tune) == history["calibration_rows"]
            and learn.race_date.max() == history["train_last"]
            and tune.race_date.max() == history["calibration_last"],
            "DIRT_V24_JRDB_PLACE_IDENTICAL_CHRONOLOGICAL_TRAINING_WIDTH",
        )
        candidate = peer._fit_components(
            learn, tune, spec, date.fromisoformat(stamp), pins
        )
        control, fixed_turn, fixed_exposure = (
            latest._models(block)
            for block in (paths, direction[stamp], exposure_models[stamp])
        )
        for role, (tree, metadata) in candidate.items():
            old_tree, meta = control[role]
            c.require(
                tree.current_iteration() == old_tree.current_iteration()
                and metadata["numeric"] == spec["numeric"]
                and all(
                    metadata[k] == meta[k]
                    for k in ("categorical", "cat_maps", "reference_offset")
                )
                and metadata["reference_offset"] == 0.65,
                "DIRT_V24_JRDB_PLACE_MODEL_SCHEMA_ONLY_ONE_REPLACEMENT",
            )
        field = fitting._rows_for_fold(target, period)
        expected_exposure = fitting._rows_for_fold(fixed_gate_rows, period)
        pd.testing.assert_frame_equal(
            field.loc[gate.applies(field), KEYS].reset_index(drop=True),
            expected_exposure[KEYS],
            check_exact=True,
            check_dtype=False,
        )
        forecast = _mix(field, control, candidate, fixed_turn, fixed_exposure)
        odds = field.assign(**peer.parent.ODDS_PROBES)
        revised, _ = source.project(odds, fields)
        odds[source.FEATURE] = revised[source.FEATURE]
        pd.testing.assert_frame_equal(
            forecast,
            _mix(odds, control, candidate, fixed_turn, fixed_exposure),
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            forecast[columns],
            fitting._rows_for_fold(raw_control, period)[columns],
            check_dtype=False,
            check_exact=True,
        )
        artifacts = retained.parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([tree], metadata) for role, (tree, metadata) in candidate.items()},
        )
        gains = {
            role: int(
                dict(zip(tree.feature_name(), tree.feature_importance(), strict=True))[
                    source.FEATURE
                ]
            )
            for role, (tree, _) in candidate.items()
        }
        receipt = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": period,
                "reference_fit_sha": history["fit_sha"],
                "retained_v24_both_experts": True,
                "raw_reference_exact_and_odds_poison_bitwise": True,
                "actual_new_model_fits": len(candidate),
                "files": artifacts,
                "transformed_feature_splits": gains,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipt)
        receipts[stamp] = receipt["fit_sha"]
        all_forecasts.append(forecast)
        print(
            stamp,
            "two true core replacement fits, both v24 specialists fixed and incumbent raw reproduced",
            flush=True,
        )
    full = flat._order(pd.concat(all_forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(
        full[KEYS], eligible, check_exact=True, check_dtype=False
    )
    return full, receipts, projection


@threadpool_limits.wrap(limits=1)
def run(output, *, only_register=False):
    store = ArtifactStore(output.resolve())
    prepared = _register(store)
    plan, context, _, known, *_ = prepared
    if only_register:
        return store.root / "registration.json"
    _, eligible, *_, pins = context
    raw, fitted, sources = _fit(store, prepared)
    with patch.multiple(retained.paired, ARMS=ARMS, CONTROL=CONTROL):
        corrected = retained.paired._correct(raw, pins)
    pd.testing.assert_frame_equal(
        corrected[KEYS], eligible, check_exact=True, check_dtype=False
    )
    followed = corrected[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
    witnessed = known["corrected"][
        [f"{exposure.CANDIDATE}_{h}" for h in HEADS]
    ].to_numpy(float)
    np.testing.assert_allclose(followed, witnessed, rtol=0, atol=1e-14)
    panels = {"raw": raw, "corrected": corrected}
    files = {
        store.write_parquet(f"{name}.parquet", frame).name: c.file_sha(
            store.path(f"{name}.parquet")
        )
        for name, frame in panels.items()
    }
    results = {
        name: {
            "pooled": fitting.measure(rows, reference=CONTROL, arms=ARMS),
            "by_semiannual_model": {
                period["anchor"]: fitting.measure(
                    fitting._rows_for_fold(rows, period), reference=CONTROL, arms=ARMS
                )
                for period in plan["chronological_windows"]
            },
        }
        for name, rows in panels.items()
    }
    qualifies = all(
        max(method["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0
        for method in results.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "input_projection_sha": sources["projection_sha"],
                "fit_receipts": fitted,
                "new_actual_tree_fits": 2 * len(fitted),
                "qualification_all_three_losses_improve_both_before_after": qualifies,
                "control_maximum_absolute_corrected_witness_gap": float(
                    np.abs(followed - witnessed).max()
                ),
                "unchanged_v24_gates_and_expert_models": True,
                "target_day_jra_odds_mutation_all_stages_bitwise": True,
                "results": results,
                "files": files,
                "source_pins": dict(pins),
                "public_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, only_register=args.action == "register"), flush=True)
