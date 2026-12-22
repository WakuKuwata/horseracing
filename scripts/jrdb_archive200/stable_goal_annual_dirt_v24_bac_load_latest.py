"""Refit the exact v24 dirt core with BAC assignment and matched KYI weight context."""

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

from . import stable_goal_annual_dirt_v24_place_residual_latest as v24
from . import stable_goal_dirt_bac_load_source as load


c, flat, latest, peer = v24.c, v24.flat, v24.latest, v24.peer
KEYS, LABELS, HEADS = v24.KEYS, v24.LABELS, v24.HEADS
CONTROL, CANDIDATE = ARMS = (v24.CONTROL, "v24_bac_weight_rule_age_sex")
OUT = v24.OUT.with_name("stable-goal-annual-dirt-v24-bac-load-latest-20261205-v1")


def _register(store):
    with TemporaryDirectory(prefix="jrdb-v24-dirt-carried-load-") as scratch:
        registered = v24._register(ArtifactStore(Path(scratch)))
    archive, context, _, *_ = registered
    _, eligible, _, _, current, _, pins = context
    for module in (__file__, v24.__file__, load.__file__, load.member_source.__file__):
        path = Path(module).resolve()
        pins[str(path)] = c.file_sha(path)
    signed = flat.production._doc(load.OUT / "report.json", "audit_sha", pins)
    c.require(
        signed["source_pins"][str(Path(load.__file__).resolve())]
        == c.file_sha(load.__file__)
        and not signed["fits_or_outcomes"]
        and signed["source_only_year"] == 2024
        and signed["support"]["known_rule_races"] >= 1000
        and signed["support"]["supported_relative_kg_races"] > 0
        and signed["current_JRA_odds_and_body_mass_mutation_invariant"]
        and set((load.RULE, load.KG)).isdisjoint(
            current["numeric"] + current["categorical"]
        )
        and len(eligible) == 21522
        and eligible.race_id.nunique() == 1517,
        "DIRT_V24_BAC_LOAD_EXACT_CHRONOLOGY_AND_SOURCE",
    )
    plan = c.seal(
        {
            "fixed_time_scope_inclusive_exclusive": list(latest.SCOPE),
            "independently_frozen_v24_roster": archive["official_roster_sha"],
            "independently_frozen_correction": archive["fixed_stock_correction_sha"],
            "analysis_fields": archive["official_fields"],
            "same_reference_models": archive["frozen_v24_annual_control_sha"],
            "exact_v23_direction_expert": archive["fixed_v23_direction_receipt"],
            "exact_v24_exposure_expert": archive["fixed_v24_exposure_receipts"],
            "independent_prior_source_audit": signed["audit_sha"],
            "existing_chronological_windows": archive["chronological_windows"],
            "arms": list(ARMS),
            "literal_categorical": load.RULE,
            "signed_numeric_kg": load.KG,
            "only_change": signed["definition"],
            "pooling": "Original flat training/calibration windows; added terms only on dirt, native missing on turf. Other column values/categories, both objectives, correction and fixed gated experts untouched.",
            "prior_use": "Latest year used by other ideas, never by this fixed representation. Source feasibility from 2024 without performance.",
            "market_and_label_safety": "No current JRA price or current measured horse mass. Headcount/weight/rule from same-date authorized program, not outcome. Same-place definition as v24 for evaluation.",
            "acceptance_rule": "All three whole-panel point losses improve in both raw and corrected replay.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    spec = {
        **current,
        "numeric": [*current["numeric"], load.KG],
        "categorical": [*current["categorical"], load.RULE],
    }
    return plan, registered, spec


def _inputs(store, plan, context):
    before, eligible, schedule, foundation, _, _, pins = context
    base, through, train, target, source = latest._inputs(
        before, eligible, schedule, foundation, pins
    )
    cols = [*KEYS, *load.INPUTS]
    left = pd.concat(
        [train.loc[train.track_code.eq(2), cols], target[cols]], ignore_index=True
    )
    c.require(
        left.groupby(KEYS, sort=False)[list(load.INPUTS)]
        .nunique(dropna=False)
        .le(1)
        .all()
        .all(),
        "DIRT_V24_BAC_LOAD_SAME_DECLARATIONS_ACROSS_RELEASES",
    )
    cards = flat._order(left.drop_duplicates(KEYS))
    source_keys, files, gaps = load.originals(cards, pins)
    project, counts = load.project(cards, source_keys)
    hold = flat._join(target, project, (load.RULE, load.KG))
    support = hold[load.KG].notna()
    source_counts = {
        "known_rule_fields": hold.loc[hold[load.RULE].notna(), "race_id"].nunique(),
        "relative_kg_supported_fields": hold.loc[support, "race_id"].nunique(),
        "relative_kg_supported_runners": int(support.sum()),
        "relative_kg_nonzero_runners": int(hold.loc[support, load.KG].ne(0).sum()),
    }
    c.require(
        source_counts["known_rule_fields"] > 1000
        and source_counts["relative_kg_supported_fields"] > 0,
        "DIRT_V24_BAC_LOAD_HELDOUT_DEFINED_SUPPORT",
    )
    learned = flat._order(
        train.merge(project, on=KEYS, how="left", validate="one_to_one")
    )
    proof = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "joint_learning_and_target_source_counts": counts,
            "held_target_source_counts_only": source_counts,
            "unchanged_v23_gate": source["target_gate"],
            "signed_BAC_KYI_members_by_date": files,
            "missing_member_dates": gaps,
            "before_any_candidate_fit": True,
            "source_pins": dict(pins),
        },
        "projection_sha",
    )
    store.write_json("source-projection.json", proof)
    return base, through, learned, hold, source_keys, proof


def _fit(store, prepared):
    plan, registered, spec = prepared
    _, context, _, witness, activated, turn, qualified = registered
    original, eligible, schedule, _, incumbent, baseline, pins = context
    base, through, learning, target, source_keys, proof = _inputs(store, plan, context)
    more = [
        *peer.FEATURES,
        *v24.retained.v20.NEW,
        *v24.retained.paired.july.AGE,
        load.RULE,
        load.KG,
    ]
    forecast, receipts = [], {}
    base_raw = witness["raw"].rename(
        columns={
            f"{v24.exposure.CANDIDATE}_{name}": f"{CONTROL}_{name}" for name in HEADS
        }
    )
    for band in original["windows"]:
        stamp = band["anchor"]
        history, control_models = baseline[stamp]
        learn, tune = (
            flat._join(block, learning, more)
            for block in v24.retained.train._split(
                base, "flat", band, schedule, through
            )
        )
        c.require(
            len(learn) == history["train_rows"]
            and len(tune) == history["calibration_rows"]
            and learn.race_date.max() == history["train_last"]
            and tune.race_date.max() == history["calibration_last"],
            "DIRT_V24_BAC_LOAD_UNCHANGED_CHRONOLOGICAL_FIT_SCOPE",
        )
        proposed = peer._fit_components(
            learn, tune, spec, date.fromisoformat(stamp), pins
        )
        control, direction, exposure = (
            latest._models(group)
            for group in (control_models, turn[stamp], qualified[stamp])
        )
        for role, (booster, layout) in proposed.items():
            old, source_layout = control[role]
            c.require(
                booster.current_iteration() == old.current_iteration()
                and layout["numeric"] == spec["numeric"]
                and layout["categorical"] == spec["categorical"]
                and all(
                    layout["cat_maps"][cat] == source_layout["cat_maps"][cat]
                    for cat in incumbent["categorical"]
                )
                and set(layout["cat_maps"][load.RULE]) == {"1", "2", "3", "4"}
                and layout["reference_offset"]
                == source_layout["reference_offset"]
                == 0.65,
                "DIRT_V24_BAC_LOAD_EXACT_TWO_FEATURE_CONTRACT",
            )
        field = v24.fitting._rows_for_fold(target, band)
        expected = v24.fitting._rows_for_fold(activated, band)
        pd.testing.assert_frame_equal(
            field.loc[v24.gate.applies(field), KEYS].reset_index(drop=True),
            expected[KEYS],
            check_dtype=False,
            check_exact=True,
        )
        projected = field.assign(**peer.parent.ODDS_PROBES, body_weight=999)
        checked, _ = load.project(projected, source_keys)
        for column in (load.RULE, load.KG):
            projected[column] = checked[column]
        with patch.object(v24, "ARMS", ARMS):
            actual = v24._mix(field, control, proposed, direction, exposure)
            probe = v24._mix(projected, control, proposed, direction, exposure)
        pd.testing.assert_frame_equal(actual, probe, check_exact=True)
        check = [*KEYS, *LABELS, *[f"{CONTROL}_{name}" for name in HEADS]]
        pd.testing.assert_frame_equal(
            actual[check],
            v24.fitting._rows_for_fold(base_raw, band)[check],
            check_dtype=False,
            check_exact=True,
        )
        files = v24.retained.parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([tree], layout) for role, (tree, layout) in proposed.items()},
        )
        splits = {}
        for role, (tree, _) in proposed.items():
            ranked = dict(
                zip(tree.feature_name(), tree.feature_importance(), strict=True)
            )
            splits[role] = {
                column: int(ranked[column]) for column in (load.RULE, load.KG)
            }
        report = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": band,
                "actual_new_core_fits": len(proposed),
                "unchanged_reference_fit_sha": history["fit_sha"],
                "true_v24_raw_and_quote_poison_exact": True,
                "files": files,
                "additional_split_counts": splits,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", report)
        receipts[stamp] = report["fit_sha"]
        forecast.append(actual)
        print(
            stamp,
            "two actual BAC load core fits; exact incumbent, frozen gates and quote invariance",
            flush=True,
        )
    concat = flat._order(pd.concat(forecast, ignore_index=True))
    pd.testing.assert_frame_equal(
        concat[KEYS], eligible, check_dtype=False, check_exact=True
    )
    return concat, receipts, proof


@threadpool_limits.wrap(limits=1)
def run(output, *, only_register=False):
    store = ArtifactStore(output.resolve())
    prepared = _register(store)
    plan, registered, _ = prepared
    if only_register:
        return store.root / "registration.json"
    _, context, _, known, *_ = registered
    _, eligible, *_, pins = context
    raw, models, proof = _fit(store, prepared)
    with patch.multiple(v24.retained.paired, ARMS=ARMS, CONTROL=CONTROL):
        after = v24.retained.paired._correct(raw, pins)
    pd.testing.assert_frame_equal(
        after[KEYS], eligible, check_dtype=False, check_exact=True
    )
    candidate_reference = after[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
    signed_reference = known["corrected"][
        [f"{v24.exposure.CANDIDATE}_{h}" for h in HEADS]
    ].to_numpy(float)
    np.testing.assert_allclose(
        candidate_reference, signed_reference, atol=1e-14, rtol=0
    )
    files, scores = {}, {}
    for mode, rows in (("raw", raw), ("corrected", after)):
        path = store.write_parquet(f"{mode}.parquet", rows)
        files[path.name] = c.file_sha(path)
        scores[mode] = {
            "pooled": v24.fitting.measure(rows, reference=CONTROL, arms=ARMS),
            "by_vintage": {
                period["anchor"]: v24.fitting.measure(
                    v24.fitting._rows_for_fold(rows, period),
                    reference=CONTROL,
                    arms=ARMS,
                )
                for period in plan["existing_chronological_windows"]
            },
        }
    qualifies = all(
        max(item["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0
        for item in scores.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "projection_sha": proof["projection_sha"],
                "shortlist_gate_all_three_raw_and_corrected": qualifies,
                "current_v24_reference_corrected_max_absolute_difference": float(
                    np.abs(candidate_reference - signed_reference).max()
                ),
                "same_day_jra_quote_invariant_all_inference_and_correction_stages": True,
                "gate_and_expert_models_fixed_for_both_arms": True,
                "actual_new_core_fits": 2 * len(models),
                "fit_receipts": models,
                "paired_scores": scores,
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
    params = parser.parse_args()
    print(run(params.output, only_register=params.action == "register"), flush=True)
