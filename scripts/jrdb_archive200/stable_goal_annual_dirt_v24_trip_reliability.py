"""Refit v24's exact dirt core, changing only past-trip observation reliability."""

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
from . import stable_goal_dirt_trip_reliability as past


c, flat, latest, peer, fitting = v24.c, v24.flat, v24.latest, v24.peer, v24.fitting
KEYS, LABELS, HEADS = v24.KEYS, v24.LABELS, v24.HEADS
CONTROL, CANDIDATE = ARMS = (v24.CONTROL, "v24_trip_downweighted_form_mean3")
OUT = v24.OUT.with_name("stable-goal-annual-dirt-v24-trip-reliability-20261205-v1")
V24_RELEASE = "0305cfbf6be65c063a868ecdc8e2f06313301256e23cf95158efe7dd05ed0ba4"
COLUMNS = [name + "_trip_core" for name in past.MEANS]


def _register(store):
    with TemporaryDirectory(prefix="jrdb-dirt-v24-trip-baseline-") as scratch:
        previous = v24._register(ArtifactStore(Path(scratch)))
    old, context, _, *_ = previous
    _, eligible, _, _, contract, _, pins = context
    for mod in (__file__, past.__file__, past.ability.__file__, v24.__file__):
        path = Path(mod).resolve()
        pins[str(path)] = c.file_sha(path)
    name = "jrdb-stable-pl-flat-annual-exposure-specialist-v24"
    path = (
        c.ROOT
        / "artifacts/source-exclusive180/stable-forecast/releases"
        / name
        / "manifest.json"
    )
    live = flat.production._doc(path, "release_sha", pins)
    c.require(
        live["release_sha"] == V24_RELEASE
        and live["model"] == name
        and live["target_market_prices_used"] is False
        and live["dirt_foundation"]["archive_report_sha"]
        == old["frozen_v24_annual_control_sha"]
        and len(eligible) == 21522
        and eligible.race_id.nunique() == 1517
        and set(past.MEANS) <= set(contract["numeric"])
        and set(COLUMNS).isdisjoint(contract["numeric"] + contract["categorical"])
        and past.WEIGHT == 0.5
        and past.LAG == 7,
        "DIRT_TRIP_V24_FIXED_RECIPE_AND_SCOPE",
    )
    prereg = c.seal(
        {
            "unchanged_v24_release": live["release_sha"],
            "exact_v24_paired_reference": old["frozen_v24_annual_control_sha"],
            "fixed_period_inclusive_exclusive": old["scope"],
            "official_roster_sha": old["official_roster_sha"],
            "complete_fixed_race_ids": old["official_fields"],
            "fixed_correction_coefficients": old["fixed_stock_correction_sha"],
            "unchanged_direction_expert": old["fixed_v23_direction_receipt"],
            "unchanged_exposure_expert": old["fixed_v24_exposure_receipts"],
            "three_true_semiannual_fit_windows": old["chronological_windows"],
            "changed_values_only": list(past.MEANS),
            "transform": "Use the precise existing formal overall latest-three starts and each metric's original valid observations, keeping physical race-relative clock and finish-rank fractions. Only if at least two observations are valid and one has positive explicit SED front/middle/back trouble, weight each marked observation 0.5; other observations retain weight 1. Do not add starts, infer absence of trouble, use actual result of target race, or change any other column. Turn/exposure specialists use the original values.",
            "archive_vs_morning": "Reconstructed historical JRDB content is restricted to D−7 but archival revision time is not assumed known then. No saved morning results used in this study.",
            "same_day_jra_quote_predictors": False,
            "other_surface_training_rows": "Identical feature matrices except the stated values on dirt; keep original flat training and calibration rosters.",
            "affected_diagnostic_fixed": "A pre-score retrospective race is affected if any dirt runner has either mean changed by more than 1e−13 by the fixed formula. The new refitted global root can change predictions on other races, which remain part of the primary whole-year panel.",
            "prior_use": "The latest whole year has been used by other fixed hypotheses, with no performance seen for this contrast before pre-commitment.",
            "decision": "Main comparison lower point loss for all win NLL, top2 Brier, actual paid-place Brier both raw and after same full historical production correction. Day-resampling intervals and affected-field diagnostic must be reported, with no threshold adjustment from this period.",
            "declared_arms": list(ARMS),
            "files_before_fit": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", prereg)
    return prereg, previous


def _inputs(store, plan, context):
    before, eligible, schedule, foundation, _, _, pins = context
    flat_data, through, learning, target, unchanged = latest._inputs(
        before, eligible, schedule, foundation, pins
    )
    cols = [*KEYS, *past.MEANS]
    frames = pd.concat(
        [learning.loc[learning.track_code.eq(2), cols], target[cols]], ignore_index=True
    )
    c.require(
        frames.groupby(KEYS, sort=False)[list(past.MEANS)]
        .nunique(dropna=False)
        .le(1)
        .all()
        .all(),
        "DIRT_TRIP_V24_UNCHANGED_ARCHIVAL_KEY_VALUES",
    )
    dirt = flat._order(frames.drop_duplicates(KEYS))
    history, evidence = past.historical(dirt.race_date.max(), pins)
    book = past.facts(history)
    values, summary = past.project(dirt, book)
    full_learning = flat._order(
        learning.merge(
            values[[*KEYS, *COLUMNS]], on=KEYS, validate="one_to_one", how="left"
        )
    )
    for field, column in zip(past.MEANS, COLUMNS, strict=True):
        full_learning[column] = full_learning[column].where(
            full_learning.track_code.eq(2), full_learning[field]
        )
    held = flat._join(target, values, COLUMNS)
    future_check = target.loc[target.race_date.eq(target.race_date.min()), cols]
    provable_cut = (
        pd.Timestamp(future_check.race_date.iloc[0]) - pd.Timedelta(days=past.LAG)
    ).date()
    altered, _ = past.project(
        future_check, book.loc[book.latest_prior_day.dt.date.le(provable_cut)]
    )
    orig, _ = past.project(future_check, book)
    pd.testing.assert_frame_equal(altered, orig, check_exact=True)
    quote_check, _ = past.project(future_check.assign(**peer.parent.ODDS_PROBES), book)
    pd.testing.assert_frame_equal(quote_check, orig, check_exact=True)
    affected = []
    for original, revised in zip(past.MEANS, COLUMNS, strict=True):
        v, w = (
            held[name].to_numpy(float, na_value=np.nan) for name in (original, revised)
        )
        affected.append(np.nan_to_num(np.abs(v - w)) > 1e-13)
    selected = np.logical_or.reduce(affected)
    affected_keys = sorted(held.loc[selected, "race_id"].unique())
    c.require(bool(affected_keys), "DIRT_TRIP_V24_NO_REAL_EXPLICIT_EFFECT")
    proof = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "active_runner_rows": int(selected.sum()),
            "pre_score_affected_fields": affected_keys,
            "affected_runner_count_by_input": {
                column: int(mask.sum())
                for column, mask in zip(past.MEANS, affected, strict=True)
            },
            "signed_card_projection_uncorrected_round_trip": summary,
            "first_day_explicit_future_row_removal_equivalent": True,
            "D_minus_7_validated_for_every_join": True,
            "exact_known_prior_fields": evidence,
            "original_v24_direction_gate_scope": unchanged["target_gate"],
            "source_pins": dict(pins),
            "candidate_outcomes_or_scores_read": False,
        },
        "projection_sha",
    )
    store.write_json("source-projection.json", proof)
    return flat_data, through, full_learning, held, proof


def _blends(rows, current, challenger, direction, exposure):
    before = v24.retained._proba(rows, current).copy()
    after = v24.retained._proba(past.replace_core_inputs(rows), challenger).copy()
    flag_turn, flag_exposure = (
        func(rows) for func in (latest.frozen._gate, v24.gate.applies)
    )
    c.require(not (flag_turn & flag_exposure).any(), "DIRT_TRIP_V24_EXPERT_PRECEDENCE")
    for flag, experts in ((flag_turn, direction), (flag_exposure, exposure)):
        if flag.any():
            mask = flag.to_numpy(bool)
            fixed = v24.retained._proba(flat._order(rows.loc[flag]), experts)
            for matrix in (before, after):
                matrix[mask] = (1 - v24.gate.MIX) * matrix[mask] + v24.gate.MIX * fixed
    return rows[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": values[:, col]
            for arm, values in zip(ARMS, (before, after), strict=True)
            for col, head in enumerate(HEADS)
        }
    )


def _fit(store, plan, previous):
    old, context, _, witness, active, turn, exposure = previous
    before, eligible, schedule, _, contract, baseline, pins = context
    base, through, learn, target, source = _inputs(store, plan, context)
    upstream = [
        *peer.FEATURES,
        *v24.retained.v20.NEW,
        *v24.retained.paired.july.AGE,
        *COLUMNS,
    ]
    exact = witness["raw"].rename(
        columns={
            f"{v24.exposure.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS
        }
    )
    columns = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    batches, fit_shas = [], {}
    for rules in old["chronological_windows"]:
        stamp = rules["anchor"]
        reference, paths = baseline[stamp]
        fit_data, tune = (
            flat._join(part, learn, upstream)
            for part in v24.retained.train._split(
                base, "flat", rules, schedule, through
            )
        )
        c.require(
            len(fit_data) == reference["train_rows"]
            and len(tune) == reference["calibration_rows"]
            and fit_data.race_date.max() == reference["train_last"]
            and tune.race_date.max() == reference["calibration_last"],
            "DIRT_TRIP_V24_NO_TRAINING_OR_CALIBRATION_ROSTER_CHANGE",
        )
        control, fixed_turn, fixed_exposure = (
            latest._models(group) for group in (paths, turn[stamp], exposure[stamp])
        )
        challenge = peer._fit_components(
            past.replace_core_inputs(fit_data),
            past.replace_core_inputs(tune),
            contract,
            date.fromisoformat(stamp),
            pins,
        )
        for role, (booster, spec) in challenge.items():
            known_model, known_spec = control[role]
            c.require(
                booster.current_iteration() == known_model.current_iteration()
                and all(
                    spec[key] == known_spec[key]
                    for key in (
                        "numeric",
                        "categorical",
                        "cat_maps",
                        "reference_offset",
                    )
                ),
                "DIRT_TRIP_V24_NO_MODEL_CONTRACT_CHANGE",
            )
        field = fitting._rows_for_fold(target, rules)
        pd.testing.assert_frame_equal(
            field.loc[v24.gate.applies(field), KEYS].reset_index(drop=True),
            fitting._rows_for_fold(active, rules)[KEYS],
            check_dtype=False,
            check_exact=True,
        )
        rows = _blends(field, control, challenge, fixed_turn, fixed_exposure)
        poison = field.assign(**peer.parent.ODDS_PROBES)
        pd.testing.assert_frame_equal(
            rows,
            _blends(poison, control, challenge, fixed_turn, fixed_exposure),
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            rows[columns],
            fitting._rows_for_fold(exact, rules)[columns],
            check_dtype=False,
            check_exact=True,
        )
        weights = v24.retained.parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {
                role: ([model], contract)
                for role, (model, contract) in challenge.items()
            },
        )
        receipt = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": rules,
                "old_dated_core_fit_sha": reference["fit_sha"],
                "actual_new_core_component_fits": len(challenge),
                "exact_same_v24_reference_raw": True,
                "odds_probe_both_actual_arms_bitwise": True,
                "weights": weights,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipt)
        batches.append(rows)
        fit_shas[stamp] = receipt["fit_sha"]
        print(
            stamp,
            "two true weighted-past core refits and exact untouched v24 reference",
            flush=True,
        )
    joined = flat._order(pd.concat(batches, ignore_index=True))
    pd.testing.assert_frame_equal(
        joined[KEYS], eligible, check_dtype=False, check_exact=True
    )
    return joined, source, fit_shas


@threadpool_limits.wrap(limits=1)
def run(output, *, mode):
    store = ArtifactStore(output.resolve())
    plan, previous = _register(store)
    if mode == "register":
        return store.root / "registration.json"
    _, context, _, known, *_ = previous
    _, eligible, *_, pins = context
    if mode == "inputs":
        _inputs(store, plan, context)
        return store.root / "source-projection.json"
    raw, projection, fits = _fit(store, plan, previous)
    with patch.multiple(v24.retained.paired, ARMS=ARMS, CONTROL=CONTROL):
        corrected = v24.retained.paired._correct(raw, pins)
    pd.testing.assert_frame_equal(
        corrected[KEYS], eligible, check_dtype=False, check_exact=True
    )
    actual = corrected[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
    exact = known["corrected"][
        [f"{v24.exposure.CANDIDATE}_{h}" for h in HEADS]
    ].to_numpy(float)
    np.testing.assert_array_equal(actual, exact)
    scores, files = {}, {}
    for mode, rows in (("raw", raw), ("corrected", corrected)):
        flags = rows.race_id.isin(projection["pre_score_affected_fields"])
        scores[mode] = {
            "whole_official": fitting.measure(rows, reference=CONTROL, arms=ARMS),
            "affected_whole_fields": fitting.measure(
                rows.loc[flags], reference=CONTROL, arms=ARMS
            ),
            "unchanged_input_whole_fields": fitting.measure(
                rows.loc[~flags], reference=CONTROL, arms=ARMS
            ),
            "by_vintage": {
                period["anchor"]: fitting.measure(
                    fitting._rows_for_fold(rows, period), reference=CONTROL, arms=ARMS
                )
                for period in plan["three_true_semiannual_fit_windows"]
            },
        }
        path = store.write_parquet(f"{mode}.parquet", rows)
        files[path.name] = c.file_sha(path)
    pass_all = all(
        max(item["whole_official"]["arms"][CANDIDATE]["delta"].values()) < 0
        for item in scores.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "source_projection_sha": projection["projection_sha"],
                "all_three_losses_improve_in_raw_and_corrected": pass_all,
                "dirt_reference_A_A_exact_raw_and_corrected": True,
                "two_frozen_v24_experts_and_correction_unchanged": True,
                "same_day_quote_mutation_bitwise_raw_and_all_correction_stages": True,
                "new_actual_component_fits": 2 * len(fits),
                "fit_receipts": fits,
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
    parser.add_argument("action", choices=("register", "inputs", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, mode=args.action), flush=True)
