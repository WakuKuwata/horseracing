"""Evaluate actual stable preparation between starts against fixed v23 on its latest year."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import ability_ablation as causal
from . import stable_goal_annual_dirt_v21_turn_specialist_latest as latest
from . import stable_goal_dirt_new_turn_specialist_july as deployed
from . import stable_goal_dirt_preparation_interval_audit as preparation

c, flat, peer, train, v20 = latest.c, latest.flat, latest.peer, latest.train, latest.v20
paired, frozen, reservoir = latest.paired, latest.frozen, latest.reservoir
fitting, parent = paired.fitting, latest.frozen.parent
KEYS, LABELS, HEADS = latest.KEYS, latest.LABELS, latest.HEADS
FEATURES = ("entry_days_after_known_previous_start", "stable_preparation_fraction")
CONTROL, CANDIDATE = ARMS = ("frozen_v23", "v23_plus_verified_stable_preparation")
OUT = latest.OUT.with_name("stable-goal-annual-dirt-v23-preparation-latest-20261205-v2")
BASELINE_SHA = "6e5a12d6b789f9572817c313dfdf6060fca9e7630d5c16cf93235fe6d5d17838"
SOURCE_AUDIT = "4d17dabe5cc584d2806057cbe8594b693ad2d58b7307d3d666124bcd3df4445f"
JULY_SHA = "5e20bc407d597311228e2e1f11ffd3576440b9bfde346e97aa5be6ea4a946166"


def _fixed_specialists(windows, previous, pins):
    read = flat.production._doc
    ready = read(deployed.OUT / "report.json", "report_sha", pins)
    reg = read(deployed.OUT / "registration.json", "registration_sha", pins)
    c.require(
        ready["report_sha"] == JULY_SHA == previous["july_fit_receipt"]
        and ready["registration_sha"] == reg["registration_sha"]
        and reg["fixed_specialist_share"] == frozen.SHARE == 0.25
        and reg["gate_denominator"] == frozen.GATE_DENOMINATOR,
        "DIRT_V23_PREPARATION_UNCHANGED_JULY_GATE",
    )
    by_date = {}
    for period in windows:
        stamp = period["anchor"]
        if stamp == latest.JULY_ANCHOR:
            files = {
                name: sha
                for name, sha in ready["files"].items()
                if name.startswith(f"{deployed.CANDIDATE}/")
            }
            folder = deployed.OUT
        else:
            record = read(latest.OUT / stamp / "fit-receipt.json", "fit_sha", pins)
            c.require(
                record["period"] == period
                and record["fit_sha"] == previous["earlier_fit_receipts"][stamp]
                and record["actual_specialist_booster_fits"] == 4,
                "DIRT_V23_PREPARATION_FIXED_EARLIER_GATED_FIT",
            )
            files, folder = record["specialist_weights"][latest.CANDIDATE], latest.OUT
        result = {}
        for role in parent.adopted.COMPONENTS:
            pair = {
                Path(name).name: flat._checked_file(folder / name, sha, pins)
                for name, sha in files.items()
                if Path(name).parent.name == role
            }
            weight = pair["model.txt" if stamp == latest.JULY_ANCHOR else "stage-1.txt"]
            result[role] = (weight, c.read(pair["model-inputs.json"]))
        by_date[stamp] = result
    return by_date


def _register(store):
    with TemporaryDirectory(prefix="jrdb-stable-preparation-v23-") as scratch:
        base = latest._register(ArtifactStore(Path(scratch)))
    old, eligible, schedule, foundation, control, baseline_models, pins = base
    for module in (latest, preparation, deployed, paired, causal):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    previous = read(latest.OUT / "report.json", "report_sha", pins)
    origin = read(latest.OUT / "registration.json", "registration_sha", pins)
    audit = read(preparation.OUT / "coverage-audit.json", "audit_sha", pins)
    c.require(
        previous["report_sha"] == BASELINE_SHA
        and previous["registration_sha"]
        == origin["registration_sha"]
        == old["registration_sha"]
        and previous["stock_v12_v13_bitwise"]
        and previous["same_day_quote_mutation_bitwise_raw_and_all_corrected_stages"]
        and not previous["saved_morning_scores_used"]
        and audit["audit_sha"] == SOURCE_AUDIT
        and not audit["actual_model_fits"]
        and audit["intended_numeric_predictors"] == list(FEATURES)
        and audit["source_pins"][str(Path(preparation.__file__).resolve())]
        == pins[str(Path(preparation.__file__).resolve())]
        and eligible.race_id.nunique() == 1517
        and len(eligible) == 21522,
        "DIRT_V23_PREPARATION_EXACT_FIXED_SOURCE",
    )
    retained = _fixed_specialists(old["windows"], previous, pins)
    for vintage in retained.values():
        for _, spec in vintage.values():
            c.require(
                spec["numeric"] == [*control["numeric"], *frozen.turn.FEATURES]
                and spec["categorical"] == control["categorical"]
                and spec["reference_offset"] == 0.65,
                "DIRT_V23_PREPARATION_KEEP_ACTUAL_SPECIALIST_SCHEMA",
            )
    known = {
        stage: table(
            latest.OUT / f"{stage}.parquet", previous["files"][f"{stage}.parquet"], pins
        )
        for stage in ("raw", "corrected")
    }
    for data in known.values():
        pd.testing.assert_frame_equal(
            data[KEYS], eligible, check_exact=True, check_dtype=False
        )
    spec = {**control, "numeric": [*control["numeric"], *FEATURES]}
    c.require(
        not set(FEATURES) & set(control["numeric"] + control["categorical"])
        and set(spec["numeric"] + spec["categorical"]).isdisjoint(parent.ODDS_PROBES),
        "DIRT_V23_PREPARATION_NEW_COLUMNS_ONLY",
    )
    plan = c.seal(
        {
            "fixed_feature_gate": audit["intended_gate"],
            "fixed_new_global_root_predictors": list(FEATURES),
            "scope": list(latest.SCOPE),
            "exact_candidate_blind_official_fields": sorted(eligible.race_id.unique()),
            "exact_official_roster_sha": origin["frozen_cohort_sha"],
            "prior_use": "Already used for other v23/body experiments. Candidate-specific holdout. Stable-preparation definitions came solely from the signed 2024/25 date and availability audit without inspecting any performance for this candidate. No further settings are tuned.",
            "earlier_stage_toggles": "Only re-fit the two global peer+historical connection+exact UKC v21 components with the two signed stable-preparation predictors; exact v23 directional specialist checkpoints and 25% one-third whole-field mixer stay fixed in both arms. Same v4-v13 correction, v14-v16 dirt passthrough.",
            "approved_historical_KYI_claim": "Verified reconstructed KYI bytes specific to each forecast date. Entry date must precede the target day, following the independently verified D−7 prior started date. No historical download timestamps inferred; actual current 09 capture was separately audited. Ignore all blank/future/date-disagreeing stable episodes.",
            "first_registration_dtype_repair": "The first process stopped before fitting on an object/string mismatch in prior-run merge keys. The canonical signed-history as-of helper now resolves input dtypes at the join boundary, keeping the same identities, D−7 cut and frozen roster.",
            "primary": list(ARMS),
            "windows": old["windows"],
            "official_archive_coverage": previous["official_archive_coverage"],
            "unchanged_v23_baseline_report_sha": previous["report_sha"],
            "unchanged_latest_stock_graph_sha": old[
                "same_annual_rosters_and_stock_coefficients"
            ],
            "per_anchor_frozen_v21_fit_shas": old["same_v21_checkpoint_each_anchor"],
            "unchanged_july_specialist_sha": JULY_SHA,
            "fixed_25pct_share": frozen.SHARE,
            "same_day_jra_odds_predictors": False,
            "saved_morning_score_performance": False,
            "qualification": "All three proper-loss point deltas negative both raw and historically corrected. Confirm the latest native inputs and forecast projection separately.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        old,
        eligible,
        schedule,
        foundation,
        control,
        spec,
        baseline_models,
        retained,
        known,
        pins,
    )


def _attached_prior(rows, pins):
    base = flat.refinement.RELEASE
    source = flat.production._doc(base / "manifest.json", "release_sha", pins)
    receipt = flat.production._doc(base / "previous-runs.json", "previous_sha", pins)
    c.require(
        receipt["release_sha"] == source["release_sha"],
        "DIRT_V23_PREPARATION_FORMAL_PRIOR_SOURCE",
    )
    path = flat._checked_file(
        base / receipt["file"]["path"], receipt["file"]["sha256"], pins
    )
    cap = (
        date.fromisoformat(rows.race_date.max()) - timedelta(days=preparation.LAG)
    ).isoformat()
    past = pd.read_parquet(
        path, columns=[*KEYS, "status"], filters=[("race_date", "<=", cap)]
    )
    past = past.loc[past.horse_id.isin(rows.horse_id)].sort_values(KEYS, kind="stable")
    c.require(
        not past.duplicated(KEYS).any()
        and past.status.isin(("finished", "stopped", "disqualified")).all(),
        "DIRT_V23_PREPARATION_MATCHED_PRIOR_RUNNER",
    )
    duplicate_date = past.duplicated(["race_date", "horse_id"], keep=False)
    previous = past.assign(
        ambiguous=duplicate_date, known_prior=pd.to_datetime(past.race_date)
    )
    previous = previous.drop_duplicates(["race_date", "horse_id"], keep="last")[
        ["horse_id", "known_prior", "ambiguous"]
    ]
    prior_date = previous.known_prior.astype("datetime64[us]")
    target_date = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    facts = previous.assign(
        known_prior=prior_date,
        effective_on=prior_date + pd.Timedelta(days=preparation.LAG),
    )
    attached = causal._asof(rows, facts, ["horse_id"], target_date)
    age = (target_date - attached.known_prior).dt.days
    c.require(
        age.dropna().ge(preparation.LAG).all(),
        "DIRT_V23_PREPARATION_D_MINUS_SEVEN_CUTOFF",
    )
    matches = (
        age.notna()
        & age.eq(rows.previous_days_ago).fillna(False)
        & ~attached.ambiguous.eq(True)
    )
    result = flat._order(rows.assign(signed_previous_date_key_matches=matches))
    features, anchors, available = preparation._features(
        result, result.signed_previous_date_key_matches
    )
    return (
        features,
        preparation._census(features, anchors, available),
        receipt["previous_sha"],
    )


def _inputs(store, registered):
    plan, old, eligible, schedule, foundation, _, _, _, _, _, pins = registered
    train_data, through, train_all, target, prior_source = latest._inputs(
        old, eligible, schedule, foundation, pins
    )
    cases = flat._order(
        pd.concat(
            [
                train_all.loc[train_all.track_code.eq(2), [*KEYS, "previous_days_ago"]],
                target[[*KEYS, "previous_days_ago"]],
            ],
            ignore_index=True,
        )
    )
    # The same earlier field can legally train subsequent vintages. Its feature
    # clock must be consistent and is computed once, outside any scoring.
    c.require(
        cases.groupby(KEYS, sort=False)
        .previous_days_ago.nunique(dropna=False)
        .le(1)
        .all(),
        "DIRT_V23_PREPARATION_ARCHIVE_PREVIOUS_GAP_PARITY",
    )
    cases = flat._order(cases.drop_duplicates(KEYS))
    with_raw, receipt, missing = preparation._attach_archival(cases, pins)
    features, coverage, formal_sha = _attached_prior(with_raw, pins)
    produced = features[[*KEYS, *FEATURES]]
    train_all = flat._order(
        train_all.merge(produced, on=KEYS, how="left", validate="one_to_one")
    )
    target = flat._join(target, produced, FEATURES)
    support = {name: int(target[name].notna().sum()) for name in FEATURES}
    c.require(
        all(count > 0 for count in support.values()),
        "DIRT_V23_PREPARATION_WHOLE_YEAR_VALID_SUPPORT",
    )
    source = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "KYI_date_members": receipt,
            "missing_KYI_dates": missing,
            "verified_prior_archive_sha": formal_sha,
            "combined_training_and_target_D_minus_7_coverage": coverage,
            "target_eligible_runners": support,
            "specialist_gate_coverage_unchanged": prior_source["target_gate"],
            "same_data_later_stage_routing": prior_source["causal_shift_probe"],
            "source_pins": dict(pins),
            "before_candidate_fitting_and_scoring": True,
        },
        "source_sha",
    )
    store.write_json("source-projection.json", source)
    return train_data, through, train_all, target, source


def _proba(rows, roles):
    return peer._predict(rows, {"_temporary_root": roles})[
        [f"_temporary_root_{h}" for h in HEADS]
    ].to_numpy(float)


def _forecast(rows, global_model, new_model, specialist):
    original, candidate = _proba(rows, global_model), _proba(rows, new_model)
    gate = frozen._gate(rows)
    select = gate.to_numpy(bool)
    if select.any():
        held = _proba(flat._order(rows.loc[gate]), specialist)
        for arm in (original, candidate):
            arm[select] = (1 - frozen.SHARE) * arm[select] + frozen.SHARE * held
    return rows[[*KEYS, *LABELS]].assign(
        **{
            f"{label}_{head}": data[:, i]
            for label, data in zip(ARMS, (original, candidate), strict=True)
            for i, head in enumerate(HEADS)
        }
    )


def _fit(store, registered):
    plan, _, eligible, schedule, _, control, spec, baseline, specialist, known, pins = (
        registered
    )
    base, through, learning, target, source = _inputs(store, registered)
    all_parts, receipts = [], {}
    features = [*peer.FEATURES, *v20.NEW, *paired.july.AGE, *FEATURES]
    old_columns = [*KEYS, *LABELS, *[f"{latest.CANDIDATE}_{head}" for head in HEADS]]
    for window in plan["windows"]:
        stamp = window["anchor"]
        history, links = baseline[stamp]
        learn, tune = (
            flat._join(arm, learning, features)
            for arm in train._split(base, "flat", window, schedule, through)
        )
        c.require(
            learn.race_date.max() == history["train_last"]
            and tune.race_date.max() == history["calibration_last"]
            and len(learn) == history["train_rows"]
            and len(tune) == history["calibration_rows"],
            "DIRT_V23_PREPARATION_MATCH_DATED_V21_CONTROL_ROWS",
        )
        original, fixed = (
            latest._models(group) for group in (links, specialist[stamp])
        )
        new = peer._fit_components(learn, tune, spec, date.fromisoformat(stamp), pins)
        for role, (tree, layout) in new.items():
            c.require(
                tree.num_trees() == original[role][0].num_trees()
                and layout["numeric"] == [*control["numeric"], *FEATURES]
                and all(
                    layout[key] == original[role][1][key]
                    for key in ("categorical", "cat_maps", "reference_offset")
                ),
                "DIRT_V23_PREPARATION_ONLY_TWO_FEATURES",
            )
        field = fitting._rows_for_fold(target, window)
        forecast = _forecast(field, original, new, fixed)
        mutated = _forecast(field.assign(**parent.ODDS_PROBES), original, new, fixed)
        pd.testing.assert_frame_equal(forecast, mutated, check_exact=True)
        renamed = forecast.rename(
            columns={f"{CONTROL}_{h}": f"{latest.CANDIDATE}_{h}" for h in HEADS}
        )
        prior = fitting._rows_for_fold(known["raw"], window)
        pd.testing.assert_frame_equal(
            renamed[old_columns],
            prior[old_columns],
            check_exact=True,
            check_dtype=False,
        )
        artifacts = parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([model], layout) for role, (model, layout) in new.items()},
        )
        counts = {
            role: {
                name: int(
                    dict(zip(tree.feature_name(), tree.feature_importance()))[name]
                )
                for name in FEATURES
            }
            for role, (tree, _) in new.items()
        }
        receipt = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": window,
                "predecessor_v21_fit_sha": history["fit_sha"],
                "fixed_v23_specialist_retained": True,
                "raw_v23_A_A_bitwise": True,
                "new_actual_trees": len(new),
                "files": artifacts,
                "split_counts": counts,
                "target_fields": field.race_id.nunique(),
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipt)
        receipts[stamp] = receipt
        all_parts.append(forecast)
        print(
            stamp,
            "two real preparation root trees refit and frozen v23 reproduced",
            flush=True,
        )
    tape = flat._order(pd.concat(all_parts, ignore_index=True))
    pd.testing.assert_frame_equal(
        tape[KEYS], eligible, check_exact=True, check_dtype=False
    )
    return tape, receipts, source


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    registered = _register(store)
    plan, _, eligible, *_, known, pins = registered
    if register_only:
        return store.root / "registration.json"
    raw, receipts, source = _fit(store, registered)
    with patch.object(paired, "ARMS", ARMS), patch.object(paired, "CONTROL", CONTROL):
        corrected = paired._correct(raw, pins)
    pd.testing.assert_frame_equal(
        corrected[KEYS], eligible, check_exact=True, check_dtype=False
    )
    original = known["corrected"][[f"{latest.CANDIDATE}_{h}" for h in HEADS]].to_numpy(
        float
    )
    compared = corrected[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
    np.testing.assert_allclose(compared, original, atol=1e-14, rtol=0)
    tapes = {
        label: store.write_parquet(f"{label}.parquet", data)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        label: {
            "pooled": fitting.measure(rows, reference=CONTROL, arms=ARMS),
            "by_semester": {
                rules["anchor"]: fitting.measure(
                    fitting._rows_for_fold(rows, rules), reference=CONTROL, arms=ARMS
                )
                for rules in plan["windows"]
            },
        }
        for label, rows in (("raw", raw), ("corrected", corrected))
    }
    qualifies = all(
        max(value["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0
        for value in scores.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "source_projection_sha": source["source_sha"],
                "archived_scope": plan["scope"],
                "new_candidate_trees": sum(
                    item["new_actual_trees"] for item in receipts.values()
                ),
                "all_three_before_after_point_improve": qualifies,
                "scores": scores,
                "frozen_reference_raw_bitwise": True,
                "frozen_reference_corrected_max_abs_gap": float(
                    np.abs(compared - original).max()
                ),
                "same_day_jra_quote_mutation_bitwise_raw_and_corrected": True,
                "all_routes_and_specialist_sources_fixed": True,
                "saved_morning_scores_read": False,
                "public_changed": False,
                "fit_receipts": {
                    stamp: item["fit_sha"] for stamp, item in receipts.items()
                },
                "files": {path.name: c.file_sha(path) for path in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
