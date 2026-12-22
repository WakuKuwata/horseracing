"""Check whether distinct whole-day v20 training samples improve its ensemble."""

from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_connection_history as baseline
from . import stable_goal_dirt_new_connection_history_july as july

c, flat, peer, parent, fitting = baseline.c, baseline.flat, baseline.peer, baseline.parent, baseline.fitting
KEYS, HEADS, LABELS = baseline.KEYS, baseline.HEADS, baseline.LABELS
CONTROL, CANDIDATE = baseline.CHALLENGER, "connection_history_day_subsample"
DOMAINS = ("v20-dirt-complete-days-a-v1|", "v20-dirt-complete-days-b-v1|")
WEIGHTS = (0.5, 0.25, 0.25)
OUT = baseline.OUT.with_name("stable-goal-annual-dirt-day-subsample-20261205-v1")
V20_ARC = "354258a578ab5b1a6d3052113cd3fae52ea4306bd4616d3fb0ff5041d9f5a1fb"


def _select(days, domain):
    unique = sorted(set(days))
    ordered = sorted(unique, key=lambda stamp: (sha256((domain + stamp).encode()).digest(), stamp))
    return sorted(ordered[: 4 * len(ordered) // 5])


def _coverage(rows):
    return {
        "first_day": str(rows.race_date.min()), "last_day": str(rows.race_date.max()),
        "days": int(rows.race_date.nunique()), "races": int(rows.race_id.nunique()), "runner_rows": len(rows),
    }


def _whole(learn, dates):
    selected = learn.loc[learn.race_date.isin(dates)].reset_index(drop=True)
    counts = selected.groupby("race_id", sort=False).horse_id.transform("size")
    c.require(
        len(dates) == selected.race_date.nunique()
        and selected.field_size.eq(counts).all()
        and not selected.duplicated(KEYS).any(),
        "DIRT_DAY_SAMPLE_COMPLETE_FIELD",
    )
    return selected


def _baseline_models(source, spec, pins):
    loaded = {}
    for role in parent.adopted.COMPONENTS:
        matched = {
            Path(path).name: flat._checked_file(baseline.OUT / path, sha, pins)
            for path, sha in source.items() if Path(path).parent.name == role
        }
        model = lgb.Booster(model_file=str(matched["stage-1.txt"]))
        schema = c.read(matched["model-inputs.json"])
        c.require(
            model.num_trees() == spec["recipe"]["trees"]
            and model.feature_name() == spec["numeric"] + spec["categorical"]
            and all(schema[col] == spec[col] for col in ("numeric", "categorical"))
            and schema["reference_offset"] == 0.65,
            "DIRT_DAY_SAMPLE_V20_COMPONENT_SCHEMA",
        )
        loaded[role] = model, schema
    return loaded


def _inputs(store):
    with TemporaryDirectory(prefix="dirt-day-sample-inputs-") as directory:
        plan, train, held, _, ledger, _, tape, graph_plan, grade, _, spec, config, pins = baseline._context(
            ArtifactStore(Path(directory).resolve())
        )
    read, table = flat.production._doc, flat.production._table
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    archive = read(baseline.OUT / "report.json", "report_sha", pins)
    prior = read(baseline.OUT / "registration.json", "registration_sha", pins)
    fitted = read(july.OUT / "report.json", "report_sha", pins)
    current = read(july.OUT / "registration.json", "registration_sha", pins)
    c.require(
        archive["report_sha"] == V20_ARC
        and archive["registration_sha"] == prior["registration_sha"] == plan["registration_sha"]
        and archive["v19_corrected_parity_bitwise"]
        and archive["quote_and_direct_id_mutation_bitwise"]
        and archive["saved_morning_evidence_used"] is False
        and fitted["registration_sha"] == current["registration_sha"]
        and fitted["2023_evidence_sha"] == current["frozen_2023_report_sha"] == archive["report_sha"]
        and current["predictor_order"] == spec["numeric"] + spec["categorical"]
        and current["saved_morning_score_used"] is False
        and current["no_same_day_jra_odds"] is True,
        "DIRT_DAY_SAMPLE_SIGNED_V20_SOURCE",
    )
    raw, corrected = (
        table(baseline.OUT / name, archive["files"][name], pins)
        for name in ("holdout-raw.parquet", "holdout-corrected.parquet")
    )
    controls, locked = {}, {}
    for window in prior["chronological_folds"]:
        anchor = window["anchor"]
        if not anchor.startswith("2023-"):
            continue
        learn, calibration = parent.train._split(train, "flat", window, config, train.race_date.max())
        reference = archive["fits"][anchor]
        c.require(
            learn.race_date.max() == reference["training_last"]
            and calibration.race_date.max() == reference["calibration_last"],
            "DIRT_DAY_SAMPLE_V20_TIME_FENCES",
        )
        a, b = (_select(learn.race_date, domain) for domain in DOMAINS)
        c.require(a != b and len(a) == len(b), "DIRT_DAY_SAMPLE_DISTINCT_DRAWS")
        controls[anchor] = _baseline_models(reference["files"][CONTROL], spec, pins)
        locked[anchor] = {
            "window": window, "training": _coverage(learn), "unchanged_calibration": _coverage(calibration),
            "calibration_dates": sorted(set(calibration.race_date)),
            "sample_a_dates": a, "sample_b_dates": b,
            "sample_a": _coverage(_whole(learn, a)), "sample_b": _coverage(_whole(learn, b)),
            "shared_sample_days": len(set(a) & set(b)),
        }
    c.require(set(locked) == {"2023-01-01", "2023-07-01"}, "DIRT_DAY_SAMPLE_FULL_COHORT")
    registration = c.seal(
        {
            "fixed_candidate": CANDIDATE, "reference": CONTROL,
            "hypothesis": "Day-level racing conditions are clustered. Averaging independent fits trained on two complete 80% day samples may reduce variance while anchoring the forecast to actual v20.",
            "selection": "Rank distinct pre-anchor learning dates by SHA-256(domain + ISO date), break ties by date and keep floor(4×count/5). Never split a race or date. Fixed domains are independent of any candidate outcome.",
            "sample_hash_domains": list(DOMAINS), "full_and_sample_shares": list(WEIGHTS),
            "same_features_and_objectives": True,
            "historical_input_policy": "Sampling changes only supervised training inclusion. Every legitimately available pre-race history fact remains eligible when projecting the same features. Refit category dictionaries in each training sample as the normal v20 pipeline does.",
            "evaluation_period": ["2023-01-01", "2024-01-01"],
            "evaluation_previously_used_for_other_candidates": True,
            "new_rule_selected_with_2023_outcomes": False,
            "races": sorted(set(held.race_id)), "halfyear": locked,
            "dated_v20_report_sha": archive["report_sha"], "july_v20_report_sha": fitted["report_sha"],
            "saved_morning_used": False, "same_day_market_predictors": False, "sources": dict(pins),
        }, "registration_sha",
    )
    store.write_json("registration.json", registration)
    return registration, train, held, ledger, tape, graph_plan, grade, spec, config, controls, raw, corrected, pins


def _predict(rows, choices):
    forecast = peer._predict(rows, choices)
    matrices = [forecast[[f"{arm}_{head}" for head in HEADS]].to_numpy(float) for arm in choices]
    combined = sum(weight * array for weight, array in zip(WEIGHTS, matrices, strict=True))
    names = {f"{CANDIDATE}_{head}": combined[:, idx] for idx, head in enumerate(HEADS)}
    return forecast.assign(**names)


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, train, held, ledger, tape, graph_plan, grade, spec, config, controls, recorded_raw, recorded_corrected, pins = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    full = baseline.project(peer._project_verified(train), ledger)
    target = baseline.project(peer._project_verified(held), ledger)
    receipts, parts = {}, []
    for stamp, rule in plan["halfyear"].items():
        window = rule["window"]
        learn, calibration = parent.train._split(full, "flat", window, config, full.race_date.max())
        c.require(
            _coverage(learn) == rule["training"]
            and _coverage(calibration) == rule["unchanged_calibration"]
            and sorted(set(calibration.race_date)) == rule["calibration_dates"],
            "DIRT_DAY_SAMPLE_REGISTERED_FOLD_CHANGED",
        )
        dates = (rule["sample_a_dates"], rule["sample_b_dates"])
        samples = [_whole(learn, scope) for scope in dates]
        c.require(
            all(_coverage(sample) == rule[f"sample_{name}"] for name, sample in zip("ab", samples, strict=True)),
            "DIRT_DAY_SAMPLE_REGISTERED_RACES_CHANGED",
        )
        anchor = date.fromisoformat(stamp)
        names = ("training_day_sample_a", "training_day_sample_b")
        models = {name: peer._fit_components(rows, calibration, spec, anchor, pins) for name, rows in zip(names, samples, strict=True)}
        roots = {CONTROL: controls[stamp], **models}
        rows = fitting._rows_for_fold(target, window)
        forecast = _predict(rows, roots)
        pd.testing.assert_frame_equal(forecast, _predict(rows.assign(**parent.ODDS_PROBES), roots), check_exact=True)
        cols = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
        pd.testing.assert_frame_equal(forecast[cols], fitting._rows_for_fold(recorded_raw, window)[cols], check_dtype=False, check_exact=True)
        receipts[stamp] = {name: parent._weights_files(
            store, stamp, name,
            {role: ([model], model_spec) for role, (model, model_spec) in branch.items()},
        ) for name, branch in models.items()}
        parts.append(forecast)
        print(stamp, "four whole-day sampled tree refits sealed", flush=True)
    raw = flat._order(pd.concat(parts, ignore_index=True))
    with patch.object(baseline.signed_v19, "ARMS", (CONTROL, CANDIDATE)):
        corrected, parity = baseline.signed_v19._correct(raw, tape, graph_plan, grade, pins)
    baseline._control_parity(corrected, recorded_corrected, corrected=True)
    files = {n: c.file_sha(store.write_parquet(n, frame)) for n, frame in (("raw.parquet", raw), ("corrected.parquet", corrected))}
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "tree_fits": 8, "fit_files": receipts,
        "raw": fitting.measure(raw, reference=CONTROL, arms=(CONTROL, CANDIDATE)),
        "corrected": fitting.measure(corrected, reference=CONTROL, arms=(CONTROL, CANDIDATE)),
        "stock_correction_a_a_max_abs": parity,
        "same_day_quote_mutation_bitwise": True, "saved_morning_used": False,
        "production_changed": False, "files": files,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, register_only=args.register_only), flush=True)
