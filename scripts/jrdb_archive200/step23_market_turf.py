"""Compare one preregistered turf start/form addition off the STEP1 dates."""

from __future__ import annotations

import argparse
import platform
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import lightgbm
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_turf_v16 as annual
from . import stable_goal_availability_train as study
from . import stable_goal_dirt_kyi_start as start

c, flat, train = study.c, study.flat, study.parent.train
KEYS, HEADS, LABELS = study.KEYS, study.HEADS, study.LABELS
OUT = study.OUT.with_name("step23-market-turf-v1")
HISTORY_YEAR = "2023"
ANCHORS = ("2023-01-01", "2023-07-01", "2026-07-01")
ARMS = ("control", "candidate")
START = tuple(start.RAW)
EARLY = "form_early_pos_frac_mean3"
EXTRA = (*START, "start_relative_x_early", "delay_relative_x_early")
PRICE_AND_LABEL_PROBES = {
    **study.parent.ODDS_PROBES,
    "finish_order": 999,
    "win": True,
    "top2": True,
    "top3": True,
    "place": True,
}


def _load_source(pins):
    seal = flat.production._doc(study.OUT / "inputs.json", "inputs_sha", pins)
    files = {
        name: flat._checked_file(study.OUT / name, seal["files"][name], pins)
        for name in ("training_full.parquet", "turf_original_morning.parquet")
    }
    archive = annual.v16_base.DIRECTORY
    v16 = flat.production._doc(archive / "report.json", "report_sha", pins)
    name = "turf-archive.parquet"
    files["historical_labels"] = flat._checked_file(archive / name, v16["output_file_sha"][name], pins)
    config = train.policy()
    pins[str(train.CONFIG)] = c.file_sha(train.CONFIG)
    return files, config, train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]


def _join_starts(rows, source):
    joined = rows.merge(source[[*KEYS, *START]], on=KEYS, how="left", validate="one_to_one")
    turf = joined.track_code.eq(1)
    early = 0.5 - joined[EARLY].where(joined[EARLY].between(0, 1))
    for raw, term in zip(START, EXTRA[2:], strict=True):
        joined[raw] = joined[raw].where(turf)
        median = joined.groupby("race_id", sort=False)[raw].transform("median")
        joined[term] = (joined[raw] - median) * early
    return flat._order(joined)


def _read_starts(training, morning, pins):
    backfill = start.BACKFILL
    original = backfill.long_dataset
    inventory, receipt = original._inventory(
        c.ROOT, date.fromisoformat(training.race_date.min()), date(2026, 6, 23)
    )
    pins[str(c.ROOT / receipt["path"])] = receipt["sha256"]
    pins[str(c.ROOT / "artifacts/source-exclusive180/dataset-base/qualification.final.json")] = receipt["qualification_sha256"]
    approved = training.loc[training.track_code.eq(1), KEYS]
    history, captured = [], []
    for stamp, rows in approved.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        refs = inventory[day].get("KYI", [])
        c.require(len(refs) == 1, f"STEP23_TURF_AMBIGUOUS_KYI {stamp}")
        ref, = refs
        member = original._member(c.ROOT, ref, day)
        history.append(start._source_rows(member, set(rows.race_id)))
    historical = pd.concat(history, ignore_index=True)
    manifest = backfill.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    members = backfill.native._morning_raw(manifest, sorted(morning.race_date.unique()))
    morning_details = {}
    for stamp, rows in morning.groupby("race_date", sort=True):
        member = members[stamp]["KYI"]
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        c.require(backfill.morning.available(member) <= cutoff, "STEP23_TURF_KYI_LATE")
        captured.append(start._source_rows(member, set(rows.race_id)))
        morning_details[stamp] = {
            "cutoff": cutoff.isoformat(),
            "source": backfill.morning.reference(member),
        }
    return historical, pd.concat(captured, ignore_index=True), morning_details


def _counts(rows):
    return {
        "races": int(rows.race_id.nunique()),
        "days": int(rows.race_date.nunique()),
        "runners": len(rows),
        "first_day": str(rows.race_date.min()),
        "last_day": str(rows.race_date.max()),
        "official_place_scored_runners": (
            int(rows.place_training_eligible.sum()) if "place_training_eligible" in rows else None
        ),
        "extra_present_runners": {name: int(rows[name].notna().sum()) for name in EXTRA},
    }


def _save_fold(store, rules, config, contract, training, held, through):
    stamp = rules["anchor"]
    learn, tune = train._split(training, "flat", rules, config, through)
    result = held[[*KEYS, *LABELS]].assign(training_anchor=stamp)
    files = {}
    for arm, columns in zip(ARMS, ([], EXTRA), strict=True):
        numeric = [*contract["numeric"], *columns]
        folder = store.root / f"fits/{stamp}/{arm}/{arm}"
        spec_path, model_path = folder / "model-inputs.json", folder / "stage-1.txt"
        print(stamp, arm, f"train={len(learn)}, tune={len(tune)}, held={len(held)}", flush=True)
        if spec_path.exists() and model_path.exists():
            spec = c.read(spec_path)
            model = lightgbm.Booster(model_file=str(model_path))
            c.require(
                spec["numeric"] == numeric
                and spec["categorical"] == contract["categorical"]
                and model.current_iteration() == contract["recipe"]["trees"],
                "STEP23_TURF_FROZEN_FIT_IDENTITY",
            )
            files.update({str(path.relative_to(store.root)): c.file_sha(path) for path in (spec_path, model_path)})
        else:
            model, spec = train._fit_flat(learn, tune, {**contract, "numeric": numeric}, date.fromisoformat(stamp))
            files.update(study.parent._weights_files(store, stamp, arm, {arm: ([model], spec)}))
        predictions = flat._predict(model, held, spec)
        poisoned = flat._predict(model, held.assign(**PRICE_AND_LABEL_PROBES), spec)
        pd.testing.assert_frame_equal(predictions, poisoned, check_exact=True)
        pd.testing.assert_frame_equal(result[KEYS], predictions[KEYS], check_exact=True)
        result = result.assign(**{f"raw_{arm}_{head}": predictions[head] for head in HEADS})
    fitting = {name: _counts(rows) for name, rows in (("fit", learn), ("calibration", tune), ("target", held))}
    fitting["files"] = files
    return result, fitting


def _score(rows, stage):
    aliases = {f"{stage}_{arm}_{head}": f"{arm}_{head}" for arm in ARMS for head in HEADS}
    return study.measure(rows.rename(columns=aliases), arms=ARMS, reference="control")


@threadpool_limits.wrap(limits=1)
def raw(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module.__file__).resolve()): c.file_sha(module.__file__) for module in (study, start, train, flat)}
    implementation = str(Path(__file__).resolve())
    pins[implementation] = c.file_sha(__file__)
    files, config, contract = _load_source(pins)
    windows = [train.period(date.fromisoformat(anchor), config) for anchor in ANCHORS]
    plan = c.seal(
        {
            "historical_evaluation": {"from": "2023-01-01", "through": "2023-12-31"},
            "saved_morning_evaluation": "all signed turf morning rows from November 2026 in input seal",
            "step1_years_not_evaluated": [2022, 2024, 2025],
            "windows": windows,
            "hypothesis": "Runners with similar early position form can compete for position differently when KYI anticipates a good or late start.",
            "control": "same Jan/Jul flat small-leaves-v1 recipe and feature contract, fresh fit on existing signed availability training_full",
            "candidate": {
                "columns": EXTRA,
                "raw_fields": start.SOURCE_COLUMNS,
                "interactions": "(raw KYI value - within designated roster median) * (0.5 - D-7 formal SED prior early fraction mean3)",
                "missing_policy": "preserve missing; entire addition missing on dirt training rows",
            },
            "metrics": ["winner_nll", "top2_brier", "official_place_brier"],
            "scores": "paired same-field scores with the established day cluster bootstrap; no feature selection",
            "annual_correction": "same archival turf-v16 graph and preceding-year coefficient cutoffs for both 2023 arms where complete coverage permits",
            "inherited_price_features": "prior-run odds and JRDB reference odds already present in the flat contract. No target race actual market odds.",
            "historical_labels": "signed archival v16 turf tape's official runner labels joined by all four keys with exact finish-order parity",
            "same_day_win_place_odds_inputs": False,
            "historical_snapshot_limit": "KYI/CHA/CYB archives are reconstructed variants. They authenticate bytes, not an original historical morning or T15 release timestamp. Prior SED form uses D-7/event time; by-fold outcome cutoff uses anchor minus 8 days.",
            "runtime": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "threads": 1},
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    registration_path = store.root / "registration.json"
    if registration_path.exists():
        frozen = flat.production._doc(registration_path, "registration_sha", {})
        equivalent = {**plan, "sources": {**plan["sources"], implementation: frozen["sources"][implementation]}}
        equivalent.pop("registration_sha")
        c.require(
            c.seal(equivalent, "registration_sha")["registration_sha"] == frozen["registration_sha"],
            "STEP23_TURF_PREREGISTRATION_CHANGED",
        )
        plan = frozen
    else:
        store.write_json("registration.json", plan)
    through = pd.read_parquet(files["training_full.parquet"], columns=["race_date"]).race_date.max()
    training = pd.read_parquet(files["training_full.parquet"], filters=[("race_date", "<=", windows[-1]["results_through"])])
    morning = pd.read_parquet(files["turf_original_morning.parquet"])
    history, captured, morning_details = _read_starts(training, morning, pins)
    training, morning = _join_starts(training, history), _join_starts(morning, captured)
    targets = training.loc[training.race_date.str.startswith(HISTORY_YEAR) & training.track_code.eq(1)]
    c.require(targets.race_id.nunique() > 1400, "STEP23_TURF_FULL_YEAR_TARGET_MISSING")
    labels = pd.read_parquet(
        files["historical_labels"], columns=[*KEYS, *LABELS],
        filters=[("race_date", ">=", windows[0]["anchor"]), ("race_date", "<", windows[1]["next_anchor"])],
    )
    target_order = targets[[*KEYS, "finish_order"]].reset_index(drop=True)
    targets = flat._order(flat._join(targets.drop(columns="finish_order"), labels, LABELS))
    pd.testing.assert_frame_equal(target_order, targets[[*KEYS, "finish_order"]], check_dtype=False)
    for rows in (targets, morning):
        c.require(rows[list(START)].notna().any(axis=1).mean() > 0.5, "STEP23_TURF_MISSING_START_FIELDS")
    blocks, folds = {}, {}
    for rules in windows[:2]:
        stamp = rules["anchor"]
        held = study._rows_for_fold(targets, rules)
        blocks[stamp], folds[stamp] = _save_fold(store, rules, config, contract, training, held, through)
    history_result = flat._order(pd.concat([blocks[stamp] for stamp in ANCHORS[:2]], ignore_index=True))
    pd.testing.assert_frame_equal(history_result[KEYS], flat._order(targets)[KEYS], check_exact=True)
    historical_name = "historical-paired-predictions.parquet"
    historical_sha = c.file_sha(store.write_parquet(historical_name, history_result))
    saved_rules = windows[-1]
    held = study._rows_for_fold(morning, saved_rules)
    saved, folds[ANCHORS[-1]] = _save_fold(store, saved_rules, config, contract, training, held, through)
    blocks[ANCHORS[-1]] = saved
    morning_name = "saved-morning-paired-predictions.parquet"
    result = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "fitted_models": len(windows) * len(ARMS),
            "fits": folds,
            "scores": {"historical_2023": _score(history_result, "raw"), **{stamp: _score(frame, "raw") for stamp, frame in blocks.items()}},
            "saved_morning_known_cutoff": morning_details,
            "same_day_price_and_target_outcome_mutation_bitwise": True,
            "files": {historical_name: historical_sha, morning_name: c.file_sha(store.write_parquet(morning_name, saved))},
            "training_source_coverage_through": through,
            "sources": pins,
            "production_changed": False,
        },
        "report_sha",
    )
    return store.write_json("raw-report.json", result)


@threadpool_limits.wrap(limits=1)
def correct(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(annual.__file__).resolve()): c.file_sha(annual.__file__)}
    read, table = flat.production._doc, flat.production._table
    raw_report = read(store.root / "raw-report.json", "report_sha", pins)
    reg = read(store.root / "registration.json", "registration_sha", pins)
    c.require(raw_report["registration_sha"] == reg["registration_sha"], "STEP23_TURF_REGISTRATION_MISMATCH")
    name = "historical-paired-predictions.parquet"
    full = table(store.root / name, raw_report["files"][name], pins)
    with patch.multiple(annual, YEARS=(HISTORY_YEAR,), SUPPORT=("2022", HISTORY_YEAR)):
        manifest, ancestors, _, v13 = annual._ancestry(pins)
        sources, histories, form, cards = annual._annual_reference(manifest, ancestors, v13, pins)
    public = annual._public_roots(pins)[HISTORY_YEAR]
    canonical = annual._year(ancestors["v16"], HISTORY_YEAR)
    target = annual._whole_targets(full, canonical)
    c.require(target.race_id.nunique() > 1000, "STEP23_TURF_CORRECTED_COVERAGE")
    source = sources[HISTORY_YEAR]
    stages = {}
    for arm in ARMS:
        probability = annual._forecast(target, f"raw_{arm}")
        fixed, fallback, _ = annual._inject(target, source, histories, form, cards, public, probability)
        c.require(all(not value["held_by_race"] for value in fallback.values()), "STEP23_TURF_CORRECTION_FALLBACK")
        target = annual._with_predictions(target, fixed, f"corrected_{arm}")
        stages[arm] = fallback
    fixed_name = "historical-corrected-paired-predictions.parquet"
    report = c.seal(
        {
            "registration_sha": reg["registration_sha"],
            "raw_report_sha": raw_report["report_sha"],
            "correction": "the same archival v16 graph, annual coefficients and fixed companion models for both arms; newer current production branches were not reconstructed",
            "correction_fits_through": {name: source[name] for name in ("before_v13_fit_through", "v15_fit_through", "v16_fit_through")},
            "canonical_witness_max_gap": {name: value for name, value in source.items() if name.endswith("witness_max_gap")},
            "raw_population": int(full.race_id.nunique()),
            "raw_on_correction_intersection": _score(target, "raw"),
            "corrected": _score(target, "corrected"),
            "correction_stages": stages,
            "files": {fixed_name: c.file_sha(store.write_parquet(fixed_name, target))},
            "sources": pins,
            "production_changed": False,
        },
        "report_sha",
    )
    return store.write_json("corrected-report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("raw", "correct"))
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    action = {"raw": raw, "correct": correct}[options.command]
    print(action(options.output), flush=True)
