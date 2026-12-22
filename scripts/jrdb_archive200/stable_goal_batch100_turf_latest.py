"""Confirm fixed turf batch survivors on 2026 without staging or publication."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy import sparse
from threadpoolctl import threadpool_limits

from . import stable_goal_batch100_turf as trial
from . import stable_turf_annual_adopted_runtime as runtime

annual, category, flat, c = trial.annual, trial.category, trial.flat, trial.c
KEYS, HEADS, LABELS = trial.KEYS, trial.HEADS, trial.LABELS
OUT = trial.OUT.with_name("stable-goal-batch100-turf-latest-20261205-v1")
YEAR, START, END = "2026", "2026-01-01", "2026-11-02"


@contextmanager
def _extended_calendar():
    years, support = annual.YEARS, annual.SUPPORT
    annual.YEARS = (*years, YEAR)
    annual.SUPPORT = (*support, YEAR)
    try:
        yield
    finally:
        annual.YEARS, annual.SUPPORT = years, support


def _prepare_native(pins):
    read, check = flat.production._doc, flat._checked_file
    old_sources = read(category.OUT / "original-sources.json", "receipt_sha", pins)
    date_stamp = max(old_sources["dates"])
    day = date.fromisoformat(date_stamp)
    receipt = old_sources["dates"][date_stamp]
    published = category.replay.replay.publisher
    original = published.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    members = category.replay.replay.REPLAY._morning_raw(original, [date_stamp])[
        date_stamp
    ]
    as_of = datetime.fromisoformat(original["days"][date_stamp]["cutoff"])
    refs = {
        kind: published.morning.reference(member) for kind, member in members.items()
    }
    c.require(
        as_of.isoformat() == receipt["as_of"]
        and refs == receipt["original_cards"]
        and "HJC" not in members,
        "TURF_BATCH_LATEST_SAVED_NATIVE_SOURCES",
    )
    factorial = read(trial.frozen.OUT / "report.json", "report_sha", pins)
    name = "saved-raw-alternatives.parquet"
    path = check(trial.frozen.OUT / name, factorial["files"][name], pins)
    known = flat._order(
        pd.read_parquet(
            path,
            columns=[*KEYS, *[f"{trial.frozen.BOTH}_{h}" for h in HEADS], "track_code"],
            filters=[("race_date", "=", date_stamp), ("track_code", "=", 1)],
        )
    )
    card = published.morning.build_features(day, members, as_of)
    kept = flat._order(
        card.loc[card.race_id.isin(known.race_id) & card.entry_status.eq("started")]
    )
    pd.testing.assert_frame_equal(kept[KEYS], known[KEYS], check_dtype=False)
    release = category.history.old.recent.backfill.RELEASE
    archive = read(release, "release_sha", pins)
    enriched, history, _, form = published._history_with_form(
        archive, release, kept, day, as_of, recover=True
    )
    c.require(history == receipt["history"], "TURF_BATCH_LATEST_SAVED_NATIVE_HISTORY")
    sizes = flat.refinement.odds.sizes_from_ids(enriched.race_id.to_numpy())
    rows = flat._order(runtime.projection._projection(enriched, sizes, form, day))
    pd.testing.assert_frame_equal(rows[KEYS], known[KEYS], check_dtype=False)
    manifest, paths = runtime.package(c.ROOT)
    for name, file in paths.items():
        check(file, manifest["files"][name], pins)
    p = runtime._forecasts(rows, sizes, paths)
    gap = annual._assert_vectors(p, annual._forecast(known, trial.frozen.BOTH))
    data = c.read(paths[runtime.CAT_FILE])
    incumbent_pl = trial.prior._project(
        rows,
        [np.asarray(w) for w in data["fit"]["weights"]],
        data["fit"]["temperatures"],
        data["features"],
        data["fit"]["encoding"],
    )
    return (
        rows,
        sizes,
        p,
        incumbent_pl,
        {
            "day": date_stamp,
            "as_of": as_of.isoformat(),
            "card_sources": refs,
            "history_refs": history,
            "turf_fields": int(len(sizes)),
            "runners": len(rows),
            "matched_deployed_raw_gap": gap,
            "reference_production_manifest_sha": manifest["release_sha"],
            "target_label_columns_read": [],
            "saved_morning_performance_evaluated": False,
        },
    )


def _native_extra(rows, index, name, spec):
    if index < 22:
        raw = trial._features(rows)[index]
        mean, sd = np.array(spec["mean"]), np.array(spec["scale"])
        scaled = np.clip((raw - mean) / np.maximum(sd, 1e-10), -8, 8)
        return sparse.csr_matrix(
            np.column_stack((np.nan_to_num(scaled), ~np.isfinite(raw)))
        )
    if index < 24:
        cross = trial._cross(rows, name).fillna(category.MISSING_CATEGORY)
        column = cross.map(spec["labels"])
        found = column.notna()
        return sparse.csr_matrix(
            (
                np.ones(int(found.sum())),
                (np.flatnonzero(found), column[found].astype(int)),
            ),
            shape=(len(rows), len(spec["labels"])),
        )
    return None


def _native_fit_proof(native, features, learner, index, name):
    rows, sizes, incumbent, incumbent_pl, evidence = native
    c.require(
        learner["registration_sha"] and learner["weights"], "TURF_BATCH_NATIVE_FIT"
    )
    parameters = [np.asarray(w) for w in learner["weights"]]

    def probabilities(inputs):
        base = category._design(inputs, features, learner["encoding"])
        variant = trial._attach(
            base, _native_extra(inputs, index, name, learner["extra_spec"])
        )
        logits = trial._offset_repr(inputs, sizes, name, parameters, variant)
        return flat.refinement._marginals(logits, sizes, learner["temperatures"])

    no_target_labels = rows.drop(
        columns=[
            "finish_order",
            "win",
            "top2",
            "top3",
            "place",
            "place_training_eligible",
        ],
        errors="ignore",
    )
    projected = probabilities(no_target_labels)
    poisoned = no_target_labels.assign(
        **trial.prior.parent.ODDS_PROBES,
        finish_order=999,
        win=True,
        top2=True,
        place=True,
    )
    np.testing.assert_array_equal(projected, probabilities(poisoned))
    candidate = incumbent + 0.25 * (projected - incumbent_pl)
    runtime.graph.native.Field(rows, incumbent).check(candidate)
    c.require(
        not np.array_equal(incumbent, candidate),
        "TURF_BATCH_NATIVE_PREDICTOR_NO_CHANGE",
    )
    return {
        **evidence,
        "same_day_jra_odds_and_target_label_poison_bitwise": True,
        "max_probability_change": float(np.max(np.abs(candidate - incumbent))),
        "candidate_probability_sha": c.digest(candidate.tolist()),
        "found_new_feature_runners": None
        if index >= 22
        else np.isfinite(trial._features(rows)[index]).sum(axis=0).astype(int).tolist(),
    }


@threadpool_limits.wrap(limits=1)
def run(output, register_only=False):
    store = ArtifactStore(output.resolve())
    pins, _, _, _, _, _, _, _, _, _, contract, paths, _, _ = trial._setup()
    read, check = flat.production._doc, flat._checked_file
    for module in (runtime, runtime.projection, runtime.graph):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    campaign = read(trial.OUT / "registration.json", "registration_sha", pins)
    existing_neural = read(category.OUT / "raw-report.json", "report_sha", pins)
    windows = [item for item in contract["windows"] if item["anchor"].startswith(YEAR)]
    known = {
        item["anchor"]: c.read(
            check(
                category.OUT / f"fits/{item['anchor']}.json",
                existing_neural["fits"][item["anchor"]]["model_sha"],
                pins,
            )
        )[trial.prior.NEURAL_ARM]
        for item in windows
    }
    c.require(len(windows) == 2, "TURF_BATCH_FULL_LATEST_SEMIANNUAL")
    with _extended_calendar():
        manifest, ancestry, stock, v13 = annual._ancestry(pins)
        matches, counts, _ = annual._frozen_inputs(pins, ancestry)
        target = annual._year(matches, YEAR)
        frozen = c.seal(
            {
                "parent_registration_sha": campaign["registration_sha"],
                "eligible_trials": "Every pre-registered turf round whose signed main report is confirmed_historical, no selection by 2026.",
                "purpose": "Two chronological refits on additional dates disjoint from 2024/25 for this recipe. 2026 truncated at the last signed correction witness, and previously used for unrelated studies.",
                "bounds": [START, END],
                "periods": windows,
                "fields": sorted(target.race_id.unique()),
                "census": counts[YEAR],
                "stock_v16_report_sha": stock["report_sha"],
                "source_pins": dict(pins),
                "publication_changed": False,
            },
            "registration_sha",
        )
        reg = store.write_json("registration.json", frozen)
        if register_only:
            return reg
        main = read(trial.OUT / "report.json", "report_sha", pins)
        candidates = main["historically_confirmed"]
        canonical = annual._public_roots(pins)
        source, history, form, cards = annual._annual_reference(
            manifest, ancestry, v13, pins
        )
    graph = source, history, form, cards, canonical
    stock_endpoint = flat._join(
        target[KEYS], annual._year(ancestry["v16"], YEAR), HEADS
    )
    canon_raw = annual._forecast(flat._join(target[KEYS], canonical[YEAR], HEADS))
    natural, fallbacks, _ = annual._inject(
        target, source[YEAR], history, form, cards, canonical[YEAR], canon_raw
    )
    c.require(
        all(not s["held_by_race"] for s in fallbacks.values()),
        "TURF_BATCH_LATEST_STOCK_FALLBACK",
    )
    gap = annual._assert_vectors(natural, annual._forecast(stock_endpoint))
    deployed_raw = annual._forecast(target, trial.frozen.BOTH)
    deployed, fallback, _ = annual._inject(
        target, source[YEAR], history, form, cards, canonical[YEAR], deployed_raw
    )
    c.require(
        all(not s["held_by_race"] for s in fallback.values()),
        "TURF_BATCH_LATEST_CONTROL_FALLBACK",
    )
    expected = annual._with_predictions(
        annual._with_predictions(
            target[[*KEYS, *LABELS]], deployed_raw, f"raw_{annual.CANDIDATE}"
        ),
        deployed,
        f"corrected_{annual.CANDIDATE}",
    )
    training = flat._order(
        pd.read_parquet(
            paths["long-rival-training.parquet"],
            filters=[("race_date", ">=", "2016-01-01"), ("track_code", "=", 1)],
        )
    )
    archive = pd.read_parquet(
        paths["turf-archive-paired-inputs.parquet"],
        filters=[("race_date", ">=", START), ("race_date", "<", END)],
    )
    folds = trial._prepare_folds(
        YEAR, target, archive, training, windows, known, contract
    )
    native = _prepare_native(pins)
    write = {}
    for num in candidates:
        index = int(num) - 1
        name, hypothesis = trial.TRIALS[index]
        registration = frozen["registration_sha"]
        prefix = f"rounds/{num}"
        fixed_result = read(trial.OUT / prefix / "report.json", "report_sha", pins)
        c.require(
            fixed_result["name"] == name
            and fixed_result["status"] == "confirmed_historical",
            "TURF_BATCH_LATEST_FROZEN_CANDIDATE",
        )
        results, fits = trial._fit_year(
            store, prefix, registration, YEAR, index, name, folds
        )
        results, metrics, affected = trial._evaluate(
            results, YEAR, target, graph, expected, probe=True
        )
        tape = store.write_parquet(f"{prefix}/historical-{YEAR}.parquet", results)
        july = check(
            store.path(f"{prefix}/2026-07-01.json"),
            fits["2026-07-01"]["model_sha"],
            pins,
        )
        technical = _native_fit_proof(
            native, contract["added_rival_features"], c.read(july), index, name
        )
        report = c.seal(
            {
                "registration_sha": registration,
                "prior_fixed_report_sha": fixed_result["report_sha"],
                "number": num,
                "name": name,
                "hypothesis": hypothesis,
                "fit": fits,
                "outcome_scores": metrics,
                "active_correction_races": affected,
                "stock_correction_AA_gap": gap,
                "native": technical,
                "historical_signs_pass": all(
                    stage["all_three"] for stage in metrics.values()
                ),
                "tape_sha": c.file_sha(tape),
                "saved_morning_evaluated_races": 0,
                "production_changed": False,
            },
            "report_sha",
        )
        write[num] = {
            "report_sha": report["report_sha"],
            "historical_signs_pass": report["historical_signs_pass"],
        }
        store.write_json(f"{prefix}/report.json", report)
        print(num, name, write[num], flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": frozen["registration_sha"],
                "reports": write,
                "scope": counts[YEAR],
                "source_pins": dict(pins),
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, args.register_only), flush=True)
