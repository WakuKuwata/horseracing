"""Run a fixed start/form candidate on alternate archived turf vintages."""

from __future__ import annotations

import argparse
import platform
from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_turf_early as early
from . import step23_market_turf as base

annual, c, flat, train = base.annual, base.c, base.flat, base.train
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
OUT = base.OUT.with_name("step23-market-turf-start-early-holdout-2022-v1")
YEAR = "2022"
BEGIN, END = "2022-01-01", "2023-01-01"
RAW_TAPE = "historical-paired-predictions.parquet"
CORRECTED_TAPE = "historical-corrected-paired-predictions.parquet"
RANKS = ("kyi_start_percentile_centered", "kyi_delay_percentile_centered")
INTERACTIONS = ("kyi_start_rank_x_prior_forward", "kyi_delay_rank_x_prior_forward")
EXTRA = (*RANKS, *INTERACTIONS)


def _label_tape(pins):
    read, table = flat.production._doc, flat.production._table
    directory = early.OUT
    report = read(directory / "report.json", "report_sha", pins)
    name = "2022-v16-analogue-predictions.parquet"
    return table(directory / name, report["files"][name], pins)


def _sources(pins):
    files, cfg, contract = base._load_source(pins)
    source = files["training_full.parquet"]
    available_through = pd.read_parquet(source, columns=["race_date"]).race_date.max()
    training = flat._order(pd.read_parquet(source, filters=[("race_date", "<", END)]))
    labels = _label_tape(pins)
    target = flat._order(
        training.loc[training.race_date.ge(BEGIN) & training.track_code.eq(1)]
    )
    pd.testing.assert_frame_equal(target[KEYS], labels[KEYS], check_dtype=False, check_exact=True)
    pd.testing.assert_series_equal(
        target.finish_order, labels.finish_order, check_dtype=False, check_exact=True
    )
    c.require(
        target.race_id.nunique() >= 1500
        and target.race_date.str[5:7].nunique() == 12
        and labels.place_training_eligible.all(),
        "STEP23_TURF_HOLDOUT_WHOLE_YEAR_LABELS",
    )
    return training, labels[[*KEYS, *LABELS]], cfg, contract, available_through


def _archived_starts(training, pins):
    original = base.start.BACKFILL.long_dataset
    inventory, receipt = original._inventory(
        c.ROOT,
        date.fromisoformat(training.race_date.min()),
        date.fromisoformat(training.race_date.max()),
    )
    pins[str(c.ROOT / receipt["path"])] = receipt["sha256"]
    pins[str(c.ROOT / "artifacts/source-exclusive180/dataset-base/qualification.final.json")] = receipt["qualification_sha256"]
    rows = training.loc[training.track_code.eq(1), KEYS]
    frames = []
    for stamp, daily in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        refs = inventory[day].get("KYI", [])
        c.require(len(refs) == 1, f"STEP23_TURF_HOLDOUT_KYI_IDENTITY {stamp}")
        ref, = refs
        member = original._member(c.ROOT, ref, day)
        frames.append(base.start._source_rows(member, set(daily.race_id)))
    return flat._order(pd.concat(frames, ignore_index=True))


def _bounded_rank(values, races):
    finite = values.where(np.isfinite(values))
    grouped = finite.groupby(races, sort=False)
    counts = grouped.transform("count")
    ranks = grouped.rank(method="average", ascending=True)
    percentile = (ranks - 1).div(counts.sub(1).where(counts.ge(4)))
    return percentile.clip(0.10, 0.90).sub(0.50)


def _add_features(training, raw):
    ranked = raw[KEYS].copy()
    for source, name in zip(base.START, RANKS, strict=True):
        ranked[name] = _bounded_rank(raw[source], raw.race_id)
    full = training.merge(ranked, on=KEYS, how="left", validate="one_to_one")
    prior = full[base.EARLY].where(full[base.EARLY].between(0, 1))
    forward = prior.rsub(0.50).clip(lower=0.0)
    for name, interaction in zip(RANKS, INTERACTIONS, strict=True):
        full[interaction] = full[name] * forward
    return flat._order(full)


def _candidate_feature_use(store, stamp):
    path = store.root / f"fits/{stamp}/candidate/candidate/stage-1.txt"
    booster = lightgbm.Booster(model_file=str(path))
    names = booster.feature_name()
    splits = booster.feature_importance(importance_type="split")
    gains = booster.feature_importance(importance_type="gain")
    return {
        name: {"splits": int(splits[names.index(name)]), "gain": float(gains[names.index(name)])}
        for name in EXTRA
    }


@threadpool_limits.wrap(limits=1)
def raw(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module.__file__).resolve()): c.file_sha(module.__file__) for module in (base, base.start, flat, train)}
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    training, labels, cfg, contract, through = _sources(pins)
    windows = [train.period(date(int(YEAR), month, 1), cfg) for month in (1, 7)]
    registration = c.seal(
        {
            "historical_year": YEAR,
            "period_inclusive_start_exclusive_end": [BEGIN, END],
            "prior_exposure": "2023 only for this revised recipe's diagnosis. STEP1 used 2022 in a separate descriptive market comparison. This 2022 holdout is not a globally unseen year.",
            "fixed_arms": {
                "control": "Existing flat small-leaves-v1, refitted January and July.",
                "candidate": "Same fit with four new numerical features; raw start/late-break estimates are excluded from the addition.",
            },
            "revision": {
                "added_columns": EXTRA,
                "kyi_raw_fields": base.start.SOURCE_COLUMNS,
                "ranks": "Within the whole signed KYI race roster, rank valid finite values ascending with average ties and normalize (rank minus 1)/(valid count minus 1), clipping to [0.10,0.90] and centering by subtracting 0.50. Missing when individual absent or valid count less than 4. Delayed-start rates preserve existing [0,100] validity bound.",
                "interactions": "Each centered rank times max(0,0.5 minus the official D-7 pre-race early fraction mean3). Missing early fraction stays missing. No class, distance, predicted-probability, market, or target-day gates.",
            },
            "windows": windows,
            "scored_strata": ["2022 overall", "2022 January vintage", "2022 July vintage"],
            "scoring": "Matched winner NLL, top2 Brier and official place Brier. Existing paired racing-day bootstrap. No subgroup tuning on this year.",
            "correction": "Use the earlier locked 2022 v16 analogue with its 2021-only late-stage fits; verify the earlier canonical witness.",
            "same_day_actual_win_place_odds_inputs": False,
            "prices": "Both arms retain the flat contract's past-race odds and JRDB reference odds.",
            "point_in_time": "Cutoffs apply to fit, calibration and prior form. Historical KYI/CHA/CYB are signed same-date archives without proof of the live edition at the decision time.",
            "runtime": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "threads": 1},
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    training = _add_features(training, _archived_starts(training, pins))
    target = flat._join(labels, training, [name for name in training if name not in {*KEYS, *LABELS}])
    evidence, scores, forecasts = {}, {}, []
    with patch.object(base, "EXTRA", EXTRA):
        for rules in windows:
            stamp = rules["anchor"]
            held = base.study._rows_for_fold(target, rules)
            frame, evidence[stamp] = base._save_fold(store, rules, cfg, contract, training, held, through)
            evidence[stamp]["candidate_feature_use"] = _candidate_feature_use(store, stamp)
            scores[stamp] = base._score(frame, "raw")
            forecasts.append(frame)
    combined = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(combined[[*KEYS, *LABELS]], labels, check_dtype=False, check_exact=True)
    scores["historical_2022"] = base._score(combined, "raw")
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "fitted_models": 2 * len(windows),
            "fits": evidence,
            "scores": scores,
            "same_day_price_and_target_outcome_mutation_bitwise": True,
            "files": {RAW_TAPE: c.file_sha(store.write_parquet(RAW_TAPE, combined))},
            "sources": pins,
            "production_changed": False,
        },
        "report_sha",
    )
    return store.write_json("raw-report.json", report)


@threadpool_limits.wrap(limits=1)
def correct_2022(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module.__file__).resolve()): c.file_sha(module.__file__) for module in (early, annual)}
    read, table = flat.production._doc, flat.production._table
    registration = read(store.root / "registration.json", "registration_sha", pins)
    raw = read(store.root / "raw-report.json", "report_sha", pins)
    c.require(
        registration["historical_year"] == "2022"
        and raw["registration_sha"] == registration["registration_sha"],
        "STEP23_TURF_HOLDOUT_CORRECTION_REGISTRATION",
    )
    result = table(store.root / RAW_TAPE, raw["files"][RAW_TAPE], pins)
    expected = _label_tape(pins)
    pd.testing.assert_frame_equal(
        result[[*KEYS, *LABELS]], expected[[*KEYS, *LABELS]], check_dtype=False, check_exact=True
    )
    manifest, signed, _, v13 = annual._ancestry(pins)
    context, graph, form, cards, parity = early._clock_analogue(manifest, signed, v13, pins)
    canonical = early._earlier_raw(pins)
    canonical_raw = annual._forecast(flat._join(result[KEYS], canonical, HEADS))
    canonical_corrected, _, _ = annual._inject(result, context, graph, form, cards, canonical, canonical_raw)
    parity["prior_2022_v16_public_analogue"] = annual._assert_vectors(
        canonical_corrected, annual._forecast(expected, f"corrected_{early.PUBLIC}")
    )
    fallback_counts = {}
    for arm in base.ARMS:
        probability = annual._forecast(result, f"raw_{arm}")
        corrected, fallback, _ = annual._inject(result, context, graph, form, cards, canonical, probability)
        c.require(all(not item["held_by_race"] for item in fallback.values()), "STEP23_TURF_HOLDOUT_CORRECTION_FALLBACK")
        result = annual._with_predictions(result, corrected, f"corrected_{arm}")
        fallback_counts[arm] = fallback
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "raw_report_sha": raw["report_sha"],
            "correction": "Prior archived v16 analogue. Signed upstream through 2022 v14 and 2021-only fitting for later stages.",
            "fixture_reproduction_max_gap": parity,
            "correction_fits_through": {
                name: context[name] for name in ("v10_v13_fit_through", "v15_fit_through", "v16_fit_through")
            },
            "correction_stages": fallback_counts,
            "scores": {stage: base._score(result, stage) for stage in ("raw", "corrected")},
            "files": {CORRECTED_TAPE: c.file_sha(store.write_parquet(CORRECTED_TAPE, result))},
            "source_pins": pins,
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
    action = {"raw": raw, "correct": correct_2022}[options.command]
    print(action(options.output), flush=True)
