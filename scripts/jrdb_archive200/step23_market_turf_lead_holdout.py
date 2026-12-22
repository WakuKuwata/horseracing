"""Run a preregistered turf lead hypothesis through the full 2024 archive."""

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

from . import ability_ablation as ability
from . import step23_market_turf_confirmation_2025 as confirm
from . import step23_market_turf_holdout as earlier

base, annual, c, flat, train = earlier.base, earlier.annual, earlier.c, earlier.flat, earlier.train
KEYS, HEADS, LABELS = earlier.KEYS, earlier.HEADS, earlier.LABELS
OUT = base.OUT.with_name("turf-lead-holdout-2024-v1")
PLAN = OUT.with_name("turf-start-retention-v1")
YEAR, BEGIN, END = "2024", "2024-01-01", "2025-01-01"
ANCHORS = ("2024-01-01", "2024-07-01")
SUPPORT = ("2022", "2023", YEAR)
REFERENCE = confirm.REFERENCE
PAST_STARTS, PAST_DAYS = 5, 540
FRONT, PROGRESSION, CONTEXT = EXTRA = (
    "prior_turf_front_retention", "prior_turf_nonfront_progression", "front_retention_times_target_start_rank",
)


def _sources(pins):
    files, config, contract = base._load_source(pins)
    source = files["training_full.parquet"]
    training = flat._order(pd.read_parquet(source, filters=[("race_date", "<", END)]))
    labels = flat._order(pd.read_parquet(
        files["historical_labels"], columns=[*KEYS, *LABELS],
        filters=[("race_date", ">=", BEGIN), ("race_date", "<", END)],
    ))
    target = flat._order(training.loc[training.race_date.ge(BEGIN) & training.track_code.eq(1)])
    pd.testing.assert_frame_equal(
        target[[*KEYS, "finish_order"]], labels[[*KEYS, "finish_order"]],
        check_dtype=False, check_exact=True,
    )
    c.require(
        labels.race_id.nunique() == 1550 and len(labels) == 20762
        and labels.race_date.str[5:7].nunique() == 12
        and labels.place_training_eligible.all(),
        "TURF_LEAD_HOLDOUT_LABEL_CENSUS",
    )
    through = pd.read_parquet(source, columns=["race_date"]).race_date.max()
    windows = [train.period(date.fromisoformat(stamp), config) for stamp in ANCHORS]
    reference = flat.production._doc(REFERENCE / "report.json", "report_sha", pins)
    return training, labels, config, contract, through, windows, reference


def _score(rows):
    panels = {"overall": rows}
    panels.update({stamp: rows.loc[rows.training_anchor.eq(stamp)] for stamp in ANCHORS})
    return {name: {stage: base._score(block, stage) for stage in ("raw", "corrected")}
            for name, block in panels.items()}


def _prior_turf_features(query, form):
    corners = ("corner_1", "corner_2", "corner_3")
    facts = form.sort_values(KEYS).reset_index(drop=True)
    c.require(not facts.duplicated(["horse_id", "race_date"]).any(), "TURF_LEAD_HOLDOUT_DUPLICATE_PAST_START")
    size = facts.groupby("race_id", sort=False).horse_id.transform("size")
    n = size.sub(1).where(size.ge(2))
    positions = facts[list(corners)].astype(float)
    first = positions.where(positions.ge(1) & positions.le(size, axis=0)).bfill(axis=1).iloc[:, 0]
    early = first.sub(1).div(n)
    finish = facts.finish_order.where(facts.abnormal_code.eq(0) & facts.finish_order.between(1, size))
    facts["seen"] = pd.to_datetime(facts.race_date)
    facts["effective_on"] = facts.seen + pd.Timedelta(days=ability.LAG)
    facts["early"], facts["gain"] = early, first.sub(finish).div(n)
    columns = ("seen", "early", "gain")
    grouped = facts.groupby("horse_id", sort=False)[list(columns)]
    previous = {}
    for index in range(PAST_STARTS):
        values = grouped.shift(index)
        previous.update({f"{name}_{index}": values[name] for name in columns})
    ledger = facts[["horse_id", "effective_on"]].assign(**previous)
    days = pd.to_datetime(query.race_date)
    starts = ability._asof(query, ledger, ["horse_id"], days)
    seen = starts[[f"seen_{i}" for i in range(PAST_STARTS)]].to_numpy(dtype="datetime64[ns]")
    when = days.to_numpy(dtype="datetime64[ns]")[:, None]
    valid_time = (seen >= when - np.timedelta64(PAST_DAYS, "D")) & (seen <= when - np.timedelta64(ability.LAG, "D"))
    early_pos = starts[[f"early_{i}" for i in range(PAST_STARTS)]].to_numpy(float, na_value=np.nan)
    gain = starts[[f"gain_{i}" for i in range(PAST_STARTS)]].to_numpy(float, na_value=np.nan)
    legitimate = valid_time & np.isfinite(gain)
    output = query[KEYS].copy()
    for name, group in ((FRONT, early_pos <= 1 / 3), (PROGRESSION, early_pos > 1 / 3)):
        mask = legitimate & group
        accum = np.where(mask, gain, 0).sum(axis=1)
        count = mask.sum(axis=1)
        output[name] = np.where(count > 0, accum / (count + 2), np.nan)
    return output


def _feature_sources(training, pins):
    directory = base.start.BACKFILL.RELEASE.parent
    manifest = flat.production._doc(directory / "manifest.json", "release_sha", pins)
    form_path = flat._checked_file(directory / "form.parquet", manifest["files"]["form.parquet"], pins)
    turf = training.loc[training.track_code.eq(1), KEYS]
    start_day = (pd.Timestamp(turf.race_date.min()) - pd.Timedelta(days=PAST_DAYS)).date().isoformat()
    form = pd.read_parquet(
        form_path, columns=[*KEYS, "finish_order", "abnormal_code", "corner_1", "corner_2", "corner_3"],
        filters=[("track_code", "=", 1), ("race_date", ">=", start_day), ("race_date", "<", END)],
    )
    return turf, form


def _add_features(training, turf, form, starts):
    history = _prior_turf_features(turf, form)
    kyi = starts[KEYS].assign(start=earlier._bounded_rank(starts.start_index, starts.race_id))
    joined = history.merge(kyi, on=KEYS, how="left", validate="one_to_one")
    joined[CONTEXT] = joined[FRONT] * (0.5 + joined.pop("start"))
    return flat._order(training.merge(joined, on=KEYS, how="left", validate="one_to_one"))


def _independent_coverage(target, pins):
    path = PLAN / "coverage-2024-independent.json"
    pins[str(path)] = c.file_sha(path)
    independent = c.read(path)
    c.require(independent["eligibility_no_target_outcomes"], "TURF_LEAD_HOLDOUT_COVERAGE_INDEPENDENCE")
    aliases = {"front": FRONT, "nonfront": PROGRESSION}
    sample = pd.DataFrame(independent["sample_ready_for_parity"]).rename(columns=aliases)
    actual = flat._join(sample[KEYS], target, list(aliases.values()))
    np.testing.assert_allclose(actual[list(aliases.values())], sample[list(aliases.values())], atol=1e-15, rtol=0, equal_nan=True)
    front, nonfront = (target[name].notna() for name in (FRONT, PROGRESSION))
    observed = {
        "front": int(front.sum()), "nonfront": int(nonfront.sum()),
        "either": int((front | nonfront).sum()), "both": int((front & nonfront).sum()),
        "horses": len(target), "races": int(target.race_id.nunique()),
    }
    c.require(observed == independent["coverage"], "TURF_LEAD_HOLDOUT_COVERAGE_PARITY")
    return {"sample_size": len(sample), "coverage": observed, "source_sha256": independent["source_sha256"]}


@threadpool_limits.wrap(limits=1)
def raw(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (ability, base, earlier, confirm, flat, train)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    path = PLAN / "protocol.json"
    pins[str(path)] = c.file_sha(path)
    plan = c.read(path)
    c.require(
        plan["evaluation"] == [BEGIN, END] and plan["refit_anchors"] == list(ANCHORS)
        and set(plan["candidate"]["new_features"]) == set(EXTRA),
        "TURF_LEAD_HOLDOUT_FROZEN_PROTOCOL",
    )
    training, labels, config, contract, through, windows, reference = _sources(pins)
    turf, form = _feature_sources(training, pins)
    registration = c.seal({
        "historical_year": YEAR,
        "period_inclusive_start_exclusive_end": [BEGIN, END],
        "prior_exposure": "2025 was the diagnostic year for this fixed recipe. 2024 previously appeared in the separate descriptive STEP1 market comparison, but this lead retention recipe had not been scored on it.",
        "control": "Fresh exact flat small-leaves-v1 Jan/Jul vintages; verify signed historical models and predictions.",
        "candidate_columns": EXTRA,
        "prior_turf": {
            "lookback_starts": PAST_STARTS, "lookback_days": PAST_DAYS, "event_lag_days": ability.LAG,
            "selection": "Up to five most recent genuine turf starts within the 540 calendar days through D-7, inclusively. Use only normal completed starts (SED abnormal_code 0) for paired gain. Invalid positions or abnormal starts still count toward the five.",
            "normalization": "Earliest valid corner among 1, 2, and 3. Official finishing rank. Both normalized as (rank-1)/(genuine SED starter count-1).",
            "subgroups": "Gain = early fraction minus finish fraction. Front early fraction <=1/3 and nonfront >1/3. Each output uses sum of gains / (valid subgroup count + 2) and remains missing if no matches.",
            "context": "Front output times (0.5 plus the existing bounded KYI start percentile in the whole KYI roster). Preserve missingness. No standalone ranks from the preceding candidate.",
        },
        "windows": windows,
        "source_scope": "Signed formal SED historical starts and historical KYI archive editions. Historical KYI and inherited CHA/CYB do not prove the live edition before a historical clock.",
        "price_scope": "Both arms retain established prior-race odds and JRDB reference odds. No same-day actual market odds added or used by the correction graph.",
        "scores": "Winner NLL, top2 and official place Brier on the same 2024 fields, paired bootstrap by racing day; no selection gates based on class or odds.",
        "correction": "Identical archived v16 upstream and chronological corrections for both variants, with signed 2024 canonical replay witness.",
        "runtime": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "threads": 1},
        "sources": pins.copy(),
    }, "registration_sha")
    store.write_json("registration.json", registration)
    enriched = _add_features(training, turf, form, earlier._archived_starts(training, pins))
    target = flat._join(labels, enriched, [name for name in enriched if name not in {*KEYS, *LABELS}])
    coverage = _independent_coverage(target, pins)
    evidence, scores, forecasts = {}, {}, []
    with patch.object(base, "EXTRA", EXTRA), patch.object(earlier, "EXTRA", EXTRA):
        for rules in windows:
            stamp = rules["anchor"]
            held = base.study._rows_for_fold(target, rules)
            frame, proof = base._save_fold(store, rules, config, contract, enriched, held, through)
            proof["control_parity"] = confirm._mirror_saved_control(store, pins, reference, stamp, held, frame)
            proof["candidate_feature_use"] = earlier._candidate_feature_use(store, stamp)
            evidence[stamp] = proof
            scores[stamp] = base._score(frame, "raw")
            forecasts.append(frame)
    paired = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(paired[[*KEYS, *LABELS]], labels, check_dtype=False, check_exact=True)
    scores["overall"] = base._score(paired, "raw")
    path = store.write_parquet(earlier.RAW_TAPE, paired)
    return store.write_json("raw-report.json", c.seal({
        "registration_sha": registration["registration_sha"], "fits": evidence, "scores": scores,
        "files": {path.name: c.file_sha(path)}, "same_day_market_and_outcome_invariance": True,
        "independent_prior_history_check": coverage,
        "source_pins": pins, "production_changed": False,
    }, "report_sha"))


@threadpool_limits.wrap(limits=1)
def correct(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module.__file__).resolve()): c.file_sha(module.__file__) for module in (annual, confirm)}
    read, table = flat.production._doc, flat.production._table
    registration = read(store.root / "registration.json", "registration_sha", pins)
    raw_report = read(store.root / "raw-report.json", "report_sha", pins)
    c.require(
        registration["historical_year"] == YEAR
        and raw_report["registration_sha"] == registration["registration_sha"],
        "TURF_LEAD_HOLDOUT_CORRECTION_REGISTRATION",
    )
    rows = table(store.root / earlier.RAW_TAPE, raw_report["files"][earlier.RAW_TAPE], pins)
    with patch.multiple(annual, YEARS=(YEAR,), SUPPORT=SUPPORT):
        manifest, ancestry, _, v13 = annual._ancestry(pins)
        context, history, form, cards = annual._annual_reference(manifest, ancestry, v13, pins)
    expected = annual._year(ancestry["v16"], YEAR)
    pd.testing.assert_frame_equal(
        annual._whole_targets(rows, expected), rows, check_dtype=False, check_exact=True
    )
    canonical = annual._public_roots(pins)[YEAR]
    reference_root = annual._forecast(flat._join(rows[KEYS], canonical, HEADS))
    source = context[YEAR]
    prior, _, _ = annual._inject(rows, source, history, form, cards, canonical, reference_root)
    parity = annual._assert_vectors(prior, annual._forecast(expected))
    stages = {}
    quote_probe = base.study.parent.ODDS_PROBES
    for arm in base.ARMS:
        probability = annual._forecast(rows, f"raw_{arm}")
        fixed, detail, _ = annual._inject(
            rows, source, history, form, cards, canonical, probability,
        )
        perturbed, _, _ = annual._inject(
            rows, {**source, "card": source["card"].assign(**quote_probe)},
            history, form, cards.assign(**quote_probe), canonical, probability,
        )
        np.testing.assert_array_equal(fixed, perturbed)
        c.require(all(not item["held_by_race"] for item in detail.values()), "TURF_LEAD_HOLDOUT_HELD_FIELD")
        rows = annual._with_predictions(rows, fixed, f"corrected_{arm}")
        stages[arm] = detail
    c.require(np.isfinite(rows.filter(regex="^corrected_").to_numpy()).all(), "TURF_LEAD_HOLDOUT_MISSING_PREDICTION")
    path = store.write_parquet(earlier.CORRECTED_TAPE, rows)
    return store.write_json("corrected-report.json", c.seal({
        "registration_sha": registration["registration_sha"],
        "raw_report_sha": raw_report["report_sha"],
        "correction_fits_through": {name: source[name] for name in ("before_v13_fit_through", "v15_fit_through", "v16_fit_through")},
        "signed_v16_fixture_max_error": parity,
        "price_mutation_bitwise": True,
        "correction_stages": stages,
        "scores": _score(rows),
        "files": {path.name: c.file_sha(path)},
        "source_pins": pins,
        "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("raw", "correct"))
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    action = {"raw": raw, "correct": correct}[options.command]
    print(action(options.output), flush=True)
