"""Fixed high-hit intersections of saved annual calibrated q/ens probabilities; no fitting."""
# ruff: noqa: E402 -- thread limits must precede numerical imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OLD_OUT = ROOT / "artifacts/roi_comprehensive_20261005/calibration_roi"
SOURCE = OLD_OUT / "predictions.parquet"
RECIPES = OLD_OUT / "recipes.json"
OLD_FREEZE = OLD_OUT / "freeze.json"
OLD_VERIFY = OLD_OUT / "verification.json"
OLD_PROTOCOL_COPY = OLD_OUT / "protocol_frozen.md"
OLD_PROTOCOL = ROOT / "docs/roi-comprehensive-review-20261005/calibration-roi.md"
OLD_SOURCE = ROOT / "scripts/roi_explore/comprehensive_20261005/calibration_roi.py"
RAW_ROWS = ROOT / "artifacts/roi_strict2007_20260930/input/rows.parquet"
BASE_METRICS = ROOT / "scripts/roi_explore/highhit_20261107/metrics.py"
SPEC = importlib.util.spec_from_file_location("highhit_calibrated_market_base", BASE_METRICS)
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)

MODEL = "calibrated_q_ens"
P_THRESHOLDS = (.2, .3, .4)
EV_THRESHOLDS = (1., 1.1, 1.2)
BOOTSTRAP = {"b": 20000, "seed": 20261107, "alpha": .05 / 27}
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
PRICE_BASIS = "saved completed-race closing win odds proxy; not a contemporaneous executable quote"
SOURCE_COLUMNS = [*KEYS, "horse_number", "race_date", "year", "odds", "q", "won", "race_ok", "dead_heat", "p_ens", "p_calibrated_q_ens"]
RAW_COLUMNS = [*KEYS, "horse_number", "race_date", "year", "field_size", "odds", "q", "won", "race_ok", "dead_heat"]


def seed_paths():
    for seed in range(1, 16):
        tag = ("armC_binary_drop-sameday+weightlive_from2007_ens15" if seed == 1 else
               f"armC_binary_seed{seed}_drop-sameday+weightlive_from2007_ens15")
        yield ROOT / "artifacts/roi_explore/results" / tag / "predictions.parquet"


def verify_old_lineage(freeze, verification):
    """Only the documented report append may differ; no old scientific source is executed."""
    required_true = ["all_frozen_hashes_unchanged", "frozen_protocol_identical_to_original_before_results_append",
                     "residual_all_clipping_inactive", "underround_original_results_reproduced"]
    if any(verification.get(key) is not True for key in required_true):
        raise ValueError("Original independent verification is incomplete")
    if (freeze["years"] != list(range(2013, 2027))
            or verification["annual_previous_year_only_recipes_checked"] != 14
            or verification["probability_sum_max_absolute_error"] > 1e-12):
        raise ValueError("Original year/probability verification differs")
    exceptions = []
    for name, expected in freeze["input_sha256"].items():
        path = ROOT/name
        if base.sha(path) == expected:
            continue
        if (path != OLD_PROTOCOL or base.sha(OLD_PROTOCOL_COPY) != expected
                or not path.read_bytes().startswith(OLD_PROTOCOL_COPY.read_bytes())):
            raise ValueError(f"Original frozen dependency changed: {name}")
        exceptions.append({"path": name, "exception": "documented original-protocol-prefix plus results appendix",
                           "original_copy_sha256": expected, "current_sha256": base.sha(path)})
    if str(OLD_SOURCE.relative_to(ROOT)) not in freeze["input_sha256"]:
        raise ValueError("Original coefficient source is not frozen")
    return {"original_dependencies": len(freeze["input_sha256"]), "verified": True,
            "document_append_exceptions": exceptions, "old_source_executed": False}


def verify_ensemble(source, seed_frames):
    """Reconstruct raw p_ens using original EV-first accumulation, with all horses retained."""
    frame = source.sort_values(ORDER).reset_index(drop=True)
    total_ev = np.zeros(len(frame))
    count = 0
    expected_keys = set(map(tuple, frame[KEYS].to_numpy()))
    for values in seed_frames:
        if not {*KEYS, "odds", "pred"}.issubset(values.columns):
            raise ValueError("Original seed is missing values")
        values = values.loc[values.race_id.isin(frame.race_id), [*KEYS, "odds", "pred"]]
        if (len(values) != len(frame) or values.duplicated(KEYS).any()
                or set(map(tuple, values[KEYS].to_numpy())) != expected_keys):
            raise ValueError("Original seed field differs")
        aligned = frame[KEYS].merge(values, on=KEYS, how="left", validate="one_to_one", sort=False)
        if (not np.isfinite(aligned[["odds", "pred"]].to_numpy(float)).all()
                or not np.allclose(aligned.odds.to_numpy(float), frame.odds.to_numpy(float), rtol=0, atol=1e-9)):
            raise ValueError("Original seed prices/predictions differ")
        total_ev += (1+aligned.pred.to_numpy(float)/100)/15
        count += 1
    if count != 15:
        raise ValueError("Exactly 15 original seed predictions are required")
    rebuilt = total_ev/frame.odds.to_numpy(float)
    error = float(np.max(np.abs(rebuilt-frame.p_ens.to_numpy(float))))
    if error > 1e-12:
        raise ValueError("Raw ensemble probabilities do not reproduce")
    return {"seeds": count, "rows": len(frame), "races": int(frame.race_id.nunique()),
            "maximum_absolute_error": error, "raw_sum_one_required": False,
            "formula": "sum_seed((1+pred_percent/100)/15) / saved_odds"}



KNOWN_BAD_RACE = "202504040407"
KNOWN_BAD_DATE = "2025-10-26"
KNOWN_BAD_FIELD = frozenset({
    ("2022110125", 1), ("2022105399", 2), ("2022103263", 3), ("2021106829", 4),
    ("2022106792", 5), ("2022100094", 6), ("2022105322", 7), ("2020101029", 8),
    ("2021106561", 9), ("2021104860", 10), ("2022105868", 11), ("2022100068", 12),
    ("2021102283", 13), ("2022105984", 14), ("2022106098", 15), ("nk:2022106098", 15),
})


def known_bad_identity_matches(frame):
    """Permit only this exact historical identity for provenance reconstruction, never scoring."""
    bad = frame.loc[frame.race_id.eq(KNOWN_BAD_RACE)]
    observed = frozenset(zip(bad.horse_id.astype(str), bad.horse_number.to_numpy(), strict=True))
    return (len(bad) == 16 and bad.horse_id.nunique() == 16
            and bad.race_date.astype(str).eq(KNOWN_BAD_DATE).all() and observed == KNOWN_BAD_FIELD)


def unexpected_duplicate_numbers(frame):
    duplicates = frame.loc[frame.duplicated(["race_id", "horse_number"], keep=False)]
    if duplicates.empty:
        return False
    return set(duplicates.race_id) != {KNOWN_BAD_RACE} or not known_bad_identity_matches(frame)


def exclude_invalid_identity_race(frame):
    """Exclude all 16 rows only after original recipes and probabilities have been verified."""
    if not known_bad_identity_matches(frame) or unexpected_duplicate_numbers(frame):
        raise ValueError("Known identity exclusion differs from the independently diagnosed original race")
    clean = frame.loc[~frame.race_id.eq(KNOWN_BAD_RACE)].copy().reset_index(drop=True)
    if (clean.empty or clean.duplicated(KEYS).any()
            or clean.duplicated(["race_id", "horse_number"]).any()
            or not clean.groupby("race_id").size().eq(clean.groupby("race_id").n.first()).all()):
        raise ValueError("Identity-clean evaluation is not a complete unique field")
    quality = {"original_rows": len(frame), "original_races": int(frame.race_id.nunique()),
               "excluded_race_ids": [KNOWN_BAD_RACE], "excluded_rows": 16,
               "reason": "one race-local horse number represented by raw and nk-prefixed IDs",
               "evaluation_rows": len(clean), "evaluation_races": int(clean.race_id.nunique()),
               "known_aliases_merged": False, "all_original_provenance_checks_precede_exclusion": True,
               "alloriginal_sensitivity_scope": "all original races after whole-race identity exclusion",
               "original_2026_coefficient_training_contains_excluded_race": True,
               "training_caveat": "Original 2026 coefficients retain this 2025 race; probabilities and coefficients are not repaired or refitted."}
    return clean, quality


def prepare(source, recipes, raw_rows):
    if source.empty or not set(SOURCE_COLUMNS).issubset(source.columns):
        raise ValueError("Missing saved calibrated-market columns")
    frame = source[SOURCE_COLUMNS].copy()
    frame.race_date = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    if (frame.duplicated(KEYS).any() or unexpected_duplicate_numbers(frame)
            or frame[SOURCE_COLUMNS].isna().any().any()
            or not frame.race_id.astype(str).str.fullmatch(r"\d{12}").all()):
        raise ValueError("Invalid saved started identity")
    dates = pd.to_datetime(frame.race_date)
    if (not dates.between("2013-01-01", "2026-06-26").all()
            or not np.array_equal(dates.dt.year.to_numpy(), frame.year.to_numpy())):
        raise ValueError("Saved evaluation date/year differs")
    if not frame.won.isin([False, True, 0, 1]).all() or not frame.groupby("race_id").won.sum().eq(1).all():
        raise ValueError("Saved winner labels incomplete or tied")
    if (frame.groupby("race_id").race_date.nunique().ne(1).any()
            or frame.groupby("race_id").year.nunique().ne(1).any()):
        raise ValueError("Saved race date/year varies within field")
    if not frame.race_ok.all() or frame.dead_heat.any():
        raise ValueError("Saved race eligibility differs")
    if not np.isfinite(frame[["odds", "q", "p_ens", "p_calibrated_q_ens"]].to_numpy(float)).all():
        raise ValueError("Nonfinite saved price/probability")
    if ((frame.odds < 1).any() or (frame[["q", "p_ens", "p_calibrated_q_ens"]] <= 0).any().any()
            or (frame[["q", "p_calibrated_q_ens"]] > 1).any().any()
            or not np.allclose(frame.odds.to_numpy(float)*100, np.round(frame.odds.to_numpy(float)*100), rtol=0, atol=1e-6)):
        raise ValueError("Invalid saved price/probability domain")
    raw = raw_rows[RAW_COLUMNS].copy()
    raw.race_date = pd.to_datetime(raw.race_date).dt.strftime("%Y-%m-%d")
    selected_raw = raw.loc[raw.race_id.isin(frame.race_id)]
    if (selected_raw.duplicated(KEYS).any() or len(selected_raw) != len(frame)
            or set(map(tuple, selected_raw[KEYS].to_numpy())) != set(map(tuple, frame[KEYS].to_numpy()))):
        raise ValueError("Original whole field differs")
    joined = frame.merge(selected_raw, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_raw"))
    for column in ("horse_number", "race_date", "year", "odds", "q", "won", "race_ok", "dead_heat"):
        if not np.array_equal(joined[column].to_numpy(), joined[f"{column}_raw"].to_numpy()):
            raise ValueError(f"Original identity/teacher/price differs: {column}")
    sizes = joined.groupby("race_id").horse_id.transform("size")
    if not joined.field_size.eq(sizes).all():
        raise ValueError("Original started count differs")
    frame["n"] = frame.race_id.map(sizes.groupby(joined.race_id).first())
    frame = frame.sort_values(ORDER).reset_index(drop=True)
    for column in ("q", "p_calibrated_q_ens"):
        if not np.allclose(frame.groupby("race_id")[column].sum().to_numpy(), 1, rtol=0, atol=1e-10):
            raise ValueError("Normalized saved probability does not sum to one")
    inverse = 1/frame.odds.to_numpy(float)
    overround = pd.Series(inverse).groupby(frame.race_id).transform("sum").to_numpy(float)
    if not np.allclose(frame.q.to_numpy(float), inverse/overround, rtol=0, atol=1e-12):
        raise ValueError("Saved normalized inverse-price q differs")
    history = raw.loc[raw.year.ge(2010) & raw.race_date.le("2026-06-26") & raw.race_ok & ~raw.dead_heat]
    reconstruction = {}
    if set(recipes) != set(frame.year.astype(str)):
        raise ValueError("Recipe and application years differ")
    for year, part in frame.groupby("year", sort=True):
        recipe = recipes[str(int(year))]
        train = history.loc[history.year.lt(year)]
        if (recipe["training_max"] >= f"{int(year)}-01-01" or recipe["training_min"] > recipe["training_max"]
                or train.empty or recipe["training_min"] != train.race_date.min()
                or recipe["training_max"] != train.race_date.max()
                or recipe["training_races"] != train.race_id.nunique() or recipe["training_horses"] != len(train)):
            raise ValueError("Original training dates/counts differ or use future data")
        if (recipe["application_min"] != part.race_date.min() or recipe["application_max"] != part.race_date.max()
                or recipe["application_races"] != part.race_id.nunique()):
            raise ValueError("Original application population differs")
        fit = recipe["fits"][MODEL]
        coef = np.asarray(fit["coefficients"], dtype=float)
        if fit.get("success") is not True or coef.shape != (2,) or not np.isfinite(coef).all() or (coef < 0).any() or (coef > 5).any():
            raise ValueError("Original annual fit failed or has invalid coefficients")
        scores = np.log(part[["q", "p_ens"]].to_numpy(float)) @ coef
        scores = pd.Series(scores, index=part.index)
        exp = np.exp(scores-scores.groupby(part.race_id).transform("max"))
        p = exp/exp.groupby(part.race_id).transform("sum")
        error = float(np.max(np.abs(p.to_numpy()-part.p_calibrated_q_ens.to_numpy(float))))
        if error > 1e-12:
            raise ValueError("Original calibrated probability does not reproduce")
        reconstruction[str(int(year))] = {"maximum_absolute_error": error, "training_min": recipe["training_min"],
                                         "training_max": recipe["training_max"], "fit_success": True,
                                         "training_races": recipe["training_races"], "training_horses": recipe["training_horses"],
                                         "application_races": recipe["application_races"]}
    frame = frame.rename(columns={"odds": "closing_win_odds", "won": "y_win"})
    frame["y_win"] = frame.y_win.astype(int)
    frame["market_overround"], frame["price_consistent"] = overround, overround >= 1.
    frame["price_anomaly"] = ~frame.price_consistent
    frame["win_return_yen"] = np.round(frame.closing_win_odds.to_numpy(float)*100)*frame.y_win.to_numpy(int)
    frame[f"ev_{MODEL}"] = frame[f"p_{MODEL}"]*frame.closing_win_odds
    frame["price_basis"] = PRICE_BASIS
    return frame, reconstruction


def selectors():
    for probability in P_THRESHOLDS:
        for ev in EV_THRESHOLDS:
            yield f"{MODEL}__win_ge_{round(probability*100):03d}__ev_ge_{round(ev*100):03d}", probability, ev


def select_bets(frame, cohort):
    rows = []
    for name, probability, ev in selectors():
        selected = frame.loc[frame[f"p_{MODEL}"].ge(probability) & frame[f"ev_{MODEL}"].ge(ev)]
        bets = selected[ORDER + ["horse_id", "n", "closing_win_odds", "market_overround"]].copy()
        bets["policy"], bets["model"], bets["cohort"] = name, MODEL, cohort
        bets["probability_threshold"], bets["ev_threshold"] = probability, ev
        bets["p"], bets["ev"] = selected[f"p_{MODEL}"].to_numpy(float), selected[f"ev_{MODEL}"].to_numpy(float)
        bets["hit"], bets["stake_yen"] = selected.y_win.to_numpy(int), 100
        bets["return_yen"] = selected.win_return_yen.to_numpy(float)
        rows.append(bets)
    return pd.concat(rows, ignore_index=True).sort_values(["policy"]+ORDER).reset_index(drop=True)


def quality(frame):
    if frame.empty:
        return {"n": 0, "races": 0, "days": 0, "mean_p": None, "hit_rate": None,
                "binary_logloss": None, "brier": None, "ece_20_equal_width": None}
    p, y = frame[f"p_{MODEL}"].to_numpy(float), frame.y_win.to_numpy(float)
    c = np.clip(p, 1e-15, 1-1e-15)
    bins = np.minimum((p*20).astype(int), 19)
    return {"n": len(frame), "races": int(frame.race_id.nunique()), "days": int(frame.race_date.nunique()),
            "mean_p": float(p.mean()), "hit_rate": float(y.mean()),
            "binary_logloss": float(-(y*np.log(c)+(1-y)*np.log1p(-c)).mean()),
            "brier": float(np.square(p-y).mean()), "ece_20_equal_width": float(np.abs(np.bincount(bins, weights=y-p, minlength=20)).sum()/len(frame))}


def period_masks(frame):
    yield "all", np.ones(len(frame), dtype=bool)
    yield "early_2013_2024", frame.race_date.lt("2025-01-01").to_numpy()
    yield "recent_2025_2026", frame.race_date.ge("2025-01-01").to_numpy()


def gate(full, recent):
    def points(row):
        return {"roi_point_gt_one": row["roi"] is not None and row["roi"] > 1,
                "n_at_least_300": row["n"] >= 300, "purchase_days_at_least_50": row["days"] >= 50,
                "race_coverage_at_least_10pct": row["race_coverage"] is not None and row["race_coverage"] >= .1,
                "observed_hit_rate_at_least_20pct": row["hit_rate"] is not None and row["hit_rate"] >= .2}
    whole, later = points(full), points(recent)
    ci = full["intervals"]["roi"]["ci"]
    whole["multiplicity_roi_lower_gt_one"] = ci is not None and ci[0] > 1
    return {"all_period": whole, "recent_period": later,
            "historical_candidate": all(whole.values()) and all(later.values()),
            "can_adopt": False, "eligible_for_verdict": False}


def evaluate(frame, b=20000, seed=20261107, alpha=.05/27):
    cohorts = {"priceconsistent": frame.loc[frame.price_consistent].copy(), "alloriginal": frame.copy()}
    summaries, all_bets, daily_rows, periods, annual, decisions = {}, [], [], [], [], []
    for cohort, universe in cohorts.items():
        inferential = cohort == "priceconsistent"
        if universe.empty:
            raise ValueError("Price-consistent population is empty")
        bets = select_bets(universe, cohort)
        all_bets.append(bets)
        days = sorted(universe.race_date.unique())
        weights = base.draws(days, b, seed) if inferential else None
        rows = []
        for name, probability, ev in selectors():
            selected = bets.loc[bets.policy.eq(name)]
            row = {"policy": name, "model": MODEL, "probability_threshold": probability, "ev_threshold": ev,
                   "cohort": cohort, "can_support": inferential, **base.account(selected, universe)}
            daily = selected.assign(count=1, p_sum=selected.p, gap_sum=selected.hit-selected.p)
            columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
            matrix = base.daily_matrix(daily, days, columns)
            daily_rows += [{"cohort": cohort, "policy": name, "race_date": str(day),
                            **dict(zip(columns, values.tolist(), strict=True))}
                           for day, values in zip(days, matrix, strict=True)]
            row["intervals"] = None
            if inferential:
                count, hit, _, gap, returns = (weights @ matrix).T
                row["intervals"] = {"roi": base.ratio_ci(returns, count*100, alpha),
                                    "hit_rate": base.ratio_ci(hit, count, alpha), "gap": base.ratio_ci(gap, count, alpha)}
            rows.append(row)
            recent = None
            for period, mask in period_masks(universe):
                sub = universe.loc[mask]
                part = selected.loc[selected.race_id.isin(sub.race_id)]
                value = {"cohort": cohort, "policy": name, "model": MODEL, "period": period, **base.account(part, sub)}
                periods.append(value)
                if period == "recent_2025_2026":
                    recent = value
            if inferential:
                decisions.append({"policy": name, "model": MODEL, **gate(row, recent)})
            for year in sorted(universe.race_date.str[:4].unique()):
                sub = universe.loc[universe.race_date.str.startswith(year)]
                part = selected.loc[selected.race_date.str.startswith(year)]
                annual.append({"cohort": cohort, "policy": name, "model": MODEL, "year": int(year), **base.account(part, sub)})
        summaries[cohort] = {"rows": len(universe), "races": int(universe.race_id.nunique()), "days": len(days),
                             "from": str(universe.race_date.min()), "to": str(universe.race_date.max()),
                             "calibration": {MODEL: quality(universe)},
                             "period_quality": [{"period": period, "models": {MODEL: quality(universe.loc[mask])}}
                                                for period, mask in period_masks(universe)],
                             "policies": rows, "can_support": inferential}
    summary = {"scope": "Previously observed annual historical OOS sensitivity, not untouched confirmation or a causal model improvement",
               "price_basis": PRICE_BASIS, "models": [MODEL],
               "bootstrap": {"b": b, "seed": seed, "alpha": alpha, "family": "9 fixed policies x ROI/hit_rate/calibration_gap = 27",
                             "sampling": "all common price-consistent race days; synchronized multinomial counts"},
               "cohorts": summaries, "price_rule": "sum(1/odds)>=1 main; original population sensitivity only",
               "new_model_fits": 0, "new_calibrator_fits": 0, "can_adopt": False, "eligible_for_verdict": False,
               "ordering": ORDER, "ordering_caveat": "Within-day race_id order is not verified post-time order"}
    decision = {"status": "PASS", "cells": decisions,
                "any_historical_candidate": any(row["historical_candidate"] for row in decisions),
                "can_adopt": False, "eligible_for_verdict": False,
                "frequency_gate": "provisional >=10% races and >=20% actual hits, not a power guarantee",
                "recent_period_caveat": "2025-2026 was already observed, not an untouched holdout"}
    return summary, pd.concat(all_bets, ignore_index=True), pd.DataFrame(daily_rows), periods, annual, decision


def verify_protocol(protocol):
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Bootstrap differs from fixed 20000 / 20261107 / 27-family settings")
    bound = set()
    for name, expected in protocol["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        if base.sha(path) != expected:
            raise ValueError(f"Frozen binding changed: {name}")
        bound.add(path.resolve())
    required = {p.resolve() for p in (SOURCE, RECIPES, OLD_FREEZE, OLD_VERIFY, OLD_PROTOCOL_COPY,
                                      OLD_SOURCE, OLD_PROTOCOL, RAW_ROWS, BASE_METRICS, Path(__file__), *seed_paths())}
    if not required.issubset(bound):
        raise ValueError("Saved predictions, recipes, original provenance, raw rows, seed predictions and source must be frozen")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory; original results are immutable")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    old_lineage = verify_old_lineage(json.loads(OLD_FREEZE.read_text()), json.loads(OLD_VERIFY.read_text()))
    source = pd.read_parquet(SOURCE, columns=SOURCE_COLUMNS)
    ensemble = verify_ensemble(source, (pd.read_parquet(path, columns=[*KEYS, "odds", "pred"]) for path in seed_paths()))
    frame, reconstruction = prepare(source, json.loads(RECIPES.read_text()), pd.read_parquet(RAW_ROWS, columns=RAW_COLUMNS))
    original_frame = frame
    frame, identity_quality = exclude_invalid_identity_race(frame)
    summary, bets, daily, periods, annual, decision = evaluate(frame, **BOOTSTRAP)
    summary["cohorts"]["alloriginal"]["identity_scope"] = identity_quality["alloriginal_sensitivity_scope"]
    summary.update({"identity_quality": identity_quality, "protocol_sha256": base.sha(args.protocol), "original_lineage": old_lineage,
                    "raw_ensemble_reconstruction": ensemble, "coefficient_reconstruction": reconstruction,
                    "original_whole_field_checks": {"keys_numbers_dates_labels_prices_exact": True,
                                                    "rows": len(original_frame), "races": int(original_frame.race_id.nunique())}})
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("prepared.parquet", frame), ("policy-bets.parquet", bets), ("policy-days.parquet", daily)):
        with (args.out/name).open("xb") as handle:
            data.to_parquet(handle, index=False)
    for name, data in (("summary.json", summary), ("periods.json", periods), ("annual.json", annual), ("decision.json", decision)):
        base.write_json(args.out/name, data)
    verify_protocol(protocol)
    base.write_json(args.out/"output-sha256.json", {p.name: base.sha(p) for p in sorted(args.out.iterdir())})
    print(json.dumps({"status": "PASS", "original_races": int(original_frame.race_id.nunique()),
                      "evaluation_races": int(frame.race_id.nunique()),
                      "main_races": int(frame.loc[frame.price_consistent, "race_id"].nunique()), "policies": 9,
                      "historical_candidates": sum(row["historical_candidate"] for row in decision["cells"]),
                      "new_model_fits": 0, "new_calibrator_fits": 0}))


if __name__ == "__main__":
    main()
