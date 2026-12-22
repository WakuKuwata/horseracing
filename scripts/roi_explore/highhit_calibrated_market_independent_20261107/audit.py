"""Independent long-history market calibration sensitivity audit; no author imports or fits."""
# ruff: noqa: E402 -- numerical thread limits precede imports.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from decimal import Decimal
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"artifacts/highhit-calibrated-market-independent-20261107"
ORIGINAL = ROOT/"artifacts/roi_comprehensive_20261005/calibration_roi"
RAW = ROOT/"artifacts/roi_strict2007_20260930/input/rows.parquet"
HELPER = ROOT/"scripts/roi_explore/highhit_market_price_independent_20261107/audit.py"
SPEC = importlib.util.spec_from_file_location("independent_market_stats", HELPER)
stats = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stats)
B = 20_000
SEED = 20261107
ALPHA = .05/27
ARM = "calibrated_q_ens"


def original_binding_check():
    original = json.loads((ORIGINAL/"freeze.json").read_text())
    exceptions = []
    for name, expected in original["input_sha256"].items():
        path = ROOT/name
        actual = stats.digest(path)
        if actual == expected:
            continue
        assert name == "docs/roi-comprehensive-review-20261005/calibration-roi.md"
        snapshot = ORIGINAL/"protocol_frozen.md"
        assert stats.digest(snapshot) == expected
        assert path.read_bytes().startswith(snapshot.read_bytes())
        exceptions.append({"path": name, "expected_original_sha256": expected, "current_sha256": actual,
                           "frozen_original_exact": True, "current_document_has_exact_original_prefix": True})
    verification = json.loads((ORIGINAL/"verification.json").read_text())
    assert verification["all_frozen_hashes_unchanged"] is True
    assert verification["annual_previous_year_only_recipes_checked"] == 14
    assert verification["frozen_protocol_identical_to_original_before_results_append"] is True
    return {"original_dependencies": len(original["input_sha256"]), "strict_document_exceptions": exceptions}


def reconstruct():
    binding_proof = original_binding_check()
    prediction = pd.read_parquet(ORIGINAL/"predictions.parquet").sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    assert len(prediction) == 631151 and prediction.race_id.nunique() == 44791
    assert not prediction.duplicated(["race_id", "horse_id"]).any()
    duplicate_number = prediction.duplicated(["race_id", "horse_number"], keep=False)
    invalid_races = set(prediction.loc[duplicate_number, "race_id"])
    assert invalid_races == {"202504040407"}
    invalid_keys = prediction.loc[duplicate_number, ["horse_id", "horse_number"]]
    assert set(map(tuple, invalid_keys.to_numpy())) == {("2022106098", 15.), ("nk:2022106098", 15.)}
    invalid_rows = int(prediction.race_id.isin(invalid_races).sum())
    assert invalid_rows == 16
    raw = pd.read_parquet(RAW, columns=["race_id", "horse_id", "horse_number", "race_date", "year", "odds", "q", "won", "race_ok", "dead_heat", "field_size"])
    raw.race_date = raw.race_date.astype(str).str[:10]
    raw = raw.loc[raw.year.ge(2010) & raw.race_date.le("2026-06-26") & raw.race_ok & ~raw.dead_heat].copy()
    raw = raw.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    application = raw.loc[raw.year.ge(2013)].reset_index(drop=True)
    assert len(application) == len(prediction)
    assert application.groupby("race_id").size().eq(application.groupby("race_id").field_size.first()).all()
    for column in ["race_id", "horse_id", "horse_number", "race_date", "year", "odds", "q", "won", "race_ok", "dead_heat"]:
        assert np.array_equal(application[column].to_numpy(), prediction[column].to_numpy()), column
    assert application.groupby("race_id").won.sum().eq(1).all()
    assert np.isfinite(prediction.odds).all() and prediction.odds.ge(1).all()
    inverse = 1/prediction.odds
    overround = inverse.groupby(prediction.race_id).transform("sum")
    assert np.allclose(prediction.q, inverse/overround, atol=1e-12, rtol=0)
    freeze = json.loads((ORIGINAL/"freeze.json").read_text())
    seed_paths = [ROOT/name for name in freeze["input_sha256"] if name.endswith("predictions.parquet") and "armC_binary" in name]
    assert len(seed_paths) == 15
    # Different summation from the historical accumulator: stack and arithmetic mean all EVs.
    ev_values = []
    for path in seed_paths:
        saved = pd.read_parquet(path, columns=["race_id", "horse_id", "odds", "pred"])
        assert not saved.duplicated(["race_id", "horse_id"]).any()
        aligned = prediction[["race_id", "horse_id"]].merge(saved, on=["race_id", "horse_id"], how="left", validate="one_to_one", sort=False)
        assert aligned.pred.notna().all()
        assert np.allclose(aligned.odds, prediction.odds, atol=1e-9, rtol=0)
        ev_values.append(1+aligned.pred.to_numpy(float)/100)
    p_ens = np.mean(np.stack(ev_values), axis=0)/prediction.odds.to_numpy(float)
    ensemble_error = float(np.max(np.abs(p_ens-prediction.p_ens)))
    assert ensemble_error <= 1e-12
    recipes = json.loads((ORIGINAL/"recipes.json").read_text())
    maximum_error = 0.
    for year, part in prediction.groupby("year", sort=True):
        recipe = recipes[str(year)]
        assert recipe["training_max"] < f"{year}-01-01"
        train = raw.loc[raw.year.lt(year)]
        assert recipe["training_min"] == train.race_date.min()
        assert recipe["training_max"] == train.race_date.max()
        assert recipe["training_races"] == train.race_id.nunique() and recipe["training_horses"] == len(train)
        assert recipe["application_min"] == part.race_date.min() and recipe["application_max"] == part.race_date.max()
        assert recipe["application_races"] == part.race_id.nunique()
        fit = recipe["fits"][ARM]
        assert fit["success"] is True
        coef = np.asarray(fit["coefficients"], dtype=float)
        assert coef.shape == (2,) and np.isfinite(coef).all() and ((0 <= coef) & (coef <= 5)).all()
        scores = coef[0]*np.log(part.q)+coef[1]*np.log(part.p_ens)
        exponential = np.exp(scores-scores.groupby(part.race_id).transform("max"))
        rebuilt = exponential/exponential.groupby(part.race_id).transform("sum")
        error = float(np.max(np.abs(rebuilt-part[f"p_{ARM}"])))
        assert error <= 1e-12
        maximum_error = max(maximum_error, error)
    prediction[ARM] = prediction[f"p_{ARM}"]
    assert np.allclose(prediction.groupby("race_id")[ARM].sum(), 1, atol=1e-12, rtol=0)
    prediction["y_win"] = prediction.won.astype(int)
    prediction["n"] = prediction.groupby("race_id").race_id.transform("size")
    prediction["market_overround"] = overround
    prediction["price_consistent"] = overround.ge(1)
    prediction["price_anomaly"] = ~prediction.price_consistent
    money = [Decimal(str(odds))*100 for odds in prediction.odds]
    assert all(value == value.to_integral_value() for value in money)
    prediction["win_return_yen"] = np.asarray([int(value) for value in money], dtype=float)*prediction.y_win
    prediction[f"ev_{ARM}"] = prediction[ARM]*prediction.odds
    # Retain the exact original recipe/application checks above, then remove the whole bad field.
    # The original 2026 fit material is not altered or refitted by this evaluation exclusion.
    prediction = prediction.loc[~prediction.race_id.isin(invalid_races)].copy()
    assert not prediction.duplicated(["race_id", "horse_number"]).any()
    return prediction.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True), {
        **binding_proof, "maximum_ensemble_probability_error": ensemble_error,
        "maximum_calibrated_probability_error": maximum_error, "annual_recipes_checked": len(recipes),
        "original_rows": 631151, "original_races": 44791,
        "identity_excluded_races": sorted(invalid_races), "identity_excluded_rows": invalid_rows,
        "original_2026_training_recipe_preserved_including_bad_race": True}


def ci(numerator, denominator):
    undefined = int((denominator <= 0).sum())
    return {"ci": None if undefined else np.quantile(numerator/denominator, [ALPHA/2, 1-ALPHA/2]).tolist(),
            "undefined_replicates": undefined}


def run_independent():
    frame, reconstruction = reconstruct()
    output = {"status": "PASS", "reconstruction": reconstruction, "cohorts": {}}
    keys = []
    all_days = []
    for cohort in ("priceconsistent", "alloriginal"):
        universe = frame.loc[frame.price_consistent] if cohort == "priceconsistent" else frame
        days = sorted(universe.race_date.unique())
        weights = (np.random.default_rng(SEED).multinomial(len(days), np.full(len(days), 1/len(days)), size=B)
                   if cohort == "priceconsistent" else None)
        scope = {"rows": len(universe), "races": int(universe.race_id.nunique()), "days": len(days),
                 "calibration": {ARM: stats.quality(universe, ARM)}, "policies": [], "periods": [], "annual": []}
        for p_min in (.2, .3, .4):
            for e_min in (1., 1.1, 1.2):
                policy = f"{ARM}__win_ge_{round(p_min*100):03d}__ev_ge_{round(e_min*100):03d}"
                selected = universe.loc[universe[ARM].ge(p_min) & universe[f"ev_{ARM}"].ge(e_min)].copy()
                row = {"policy": policy, "model": ARM, **stats.account(selected, universe, ARM)}
                selected["count"] = 1.
                selected["hit"] = selected.y_win
                selected["p_sum"] = selected[ARM]
                selected["gap_sum"] = selected.y_win-selected[ARM]
                selected["return_yen"] = selected.win_return_yen
                columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
                daily = selected.groupby("race_date")[columns].sum().reindex(days, fill_value=0)
                row["intervals"] = None
                if weights is not None:
                    count, hit, _, gap, payout = (weights@daily.to_numpy(float)).T
                    row["intervals"] = {"roi": ci(payout, count*100), "hit_rate": ci(hit, count), "gap": ci(gap, count)}
                scope["policies"].append(row)
                for day, values in daily.iterrows():
                    all_days.append({"cohort": cohort, "policy": policy, "race_date": day, **values.to_dict()})
                for label, data in (("all", universe), ("early_2013_2024", universe.loc[universe.race_date.lt("2025-01-01")]),
                                    ("recent_2025_2026", universe.loc[universe.race_date.ge("2025-01-01")])):
                    part = selected.loc[selected.race_id.isin(data.race_id)]
                    scope["periods"].append({"policy": policy, "period": label, **stats.account(part, data, ARM)})
                for year, data in universe.groupby("year", sort=True):
                    part = selected.loc[selected.race_id.isin(data.race_id)]
                    scope["annual"].append({"policy": policy, "year": int(year), **stats.account(part, data, ARM)})
                for horse in selected.itertuples():
                    keys.append({"cohort": cohort, "policy": policy, "race_id": horse.race_id, "horse_id": horse.horse_id})
        output["cohorts"][cohort] = scope
    return output, pd.DataFrame(keys), pd.DataFrame(all_days), frame


def verify_outputs(primary, independent, own_keys, own_days, frame):
    prepared = pd.read_parquet(primary/"prepared.parquet")
    expected = frame.copy()
    expected["closing_win_odds"] = expected.odds
    expected["price_basis"] = "saved completed-race closing win odds proxy; not a contemporaneous executable quote"
    pd.testing.assert_frame_equal(prepared, expected[prepared.columns], check_exact=True)
    summary = json.loads((primary/"summary.json").read_text())
    assert summary["bootstrap"]["b"] == B and summary["bootstrap"]["seed"] == SEED
    assert summary["bootstrap"]["alpha"] == ALPHA
    assert summary["new_model_fits"] == 0 and summary["new_calibrator_fits"] == 0
    assert summary["raw_ensemble_reconstruction"]["seeds"] == 15
    assert summary["raw_ensemble_reconstruction"]["maximum_absolute_error"] <= 1e-12
    assert summary["original_lineage"]["original_dependencies"] == 23
    assert summary["original_lineage"]["old_source_executed"] is False
    identity = summary["identity_quality"]
    assert identity["original_rows"] == 631151 and identity["original_races"] == 44791
    assert identity["excluded_race_ids"] == ["202504040407"] and identity["excluded_rows"] == 16
    assert identity["evaluation_rows"] == len(frame) and identity["evaluation_races"] == frame.race_id.nunique()
    assert identity["known_aliases_merged"] is False
    assert identity["all_original_provenance_checks_precede_exclusion"] is True
    assert identity["original_2026_coefficient_training_contains_excluded_race"] is True
    for cohort, scope in independent["cohorts"].items():
        actual = summary["cohorts"][cohort]
        assert actual["rows"] == scope["rows"] and actual["races"] == scope["races"] and actual["days"] == scope["days"]
        assert actual["can_support"] is (cohort == "priceconsistent")
        stats.equal(actual["calibration"], scope["calibration"], f"quality/{cohort}")
        universe = frame.loc[frame.price_consistent] if cohort == "priceconsistent" else frame
        for row in actual["period_quality"]:
            label = row["period"]
            part = (universe if label == "all" else universe.loc[universe.race_date.lt("2025-01-01")]
                    if label == "early_2013_2024" else universe.loc[universe.race_date.ge("2025-01-01")])
            stats.equal(row["models"], {ARM: stats.quality(part, ARM)}, f"quality/{cohort}/{label}")
        lookup = {cell["policy"]: cell for cell in scope["policies"]}
        assert len(actual["policies"]) == 9
        for cell in actual["policies"]:
            stats.equal(cell, lookup[cell["policy"]], f"policy/{cohort}/{cell['policy']}")
            assert cell["can_support"] is (cohort == "priceconsistent")
    periods = json.loads((primary/"periods.json").read_text())
    annual = json.loads((primary/"annual.json").read_text())
    period_map = {(cohort, row["period"], row["policy"]): row for cohort, scope in independent["cohorts"].items() for row in scope["periods"]}
    annual_map = {(cohort, row["year"], row["policy"]): row for cohort, scope in independent["cohorts"].items() for row in scope["annual"]}
    assert len(periods) == len(period_map) and len(annual) == len(annual_map)
    for row in periods:
        stats.equal(row, period_map[(row["cohort"], row["period"], row["policy"])], "period")
    for row in annual:
        stats.equal(row, annual_map[(row["cohort"], row["year"], row["policy"])], "annual")
    bets = pd.read_parquet(primary/"policy-bets.parquet")
    key = ["cohort", "policy", "race_id", "horse_id"]
    assert sorted(map(tuple, bets[key].to_numpy())) == sorted(map(tuple, own_keys[key].to_numpy()))
    assert bets.stake_yen.eq(100).all()
    linked = bets.merge(frame[["race_id", "horse_id", "y_win", "win_return_yen", "odds", ARM, f"ev_{ARM}"]],
                        on=["race_id", "horse_id"], validate="many_to_one")
    for a, b in (("hit", "y_win"), ("return_yen", "win_return_yen"), ("closing_win_odds", "odds"),
                 ("p", ARM), ("ev", f"ev_{ARM}")):
        assert np.array_equal(linked[a], linked[b]), (a, b)
    daily = pd.read_parquet(primary/"policy-days.parquet")
    order = ["cohort", "policy", "race_date"]
    pd.testing.assert_frame_equal(daily.sort_values(order).reset_index(drop=True),
                                  own_days[daily.columns].sort_values(order).reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    target_cells = []
    for cell in independent["cohorts"]["priceconsistent"]["policies"]:
        later = period_map[("priceconsistent", "recent_2025_2026", cell["policy"])]
        a, b = stats.point_gate(cell), stats.point_gate(later)
        interval = cell["intervals"]["roi"]["ci"]
        a["multiplicity_roi_lower_gt_one"] = interval is not None and interval[0] > 1
        target_cells.append({"policy": cell["policy"], "model": ARM, "all_period": a, "recent_period": b,
                             "historical_candidate": all(a.values()) and all(b.values()),
                             "can_adopt": False, "eligible_for_verdict": False})
    decision = json.loads((primary/"decision.json").read_text())
    stats.equal(decision["cells"], target_cells, "decisions")
    stats.equal(decision["any_historical_candidate"], any(c["historical_candidate"] for c in target_cells), "any_candidate")
    assert summary["can_adopt"] is False and summary["eligible_for_verdict"] is False
    return {"status": "PASS", "original_rows": 631151, "original_races": 44791,
            "identity_valid_rows": len(frame), "identity_valid_races": int(frame.race_id.nunique()),
            "main_races": int(frame.loc[frame.price_consistent].race_id.nunique()), "cohorts": 2,
            "policies": 18, "periods": len(periods), "annual": len(annual), "bets": len(bets), "daily_rows": len(daily),
            "bootstrap_repetitions": B, "historical_candidates": sum(c["historical_candidate"] for c in target_cells),
            "new_fits": 0, "reconstruction": independent["reconstruction"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "audit"])
    parser.add_argument("--primary-out", type=Path, required=True)
    parser.add_argument("--primary-protocol", type=Path, required=True)
    args = parser.parse_args()
    primary = args.primary_out.resolve()
    original = json.loads((ORIGINAL/"freeze.json").read_text())
    paths = [Path(__file__), HELPER, RAW, args.primary_protocol.resolve(),
             ORIGINAL/"predictions.parquet", ORIGINAL/"recipes.json", ORIGINAL/"freeze.json",
             ORIGINAL/"verification.json", ORIGINAL/"protocol_frozen.md",
             ROOT/"docs/plan/highhit-calibrated-market-20261107.md",
             ROOT/"scripts/roi_explore/highhit_calibrated_market_20261107/run.py",
             ROOT/"scripts/roi_explore/highhit_20261107/metrics.py"]
    paths += [ROOT/name for name in original["input_sha256"]]
    parent_protocol = json.loads(args.primary_protocol.resolve().read_text())
    for name, expected in parent_protocol["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        assert stats.digest(path) == expected, ("primary_binding", name)
        paths.append(path)
    paths += [p for p in primary.iterdir() if p.is_file()]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        stats.write(OUT/"protocol.json", {"inputs_and_source_sha256": {str(p.relative_to(ROOT)): stats.digest(p) for p in sorted(set(paths))},
                                          "b": B, "seed": SEED, "alpha": ALPHA, "author_imported": False})
        return
    protocol = json.loads((OUT/"protocol.json").read_text())
    for name, expected in protocol["inputs_and_source_sha256"].items():
        assert stats.digest(ROOT/name) == expected, ("before", name)
    independent, keys, days, frame = run_independent()
    checks = verify_outputs(primary, independent, keys, days, frame)
    stats.write(OUT/"independent-results.json", independent)
    with (OUT/"independent-bet-keys.parquet").open("xb") as handle:
        keys.to_parquet(handle, index=False)
    with (OUT/"independent-days.parquet").open("xb") as handle:
        days.to_parquet(handle, index=False)
    for name, expected in protocol["inputs_and_source_sha256"].items():
        assert stats.digest(ROOT/name) == expected, ("after", name)
    checks.update({"protocol_sha256": stats.digest(OUT/"protocol.json"), "source_sha256": stats.digest(Path(__file__)),
                   "frozen_bindings": len(protocol["inputs_and_source_sha256"]), "pre_post_bindings_equal": True})
    stats.write(OUT/"audit.json", checks)
    print(json.dumps(checks))


if __name__ == "__main__":
    main()

