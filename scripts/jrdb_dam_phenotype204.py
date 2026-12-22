"""Test a dam's own clock on the fixed annual 204 winner prediction."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from horseracing_eval.metrics import ece_equal_mass
from scripts import jrdb_annual15_forward as Annual
from scripts import jrdb_clock_residual_model as Clock
from scripts import jrdb_dam_phenotype_features as F
from scripts import jrdb_maternal_clock204 as M

C, E, O, BASE, ROI = M.C, M.E, M.O, M.BASE, M.ROI
OUT = C.ROOT / "artifacts/sk-10am-dam-phenotype204-20261125"
REG, PREP, FIT, REPORT = (OUT / name for name in ("registration.json", "preparation.json", "frozen.json", "report.json"))
RESIDUAL_SOURCE = Clock.RESEARCH / "experiment.py"
HISTORY = Clock.BASE / "historical-adoption-replay/report.json"
ACTIVE = C.ROOT / "artifacts/source-adoption201/annual15-deployment-20261125/activation-result.json"
ARMS = ("annual204", "dam_availability", "dam_clock")
PAIRS = ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]))
PENALTIES = (0.002, 0.02, 0.2)
INNER = (2022, 2023)
WEIGHT = E.CONDITIONAL_WEIGHT
THRESHOLD, STAKE = M.THRESHOLD, M.STAKE


def register():
    residual = C.read(Clock.RESEARCH / "registration.json")
    protocol = C.read(E.verified(residual["composite_protocol"]))
    for year in (2021, *INNER):
        cutoff = protocol["parent_OOF_cutoffs"][str(year)]
        assert cutoff == {"market_training_before": f"{year}-01-01", "old112_through": f"{year-1}-12-31"}
    base = M.registration()
    C.write(REG, C.seal({
        "method": "Two fitted residual models over frozen, market-adjusted annual S+K parent",
        "fit_years": [2021, 2022, 2023], "selection_years": list(INNER),
        "evaluation_years": [2024, 2025, 2026], "penalties": list(PENALTIES),
        "scope": "0–2 previous starts only; control features are identity resolved and log1p clock count; "
                 "candidate adds mean of condition-adjusted maternal clocks before foal birth",
        "identity": "UKC on target day, embedded update date no later than file day; maternal name NFKC + "
                    "birth year must match one female canonical ID observed by target day; exclude self",
        "historical_1000_ukc_publication_time_proven": False,
        "calibration": BASE["CALIBRATION_EXPONENT"], "sk_weight": WEIGHT,
        "payout_stake": STAKE, "ticket_threshold_exclusive": THRESHOLD,
        "code": [E.as_ref(Path(__file__).resolve()), E.as_ref(Path(F.__file__).resolve()), E.as_ref(RESIDUAL_SOURCE)],
        "clock_labels": base["clock_labels"], "inputs": base["pins"]["source"],
        "oof": residual["blend_oof"], "oof_components": residual["oof_components"],
        "oof_protocol": residual["composite_protocol"], "annual3_parents": residual["tree_native_results"],
        "annual15": E.as_ref(Annual.RESEARCH / "report.json"),
        "prior_annual_comparison": E.as_ref(HISTORY), "live_activation": E.as_ref(ACTIVE),
        "payouts": M.prepared(base)["payouts"],
        "evaluation_known_from_prior_studies": True,
    }, "registration_sha"), immutable=True)


def registration():
    result = C.sealed(C.read(REG), "registration_sha")
    for item in result["code"]:
        E.verified(item)
    return result


def prepare(reg):
    oof = pd.read_parquet(E.verified(reg["oof"]), columns=E.FIELDS + ["year"])
    held = pd.read_parquet(E.verified(reg["inputs"]["evaluation"]), columns=E.FIELDS + ["year"])
    assert (oof.race_id.nunique(), held.race_id.nunique()) == (6747, 6249)
    metadata = pd.concat([
        pd.read_parquet(E.verified(ref), columns=F.KEYS + ["career_starts", "post_hhmm", "year"],
                        filters=[("year", ">=", 2021)])
        for ref in reg["inputs"].values()
    ], ignore_index=True)
    targets = pd.concat([oof, held], ignore_index=True).merge(
        metadata, on=F.KEYS + ["year"], how="left", sort=False, validate="one_to_one",
    )
    assert len(targets) == 92190 + 85515 and targets.career_starts.notna().all()
    scope = targets.career_starts.between(0, F.LOW_CAREER)
    child, females, ukc, record_checks = F.scan_ukc(targets.loc[scope, F.KEYS])
    resolved = F.resolve_mothers(targets.loc[scope, F.KEYS], child, females)
    clocks = pd.read_parquet(E.verified(reg["clock_labels"]),
                             columns=F.KEYS + ["clock_target", "reference_last_day"])
    assert not clocks.duplicated(F.KEYS).any()
    features = F.maternal_clocks(resolved, clocks)
    outputs = targets[F.KEYS + ["career_starts", "post_hhmm", "year"]].merge(
        features, on=F.KEYS, how="left", validate="one_to_one", sort=False,
    )
    assert outputs[F.KEYS].equals(targets[F.KEYS])
    assert outputs.dam_link.notna().equals(scope)
    known = outputs.dam_mean_clock.notna()
    coverage = {}
    for year, row in outputs.groupby("year", sort=True):
        mask = known.loc[row.index]
        coverage[str(year)] = {
            "low_career_rows": int(scope.loc[row.index].sum()), "clock_rows": int(mask.sum()),
            "clock_races": int(row.loc[mask, "race_id"].nunique()), "dams": int(row.loc[mask, "dam_id"].nunique()),
            "debut_rows": int(row.career_starts.eq(0).sum()),
            "debut_clock_rows": int((mask & row.career_starts.eq(0)).sum()),
            "ambiguous": int(row.dam_key_ambiguous.eq(True).sum()),
        }
    out = OUT / "features.parquet"
    outputs.to_parquet(out, index=False)
    C.write(PREP, C.seal({
        "registration_sha": reg["registration_sha"], "features": E.as_ref(out),
        "ukc_files": ukc, "ukc_checks": record_checks, "coverage": coverage,
    }, "prepare_sha"), immutable=True)
    print("prepared", {year: value["clock_rows"] for year, value in coverage.items()}, flush=True)


def add_features(rows, data):
    fields = F.KEYS + ["career_starts", "post_hhmm", *F.FEATURES]
    result = rows.merge(data[fields], on=F.KEYS, how="left", validate="one_to_one", sort=False)
    assert result[E.FIELDS].equals(rows[E.FIELDS]) and result.career_starts.notna().all()
    return result


def covariates(rows, profile, arm):
    available = rows.dam_link.fillna(0).to_numpy(float)
    count = np.log1p(rows.dam_clock_count.fillna(0).to_numpy(float)) / profile["count_scale"]
    x = [available, count]
    if arm == ARMS[2]:
        score = (rows.dam_mean_clock - profile["mean_clock"]) / profile["clock_scale"]
        x.append(score.fillna(0).clip(-4, 4).to_numpy(float))
    return np.column_stack(x)


def fit(rows, arm, penalty, residual):
    counts = rows.dam_clock_count.dropna().to_numpy(float)
    clocks = rows.dam_mean_clock.dropna().to_numpy(float)
    profile = {
        "count_scale": max(0.3, float(np.log1p(counts).std())),
        "mean_clock": float(clocks.mean()), "clock_scale": max(0.03, float(clocks.std())),
    }
    matrix = covariates(rows, profile, arm)
    objective = residual["WinnerLoss"](rows, matrix, penalty)
    empty = np.zeros(matrix.shape[1])
    params = minimize(objective, empty, jac=True, method="L-BFGS-B",
                      options={"maxiter": 200, "gtol": 1e-10, "ftol": 1e-14})
    assert params.success and np.isfinite(params.x).all()
    assert params.fun <= objective(empty)[0] + 1e-13
    return {
        **profile, "beta": params.x.tolist(), "penalty": penalty,
        "training_races": rows.race_id.nunique(), "training_rows": len(rows),
        "first_date": rows.race_date.min(), "last_date": rows.race_date.max(),
        "iterations": int(params.nit), "objective_initial": objective(empty)[0], "objective_final": float(params.fun),
    }


def adjust(rows, arm, spec, residual):
    sizes, starts = residual["layout"](rows)
    base = rows.p204.to_numpy(float)
    delta = residual["SHIFT_CAP"] * np.tanh(covariates(rows, spec, arm) @ np.asarray(spec["beta"]))
    after = O.probabilities(np.log(base) + delta, sizes)
    changed = np.repeat(np.add.reduceat(np.abs(delta), starts) > 0, sizes)
    return np.where(changed, after, base)


def learn(reg, data, residual):
    base = pd.read_parquet(E.verified(reg["oof"]))
    components = pd.read_parquet(E.verified(reg["oof_components"]))
    assert base[E.FIELDS + ["q"]].equals(components[E.FIELDS + ["q"]])
    np.testing.assert_array_equal(base.year, components.year)
    np.testing.assert_allclose(components.c112, (1 - WEIGHT) * base.p112, rtol=0, atol=1e-12)
    rows = add_features(base.assign(c112=components.c112), data)
    assert rows.race_id.nunique() == 6747 and rows.race_date.max() < "2024-01-01"
    residual["check_gradient"]()
    results = {}
    for penalty in PENALTIES:
        folds = {}
        for year in INNER:
            earlier, held = (rows.loc[mask].reset_index(drop=True)
                             for mask in (rows.year.lt(year), rows.year.eq(year)))
            assert earlier.race_date.max() < held.race_date.min()
            assert not set(earlier.race_id).intersection(held.race_id)
            predictions = {ARMS[0]: held.p204.to_numpy(float)}
            for arm in ARMS[1:]:
                predictions[arm] = adjust(held, arm, fit(earlier, arm, penalty, residual), residual)
            losses = {arm: float(residual["winner_losses"](held, prob).sum()) for arm, prob in predictions.items()}
            folds[str(year)] = {"races": held.race_id.nunique(), "sum_nll": losses}
        results[penalty] = folds

    def pooled_loss(penalty):
        folds = results[penalty].values()
        return sum(row["sum_nll"][arm] for row in folds for arm in ARMS[1:]) / sum(
            2 * row["races"] for row in folds
        )
    selected = min(PENALTIES, key=lambda p: (pooled_loss(p), -p))
    models = {arm: fit(rows, arm, selected, residual) for arm in ARMS[1:]}
    C.write(FIT, C.seal({
        "registration_sha": reg["registration_sha"], "feature_proof": E.as_ref(PREP),
        "models": models, "penalty": selected, "inner": {str(k): v for k, v in results.items()},
    }, "fit_sha"), immutable=True)
    print("fit complete", selected, flush=True)


def baseline(reg, residual):
    report = C.read(E.verified(reg["annual15"]))
    plan = C.read(E.verified(report["registration"]))
    held = M.EARLY["read_rows"](plan, 2024, 2026)
    tree = pd.read_parquet(E.verified(reg["annual3_parents"]))
    assert held[E.FIELDS].equals(tree[E.FIELDS]) and held.race_id.nunique() == 6249
    annual = pd.read_parquet(E.verified(report["predictions"]))
    fit_members = [C.read(E.verified(ref))["prediction"] for ref in report["fit_receipts"]]
    old_history = C.sealed(C.read(E.verified(reg["prior_annual_comparison"])), "report_sha")
    live = C.sealed(C.read(E.verified(reg["live_activation"])), "receipt_sha")
    descriptor = live["annual_winner_promotion"]
    promotion = Clock.load_json({"path": descriptor["promotion_path"], "sha256": descriptor["promotion_file_sha"]})
    assert C.sealed(promotion, "promotion_sha")["experiment_report"]["file_sha"] == reg["annual15"]["sha256"]
    assert [i["model"]["file_sha"] for i in promotion["models"]] == [m["sha256"] for m in report["models"]]
    result = []
    for year, (take, _, sizes, bump, old112, _, _) in BASE["incumbent_inputs"](plan["pins"], held).items():
        panel = held.loc[take, E.FIELDS + ["year"]].reset_index(drop=True)
        winner = tree.loc[take, "annual"].to_numpy(float)
        if year == 2026:
            assert len(fit_members) == 15 and annual[E.FIELDS].equals(panel[E.FIELDS])
            members = [pd.read_parquet(E.verified(ref)) for ref in fit_members]
            assert all(member[E.FIELDS].equals(panel[E.FIELDS]) for member in members)
            stack = np.stack([member.parent for member in members])
            np.testing.assert_array_equal(stack[:3].mean(0), winner)
            winner = stack.mean(0)
        parent = O.probabilities(np.log(winner) + bump, sizes)
        probability, _ = BASE["calibrate"](panel, old112 + WEIGHT * parent)
        if year == 2026:
            np.testing.assert_array_equal(probability, annual.annual15)
        group = panel.assign(p204=parent, c112=old112, annual204=probability)
        losses = residual["winner_losses"](group, parent, calibrate=True)
        expected = old_history["results"][str(year)]["score"]["annual204_vs_current204"]["candidate"]["winner_nll"]
        np.testing.assert_allclose(losses.mean(), expected, rtol=0, atol=1e-12)
        result.append(group)
    out = pd.concat(result, ignore_index=True)
    assert out[E.FIELDS].equals(held[E.FIELDS])
    return out


def subgroup_stats(rows, probabilities, selected):
    p = rows[probabilities]
    mass = p.groupby(rows.race_id).transform("sum")
    winners = selected & rows.won
    pred = p.loc[selected].to_numpy(float)
    label = rows.loc[selected, "won"].to_numpy(float)
    clipped = pred.clip(1e-15, 1 - 1e-15)
    return {
        "winner_nll": float(-np.log((p / mass).loc[winners]).mean()), "nll_races": int(winners.sum()),
        "logloss": float(-np.mean(label * np.log(clipped) + (1 - label) * np.log1p(-clipped))),
        "brier": float(np.mean((pred - label)**2)), "ece": float(ece_equal_mass(pred, label, bins=10)["ece"]),
        "horses": int(selected.sum()), "races_with_target": int(rows.loc[selected, "race_id"].nunique()),
    }


def tickets(rows):
    budgets = (rows.annual204 * rows.odds > THRESHOLD).groupby(rows.race_id).sum()
    result = {}
    for arm in ARMS:
        ev = rows[arm] * rows.odds
        variants = {"equal_points_per_race": ROI["choose"](rows, ev, budgets).sort_values(),
                    "existing_threshold": rows.index[ev.gt(THRESHOLD)]}
        result[arm] = {label: ROI["result"](rows, picked, rows.gross, STAKE)[0]
                       for label, picked in variants.items()}
    assert len({m["equal_points_per_race"]["bets"] for m in result.values()}) == 1
    assert result[ARMS[0]]["equal_points_per_race"] == result[ARMS[0]]["existing_threshold"]
    return result


def compare(group):
    p = {k: group[E.FIELDS].assign(p_raw=group[k]) for k in ARMS}
    return {f"{a}_vs_{b}": E.compare_pair(p[a], p[b]) for a, b in PAIRS}


def evaluate(reg, data, frozen, residual):
    rows = add_features(baseline(reg, residual), data)
    payouts = pd.read_parquet(E.verified(reg["payouts"]))
    rows = rows.merge(payouts, on="race_id", validate="many_to_one", sort=False)
    assert rows.win_payoff_yen.ge(100).all()
    rows["gross"] = np.where(rows.won, rows.win_payoff_yen, 0)
    hh, mm = divmod(rows.post_hhmm.astype(int), 100)
    rows["lead_minutes"] = hh * 60 + mm - 600
    count = {}
    for arm, fitted in frozen["models"].items():
        parent = adjust(rows, arm, fitted, residual)
        rows[arm], count[arm] = BASE["calibrate"](rows, rows.c112.to_numpy(float) + WEIGHT * parent)
    assert rows.race_id.nunique() == 6249
    groups = {"pooled": rows} | {str(k): g for k, g in rows.groupby("year", sort=True)}
    results = {}
    for key, group in groups.items():
        early = group.loc[group.lead_minutes.between(90, 150)]
        scopes = {"low_career": group.career_starts.between(0, F.LOW_CAREER),
                  "debut": group.career_starts.eq(0), "maternal_clock_available": group.dam_mean_clock.notna()}
        results[key] = {
            "races": group.race_id.nunique(), "all_quality": compare(group), "all_tickets": tickets(group),
            "lead_90_to_150": {"races": early.race_id.nunique(), "quality": compare(early), "tickets": tickets(early)},
            "subgroups": {
                k: {"quality": {arm: subgroup_stats(group, arm, mask) for arm in ARMS},
                    "tickets": tickets(group.loc[mask])}
                for k, mask in scopes.items()
            },
        }
    outputs = OUT / "paired-predictions.parquet"
    rows[E.FIELDS + ["year", "lead_minutes", "career_starts", *F.FEATURES, *ARMS, "win_payoff_yen"]].to_parquet(outputs, index=False)
    candidate = C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "preparation": E.as_ref(PREP),
        "fit": E.as_ref(FIT), "predictions": E.as_ref(outputs), "results": results,
        "evaluation_span": [rows.race_date.min(), rows.race_date.max()],
        "annual_seed_counts": {"2024": 3, "2025": 3, "2026": 15},
        "fixed_2026_production_annual15_replay_bit_equal": True, "calibration_fallback_races": count,
        "changed_production_settings": 0,
    }, "report_sha")
    C.write(REPORT, candidate, immutable=True)
    print(REPORT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run",))
    parser.parse_args()
    if not REG.exists():
        register()
    reg = registration()
    if not PREP.exists():
        prepare(reg)
    prep = C.sealed(C.read(PREP), "prepare_sha")
    assert prep["registration_sha"] == reg["registration_sha"]
    data = pd.read_parquet(E.verified(prep["features"]))
    residual = runpy.run_path(str(RESIDUAL_SOURCE))
    if not FIT.exists():
        learn(reg, data, residual)
    frozen = C.sealed(C.read(FIT), "fit_sha")
    assert frozen["registration_sha"] == reg["registration_sha"] and E.verified(frozen["feature_proof"]) == PREP
    if not REPORT.exists():
        evaluate(reg, data, frozen, residual)
    C.sealed(C.read(REPORT), "report_sha")


if __name__ == "__main__":
    main()
