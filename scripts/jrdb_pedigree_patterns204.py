"""Run six paired pedigree experiments on the frozen annual 204 forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from horseracing_eval.bootstrap import race_day_cluster_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass
from scripts import jrdb_dam_phenotype204 as D
from scripts import jrdb_maternal_clock204 as M
from scripts import jrdb_pedigree_family_features as F

C, E, O, BASE, ROI = D.C, D.E, D.O, D.BASE, D.ROI
ROOT = Path(__file__).resolve().parent
OUT = C.ROOT / "artifacts/sk-10am-pedigree-patterns204-20261126"
SOURCE, REG, PREP, FIT, REPORT = (OUT / name for name in
    ("sources.json", "registration.json", "preparation.json", "frozen.json", "report.json"))
PAIRS = (("control", "annual204"), ("pedigree", "annual204"), ("pedigree", "control"))
ARMS = ("annual204", "control", "pedigree")
NAMES = ("distance", "growth", "pace", "maternal_distance", "workout", "distribution")
PENALTIES = D.PENALTIES
KEYS = F.KEYS
WORKOUT = ["jrdb179_workout_index", "jrdb179_finish_index", "jrdb179_course", "jrdb179_course_type"]
HISTORY_FIELDS = KEYS + ["career_starts", "track_type", "dist_band", "distance", "class_rank",
                         "trainer_id", "days_since_last", "horse_number", *WORKOUT]
TARGET_FIELDS = KEYS + ["year", "career_starts", "track_type", "dist_band", "distance",
                        "post_hhmm", "days_since_last", *WORKOUT,
                        "jrdb197_k_ten_rank_frac", "jrdb190_r_peer_front_share"]


def materialize_sources():
    old = D.registration()
    history_ref = M.registration()["canonical_starts"]
    history = pd.read_parquet(E.verified(history_ref), columns=KEYS)
    assert not history.duplicated(KEYS).any()
    keys, audit = F.sire_keys(history)
    keys_path = OUT / "dated-sire-keys.parquet"
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    keys.to_parquet(keys_path, index=False)
    os_scope = pd.read_parquet(E.verified(old["oof"]), columns=E.FIELDS + ["year"])
    held_scope = pd.read_parquet(E.verified(old["inputs"]["evaluation"]), columns=E.FIELDS + ["year"])
    assert (os_scope.race_id.nunique(), held_scope.race_id.nunique()) == (6747, 6249)
    scope = pd.concat([os_scope, held_scope], ignore_index=True)
    target = pd.concat([
        pd.read_parquet(E.verified(ref), columns=TARGET_FIELDS, filters=[("year", ">=", 2021)])
        for ref in old["inputs"].values()
    ], ignore_index=True)
    target = scope[KEYS + ["year"]].merge(target, on=KEYS + ["year"], validate="one_to_one", sort=False)
    assert target[KEYS].equals(scope[KEYS]) and len(target) == 177705
    path = OUT / "target-fields.parquet"
    target.to_parquet(path, index=False)
    C.write(SOURCE, C.seal({
        "dated_sire_keys": E.as_ref(keys_path), "target_rows": E.as_ref(path),
        "historical_rows": history_ref, "clock": old["clock_labels"], "maternal_preparation": E.as_ref(D.PREP),
        "ukc_audit": audit, "raw_historical_10am_ukc_publication_time_proven": False,
        "materialization_code": E.as_ref(Path(F.__file__).resolve()),
    }, "source_sha"), immutable=True)
    print(f"Source rows ready: {len(target):,} targets, {len(keys):,} dated UKC keys", flush=True)


def register(source):
    from scripts.jrdb_pedigree_pace_workout import pace_source_refs

    assert E.as_ref(Path(F.__file__).resolve()) == source["materialization_code"]
    paths = [Path(__file__).resolve(), Path(F.__file__).resolve(), D.RESIDUAL_SOURCE,
             ROOT / "jrdb_pedigree_distance_growth.py", ROOT / "jrdb_pedigree_pace_workout.py"]
    C.write(REG, C.seal({
        "source": E.as_ref(SOURCE), "old_protocol": E.as_ref(D.REG),
        "code": [E.as_ref(p) for p in paths], "order": list(NAMES),
        "selection_years": list(D.INNER), "fit_years": [2021, 2022, 2023],
        "evaluation_years": [2024, 2025, 2026], "penalties": list(PENALTIES),
        "same_evaluation_field": True, "settlement": "JRDB HJC recorded win payout",
        "conditional_weight": D.WEIGHT, "calibration_exponent": BASE["CALIBRATION_EXPONENT"],
        "eligible_intercept_and_columns": "Same eligible mask and feature metadata for control and candidate",
        "prior_periods": "Other offspring filtered before Jan 1 of the forecast year; maternal races before foal birth",
        "pace_sources": pace_source_refs(),
        "payout_threshold": D.THRESHOLD, "search_used_eval": False,
        "historical_holdout_previously_used": True,
    }, "registration_sha"), immutable=True)


def prepare(source, reg):
    from scripts.jrdb_pedigree_distance_growth import build_distance_growth
    from scripts.jrdb_pedigree_pace_workout import build_pace_workout

    targets = pd.read_parquet(E.verified(source["target_rows"]))
    history = pd.read_parquet(E.verified(source["historical_rows"]), columns=HISTORY_FIELDS)
    keys = pd.read_parquet(E.verified(source["dated_sire_keys"]))
    clock = pd.read_parquet(E.verified(source["clock"]),
                            columns=KEYS + ["clock_target", "reference_last_day"])
    assert clock.reference_last_day.lt(clock.race_date).all()
    for ref in reg["pace_sources"].values():
        E.verified(ref)
    overlap = targets[KEYS + WORKOUT].merge(history[KEYS + WORKOUT], on=KEYS, validate="one_to_one",
                                            suffixes=("_cohort", "_history"))
    assert len(overlap) == len(targets)
    for col in WORKOUT:
        a, b = overlap[f"{col}_cohort"], overlap[f"{col}_history"]
        assert (a.eq(b) | (a.isna() & b.isna())).fillna(False).all(), col
    mat = C.sealed(C.read(E.verified(source["maternal_preparation"])), "prepare_sha")
    dam = pd.read_parquet(E.verified(mat["features"]))
    cases = build_distance_growth(targets, history, keys, clock)
    cases["maternal_distance"] = F.maternal_distance(targets, history, clock, dam)
    cases["distribution"] = F.sire_distribution(targets, history, keys, clock)
    cases.update(build_pace_workout(targets, history, keys, clock, work=None))
    assert set(cases) == set(NAMES)
    written = {}
    for name in NAMES:
        values = cases[name].reset_index(drop=True).drop(columns="ctrl_eligible", errors="ignore")
        assert values[KEYS].equals(targets[KEYS])
        assert values.eligible.dtype == bool and values.eligible.any()
        cnt = [c for c in values if c.startswith("ctrl_")]
        new = [c for c in values if c.startswith("blood_")]
        assert cnt and new and set(values) == {*KEYS, "eligible", *cnt, *new}
        assert all(pd.api.types.is_numeric_dtype(values[column]) for column in cnt + new)
        assert not np.isinf(values[cnt + new].to_numpy(float)).any()
        path = OUT / f"{name}-features.parquet"
        values.to_parquet(path, index=False)
        coverage = {}
        for year, rows in values.assign(year=targets.year).groupby("year"):
            supported = rows.loc[rows.eligible & rows[new].notna().any(axis=1)]
            coverage[str(year)] = {
                "starters": int(rows.eligible.sum()), "races": int(rows.loc[rows.eligible, "race_id"].nunique()),
                "pedigree_starters": len(supported), "pedigree_races": int(supported.race_id.nunique()),
            }
            assert len(supported) > 0
        written[name] = {"presence": coverage, "feature_file": E.as_ref(path), "control": cnt, "extra": new}
        print(f"{name}: {coverage}", flush=True)
    C.write(PREP, C.seal({"registration_sha": reg["registration_sha"], "patterns": written},
                        "prepare_sha"), immutable=True)


def inner_rows():
    old = D.registration()
    frame = pd.read_parquet(E.verified(old["oof"]))
    parts = pd.read_parquet(E.verified(old["oof_components"]))
    assert frame[E.FIELDS + ["q"]].equals(parts[E.FIELDS + ["q"]])
    np.testing.assert_array_equal(frame.year, parts.year)
    np.testing.assert_allclose(parts.c112, (1 - D.WEIGHT) * frame.p112, rtol=0, atol=1e-12)
    assert frame.race_id.nunique() == 6747
    assert frame.race_date.max() < "2024-01-01"
    return frame.assign(c112=parts.c112)


def merge_case(rows, case):
    frame = rows.merge(case, on=KEYS, validate="one_to_one", how="left", sort=False)
    assert frame[E.FIELDS].equals(rows[E.FIELDS]) and frame.eligible.notna().all()
    return frame


def design(frame, spec):
    use = frame.eligible.to_numpy(bool)
    out = [use.astype(float)]
    for column, (mean, scale, missing) in spec.items():
        x = frame[column].to_numpy(float)
        valid = np.isfinite(x)
        values = np.where(use & valid, np.clip((x - mean) / scale, -4, 4), 0.0)
        out.append(values)
        if missing:
            out.append((use & ~valid).astype(float))
    return np.column_stack(out)


def train_model(frame, features, penalty, engine):
    eligible = frame.loc[frame.eligible]
    scales = {}
    for col in features:
        data = eligible[col]
        valid = data.dropna()
        scales[col] = [float(valid.mean()) if len(valid) else 0.0,
                       max(float(valid.std(ddof=0)), 1e-6) if len(valid) else 1.0,
                       bool(col.startswith("ctrl_") and data.isna().any())]
    matrix = design(frame, scales)
    objective = engine["WinnerLoss"](frame, matrix, penalty)
    zero = np.zeros(matrix.shape[1])
    fit = minimize(objective, zero, jac=True, method="L-BFGS-B",
                   options={"maxiter": 200, "gtol": 1e-10, "ftol": 1e-14})
    assert fit.success and np.isfinite(fit.x).all() and fit.fun <= objective(zero)[0] + 1e-13, fit.message
    return {"scales": scales, "beta": fit.x.tolist(), "final_objective": float(fit.fun),
            "initial_objective": objective(zero)[0], "eligible_rows": len(eligible),
            "training_races": frame.race_id.nunique(), "training_last": frame.race_date.max(),
            "iterations": int(fit.nit)}


def parent(frame, model, engine):
    # Sort named inputs by the frozen design order, carried explicitly through JSON.
    spec = {key: model["scales"][key] for key in model["ordered_features"]}
    design_matrix = design(frame, spec)
    change = engine["SHIFT_CAP"] * np.tanh(design_matrix @ np.asarray(model["beta"]))
    initial = frame.p204.to_numpy(float)
    sizes, begins = engine["layout"](frame)
    updated = O.probabilities(np.log(initial) + change, sizes)
    effective_race = np.add.reduceat(np.abs(change), begins) > 0
    return np.where(np.repeat(effective_race, sizes), updated, initial)


def select_and_fit(frame, controls, extras, engine):
    columns = {"control": controls, "pedigree": controls + extras}
    history = {}
    for p in PENALTIES:
        folds = {}
        for year in D.INNER:
            prior = frame.loc[frame.year.lt(year)].reset_index(drop=True)
            valid = frame.loc[frame.year.eq(year)].reset_index(drop=True)
            assert prior.race_date.max() < valid.race_date.min()
            fold = {"annual204": float(engine["winner_losses"](valid, valid.p204.to_numpy(float)).mean())}
            for arm, features in columns.items():
                model = train_model(prior, features, p, engine) | {"ordered_features": features}
                fold[arm] = float(engine["winner_losses"](valid, parent(valid, model, engine)).mean())
            folds[str(year)] = {"races": valid.race_id.nunique(), "average_nll": fold}
        history[p] = folds

    def validation_loss(p):
        return sum(v["races"] * sum(v["average_nll"][a] for a in columns) for v in history[p].values())

    chosen = min(PENALTIES, key=lambda p: (validation_loss(p), -p))
    return {
        "penalty": chosen, "folds": {str(k): v for k, v in history.items()},
        "models": {arm: train_model(frame, names, chosen, engine) | {"ordered_features": names}
                   for arm, names in columns.items()},
    }


def paired_quality(frame):
    predictions = {a: frame[E.FIELDS].assign(p_raw=frame[a]) for a in ARMS}
    return {f"{a}_vs_{b}": E.compare_pair(predictions[a], predictions[b]) for a, b in PAIRS}


def tickets(rows):
    slots = (rows.annual204 * rows.odds > D.THRESHOLD).groupby(rows.race_id).sum()
    bets = {}
    for arm in ARMS:
        ev = rows[arm] * rows.odds
        matched = ROI["choose"](rows, ev, slots).sort_values()
        picked = rows.index[ev.gt(D.THRESHOLD)]
        bets[arm] = {"equal_points": ROI["result"](rows, matched, rows.gross, D.STAKE)[0],
                     "existing_threshold": ROI["result"](rows, picked, rows.gross, D.STAKE)[0]}
    assert len({plan["equal_points"]["bets"] for plan in bets.values()}) == 1
    assert bets["annual204"]["equal_points"] == bets["annual204"]["existing_threshold"]
    return bets


def subgroups(rows):
    eligible = rows.eligible
    count = eligible.groupby(rows.race_id).transform("sum")
    mixed = rows.won & count.gt(0) & count.lt(rows.field_size)
    within = rows.won & eligible & count.gt(1)
    result, losses = {}, {}
    for arm in ARMS:
        prob = rows[arm]
        group = prob.where(eligible, 0).groupby(rows.race_id).transform("sum")
        mass = prob.groupby(rows.race_id).transform("sum")
        mixed_probability = (group / mass).loc[mixed].clip(1e-15, 1.0 - 1e-15)
        group_y = eligible.loc[mixed].to_numpy(float)
        within_probability = (prob.loc[within] / group.loc[within]).to_numpy(float)
        losses[arm] = -np.log(within_probability)
        result[arm] = {
            **D.subgroup_stats(rows, arm, eligible),
            "group_logloss": (float(-np.mean(group_y * np.log(mixed_probability)
                + (1 - group_y) * np.log1p(-mixed_probability))) if mixed.any() else None),
            "group_brier": float(np.mean((mixed_probability - group_y) ** 2)) if mixed.any() else None,
            "group_ece": float(ece_equal_mass(mixed_probability, group_y, bins=10)["ece"]) if mixed.any() else None,
            "within_group_nll": float(losses[arm].mean()) if within.any() else None,
        }
    contrasts = {}
    if within.any():
        days = rows.loc[within, "race_date"].to_numpy()
        for a, b in PAIRS:
            diff = pd.DataFrame({"day": days, "delta": losses[a] - losses[b]})
            ci = race_day_cluster_bootstrap_ci_v1(diff.groupby("day")["delta"].agg(list).to_dict(), alpha=.01)
            contrasts[f"{a}_vs_{b}"] = {"delta_nll": ci.point, "ci_low": ci.ci_low, "ci_high": ci.ci_high}
    return {"mixed_races": int(mixed.sum()), "within_races": int(within.sum()),
            "scores": result, "within_contrasts": contrasts, "tickets": tickets(rows.loc[eligible])}


def evaluate(case, fitted, field, engine):
    full = merge_case(field, case)
    reports = {}
    fallback = {}
    for arm, model in fitted["models"].items():
        probs = parent(full, model, engine)
        full[arm], fallback[arm] = BASE["calibrate"](full, full.c112.to_numpy(float) + D.WEIGHT * probs)
        predicts = full.eligible.groupby(full.race_id).transform("any")
        np.testing.assert_array_equal(full.loc[~predicts, arm], full.loc[~predicts, "annual204"])
    for year, rows in {"pooled": full, **{str(y): g for y, g in full.groupby("year")}}.items():
        range90 = rows.loc[rows.lead_minutes.between(90, 150)]
        targets = rows.loc[rows.eligible.groupby(rows.race_id).transform("any")]
        reports[year] = {
            "races": rows.race_id.nunique(), "quality": paired_quality(rows), "tickets": tickets(rows),
            "eligible": subgroups(rows), "races_with_eligible_quality": paired_quality(targets),
            "lead_90_150": {"races": range90.race_id.nunique(), "quality": paired_quality(range90),
                           "tickets": tickets(range90)},
        }
    return full, reports, fallback


def train_and_evaluate(reg, prep):
    engine = runpy.run_path(str(D.RESIDUAL_SOURCE))
    engine["check_gradient"]()
    train = inner_rows()
    if not FIT.exists():
        models = {}
        for name in NAMES:
            item = prep["patterns"][name]
            case = pd.read_parquet(E.verified(item["feature_file"]))
            rows = merge_case(train, case)
            models[name] = select_and_fit(rows, item["control"], item["extra"], engine)
            print(f"{name} fitting complete (penalty {models[name]['penalty']})", flush=True)
        C.write(FIT, C.seal({"registration_sha": reg["registration_sha"], "models": models,
                            "feature_proof": E.as_ref(PREP)}, "fit_sha"), immutable=True)
    fit = C.sealed(C.read(FIT), "fit_sha")
    assert fit["registration_sha"] == reg["registration_sha"] and E.verified(fit["feature_proof"]) == PREP
    # Load final holdout labels and settlement only after the six specifications are sealed.
    ref = D.registration()
    field = D.baseline(ref, engine)
    source = C.sealed(C.read(E.verified(reg["source"])), "source_sha")
    timestamps = pd.read_parquet(E.verified(source["target_rows"]), columns=KEYS + ["post_hhmm"])
    field = field.merge(timestamps, on=KEYS, validate="one_to_one", sort=False)
    field = field.merge(pd.read_parquet(E.verified(ref["payouts"])), on="race_id", validate="many_to_one", sort=False)
    hh, mm = divmod(field.post_hhmm.astype(int), 100)
    field["lead_minutes"] = hh * 60 + mm - 600
    field["gross"] = np.where(field.won, field.win_payoff_yen, 0)
    assert len(field) == 85515 and field.race_id.nunique() == 6249 and field.win_payoff_yen.ge(100).all()
    all_results = {}
    predictions = field[E.FIELDS + ["year", "lead_minutes", "annual204", "win_payoff_yen"]].copy()
    for name in NAMES:
        case = pd.read_parquet(E.verified(prep["patterns"][name]["feature_file"]))
        scores, periods, fallback = evaluate(case, fit["models"][name], field, engine)
        assert scores[E.FIELDS].equals(field[E.FIELDS])
        all_results[name] = {"periods": periods, "fallbacks": fallback, "scope": prep["patterns"][name]["presence"]}
        for col in ("eligible", "control", "pedigree"):
            predictions[f"{name}_{col}"] = scores[col]
        headline = periods["pooled"]["quality"]["pedigree_vs_annual204"]["delta_nll"]
        print(f"{name} evaluated; delta NLL {headline:+.7f}", flush=True)
    path = OUT / "paired-predictions.parquet"
    predictions.to_parquet(path, index=False)
    C.write(REPORT, C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "features": E.as_ref(PREP), "fit": E.as_ref(FIT),
        "predictions": E.as_ref(path), "start": field.race_date.min(), "end": field.race_date.max(),
        "race_count": 6249, "field_count": len(field), "annual_ensemble_sizes": {"2024": 3, "2025": 3, "2026": 15},
        "official_quote_proxy": "JRDB 10:00 win odds; early scope 90–150 minutes from published post",
        "results": all_results, "production_changes": 0,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sources", "run"))
    args = parser.parse_args()
    if not SOURCE.exists():
        materialize_sources()
    source = C.sealed(C.read(SOURCE), "source_sha")
    if args.stage == "sources":
        return
    if not REG.exists():
        register(source)
    reg = C.sealed(C.read(REG), "registration_sha")
    for item in reg["code"]:
        E.verified(item)
    assert E.verified(reg["source"]) == SOURCE and E.verified(reg["old_protocol"]) == D.REG
    if not PREP.exists():
        prepare(source, reg)
    prep = C.sealed(C.read(PREP), "prepare_sha")
    assert prep["registration_sha"] == reg["registration_sha"]
    if not REPORT.exists():
        train_and_evaluate(reg, prep)
    C.sealed(C.read(REPORT), "report_sha")


if __name__ == "__main__":
    main()
