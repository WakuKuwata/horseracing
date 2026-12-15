"""Compare fixed and annual S+K training with a historical choice of tree count."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.metrics import ece_equal_mass
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix

OUT = Path(__file__).resolve().parent
ART = OUT.parent
sys.path.insert(0, str(ART.parent))
WALK_CODE = ART / "sk-10am-walk-forward-20261123" / "walk_forward.py"
PARENT_CODE = ART / "sk-10am-blend209" / "parents.py"
W = runpy.run_path(str(WALK_CODE))
P = runpy.run_path(str(PARENT_CODE))
E, O, BASE, ROI = (W[name] for name in ("E", "objective_module", "BASE", "ROI"))
REG = OUT / "registration.json"
CHOICE = OUT / "selection.json"
INNER, OUTER = (2022, 2023), (2024, 2025, 2026)
SEEDS = W["SEEDS"]
CAP = W["ROUNDS"]
GRID = tuple(range(25, CAP + 1, 25))
ARMS = ("current204", "fixed_300", "annual_300", "fixed_early", "annual_early")
PAIRS = (
    ("annual_300", "fixed_300"),
    ("fixed_early", "fixed_300"),
    ("annual_early", "annual_300"),
    ("annual_early", "fixed_early"),
    ("annual_early", "current204"),
    ("fixed_early", "current204"),
)


def read_rows(reg, first, last):
    pins = reg["pins"]
    if last < 2024:
        pins = {"source": {"training": pins["source"]["training"]}}
    return W["read_subset"]({**reg, "pins": pins}, first, last)


def schema(reg, train):
    maps, seen = category_maps(train, reg["categorical"])
    return {k: reg[k] for k in ("numeric", "categorical")} | {
        "cat_maps": maps, "observed_categories": seen,
    }


def inner_receipt(parent, year, kind, seed):
    if year == 2023 and seed == 1:
        path = E.verified(parent["existing_2023_seed1"][kind])
        reg_path = E.verified(parent["previous_calibration_registration"])
    else:
        path = P["OUT"] / "fits" / str(year) / kind / str(seed) / "result.json"
        reg_path = P["REG"]
    assert E.read(path)["registration_sha"] == E.sha(reg_path)
    return path


def outer_receipt(walk, year, seed):
    if year == 2024:
        path = E.OUT / "fits" / "long_win" / str(seed) / "result.json"
        fit = E.read(path)
        assert fit["reg_sha"] == E.sha(E.REGISTRATION) and fit["mode"] == "long_win"
    else:
        path = W["job"](year, "expanding") / str(seed) / "fit.json"
        fit = E.read(path)
        assert fit["registration_sha"] == E.sha(W["REG"])
        evidence = walk["fit_manifests"][f"{year}/expanding"]
        assert path in (E.verified(item) for item in evidence["fits"])
    assert fit["seed"] == seed
    return path


def register():
    assert not REG.exists() and GRID[-1] == CAP == 300
    walk_reg, parent, source = W["registration"](scoring=True), P["registration"](), E.registration()
    walk_path = W["OUT"] / "report.json"
    walk = E.read(walk_path)
    assert E.verified(walk["registration"]) == W["REG"]
    assert walk_reg["fit_params"] == W["PARAMS"] and walk_reg["rounds"] == CAP
    assert walk_reg["numeric"] == source["numeric"] and walk_reg["categorical"] == source["categorical"]
    assert len(set(source["numeric"] + source["categorical"])) == 234
    inner, outer = {}, {}
    for year in INNER:
        inner[str(year)] = {
            kind: [E.as_ref(inner_receipt(parent, year, kind, s)) for s in SEEDS]
            for kind in ("winner", "market")
        } | {"old112": parent["old112_models"][str(year)]}
    for year in OUTER:
        outer[str(year)] = [E.as_ref(outer_receipt(walk, year, s)) for s in SEEDS]
    oof_path = P["OUT"] / "blend-model.json"
    E.write(REG, {
        "code": E.as_ref(__file__),
        "walk_code": E.as_ref(WALK_CODE),
        "parent_code": E.as_ref(PARENT_CODE),
        "walk_report": E.as_ref(walk_path),
        "walk_registration": E.as_ref(W["REG"]),
        "oof_registration": E.as_ref(P["REG"]),
        "oof_reference": E.read(oof_path)["oof"],
        "pins": walk_reg["pins"],
        "numeric": source["numeric"],
        "categorical": source["categorical"],
        "inner_years": list(INNER),
        "outer_years": list(OUTER),
        "seeds": list(SEEDS),
        "stopping_candidates": list(GRID),
        "selection_rule": "Minimum race-weighted pooled 2022/2023 winner NLL. Within 1e-12 of the minimum choose the smaller tree count.",
        "selection_calibration": "Exponent 1.0 for both historical selection folds. Production exponent used for 2024–26 only.",
        "selection_market_and_112": "For each selection year, 3-seed OOF market and 112 trained through prior year. One fixed checkpoint applied to both retraining strategies.",
        "validation_fits": inner,
        "evaluation_fits": outer,
        "frozen_training_years": [2010, 2023],
        "annual_training_years": {str(y): [2010, y - 1] for y in OUTER},
        "comparisons": [list(p) for p in PAIRS],
        "quality_groups": {
            "morning_odds_rank": ["1", "2–3", "4–6", "7+"],
            "current_ev_threshold_band": [1.1, 1.3],
            "rank_tie_break": "horse number",
        },
        "receipt_probe": "2022 held-out fold seed 1 is retrained to selected tree count for native prefix equivalence.",
        "historical_evaluation_previously_used": True,
        "automatic_production_adoption": False,
    })
    W["emit"]("registered", registration_sha=E.sha(REG))


def registration():
    reg = E.read(REG)
    for key in ("code", "walk_code", "parent_code", "walk_report", "walk_registration", "oof_registration", "oof_reference"):
        E.verified(reg[key])
    assert E.verified(reg["code"]) == Path(__file__).resolve()
    assert reg["stopping_candidates"] == list(GRID) and reg["comparisons"] == [list(p) for p in PAIRS]
    return reg


def winner_booster(reg, fit):
    model = lgb.Booster(model_file=str(E.verified(fit["model"])))
    assert model.feature_name() == reg["numeric"] + reg["categorical"]
    assert model.current_iteration() == CAP
    return model


def race_losses(frame, raw):
    sizes = O.sizes_from_ids(frame.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    q = raw / np.repeat(np.add.reduceat(raw, starts), sizes)
    return -np.log(q[frame.won.to_numpy(bool)])


def combine(parent, sizes, market_bump, old_contribution):
    winner = O.probabilities(np.log(parent) + market_bump, sizes)
    return old_contribution + E.CONDITIONAL_WEIGHT * winner


def check_inner_winner(reg, year, train, held, matrix):
    models = []
    for seed, item in zip(SEEDS, reg["validation_fits"][str(year)]["winner"], strict=True):
        fit = E.read(E.verified(item))
        assert fit["forecast_year"] == year and fit["training_through"] == train.race_date.max()
        if (year, seed) != (2023, 1):
            assert fit["training_races"] == train.race_id.nunique()
        saved = pd.read_parquet(E.verified(fit["prediction"]))
        assert saved[E.FIELDS].equals(held[E.FIELDS])
        model = winner_booster(reg, fit)
        np.testing.assert_array_equal(model.predict(matrix, num_iteration=CAP, raw_score=True, num_threads=1), saved.raw_score)
        models.append(model)
    return models


def select():
    reg = registration()
    assert not CHOICE.exists()
    reference = pd.read_parquet(E.verified(reg["oof_reference"]))
    by_year, evidence = {}, {}
    for year in INNER:
        train, held = read_rows(reg, 2010, year - 1), read_rows(reg, year, year)
        assert train.race_date.max() < held.race_date.min()
        assert not set(train.race_id).intersection(held.race_id)
        spec = schema(reg, train)
        x = design_matrix(held, spec)
        sizes = O.sizes_from_ids(held.race_id.to_numpy())
        models = check_inner_winner(reg, year, train, held, x)
        refs = reg["validation_fits"][str(year)]
        moves, old112 = [], []
        for item in refs["market"]:
            fit = E.read(E.verified(item))
            assert fit["forecast_year"] == year and fit["training_through"] == train.race_date.max()
            E.verified(fit["model"])
            saved = pd.read_parquet(E.verified(fit["prediction"]))
            assert saved[E.FIELDS].equals(held[E.FIELDS])
            moves.append(saved.raw_score.to_numpy(float))
        bump = E.CORRECTION_WEIGHT * BASE["R"].movement(np.mean(moves, axis=0), held.q.to_numpy(float), sizes)
        for item in refs["old112"]:
            old_spec = E.read(E.verified(item["schema"]))
            assert old_spec["training_cutoff"] == f"{year - 1}-12-31"
            model = lgb.Booster(model_file=str(E.verified(item["model"])))
            old112.append(model.predict(design_matrix(held, old_spec), num_threads=1))
        old112 = np.mean(old112, axis=0)
        target = reference.loc[reference.year.eq(year)].reset_index(drop=True)
        assert target[E.FIELDS].equals(held[E.FIELDS])
        np.testing.assert_allclose(old112, target.p112, rtol=0, atol=1e-12)
        old_contribution = (1 - E.CONDITIONAL_WEIGHT) * old112
        by_year[year] = {}
        for rounds in GRID:
            members = [O.probabilities(model.predict(x, num_iteration=rounds, raw_score=True, num_threads=1), sizes) for model in models]
            parent = np.mean(members, axis=0)
            raw = combine(parent, sizes, bump, old_contribution)
            if rounds == CAP:
                np.testing.assert_allclose((raw - old_contribution) / E.CONDITIONAL_WEIGHT, target.p204, rtol=0, atol=1e-12)
            by_year[year][rounds] = float(race_losses(held, raw).sum())
        evidence[str(year)] = {
            "training_first": train.race_date.min(),
            "training_last": train.race_date.max(),
            "validation_races": len(sizes),
            "validation_first": held.race_date.min(),
            "validation_last": held.race_date.max(),
        }
        W["emit"]("selection_fold_complete", year=year, races=len(sizes))
    counts = [evidence[str(y)]["validation_races"] for y in INNER]
    curve = {
        str(t): {
            **{str(y): by_year[y][t] / n for y, n in zip(INNER, counts, strict=True)},
            "pooled": sum(by_year[y][t] for y in INNER) / sum(counts),
        } for t in GRID
    }
    lowest = min(row["pooled"] for row in curve.values())
    best = next(t for t in GRID if curve[str(t)]["pooled"] <= lowest + 1e-12)
    E.write(CHOICE, {
        "registration": E.as_ref(REG),
        "evidence": evidence,
        "curve": curve,
        "selected_rounds": best,
        "selection_races": sum(counts),
    })
    W["emit"]("stopping_rounds_frozen", rounds=best, races=sum(counts), sha=E.sha(CHOICE))


def selected():
    choice = E.read(CHOICE)
    assert E.verified(choice["registration"]) == REG
    assert choice["selected_rounds"] in GRID
    return choice["selected_rounds"]


def verify_fit():
    reg, rounds = registration(), selected()
    path = OUT / "prefix-equivalence.json"
    assert not path.exists() and not (OUT / "prefix-verification-model.txt").exists()
    year, seed = INNER[0], SEEDS[0]
    train, held = read_rows(reg, 2010, year - 1), read_rows(reg, year, year)
    spec = schema(reg, train)
    x, xt = design_matrix(train, spec), design_matrix(held, spec)
    sizes = O.sizes_from_ids(train.race_id.to_numpy())
    labels = train.won.to_numpy(float)
    dataset = lgb.Dataset(x, label=labels, feature_name=reg["numeric"] + reg["categorical"],
                          categorical_feature=list(range(len(reg["numeric"]), len(reg["numeric"]) + len(reg["categorical"]))))
    objective = O.conditional_objective(sizes, labels)
    start = monotonic()
    W["emit"]("prefix_verification_fit_start", year=year, seed=seed, rounds=rounds, training_races=len(sizes))
    model = lgb.train({**W["PARAMS"], "objective": objective, "seed": seed},
                      dataset, num_boost_round=rounds)
    assert model.current_iteration() == rounds
    fit = E.read(E.verified(reg["validation_fits"][str(year)]["winner"][0]))
    original = winner_booster(reg, fit)
    reference = original.predict(xt, num_iteration=rounds, raw_score=True, num_threads=1)
    output = OUT / "prefix-verification-model.txt"
    model.save_model(str(output))
    replay = lgb.Booster(model_file=str(output))
    assert replay.current_iteration() == rounds
    np.testing.assert_array_equal(replay.predict(xt, raw_score=True, num_threads=1), reference)
    E.write(path, {
        "registration": E.as_ref(REG), "selection": E.as_ref(CHOICE),
        "model": E.as_ref(output), "original": fit["model"], "year": year, "seed": seed,
        "rounds": rounds, "training_races": len(sizes), "prediction_rows": len(held),
        "raw_prediction_bit_equal": True, "seconds": monotonic() - start,
    })
    W["emit"]("prefix_verification_fit_complete", result=str(path), seconds=monotonic() - start)


def outer_members(reg, year, rounds, held):
    train = read_rows(reg, 2010, year - 1)
    assert train.race_date.max() < held.race_date.min() and not set(train.race_id).intersection(held.race_id)
    spec = schema(reg, train)
    x = design_matrix(held, spec)
    sizes = O.sizes_from_ids(held.race_id.to_numpy())
    predictions = {t: [] for t in (CAP, rounds)}
    for item in reg["evaluation_fits"][str(year)]:
        fit = E.read(E.verified(item))
        saved = pd.read_parquet(E.verified(fit["prediction"]))
        if year == 2024:
            assert fit["rounds"] == CAP
            assert saved[E.FIELDS].equals(held[E.FIELDS])
            name = "value"
        else:
            assert fit["test_year"] == year and fit["train_start"] == train.race_date.min()
            assert fit["train_end"] == train.race_date.max()
            assert fit["train_races"] == train.race_id.nunique() and fit["train_rows"] == len(train)
            assert E.read(E.verified(fit["feature_spec"])) == spec
            assert saved[E.FIELDS].equals(held[E.FIELDS])
            name = "parent"
        model = winner_booster(reg, fit)
        for t in predictions:
            raw = model.predict(x, num_iteration=t, raw_score=True, num_threads=1)
            predictions[t].append(O.probabilities(raw, sizes))
        np.testing.assert_array_equal(predictions[CAP][-1], saved[name])
    return {k: np.mean(values, axis=0) for k, values in predictions.items()}


def price_actions(sample, gross):
    budget = (sample.current204 * sample.odds > 1.2).groupby(sample.race_id).sum()
    results, daily = {}, {}
    for arm in ARMS:
        picked = ROI["choose"](sample, sample[arm] * sample.odds, budget)
        results[arm], daily[arm] = ROI["result"](sample, picked, gross, 100)
    comparisons = {}
    for candidate, control in (*PAIRS, ("annual_300", "current204")):
        a, b = daily[candidate], daily[control]
        assert a.stake_yen.equals(b.stake_yen)
        delta = (a.return_yen - b.return_yen).to_numpy()
        comparisons[f"{candidate}_vs_{control}"] = {
            "delta_roi": results[candidate]["roi"] - results[control]["roi"],
            "delta_profit_yen": results[candidate]["profit_yen"] - results[control]["profit_yen"],
            "ci95": ROI["interval"](delta, b.stake_yen.to_numpy()),
        }
    return {"metrics": results, "comparisons": comparisons, "skipped_races": int(budget.eq(0).sum())}


def grouped_quality(sample):
    ordered = sample.sort_values(["race_id", "odds", "horse_number"])
    rank = (ordered.groupby("race_id", sort=False).cumcount() + 1).reindex(sample.index)
    groups = {
        "odds_rank_1": rank.eq(1),
        "odds_rank_2_3": rank.between(2, 3),
        "odds_rank_4_6": rank.between(4, 6),
        "odds_rank_7_plus": rank.ge(7),
        "current_ev_1.1_to_1.3": (sample.current204 * sample.odds).between(1.1, 1.3),
    }
    result = {}
    for group, mask in groups.items():
        rows = sample.loc[mask]
        observed = float(rows.won.mean())
        result[group] = {
            "horses": len(rows),
            "races": int(rows.race_id.nunique()),
            "observed_win_rate": observed,
            "metrics": {
                arm: {
                    "mean_win_probability": float(rows[arm].mean()),
                    "mean_error": float(rows[arm].mean()) - observed,
                    "ece": ece_equal_mass(rows[arm], rows.won, bins=10)["ece"],
                }
                for arm in ARMS
            },
        }
    return result


def evaluate():
    reg, rounds = registration(), selected()
    proof = OUT / "prefix-equivalence.json"
    check = E.read(proof)
    assert E.verified(check["registration"]) == REG and E.verified(check["selection"]) == CHOICE
    assert check["raw_prediction_bit_equal"]
    E.verified(check["model"])
    held = read_rows(reg, min(OUTER), max(OUTER))
    assert (len(held), held.race_id.nunique()) == (85515, 6249)
    pinned = E.read(E.verified(reg["walk_report"]))
    benchmark = pd.read_parquet(E.verified(pinned["predictions"]))
    assert benchmark[E.FIELDS].equals(held[E.FIELDS])
    panels = BASE["incumbent_inputs"](reg["pins"], held)
    frozen = outer_members(reg, OUTER[0], rounds, held)
    parts, fallback = [], {}
    for year, (use, field, sizes, bump, c112, current, n_fallback) in panels.items():
        field["current204"] = current
        annual = {t: parent[use] for t, parent in frozen.items()} if year == OUTER[0] else outer_members(reg, year, rounds, held.loc[use].reset_index(drop=True))
        case = {
            "fixed_300": frozen[CAP][use],
            "annual_300": annual[CAP],
            "fixed_early": frozen[rounds][use],
            "annual_early": annual[rounds],
        }
        fallback[str(year)] = {"current204": n_fallback}
        for arm, parent in case.items():
            published = combine(parent, sizes, bump, c112)
            field[arm], fallback[str(year)][arm] = BASE["calibrate"](field, published)
        for arm, prior in (("current204", "current204"), ("fixed_300", "frozen_2023_3seed"), ("annual_300", "expanding")):
            np.testing.assert_array_equal(field[arm], benchmark.loc[use, prior])
        if year == OUTER[0]:
            np.testing.assert_array_equal(field.fixed_early, field.annual_early)
        parts.append(field)
        W["emit"]("evaluation_predictions_complete", year=year, races=len(sizes))
    frame = pd.concat(parts, ignore_index=True)
    assert frame[E.FIELDS].equals(held[E.FIELDS])
    assert frame[list(ARMS)].apply(lambda s: s.between(0, 1).all()).all()
    close = pd.read_parquet(E.verified(reg["pins"]["closing"]), columns=E.C.KEYS + ["odds", "won", "race_date"])
    close = close.rename(columns={"odds": "close", "won": "close_won", "race_date": "close_date"})
    scored = frame.merge(close, on=E.C.KEYS, how="left", validate="one_to_one", sort=False)
    assert scored[E.FIELDS].equals(frame[E.FIELDS]) and scored.close.ge(1).all()
    assert scored.won.equals(scored.close_won) and scored.race_date.equals(scored.close_date)
    gross = (100 * scored.won * scored.close).round().astype(int)
    results = {}
    for period in ("2024", "2025", "2026", "pooled"):
        sample = scored if period == "pooled" else scored.loc[scored.race_date.str.startswith(period)]
        predictions = {a: sample[E.FIELDS].assign(p_raw=sample[a]) for a in ARMS}
        comparisons = {
            f"{a}_vs_{b}": E.compare_pair(predictions[a], predictions[b])
            for a, b in (*PAIRS, ("annual_300", "current204"))
        }
        metrics = {
            "current204": comparisons["annual_early_vs_current204"]["control"],
            "fixed_300": comparisons["fixed_early_vs_fixed_300"]["control"],
            "annual_300": comparisons["annual_early_vs_annual_300"]["control"],
            "fixed_early": comparisons["fixed_early_vs_fixed_300"]["candidate"],
            "annual_early": comparisons["annual_early_vs_annual_300"]["candidate"],
        }
        results[period] = {
            "races": int(sample.race_id.nunique()),
            "metrics": metrics,
            "precision_pairs": comparisons,
            "quality_by_group": grouped_quality(sample),
            "matched_roi_proxy": price_actions(sample, gross),
        }
    output = OUT / "paired-predictions.parquet"
    assert not output.exists()
    frame.to_parquet(output, index=False)
    E.write(OUT / "report.json", {
        "status": "COMPLETED",
        "registration": E.as_ref(REG),
        "selection": E.as_ref(CHOICE),
        "fit_verification": E.as_ref(proof),
        "predictions": E.as_ref(output),
        "selected_rounds": rounds,
        "prior_300_predictions_bit_equal": True,
        "reused_s_k_models": {"selection": 6, "evaluation": 9},
        "new_technical_verification_fits": 1,
        "first_date": held.race_date.min(),
        "last_date": held.race_date.max(),
        "market_and_112_fixed_across_outer_arms": True,
        "calibration_fallbacks": fallback,
        "roi": "JRDB 10am purchase quote and JRDB closing odds settlement proxy, matched per-race budget, 100 yen per stake",
        "evaluation_dates_previously_seen": True,
        "original_historical_files_pit_proven": False,
        "production_changes": 0,
        "network_requests": 0,
        "database_reads": 0,
        "database_writes": 0,
        "results": results,
    })
    W["emit"]("complete", report=str(OUT / "report.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "select": select, "verify-fit": verify_fit, "evaluate": evaluate}
    parser.add_argument("action", choices=tuple(actions))
    actions[parser.parse_args().action]()
