"""Fit 500 separate accuracy and payout hypotheses against the active 10:00 recipe."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_10am_feature_search as prior
from scripts import jrdb_10am_feature_winner as winner
from scripts import jrdb_10am_purchase_live as live
from scripts import jrdb_10am_winner_lifecycle as storage
from scripts import jrdb_long_10am_purchase_policies as payout_study


C, O = prior.C, prior.O
OUT = prior.OUT.with_name("sk-10am-dual-search-500-20261127")
META = prior.META[:-1]
YEARS = {"development": [2021, 2022, 2023], "confirmation": [2024, 2025, 2026]}
WORKERS = 2
BASE = ("morning_rank", "log_quote", "q_entropy_norm", "field_size", "current_log_disagreement",
        "current_margin", "current_rank_gap", "payout_market_gap")
BLOCKS = {
    "idm_consensus": ("jrdb197_k_idm_rank_frac", "jrdb197_s_mean3_idm", "jrdb197_s_max5_idm", "market_relative_idm"),
    "pace_match": ("jrdb190_r_peer_front_share", "jrdb190_r_self_frontness_x_peer_pressure", "late_pace_interaction"),
    "early_position": ("jrdb197_k_start_index", "jrdb197_k_deokure_rate", "jrdb181_p_mean3_early_position_frac"),
    "workout_relative": ("jrdb179_workout_index", "jrdb179_finish_index", "relative_finish_workout", "workout_vs_form"),
    "race_clock": ("history_count", "history_sd5", "clock_peak_context", "clock_surface_relative"),
    "rank_volatility": ("avg_last3_finish", "best_finish_last5", "prev_finish_pct", "prev_margin_sec", "relative_form_spread"),
    "stable_transition": ("jrdb179_starts_since_entry", "jrdb179_stable_days", "days_since_last", "stable_change_risk"),
    "suitability": ("dist_change", "jrdb197_k_omo_aptitude", "jrdb197_k_distance_aptitude", "relative_distance_penalty"),
    "experience": ("age", "career_starts", "class_change", "is_debut", "novice_share"),
    "connections": ("jockey_excess_365", "trainer_excess_365", "combo_starts_all", "connections_agreement"),
    "book_shape": ("fav_q", "odds_gap12", "n_odds_under_10", "current_book_top3", "current_market_top3_gap"),
    "consensus_tips": ("jrdb197_k_sogo_index", "jrdb197_k_info_index", "jrdb197_k_tokutei_honmei", "tip_rank_disagreement"),
    "venue_context": ("frame", "race_number", "month", "jockey_weight", "relative_weight"),
    "missing_signal": ("coverage_idm", "coverage_workout", "coverage_clock", "coverage_aptitude"),
}
PROFILES = {
    "accuracy": (
        {"window": 0, "trees": 24, "leaves": 5, "depth": 2, "weighting": "uniform", "strength": 0.75},
        {"window": 4, "trees": 32, "leaves": 7, "depth": 3, "weighting": "uniform", "strength": 0.85},
        {"window": 0, "trees": 28, "leaves": 7, "depth": 3, "weighting": "recent", "strength": 0.75},
        {"window": 0, "trees": 24, "leaves": 5, "depth": 2, "weighting": "uncertain", "strength": 0.85},
        {"window": 0, "trees": 20, "leaves": 4, "depth": 2, "weighting": "short_favorite", "strength": 0.65},
    ),
    "roi": (
        {"window": 0, "trees": 20, "leaves": 5, "depth": 2, "objective": "gamma", "target": "ratio", "strength": 0.75},
        {"window": 3, "trees": 28, "leaves": 7, "depth": 3, "objective": "gamma", "target": "ratio", "strength": 0.75},
        {"window": 0, "trees": 24, "leaves": 5, "depth": 2, "objective": "gamma", "target": "winsorized_ratio", "strength": 0.65},
        {"window": 0, "trees": 24, "leaves": 5, "depth": 2, "objective": "quantile", "target": "log_ratio", "strength": 0.65},
        {"window": 4, "trees": 24, "leaves": 7, "depth": 3, "objective": "regression_l1", "target": "log_ratio", "strength": 0.75},
    ),
}


def proposals():
    variants = tuple((key,) for key in BLOCKS) + tuple(sorted(combinations(BLOCKS, 2), key=C.digest))[:36]
    out = []
    for group in variants:
        cols = list(dict.fromkeys([*BASE, *(col for block in group for col in BLOCKS[block])]))
        for j in range(5):
            for family in PROFILES:
                spec = {"family": family, "blocks": list(group), "columns": cols, "profile": PROFILES[family][j]}
                out.append({"round": len(out) + 1, "id": C.digest(spec), **spec})
    assert len(out) == len({t['id'] for t in out}) == 500
    return out


def register(directory):
    from scripts import jrdb_10am_dual_metrics as scoring

    plan = directory / "registration.json"
    if not plan.exists():
        active = live.load_release()
        model = C.sealed(C.read(winner.verified(active["winner_adjustment"]["manifest"])), "manifest_sha")
        C.require(model["round"] == 204, "DUAL_BASELINE_ROUND_CHANGED")
        report = C.sealed(C.read(prior.OUT / "report.json"), "report_sha")
        held = next(row for row in report["confirmed"] if row["round"] == model["round"])
        dev_path = prior.OUT / "rounds" / "204" / "development.json"
        dev = C.sealed(C.read(dev_path), "result_sha")
        C.require(held["id"] == dev["id"] and model["columns"] == held["features"], "DUAL_BASELINE_FEATURES_CHANGED")
        payout = C.sealed(C.read(payout_study.REPORT), "report_sha")
        trials = proposals()
        C.write(plan, C.seal({"registered_at": datetime.now(UTC).isoformat(), "trials": trials, "years": YEARS,
                  "training_first_year": 2019, "selection": {"accuracy_finalists": 10, "roi_finalists": 10, "joint_pairs": 4},
                  "code": [winner.ref(p) for p in (__file__, scoring.__file__, prior.__file__, O.__file__)],
                  "active_release": winner.ref(live.RELEASE), "winner": active["winner_adjustment"]["manifest"],
                  "payout_model": active["model"], "rule": active["purchase_rule"], "min_accuracy_delta": -0.001,
                  "prior_feature_registration": winner.ref(prior.OUT / "registration.json"),
                  "baseline_winner_dev": dev["forecasts"], "baseline_winner_final": held["forecast_refs"],
                  "payout_report": winner.ref(payout_study.REPORT), "payout_and_settlement": payout["predictions"],
                  "bootstrap": {"seed": 6502, "samples": 10000, "confidence": 0.95},
                  "caveats": ["historical JRDB SED field labelled 10:00", "cash returns from JRDB HJC historical settlements",
                              "confirmation years previously used for research", "single-win, flat stake JPY 100"]},
                  "registration_sha"), immutable=True)
    reg = C.sealed(C.read(plan), "registration_sha")
    for item in [*reg["code"], reg["winner"], reg["payout_model"], reg["prior_feature_registration"],
                 reg["payout_report"], reg["payout_and_settlement"], *reg["baseline_winner_dev"], *reg["baseline_winner_final"]]:
        winner.verified(item)
    return reg


def features(rows):
    race = rows.groupby("race_id", sort=False)
    relative = lambda col: race[col].rank(method="average", pct=True)
    share = rows.current / race.current.transform("sum")
    top = rows.current.where(race.current.rank(method="min", ascending=False).le(3), 0)
    market = np.exp(rows.log_market_probability)
    top3 = top.groupby(rows.race_id, sort=False).transform("sum") / race.current.transform("sum")
    market_top3 = market.where(rows.morning_rank.le(3), 0).groupby(rows.race_id, sort=False).transform("sum")
    return rows.assign(
        log_quote=np.log(rows.odds), current_log_disagreement=np.log(share) - rows.log_market_probability,
        current_margin=np.log(rows.current / race.current.transform("max")),
        current_rank_gap=(race.current.rank(method="min", ascending=False) - rows.morning_rank) / rows.field_size,
        payout_market_gap=np.log(rows.payout / rows.odds), market_relative_idm=relative("jrdb197_s_mean3_idm") - (1 - rows.morning_rank / rows.field_size),
        late_pace_interaction=rows.jrdb181_p_mean3_finish_gain_from_final_corner_frac * rows.jrdb190_r_peer_front_share,
        relative_finish_workout=relative("jrdb179_finish_index"), workout_vs_form=relative("jrdb179_workout_index") - relative("jrdb197_s_mean3_idm"),
        clock_peak_context=rows.history_last - rows.history_mean3, clock_surface_relative=relative("surface_mean3"),
        relative_form_spread=relative("avg_last3_finish") - relative("best_finish_last5"),
        stable_change_risk=np.log1p(rows.days_since_last.clip(lower=0)) * rows.jrdb179_second_in_stable,
        relative_distance_penalty=rows.dist_change.abs() * (1 - share),
        novice_share=rows.career_starts.le(2).groupby(rows.race_id, sort=False).transform("mean"),
        connections_agreement=rows.jockey_excess_365 * rows.trainer_excess_365,
        current_book_top3=top3, current_market_top3_gap=top3 - market_top3,
        tip_rank_disagreement=relative("jrdb197_k_sogo_index") - (1 - rows.morning_rank / rows.field_size),
        relative_weight=rows.jockey_weight - race.jockey_weight.transform("median"),
        coverage_idm=race.jrdb197_s_mean3_idm.transform("count") / rows.field_size,
        coverage_workout=race.jrdb179_finish_index.transform("count") / rows.field_size,
        coverage_clock=race.history_mean3.transform("count") / rows.field_size,
        coverage_aptitude=race.jrdb197_k_distance_aptitude.transform("count") / rows.field_size)


def input_panel(directory, reg):
    path = directory / "inputs.json"
    if path.exists():
        proof = C.sealed(C.read(path), "inputs_sha")
        C.require(proof["registration_sha"] == reg["registration_sha"], "DUAL_INPUT_REGISTRATION_DIFFERS")
        return winner.verified(proof["panel"])
    old = C.sealed(C.read(winner.verified(reg["prior_feature_registration"])), "registration_sha")
    archive = prior.panel_frame(old, "confirmation").loc[lambda x: x.year.ge(2019)].reset_index(drop=True)
    current = pd.concat([pd.read_parquet(winner.verified(ref)) for ref in reg["baseline_winner_dev"] + reg["baseline_winner_final"]], ignore_index=True)
    pd.testing.assert_frame_equal(archive[prior.META], current[prior.META], check_dtype=False, check_exact=True)
    cash = pd.read_parquet(winner.verified(reg["payout_and_settlement"]),
                           columns=[*META, "p_win_10am", "winner_payout_multiplier", "actual_return_yen"], filters=[("year", ">=", 2019)])
    matched = current.merge(cash, on=META, how="left", validate="one_to_one", indicator=True)
    C.require(len(current) == len(matched) == 239004 and matched._merge.eq("both").all(), "DUAL_SETTLEMENT_DOES_NOT_MATCH")
    np.testing.assert_array_equal(matched.current, matched.p_win_10am)
    rows = features(archive.assign(current=matched.candidate, payout=matched.winner_payout_multiplier, actual_return_yen=matched.actual_return_yen))
    extra = sorted(set(c for trial in reg["trials"] for c in trial["columns"]))
    cols = [*META, "current", "payout", "actual_return_yen", *extra]
    assert not rows.duplicated(winner.KEYS).any() and np.isfinite(rows.payout).all() and rows.payout.ge(1).all()
    assert (rows.actual_return_yen.gt(0) == rows.won).all() and not np.isinf(rows[extra].to_numpy(float)).any()
    panel = directory / "inputs.parquet"
    storage.save_new_file(panel, lambda stream: rows[cols].to_parquet(stream, index=False))
    C.write(path, C.seal({"registration_sha": reg["registration_sha"], "panel": winner.ref(panel),
             "by_year": {str(y): int(part.race_id.nunique()) for y, part in rows.groupby("year")}}, "inputs_sha"), immutable=True)
    return panel


class Panel:
    def __init__(self, path, rule):
        from scripts.jrdb_10am_dual_metrics import PanelMetrics

        self.rows = pd.read_parquet(path)
        self.positions = {name: i for i, name in enumerate(self.rows.columns[len(META) + 3:])}
        self.values = self.rows[list(self.positions)].to_numpy(float)
        self.slices = {int(y): slice(int(p.index[0]), int(p.index[-1]) + 1) for y, p in self.rows.groupby("year", sort=True)}
        self.years = self.rows.year.to_numpy()
        self.scorers = {key: PanelMetrics(self.rows.iloc[self.scope(years)], rule) for key, years in YEARS.items()}

    def scope(self, years):
        return slice(self.slices[years[0]].start, self.slices[years[-1]].stop)


_panel = None


def start_worker(panel, rule):
    global _panel
    _panel = Panel(panel, rule)


def train_weights(frame, year, mode):
    if mode == "recent":
        return np.exp2(-(year - 1 - frame.year.to_numpy()) / 2)
    if mode == "uncertain":
        return 0.65 + frame.q_entropy_norm.to_numpy()
    if mode == "short_favorite":
        leader = frame.groupby("race_id", sort=False).current.transform("max")
        return 0.6 + leader.to_numpy()
    return 1.0


def fit_model(trial, xs, rows, year):
    cfg = trial["profile"]
    params = {**prior.previous.PARAMETERS, "num_leaves": cfg["leaves"], "max_depth": cfg["depth"],
              "min_data_in_leaf": 240 if trial["family"] == "accuracy" else 95}
    if trial["family"] == "accuracy":
        label = rows.won.to_numpy(float)
        offset = np.log(rows.current.to_numpy())
        loss = O.conditional_objective(O.sizes_from_ids(rows.race_id), label)
        weights = train_weights(rows, year, cfg["weighting"])
        checked = False

        def objective(scores, data):
            nonlocal checked
            if not checked:
                np.testing.assert_array_equal(scores, offset)
                checked = True
            grad, hess = loss(scores, data)
            return grad * weights, hess * weights

        data = lgb.Dataset(xs, label=label, init_score=offset, feature_name=trial["columns"])
        model = lgb.train({**params, "objective": objective}, data, num_boost_round=cfg["trees"])
        assert checked
    else:
        won = rows.won.to_numpy()
        target = rows.actual_return_yen.to_numpy()[won] / (100 * rows.payout.to_numpy()[won])
        if cfg["target"] == "winsorized_ratio":
            target = np.minimum(target, np.quantile(target, 0.95))
        elif cfg["target"] == "log_ratio":
            target = np.log(target)
        data = lgb.Dataset(xs[won], label=target, feature_name=trial["columns"])
        model = lgb.train({**params, "objective": cfg["objective"], "alpha": 0.60}, data, num_boost_round=cfg["trees"])
    assert model.current_iteration() == cfg["trees"]
    return model


def year_fit(trial, phase, directory, reg_sha, year):
    panel, profile = _panel, trial["profile"]
    first = max(2019, year - profile["window"]) if profile["window"] else 2019
    train, held = panel.scope([first, year - 1]), panel.slices[year]
    rows, test = panel.rows.iloc[train], panel.rows.iloc[held]
    assert rows.race_date.max() < test.race_date.min() and rows.year.max() == year - 1
    columns = [panel.positions[name] for name in trial["columns"]]
    xt = panel.values[held][:, columns]
    receipt = directory / str(year) / "fit.json"
    model_path = receipt.with_name("model.txt")
    identifies = {"trial_id": trial["id"], "phase": phase, "registration_sha": reg_sha, "year": year}
    if receipt.exists():
        proof = C.sealed(C.read(receipt), "fit_sha")
        assert all(proof[key] == value for key, value in identifies.items())
        model = lgb.Booster(model_file=str(winner.verified(proof["model"])))
    else:
        model = fit_model(trial, panel.values[train][:, columns], rows, year)
        native = model.model_to_string().encode()
        storage.save_new_file(model_path, lambda stream: stream.write(native))
        replay = lgb.Booster(model_file=str(model_path))
        np.testing.assert_array_equal(model.predict(xt, raw_score=True, num_threads=1), replay.predict(xt, raw_score=True, num_threads=1))
        proof = C.seal({**identifies, "train_first": rows.race_date.min(), "train_last": rows.race_date.max(),
                       "test_first": test.race_date.min(), "training_races": int(rows.won.sum()), "test_races": int(test.won.sum()),
                       "native_reload_exact": True, "model": winner.ref(model_path)}, "fit_sha")
        C.write(receipt, proof, immutable=True)
    if trial["family"] == "accuracy":
        baseline = test[winner.KEYS + ["odds"]].assign(p_raw=test.current)
        p, _ = winner.adjust(baseline, model.predict(xt, raw_score=True, num_threads=1), profile["strength"])
        return p, winner.ref(receipt)
    ratio = model.predict(xt, num_threads=1)
    if profile["target"] == "log_ratio":
        ratio = np.exp(np.clip(ratio, -2, 2))
    multiplier = np.clip(ratio, 0.55, 1.65) ** profile["strength"]
    return np.maximum(1, test.payout.to_numpy() * multiplier), winner.ref(receipt)


def trial_run(trial, phase, output, reg_sha):
    directory = output / "rounds" / f"{trial['round']:03d}" / phase
    receipt = directory / "result.json"
    if receipt.exists():
        rec = C.sealed(C.read(receipt), "result_sha")
        assert rec["id"] == trial["id"] and rec["registration_sha"] == reg_sha
        return rec
    values, fits = zip(*(year_fit(trial, phase, directory, reg_sha, year) for year in YEARS[phase]), strict=True)
    forecasts = np.concatenate(values)
    frame = _panel.rows.iloc[_panel.scope(YEARS[phase])]
    p, payout = (forecasts, frame.payout.to_numpy()) if trial["family"] == "accuracy" else (frame.current.to_numpy(), forecasts)
    score = _panel.scorers[phase].evaluate(p, payout)
    refs = {}
    if phase == "confirmation":
        path = directory / "forecast.npy"
        storage.save_new_file(path, lambda stream: np.save(stream, forecasts, allow_pickle=False))
        refs["forecast"] = winner.ref(path)
    result = C.seal({**trial, "registration_sha": reg_sha, "phase": phase, "folds": fits, "score": score, **refs}, "result_sha")
    C.write(receipt, result, immutable=True)
    return result


def choose(history, sizes):
    accuracy = [r for r in history if r["family"] == "accuracy"]
    roi = [r for r in history if r["family"] == "roi"]
    accuracy.sort(key=lambda r: (r["score"]["overall"]["delta_nll"], r["round"]))

    def robust(r):
        score = r["score"]
        overall = score["overall"]["live"]
        values = [score[k]["live"]["delta_roi"] for k in ("without_top5_days", "without_top10_days")]
        worst = min([overall["delta_roi"], *values])
        return (overall["bets"] < 400, -worst, -overall["delta_profit_yen"], r["round"])

    roi.sort(key=robust)
    return accuracy[:sizes["accuracy_finalists"]], roi[:sizes["roi_finalists"]]


def comparison(panel, phase, results, shortlisted, bootstrap):
    held = panel.rows.iloc[panel.scope(YEARS[phase])]
    current, payout = held.current.to_numpy(), held.payout.to_numpy()
    evaluator = panel.scorers[phase]
    baseline = evaluator.evaluate(current, payout)
    np.testing.assert_allclose(baseline["overall"]["live"]["roi"], 1.039472616632860, atol=1e-12, rtol=0)
    assert baseline["overall"]["live"]["bets"] == 2465
    cached = {r["round"]: np.load(winner.verified(r["forecast"]), allow_pickle=False) for r in results}
    groups = [(r["family"], [r["round"]]) for r in results]
    groups.extend(("joint", [p["round"], q["round"]]) for p in shortlisted[0][:2] for q in shortlisted[1][:2])
    arms, daily = [], []
    for family, ids in groups:
        prob = cached[ids[0]] if family != "roi" else current
        price = cached[ids[-1]] if family != "accuracy" else payout
        all_results = evaluator.evaluate(prob, price, keep_daily=True)
        daily.append(all_results.pop("daily"))
        arms.append({"family": family, "rounds": ids, "score": all_results})
    nll_gaps = np.column_stack([d["delta_nll_sum"] for d in daily])
    bets = np.column_stack([d["live_bets"] for d in daily])
    gross = np.column_stack([d["live_return_yen"] for d in daily])
    ref_bets, ref_return = daily[0]["baseline_bets"], daily[0]["baseline_return_yen"]
    day_races = daily[0]["race_count"]
    actual_nll = nll_gaps.sum(axis=0) / day_races.sum()
    actual_roi = gross.sum(axis=0) / (100 * bets.sum(axis=0)) - ref_return.sum() / (100 * ref_bets.sum())
    rng = np.random.default_rng(bootstrap["seed"])
    nll_max, roi_max = [], []
    for first in range(0, bootstrap["samples"], 200):
        draw = rng.multinomial(len(day_races), np.full(len(day_races), 1 / len(day_races)),
                               size=min(200, bootstrap["samples"] - first)).astype(float)
        nll = (draw @ nll_gaps) / (draw @ day_races)[:, None]
        roi = (draw @ gross) / (100 * (draw @ bets)) - ((draw @ ref_return) / (100 * (draw @ ref_bets)))[:, None]
        nll_max.extend((actual_nll - nll).max(axis=1))
        roi_max.extend((roi - actual_roi).max(axis=1))
    nll_upper = actual_nll + np.quantile(nll_max, bootstrap["confidence"])
    roi_lower = actual_roi - np.quantile(roi_max, bootstrap["confidence"])
    for j, item in enumerate(arms):
        score = item["score"]
        item["simultaneous_upper95_delta_nll"] = float(nll_upper[j])
        item["simultaneous_lower95_delta_roi"] = float(roi_lower[j])
        item["accuracy_gate"] = bool(actual_nll[j] <= -0.001 and nll_upper[j] < 0)
        item["roi_gate"] = bool(roi_lower[j] > 0 and all(
            s["live"]["delta_roi"] > 0 and s["live"]["delta_profit_yen"] > 0 for s in score["by_year"].values())
            and all(score[k]["live"]["delta_roi"] > 0 for k in ("without_top5_days", "without_top10_days"))
            and score["overall"]["same_count"]["delta_profit_yen"] > 0)
    return baseline, arms


def run(output):
    reg = register(output)
    path = input_panel(output, reg)
    digest = reg["registration_sha"]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_worker, initargs=(path, reg["rule"])) as pool:
        jobs = [pool.submit(trial_run, trial, "development", output, digest) for trial in reg["trials"]]
        history = []
        for future in jobs:
            history.append(future.result())
            if len(history) % 10 == 0:
                print(f"Development {len(history)}/500; completed {3 * len(history)} fitted year models", flush=True)
        assert len(history) == len({r["id"] for r in history}) == 500
        chosen = choose(history, reg["selection"])
        frozen = C.seal({"registration_sha": digest, "development_receipts": [r["result_sha"] for r in history],
                         "accuracy": chosen[0], "roi": chosen[1]}, "finalists_sha")
        C.write(output / "finalists.json", frozen, immutable=True)
        ids = {r["round"] for family in chosen for r in family}
        jobs = [pool.submit(trial_run, trial, "confirmation", output, digest) for trial in reg["trials"] if trial["round"] in ids]
        final = []
        for future in jobs:
            final.append(future.result())
            print(f"Confirmation {len(final)}/{len(jobs)}", flush=True)
    panel = Panel(path, reg["rule"])
    baseline, arms = comparison(panel, "confirmation", final, chosen, reg["bootstrap"])
    return C.write(output / "report.json", C.seal({
        "status": "COMPLETE", "registration_sha": digest, "finalists_sha": frozen["finalists_sha"],
        "rounds_completed": len(history), "accuracy_rounds": sum(r["family"] == "accuracy" for r in history),
        "roi_rounds": sum(r["family"] == "roi" for r in history), "development_fits": sum(len(r["folds"]) for r in history),
        "confirmation_fits": sum(len(r["folds"]) for r in final), "confirmation_receipts": final,
        "best_development": {"accuracy": chosen[0][0], "roi": chosen[1][0]}, "baseline": baseline, "comparisons": arms,
        "caveats": reg["caveats"], "production_changes": 0}, "report_sha"), immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output.resolve()
    with C.lock(output / "run.lock"):
        print(run(output), flush=True)


if __name__ == "__main__":
    main()
