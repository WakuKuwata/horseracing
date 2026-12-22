"""Run 300 structural winner and cash experiments on the frozen morning archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import jrdb_10am_dual_search as dual
from scripts import jrdb_10am_structural_cash as cash_model
from scripts import jrdb_10am_structural_rank as rank_model
from scripts import jrdb_10am_structural_scenarios as scenarios
from scripts import jrdb_long_10am_full_single_winner as archived
from scripts.jrdb_10am_dual_metrics import PanelMetrics


C, winner, storage = dual.C, dual.winner, dual.storage
OUT = dual.OUT.with_name("sk-10am-structural-search-300-20261127")
META = archived.META
YEARS = dual.YEARS
FAMILIES = ("rank", "cash", "scenarios")
COMMON = ("field_size", "jrdb190_r_peer_front_share", "distance", "field_form_spread", "relative_idm",
          "career_log", "prev_finish_pct", "jrdb197_k_idm_rank_frac", "rest_log")
PACKS = {
    "form_transition": ("relative_finish_pct", "jrdb197_s_max5_idm", "class_change", "dist_change", "form_improvement"),
    "early_late_race": ("jrdb181_p_mean3_early_position_frac", "jrdb181_p_mean3_last3f_rank_frac", "jrdb197_k_pred_ten_index",
                        "jrdb197_k_pred_agari_index", "early_pressure", "late_pressure"),
    "ability_variability": ("prev_margin_sec", "best_finish_last5", "wins_last5", "form_spread_self", "relative_form_spread"),
    "readiness_and_conditions": ("jrdb179_workout_index", "jrdb179_finish_index", "jrdb179_workout_minus_week_before",
                                 "jrdb179_starts_since_entry", "jrdb197_k_distance_aptitude", "jrdb197_k_omo_aptitude"),
    "human_pairings": ("jockey_excess_365", "trainer_excess_365", "combo_log", "relative_weight", "connections_interaction"),
}
DERIVED = {"field_form_spread", "relative_idm", "career_log", "rest_log", "relative_finish_pct", "form_improvement", "early_pressure", "late_pressure",
           "form_spread_self", "relative_form_spread", "combo_log", "relative_weight", "connections_interaction", "log_quote", "market_disagreement"}
EXTRA_RAW = {"jrdb197_s_mean3_idm", "career_starts", "days_since_last", "avg_last3_finish", "combo_starts_all", "jockey_weight",
             "q_entropy_norm", "jrdb197_k_kijun_odds"}
HISTORY = ((0, 0.016), (0, 0.055), (8, 0.025), (5, 0.03))
RANK_MODES = ("winner_only", "top3", "top6", "full", "full_discounted")
SCENARIO_MODES = ("single", "two_constant", "two_gated", "two_gated_roles", "two_gated_context")


def proposals():
    candidates = []
    for pack, columns in PACKS.items():
        for schedule, (years, penalty) in enumerate(HISTORY):
            for i in range(5):
                for family in FAMILIES:
                    x = list(dict.fromkeys([*COMMON, *columns]))
                    if family == "rank":
                        mode = RANK_MODES[i]
                        profile = {"top_k": (1, 3, 6, 0, 0)[i], "decay": .62 if i == 4 else 1,
                                   "market_weight": (1, 0, .7, 1)[schedule], "l2": penalty, "maxiter": 26}
                    elif family == "scenarios":
                        mode = SCENARIO_MODES[i]
                        x.append("q_entropy_norm")
                        gate_columns = ([], [], [0, 1, len(x)-1], [1, 3], [0, 2, 3, len(x)-1])[i]
                        profile = {"scenarios": 1 if i == 0 else 2, "gate": "constant" if i < 2 else "race", "gate_columns": gate_columns,
                                   "initial_separation": .65, "maxiter": 26, "l2": penalty, "market_scale": (1, 0, .7, 1)[schedule]}
                    else:
                        mode = cash_model.MODES[i]
                        x.extend(("log_quote", "q_entropy_norm", "market_disagreement"))
                        profile = {"mode": mode, "l2": penalty, "risk_aversion": .022}
                    key = {"family": family, "mode": mode, "pack": pack, "history": years, "schedule": schedule, "columns": x, "profile": profile}
                    candidates.append({"round": len(candidates) + 1, "id": C.digest(key), **key})
    assert len(candidates) == len({q["id"] for q in candidates}) == 300
    return candidates


def register(root):
    path = root / "registration.json"
    if not path.exists():
        existing = dual.register(dual.OUT)
        dual_source = C.sealed(C.read(dual.OUT / "inputs.json"), "inputs_sha")
        assert existing["registration_sha"] == dual_source["registration_sha"]
        features = C.sealed(C.read(archived.INPUTS), "inputs_sha")
        records = {"wide_features": features["features"], "settlement": existing["payout_and_settlement"], "current": dual_source["panel"],
                   "prior_registration": winner.ref(dual.OUT / "registration.json"), "wide_receipt": winner.ref(archived.INPUTS)}
        C.write(path, C.seal({"created_at": datetime.now(UTC).isoformat(), "rounds": proposals(), "sources": records,
                 "code": [winner.ref(p) for p in (__file__, rank_model.__file__, scenarios.__file__, cash_model.__file__)],
                 "winner_model": existing["winner"], "payout_model": existing["payout_model"],
                 "train_first_possible": 2010, "evaluation": YEARS, "rule": existing["rule"], "max_workers": 2,
                 "selection": "Deviation-minimized NLL leads for rank and scenarios, same-race equal-count net profit leads for direct cash. Top 6 per family, then same-feature winner-only/single-state controls for the leading novel architecture.",
                 "bootstrap": {"draws": 10000, "seed": 300, "tail": 0.95},
                 "caveats": ["Historical SED designated 10:00 price and HJC settled cash", "Single-win flat 100 yen", "Confirmation years reused across past studies", "Mixture components are unlabelled, not physical pace labels"]}, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    for ref in [*reg["sources"].values(), *reg["code"], reg["winner_model"], reg["payout_model"]]:
        winner.verified(ref)
    return reg


def prepare(root, reg):
    path = root / "inputs.json"
    if path.exists():
        receipt = C.sealed(C.read(path), "inputs_sha")
        assert receipt["registration_sha"] == reg["registration_sha"]
        return winner.verified(receipt["panel"])
    files = reg["sources"]
    cols = {c for r in reg["rounds"] for c in r["columns"]}
    data = pd.read_parquet(winner.verified(files["wide_features"]), columns=META + sorted((cols - DERIVED) | EXTRA_RAW), filters=[("year", ">=", 2010)])
    truth = pd.read_parquet(winner.verified(files["settlement"]), columns=META + ["q", "won", "finish_order", "result_status", "actual_return_yen", "winner_payout_multiplier"])
    base = pd.read_parquet(winner.verified(files["current"]), columns=META + ["current", "won", "actual_return_yen", "payout"])
    pd.testing.assert_frame_equal(data[META], truth[META], check_exact=True, check_dtype=False)
    later = truth.loc[truth.year.ge(2019)].reset_index(drop=True)
    pd.testing.assert_frame_equal(later[META + ["won", "actual_return_yen", "winner_payout_multiplier"]].rename(columns={"winner_payout_multiplier": "payout"}),
                                  base[META + ["won", "actual_return_yen", "payout"]], check_exact=True, check_dtype=False)
    assert len(data) == 525967 and data.race_id.nunique() == 37605 and truth.result_status.eq("finished").all()
    assert truth.won.equals(truth.finish_order.eq(1)) and truth.won.equals(truth.actual_return_yen.gt(0))
    assert not data.duplicated(winner.KEYS).any()
    race = data.groupby("race_id", sort=False)
    assert (race.odds.transform("size") == data.field_size).all()
    one = 1 / data.odds
    np.testing.assert_allclose(one / one.groupby(data.race_id, sort=False).transform("sum"), truth.q, rtol=0, atol=1e-12)
    # Each quantity below uses only the current pre-race field or archived past races.
    centered = lambda col: data[col] - race[col].transform("median")
    spread = data.avg_last3_finish - data.best_finish_last5
    data = data.assign(market=truth.q, current=np.nan,
                       payout=truth.winner_payout_multiplier, actual_return_yen=truth.actual_return_yen, won=truth.won, finish=truth.finish_order,
                       field_form_spread=race.prev_finish_pct.transform("std"), relative_idm=centered("jrdb197_s_mean3_idm"),
                       career_log=np.log1p(data.career_starts), rest_log=np.log1p(data.days_since_last.clip(lower=0)),
                       relative_finish_pct=centered("prev_finish_pct"), form_improvement=data.prev_finish_pct - data.avg_last3_finish / data.field_size,
                       early_pressure=data.jrdb181_p_mean3_early_position_frac * data.jrdb190_r_peer_front_share,
                       late_pressure=data.jrdb181_p_mean3_last3f_rank_frac * data.jrdb190_r_peer_front_share,
                       form_spread_self=spread, relative_form_spread=spread - spread.groupby(data.race_id, sort=False).transform("median"),
                       combo_log=np.log1p(data.combo_starts_all.clip(lower=0)), relative_weight=centered("jockey_weight"),
                       connections_interaction=data.jockey_excess_365 * data.trainer_excess_365,
                       log_quote=np.log(data.odds), market_disagreement=np.log(data.odds / data.jrdb197_k_kijun_odds.where(data.jrdb197_k_kijun_odds.gt(0))))
    data.loc[data.year.ge(2019), "current"] = base.current.to_numpy()
    assert data.loc[data.year.ge(2019), "current"].between(0, 1, inclusive="right").all()
    panel = root / "inputs.parquet"
    schema = META + ["won", "finish", "market", "current", "payout", "actual_return_yen"] + sorted(cols)
    storage.save_new_file(panel, lambda stream: data[schema].to_parquet(stream, index=False))
    C.write(path, C.seal({"registration_sha": reg["registration_sha"], "panel": winner.ref(panel), "races": data.race_id.nunique(),
            "rows": len(data), "first": data.race_date.min(), "last": data.race_date.max(),
            "year_races": {str(y): int(v) for y, v in data.groupby("year").race_id.nunique().items()}}, "inputs_sha"), immutable=True)
    return panel


class Panel:
    def __init__(self, path, rule):
        self.rows = pd.read_parquet(path)
        features = self.rows.columns[len(META) + 6:]
        self.positions = {c: i for i, c in enumerate(features)}
        self.x = self.rows[features].to_numpy(float)
        self.years = {int(y): slice(int(p.index[0]), int(p.index[-1]) + 1) for y, p in self.rows.groupby("year", sort=True)}
        self.groups = {y: dual.O.sizes_from_ids(self.rows.iloc[s].race_id) for y, s in self.years.items()}
        self.eval = {phase: PanelMetrics(self.rows.iloc[self.scope(years)], rule) for phase, years in YEARS.items()}

    def scope(self, years):
        return slice(self.years[years[0]].start, self.years[years[-1]].stop)


_state = None


def start(path, rule):
    global _state
    _state = Panel(path, rule)


def fit_fold(trial, year, folder, reg_id):
    panel = _state
    first = max(2010, year - trial["history"]) if trial["history"] else 2010
    training, test = panel.scope([first, year - 1]), panel.years[year]
    fitpath = folder / str(year) / "fit.json"
    prediction = folder / str(year) / "prediction.npy"
    identifiers = {"reg_id": reg_id, "id": trial["id"], "year": year}
    if fitpath.exists():
        old = C.sealed(C.read(fitpath), "fit_sha")
        assert all(old[k] == v for k, v in identifiers.items())
        return np.load(winner.verified(old["prediction"]), allow_pickle=False), winner.ref(fitpath)
    train, held = panel.rows.iloc[training], panel.rows.iloc[test]
    assert train.race_date.max() < held.race_date.min() and train.year.max() == year - 1
    cols = [panel.positions[c] for c in trial["columns"]]
    train_x, test_x = panel.x[training][:, cols], panel.x[test][:, cols]
    training_sizes = np.concatenate([panel.groups[y] for y in range(first, year)])
    test_sizes = panel.groups[year]
    train_market, test_market = train.market.to_numpy(), held.market.to_numpy()
    profile = trial["profile"]
    if trial["family"] == "rank":
        values, parameters = rank_model.fit_predict(train_x, test_x, training_sizes, test_sizes, train.won.to_numpy(), train.finish.to_numpy(),
                                                     train_market, test_market, profile)
        restored = np.clip(np.where(np.isfinite(test_x), (test_x - parameters["center"]) / parameters["scale"], 0),
                           -parameters["feature_clip"], parameters["feature_clip"])
        offset = np.log(test_market) * parameters["market_weight"]
        np.testing.assert_array_equal(values, dual.O.probabilities(offset + restored @ np.array(parameters["coefficient"]), test_sizes))
    elif trial["family"] == "scenarios":
        exponent = profile["market_scale"]
        off = (train_market ** exponent, test_market ** exponent)
        values, parameters = scenarios.fit_predict(train_x, test_x, training_sizes, test_sizes, train.won.to_numpy(), *off, profile)
        np.testing.assert_array_equal(values, scenarios.predict(test_x, test_sizes, off[1], parameters))
    else:
        quote = (train_market * train.odds.to_numpy(), test_market * held.odds.to_numpy())
        values, parameters = cash_model.fit_predict(train_x, test_x, training_sizes, train.actual_return_yen.to_numpy(), *quote, profile)
        np.testing.assert_array_equal(values, cash_model.predict(test_x, quote[1], parameters))
    assert values.shape == (len(held),) and np.isfinite(values).all() and (values > 0).all()
    if trial["family"] != "cash":
        np.testing.assert_allclose(np.add.reduceat(values, np.r_[0, np.cumsum(test_sizes)[:-1]]), 1, atol=1e-12, rtol=0)
    storage.save_new_file(prediction, lambda stream: np.save(stream, values, allow_pickle=False))
    np.testing.assert_array_equal(values, np.load(prediction, allow_pickle=False))
    proof = C.seal({**identifiers, "train_first": train.race_date.min(), "train_last": train.race_date.max(), "test_first": held.race_date.min(),
                    "train_races": len(training_sizes), "test_races": len(test_sizes), "prediction": winner.ref(prediction), "model": parameters}, "fit_sha")
    C.write(fitpath, proof, immutable=True)
    return values, winner.ref(fitpath)


def metrics(trial, phase, values, keep_daily=False):
    rows = _state.rows.iloc[_state.scope(YEARS[phase])]
    if trial["family"] == "cash":
        p = rows.current.to_numpy()
        return _state.eval[phase].evaluate(p, values / p, keep_daily=keep_daily)
    return _state.eval[phase].evaluate(values, rows.payout.to_numpy(), keep_daily=keep_daily)


def execute(trial, phase, root, reg_id):
    folder = root / "rounds" / f"{trial['round']:03d}" / phase
    out = folder / "result.json"
    if out.exists():
        past = C.sealed(C.read(out), "result_sha")
        assert past["reg_id"] == reg_id and past["id"] == trial["id"]
        return past
    results, refs = zip(*(fit_fold(trial, y, folder, reg_id) for y in YEARS[phase]), strict=True)
    score = metrics(trial, phase, np.concatenate(results))
    rcpt = C.seal({**trial, "reg_id": reg_id, "phase": phase, "folds": refs, "score": score}, "result_sha")
    C.write(out, rcpt, immutable=True)
    return rcpt


def choose(dev):
    by_family = {f: [v for v in dev if v["family"] == f] for f in FAMILIES}
    order = lambda v: (v["score"]["overall"]["delta_nll"], v["round"])
    choices = {}
    pairs = []
    for family in FAMILIES:
        candidates = by_family[family]
        if family == "cash":
            def cash_key(v):
                equal = v["score"]["overall"]["same_count"]
                trimmed = v["score"]["without_top5_days"]["same_count"]
                return (-min(equal["delta_profit_yen"], trimmed["delta_profit_yen"]), -equal["delta_profit_yen"], v["round"])
            choices[family] = sorted(candidates, key=cash_key)[:6]
            continue
        ranked = sorted(candidates, key=order)
        control = "winner_only" if family == "rank" else "single"
        experimental = [a for a in ranked if a["mode"] != control][:5]
        choices[family] = [*experimental, next(a for a in ranked if a["mode"] == control)]
        for option in experimental[:2]:
            same = next(a for a in ranked if a["mode"] == control and all(a[k] == option[k] for k in ("pack", "schedule")))
            if same not in choices[family]:
                choices[family].append(same)
            pairs.append({"family": family, "variant": option["round"], "control": same["round"]})
    return choices, pairs


def final_metrics(final, pairs, reg):
    held = _state.rows.iloc[_state.scope(YEARS["confirmation"])]
    base = _state.eval["confirmation"].evaluate(held.current.to_numpy(), held.payout.to_numpy())
    assert base["overall"]["races"] == 6249 and base["overall"]["live"]["profit_yen"] == 9730
    arms, daily = [], []
    for option in final:
        values = np.concatenate([np.load(winner.verified(C.read(winner.verified(pin))["prediction"]), allow_pickle=False) for pin in option["folds"]])
        result = metrics(option, "confirmation", values, keep_daily=True)
        day = result.pop("daily")
        daily.append(day)
        increment = ((day["live_return_yen"] - day["baseline_return_yen"]) - 100 * (day["live_bets"] - day["baseline_bets"]))
        top = np.lexsort((day["date"], -increment))[:5]
        top = top[increment[top] > 0]
        arms.append({**option, "score": result, "leave_top5_incremental_pnl_dates": day["date"][top].tolist(),
                     "pnl_delta_without_top5_incremental_days": int(increment.sum() - increment[top].sum())})
    days = daily[0]["race_count"]
    nll = np.column_stack([d["delta_nll_sum"] for d in daily])
    equal_profit = np.column_stack([d["same_count_return_yen"] - d["baseline_return_yen"] for d in daily])
    actual_nll, profit_mean = nll.sum(axis=0) / days.sum(), equal_profit.sum(axis=0)
    rng = np.random.default_rng(reg["bootstrap"]["seed"])
    high, low = [], []
    for left in range(0, reg["bootstrap"]["draws"], 250):
        w = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=min(250, reg["bootstrap"]["draws"]-left)).astype(float)
        samples = (w @ nll) / (w @ days)[:,None]
        high.extend((actual_nll - samples).max(axis=1))
        low.extend((w @ equal_profit - profit_mean).max(axis=1))
    nll_upper = actual_nll + np.quantile(high, reg["bootstrap"]["tail"])
    lower = profit_mean - np.quantile(low, reg["bootstrap"]["tail"])
    by_id = {row["round"]: row for row in arms}
    for i, arm in enumerate(arms):
        arm["simultaneous_upper95_delta_nll"] = float(nll_upper[i])
        arm["simultaneous_lower95_same_count_pnl_yen"] = float(lower[i])
        arm["accuracy_pass"] = bool(actual_nll[i] <= -.001 and nll_upper[i] < 0)
        arm["roi_pass"] = bool(lower[i] > 0 and arm["pnl_delta_without_top5_incremental_days"] > 0
                               and arm["score"]["overall"]["live"]["delta_profit_yen"] > 0
                               and all(z["live"]["delta_profit_yen"] > 0 for z in arm["score"]["by_year"].values()))
    matched = [{**pair, "delta_nll_vs_structure_control": by_id[pair["variant"]]["score"]["overall"]["nll"] - by_id[pair["control"]]["score"]["overall"]["nll"]} for pair in pairs]
    return base, arms, matched


def run(root):
    reg = register(root)
    panel = prepare(root, reg)
    with ProcessPoolExecutor(max_workers=reg["max_workers"], initializer=start, initargs=(panel, reg["rule"])) as pool:
        tasks = [pool.submit(execute, r, "development", root, reg["registration_sha"]) for r in reg["rounds"]]
        history = []
        for task in tasks:
            history.append(task.result())
            if len(history) % 15 == 0:
                print(f"Development {len(history)}/300; {3 * len(history)} fitted year models", flush=True)
        assert len({rec["result_sha"] for rec in history}) == 300
        chosen, pairs = choose(history)
        paths = C.seal({"reg_id": reg["registration_sha"], "development": [row["result_sha"] for row in history],
                        "finalists": {family: [a["round"] for a in v] for family, v in chosen.items()}, "paired_controls": pairs}, "plan_sha")
        C.write(root / "finalists.json", paths, immutable=True)
        tasks = [pool.submit(execute, r, "confirmation", root, reg["registration_sha"]) for rs in chosen.values() for r in rs]
        final = []
        for task in tasks:
            final.append(task.result())
            print(f"Confirmation {len(final)}/{len(tasks)}", flush=True)
    start(panel, reg["rule"])
    baseline, arms, contrasted = final_metrics(final, pairs, reg)
    result = C.seal({"status": "COMPLETE", "reg_id": reg["registration_sha"], "trial_count": len(history),
                     "counts_by_family": {f: sum(q["family"] == f for q in history) for f in FAMILIES},
                     "development_fits": sum(len(r["folds"]) for r in history), "confirmation_fits": sum(len(r["folds"]) for r in final),
                     "development_races": 6747, "confirmation_races": 6249, "data_races": 37605, "finalists_plan": winner.ref(root / "finalists.json"),
                     "baseline": baseline, "confirmation": arms, "matched_structure_controls": contrasted, "caveats": reg["caveats"],
                     "production_changes": 0}, "report_sha")
    return C.write(root / "report.json", result, immutable=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", default=OUT, type=Path)
    out = cli.parse_args().output.resolve()
    with C.lock(out / "run.lock"):
        print(run(out), flush=True)
