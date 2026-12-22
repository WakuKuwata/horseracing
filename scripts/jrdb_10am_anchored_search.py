"""Research 300 structural changes around the preserved incumbent forecasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import jrdb_10am_anchored_mixture as mixture
from scripts import jrdb_10am_anchored_roles as roles
from scripts import jrdb_10am_crossrace_policy as policy
from scripts import jrdb_10am_dual_search as dual
from scripts.jrdb_10am_dual_metrics import PanelMetrics, STAKE_YEN


C, winner, storage = dual.C, dual.winner, dual.storage
OUT = dual.OUT.with_name("sk-10am-anchored-search-300-20261127")
YEARS = dual.YEARS
FAMILIES = ("roles", "mixtures", "allocation")
CORE = ("field_size", "q_entropy_norm", "jrdb190_r_peer_front_share", "current_log_disagreement", "current_margin", "current_rank_gap")
OWN = ("prev_finish_pct", "jrdb197_s_mean3_idm", "jrdb181_p_mean3_early_position_frac", "career_starts", "days_since_last")
PACKS = {
    "own": OWN,
    "rival_pressure": (*OWN, "rival_pressure", "rival_ability_flow"),
    "rival_value": (*OWN, "rival_market_flow", "rival_pressure"),
    "field_variance": (*OWN, "field_form_spread", "rest_against_field", "late_pace_interaction"),
    "readiness_gap": (*OWN, "rival_market_flow", "workout_vs_form", "coverage_workout", "jrdb179_starts_since_entry"),
}
HISTORY = ((0, .080, .5), (0, .160, .8), (5, .085, .7), (3, .140, 1.0))
POLICY_SETTINGS = {"modes": ("edge", "shrinkage", "spread", "single", "conditional"),
                   "strengths": (.25, .55, .85, 1.10, 1.50), "budgets": (.70, .85, 1.0, 1.15)}


def proposals():
    items = []
    for pack, columns in PACKS.items():
        for schedule, (window, penalty, strength) in enumerate(HISTORY):
            for i in range(5):
                config = {
                    "roles": {"mode": roles.MODES[i], "l2": penalty, "strength": strength, "maxiter": 65},
                    "mixtures": {"mode": mixture.MODES[i], "l2": penalty, "tilt_l2": .060, "gate_l2": .080, "maxiter": 95,
                                 "gate_columns": [0, 1, 2] if pack == "own" else [0, 1, 2, len(CORE) + len(columns) - 1]},
                    "allocation": {"mode": POLICY_SETTINGS["modes"][i], "budget_scale": POLICY_SETTINGS["budgets"][schedule],
                                   "strength": POLICY_SETTINGS["strengths"][list(PACKS).index(pack)]},
                }
                for family in FAMILIES:
                    trial = {"family": family, "mode": config[family]["mode"], "schedule": schedule,
                             "history": window if family != "allocation" else 0, "profile": config[family]}
                    if family != "allocation":
                        trial.update(pack=pack, columns=list(dict.fromkeys([*CORE, *columns])))
                    items.append({"round": 1 + len(items), "id": C.digest(trial), **trial})
    assert len(items) == len({t["id"] for t in items}) == 300
    return items


def register(root):
    path = root / "registration.json"
    if not path.is_file():
        previous = dual.register(dual.OUT)
        inputs = C.sealed(C.read(dual.OUT / "inputs.json"), "inputs_sha")
        assert previous["registration_sha"] == inputs["registration_sha"]
        latest_path = dual.OUT / "november" / "baseline.json"
        latest = C.sealed(C.read(latest_path), "baseline_sha")
        C.write(path, C.seal({"created_at": datetime.now(UTC).isoformat(), "years": YEARS,
              "trials": proposals(), "rule": previous["rule"], "threads": 2,
              "sources": {"annual_panel": inputs["panel"], "annual_receipt": winner.ref(dual.OUT / "inputs.json"),
                          "baseline_registration": winner.ref(dual.OUT / "registration.json"), "november": latest["panel"],
                          "november_receipt": winner.ref(latest_path)},
              "code": [winner.ref(p) for p in (__file__, mixture.__file__, roles.__file__, policy.__file__)],
              "scope": ["17,487 historical races have aligned incumbent, SED and payout forecast; 6,747 development and 6,249 confirmation",
                        "Hold race-level raw win mass fixed for probability arms. Probability arm equal counts by race; allocation arm equal counts by day",
                        "Allocation assumes all races in the archived morning batch are available together. November JRA cash comparison is already-used temporal stress, not unseen confirmation"],
              "selection": "Use development not confirmation; robust NLL or matched-day P&L by family, six distinct score profiles each and separately paired structural controls; at most two allotted finalists use the same mode",
              "inference": "Year-fold prior only, same JPY100 unit cash; day bootstrap simultaneous family of finalists; after dropping each arm's five highest positive daily contributions, separately in live and matched-count modes",
              "bootstrap": {"draws": 10000, "seed": 388231}}, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    for source in [*reg["sources"].values(), *reg["code"]]:
        winner.verified(source)
    return reg


def make_features(frame):
    """Form matchup features using only complete pre-race fields."""
    data = frame.copy()
    sizes = dual.O.sizes_from_ids(data.race_id)
    race = np.repeat(np.arange(len(sizes)), sizes)
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    slots = np.arange(len(data)) - start[race]
    shape = (len(sizes), int(sizes.max()))
    active = np.arange(shape[1]) < sizes[:, None]
    teammates = active[:, None, :] & active[:, :, None] & ~np.eye(shape[1], dtype=bool)
    early = data.jrdb181_p_mean3_early_position_frac.fillna(.5)
    p0 = data.current.to_numpy()
    finish = data.prev_finish_pct.fillna(.5).to_numpy()
    disagreement = data.current_log_disagreement.to_numpy()

    def wide(values):
        out = np.zeros(shape)
        out[race, slots] = values
        return out

    weighted = teammates * wide(p0)[:, None, :]
    weighted /= np.maximum(1e-15, weighted.sum(axis=2, keepdims=True))
    early_band = wide(early.to_numpy())
    affinity = np.exp(-np.abs(early_band[:, :, None] - early_band[:, None, :]) / .15)
    form = wide(finish)
    opinion = wide(disagreement)
    role_rank = early.groupby(data.race_id, sort=False).rank(method="average", pct=True)
    data["role"] = np.clip(np.ceil(role_rank * 3).astype(int) - 1, 0, 2)
    data["domain"] = data.race_id.str[4:6].astype(int) * 2 + (data.field_size >= 14).astype(int)
    data["rival_pressure"] = (weighted * affinity).sum(axis=2)[race, slots]
    data["rival_ability_flow"] = (weighted * affinity * np.tanh(3 * (form[:, None, :] - form[:, :, None]))).sum(axis=2)[race, slots]
    data["rival_market_flow"] = (weighted * np.tanh(opinion[:, :, None] - opinion[:, None, :])).sum(axis=2)[race, slots]
    data["field_form_spread"] = data.prev_finish_pct.groupby(data.race_id, sort=False).transform("std")
    data["rest_against_field"] = data.days_since_last - data.days_since_last.groupby(data.race_id, sort=False).transform("median")
    return data


class Panel:
    def __init__(self, ref, rule):
        self.rows = make_features(pd.read_parquet(winner.verified(ref)))
        self.rule = rule
        self.slices = {int(y): slice(int(group.index[0]), int(group.index[-1]) + 1) for y, group in self.rows.groupby("year", sort=True)}
        self.groups = {y: dual.O.sizes_from_ids(self.rows.iloc[sl].race_id) for y, sl in self.slices.items()}
        self.eval = {phase: PanelMetrics(self.scope(years), rule) for phase, years in YEARS.items()}
        assert self.rows.race_id.nunique() == 17487 and self.rows.shape[0] == 239004

    def scope(self, years):
        return self.rows.iloc[self.slices[years[0]].start:self.slices[years[-1]].stop]


_panel = None


def init(ref, rule):
    global _panel
    _panel = Panel(ref, rule)


def forecast(trial, rows, groups, state, rule):
    family = trial["family"]
    if family == "allocation":
        return np.column_stack(policy.predict_pair(rows, rule, state))
    matrix = rows[trial["columns"]].to_numpy(float)
    base = rows.current.to_numpy()
    if family == "roles":
        return roles.predict(matrix, groups, base, rows.role.to_numpy(), state)
    return mixture.predict(matrix, groups, base, state)


def fit_fold(trial, year, folder, registration):
    panel = _panel
    window = trial["history"]
    first = max(2019, year - window) if window else 2019
    y0 = list(range(first, year))
    train, hold = panel.scope(y0), panel.scope([year])
    assert train.race_date.max() < hold.race_date.min() and train.year.max() == year - 1
    path = folder / str(year) / "fit.json"
    expectation = {"registration": registration, "trial_id": trial["id"], "year": year}
    if path.is_file():
        done = C.sealed(C.read(path), "fit_sha")
        assert all(done[k] == v for k, v in expectation.items())
        return np.load(winner.verified(done["forecast"]), allow_pickle=False), winner.ref(path)
    groups = np.concatenate([panel.groups[y] for y in y0])
    test_groups = panel.groups[year]
    profile = trial["profile"]
    if trial["family"] == "allocation":
        state = policy.fit(train, panel.rule, profile)
        values = forecast(trial, hold, test_groups, state, panel.rule)
    else:
        a, b = (rows[trial["columns"]].to_numpy(float) for rows in (train, hold))
        arguments = (a, b, groups, test_groups, train.won.to_numpy(), train.current.to_numpy(), hold.current.to_numpy())
        if trial["family"] == "roles":
            values, state = roles.fit_predict(*arguments, train.role.to_numpy(), hold.role.to_numpy(), train.domain.to_numpy(), profile)
        else:
            values, state = mixture.fit_predict(*arguments, profile)
        ends = np.r_[0, np.cumsum(test_groups)[:-1]]
        np.testing.assert_allclose(np.add.reduceat(values, ends), np.add.reduceat(hold.current.to_numpy(), ends), rtol=0, atol=1e-12)
    # The same prediction function with JSON round-tripped model parameters must be exact.
    import json
    repeated = forecast(trial, hold, test_groups, json.loads(C.canonical(state)), panel.rule)
    np.testing.assert_array_equal(values, repeated)
    target = path.with_name("forecast.npy")
    storage.save_new_file(target, lambda file: np.save(file, values, allow_pickle=False))
    np.testing.assert_array_equal(values, np.load(target, allow_pickle=False))
    doc = C.seal({**expectation, "train_first": train.race_date.min(), "train_last": train.race_date.max(), "held_first": hold.race_date.min(),
                  "train_races": len(groups), "held_races": len(test_groups), "parameters": state, "forecast": winner.ref(target),
                  "exact_model_replay": True}, "fit_sha")
    C.write(path, doc, immutable=True)
    return values, winner.ref(path)


def evaluate(trial, rows, values, rule, scorer, *, keep_daily=False):
    if trial["family"] == "allocation":
        return policy.evaluate(rows, rule, values[:, 0], same_count=values[:, 1], keep_daily=keep_daily)
    return scorer.evaluate(values, rows.payout.to_numpy(), keep_daily=keep_daily)


def score(trial, phase, values, keep_daily=False):
    return evaluate(trial, _panel.scope(YEARS[phase]), values, _panel.rule, _panel.eval[phase], keep_daily=keep_daily)


def trial_run(trial, phase, root, registration):
    directory = root / "rounds" / f"{trial['round']:03d}" / phase
    path = directory / "result.json"
    if path.is_file():
        done = C.sealed(C.read(path), "result_sha")
        assert done["registration"] == registration and done["id"] == trial["id"]
        return done
    values, pins = zip(*(fit_fold(trial, y, directory, registration) for y in YEARS[phase]), strict=True)
    result = C.seal({**trial, "phase": phase, "registration": registration, "folds": pins,
                     "score": score(trial, phase, np.concatenate(values))}, "result_sha")
    C.write(path, result, immutable=True)
    return result


def choose(results):
    def key(t):
        m = t["score"]
        if t["family"] == "allocation":
            all_days = m["overall"]["same_count"]["delta_profit_yen"]
            without = m["without_top5_days"]["same_count"]["delta_profit_yen"]
            return (-min(all_days, without), -all_days, t["round"])
        nll = m["overall"]["delta_nll"]
        worst = max(row["delta_nll"] for row in m["by_year"].values())
        return (nll + .25 * max(0, worst), nll, t["round"])

    finalists, pairs = {}, []
    for family in FAMILIES:
        ranked = sorted((t for t in results if t["family"] == family), key=key)
        options, modes, signatures = [], {}, set()
        for t in ranked:
            signature = C.digest(t["score"])
            mode = t["mode"]
            if modes.get(mode, 0) < 2 and signature not in signatures:
                options.append(t)
                modes[mode] = modes.get(mode, 0) + 1
                signatures.add(signature)
            if len(options) == 6:
                break
        assert len(options) == 6
        if family == "roles":
            for selected in [v for v in options if v.get("pack") != "own"][:2]:
                reference = next(v for v in ranked if v["pack"] == "own" and v["mode"] == selected["mode"] and v["schedule"] == selected["schedule"])
                if reference not in options:
                    options.append(reference)
                pairs.append({"family": family, "candidate": selected["round"], "control": reference["round"], "change": "opponent and field features against own-runner inputs"})
        if family == "mixtures":
            for selected in [v for v in options if v["mode"] != "single"][:2]:
                reference = next(v for v in ranked if v["pack"] == selected["pack"] and v["mode"] == "single" and v["schedule"] == selected["schedule"])
                if reference not in options:
                    options.append(reference)
                pairs.append({"family": family, "candidate": selected["round"], "control": reference["round"], "change": "mixture versus one state with same feature pack"})
        finalists[family] = options
    return finalists, pairs


def profit_outlier(daily, mode):
    pnl = daily[mode + "_return_yen"] - daily["baseline_return_yen"] - STAKE_YEN * (daily[mode + "_bets"] - daily["baseline_bets"])
    order = np.lexsort((daily["date"], -pnl))[:5]
    order = order[pnl[order] > 0]
    return {"excluded": daily["date"][order].tolist(), "pnl_delta_yen": int(pnl.sum() - pnl[order].sum())}


def historical(final, pairs, seed, draws):
    arms, daily = [], []
    frame = _panel.scope(YEARS["confirmation"])
    current = _panel.eval["confirmation"].evaluate(frame.current.to_numpy(), frame.payout.to_numpy())
    assert current["overall"]["races"] == 6249 and current["overall"]["live"]["profit_yen"] == 9730
    for trial in final:
        values = np.concatenate([np.load(winner.verified(C.sealed(C.read(winner.verified(ref)), "fit_sha")["forecast"]), allow_pickle=False)
                                 for ref in trial["folds"]])
        stats = score(trial, "confirmation", values, keep_daily=True)
        day = stats.pop("daily")
        daily.append(day)
        arms.append({**trial, "score": stats, "controls": "same-date-count" if trial["family"] == "allocation" else "same-race-count",
                     "leave_top5_incremental": {mode: profit_outlier(day, mode) for mode in ("live", "same_count")}})
    rows = daily[0]["race_count"]
    assert all(np.array_equal(rows, day["race_count"]) and np.array_equal(day["date"], daily[0]["date"]) for day in daily)
    loss = np.column_stack([d["delta_nll_sum"] for d in daily])
    cash = np.column_stack([d["same_count_return_yen"] - d["baseline_return_yen"] for d in daily])
    base_nll, base_cash = loss.sum(axis=0) / rows.sum(), cash.sum(axis=0)
    rng = np.random.default_rng(seed)
    hi, lo = [], []
    for step in range(0, draws, 200):
        w = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=min(200, draws-step)).astype(float)
        hi.extend((base_nll - (w @ loss) / (w @ rows)[:, None]).max(axis=1))
        lo.extend((w @ cash - base_cash).max(axis=1))
    u, l = np.quantile(hi, .95), np.quantile(lo, .95)
    for i, a in enumerate(arms):
        a["simultaneous_upper95_delta_nll"] = float(base_nll[i] + u)
        a["simultaneous_lower95_matched_pnl_yen"] = float(base_cash[i] - l)
        a["accuracy_pass"] = bool(base_nll[i] <= -.001 and base_nll[i] + u < 0)
        a["roi_pass"] = bool(base_cash[i] - l > 0 and all(v["pnl_delta_yen"] > 0 for v in a["leave_top5_incremental"].values())
                             and a["score"]["overall"]["live"]["delta_profit_yen"] > 0
                             and all(g["same_count"]["delta_profit_yen"] > 0 for g in a["score"]["by_year"].values()))
    lookup = {a["round"]: a for a in arms}
    contrasts = [{**p, "delta_nll_from_control": lookup[p["candidate"]]["score"]["overall"]["nll"] - lookup[p["control"]]["score"]["overall"]["nll"]} for p in pairs]
    return current, arms, contrasts


def recent(final, reg):
    rows = make_features(pd.read_parquet(winner.verified(reg["sources"]["november"])))
    sizes = dual.O.sizes_from_ids(rows.race_id)
    assert len(sizes) == 79
    evaluator = PanelMetrics(rows, reg["rule"])
    current = evaluator.evaluate(rows.current.to_numpy(), rows.payout.to_numpy())
    result = []
    for t in final:
        fit = C.sealed(C.read(winner.verified(t["folds"][-1])), "fit_sha")
        assert fit["year"] == 2026 and fit["train_last"] < "2026-01-01"
        values = forecast(t, rows, sizes, fit["parameters"], reg["rule"])
        scores = evaluate(t, rows, values, reg["rule"], evaluator)
        result.append({"round": t["round"], "family": t["family"], "score": scores["overall"], "budget": "same-date-count" if t["family"] == "allocation" else "same-race-count"})
    return {"baseline": current["overall"], "comparisons": result, "races": len(sizes), "dates": int(rows.race_date.nunique()),
            "outcome_basis": "JRA settled cash, archival SED morning odds, 2026 folds already frozen; this cohort was previously used"}


def run(root):
    reg = register(root)
    ref, rule, identifier = reg["sources"]["annual_panel"], reg["rule"], reg["registration_sha"]
    with ProcessPoolExecutor(max_workers=reg["threads"], initializer=init, initargs=(ref, rule)) as jobs:
        work = [jobs.submit(trial_run, trial, "development", root, identifier) for trial in reg["trials"]]
        development = []
        for job in work:
            development.append(job.result())
            if len(development) % 15 == 0:
                print(f"Development {len(development)}/300; {len(development) * 3} fitted year models", flush=True)
        assert len(development) == len({a["id"] for a in development}) == 300
        picked, pairs = choose(development)
        path = C.write(root / "finalists.json", C.seal({"registration": identifier, "development": [x["result_sha"] for x in development],
                       "finalists": {family: [t["round"] for t in items] for family, items in picked.items()}, "paired_controls": pairs}, "finalists_sha"), immutable=True)
        work = [jobs.submit(trial_run, trial, "confirmation", root, identifier) for items in picked.values() for trial in items]
        final = []
        for job in work:
            final.append(job.result())
            print(f"Confirmation {len(final)}/{len(work)}", flush=True)
    init(ref, rule)
    baseline, held, contrasts = historical(final, pairs, reg["bootstrap"]["seed"], reg["bootstrap"]["draws"])
    late = C.write(root / "november-replay.json", C.seal({"registration": identifier, **recent(final, reg)}, "replay_sha"), immutable=True)
    report = C.seal({"status": "COMPLETE", "registration": identifier, "trials": len(development), "years": YEARS,
              "by_family": {f: sum(t["family"] == f for t in development) for f in FAMILIES},
              "development_fits": sum(len(t["folds"]) for t in development), "confirmation_fits": sum(len(t["folds"]) for t in final),
              "baseline": baseline, "confirmation": held, "paired_structure": contrasts, "scope": reg["scope"],
              "frozen_finalists": winner.ref(path), "november": winner.ref(late), "production_changes": 0}, "report_sha")
    return C.write(root / "report.json", report, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    destination = parser.parse_args().output.resolve()
    with C.lock(destination / "run.lock"):
        print(run(destination), flush=True)
