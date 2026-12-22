"""Run 500 auditable feature additions against a frozen morning winner model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_10am_place215 as place
from scripts import jrdb_10am_recent_precision_search as recent


previous, confirm = recent.previous, recent.confirm
C, E, O, runner = recent.C, recent.E, recent.O, recent.runner
OUT = recent.OUT.with_name("sk-10am-feature-search-500-20261127")
CLOCK = recent.OUT.with_name("sk-10am-long-speed-range-20261127") / "inputs.json"
DEV, HELD = recent.DEV, recent.HELD
ROUNDS, BLOCK_SIZE, WORKERS = 500, 12, 2
CONTROL_ROUND, STRENGTH = 71, 2 / 3
CONTROL_COLUMNS = tuple(dict.fromkeys([*recent.CORE, *(c for block in ("JRDB事前指数", "市場と現行の見解差", "過去走力") for c in recent.BLOCKS[block])]))
META = [*previous.META, "current"]
CLOCK_COLUMNS = ("history_last", "history_mean3", "history_sd5", "history_count", "surface_last", "surface_mean3",
                 "surface_sd5", "surface_count", "peer_mean", "peer_surface_mean")
BLOCKS = {
    "place_gap": ("10時複勝と単勝の支持差", place.FEATURES[:2]),
    "place_interactions": ("複勝支持差と単勝人気・頭数の相互作用", place.FEATURES[2:]),
    "clock_general": ("過去の標準化走破時計", CLOCK_COLUMNS[:4]),
    "clock_surface": ("同じ芝・ダートの過去時計と相手との比較", CLOCK_COLUMNS[4:]),
    "kyi_current": ("KYIの情報・総合・厩舎指数", ("jrdb197_k_info_index", "jrdb197_k_sogo_index", "jrdb197_k_kyusha_index")),
    "kyi_workout": ("KYIの調教指数と調教評価", ("jrdb197_k_chokyo_index", "jrdb197_k_chokyo_arrow", "jrdb197_k_kyusha_hyoka")),
    "kyi_idm_gap": ("KYIのIDMの水準と上位馬との差", ("jrdb197_k_idm", "jrdb197_k_idm_minus_top", "jrdb197_k_sogo_minus_top")),
    "kyi_forecast_mid": ("KYIの事前の中盤位置予測", ("jrdb197_k_pred_ichi_index", "jrdb197_k_pred_mid_rank", "jrdb197_k_pred_mid_diff")),
    "kyi_forecast_end": ("KYIの事前の直線・ゴール位置予測", ("jrdb197_k_pred_late3f_rank", "jrdb197_k_pred_late3f_diff", "jrdb197_k_pred_goal_rank", "jrdb197_k_pred_goal_diff")),
    "kyi_forecast_speed": ("KYIの事前のテン・上がり速度予測", ("jrdb197_k_pred_ten_index", "jrdb197_k_pred_agari_index", "jrdb197_k_pred_pace_index")),
    "kyi_start": ("KYIの出遅れと発馬評価", ("jrdb197_k_start_index", "jrdb197_k_deokure_rate", "jrdb197_k_predicted_style")),
    "kyi_aptitude": ("KYIの距離・馬場・芝・ダート適性", ("jrdb197_k_distance_aptitude", "jrdb197_k_omo_aptitude", "jrdb197_k_turf_aptitude", "jrdb197_k_dirt_aptitude")),
    "kyi_tip_top": ("KYIの本命・対抗印の支持", ("jrdb197_k_tokutei_honmei", "jrdb197_k_tokutei_taikou", "jrdb197_k_sogo_honmei", "jrdb197_k_sogo_taikou")),
    "kyi_tip_other": ("KYIの単穴・連下・穴の印", ("jrdb197_k_sogo_tanana", "jrdb197_k_sogo_renka", "jrdb197_k_sogo_batsu", "jrdb197_k_gekiso_rank_frac")),
    "sed_clock_pace": ("SED過去3走のテン・上がり・ペース", ("jrdb197_s_mean3_ten_index", "jrdb197_s_mean3_agari_index", "jrdb197_s_mean3_pace_index")),
    "sed_section_diffs": ("SEDの過去3走の前後半と先頭の差", ("jrdb197_s_mean3_first3f_lead_diff", "jrdb197_s_mean3_last3f_lead_diff", "jrdb197_s_prev_uma_minus_race_pace")),
    "sed_recent_run": ("SED直近走のIDMとペース補正", ("jrdb197_s_prev_idm", "jrdb197_s_prev_soten", "jrdb197_s_prev_pace_adj", "jrdb197_s_prev_deokure")),
    "run_positional_change": ("過去走の位置取りと追い上げ", ("jrdb181_p_mean3_early_position_frac", "jrdb181_p_mean3_position_gain_frac", "jrdb181_p_mean3_finish_gain_from_final_corner_frac")),
    "run_peer_comparison": ("過去走の脚質を今回の相手と比較", ("jrdb190_r_early_position_peer_median_delta", "jrdb190_r_last3f_rank_peer_median_delta", "jrdb190_r_pace_balance_peer_percentile")),
    "run_pressure": ("出走馬の先行争いと後半の位置取り", ("jrdb190_r_peer_front_share", "jrdb190_r_self_frontness_x_peer_pressure", "jrdb181_p_prev_last3f_rank_frac")),
    "workout_improvement": ("1週前から本追切への変化", ("jrdb179_week_before_index", "jrdb179_workout_minus_week_before", "jrdb179_workout_index", "jrdb179_finish_index")),
    "workout_load": ("追切の負荷と本数", ("jrdb179_workout_days", "jrdb179_reps", "jrdb179_furlongs", "jrdb179_paired_age")),
    "workout_peers": ("調教指数の出走馬内比較", ("jrdb190_r_workout_peer_median_delta", "jrdb190_r_finish_peer_median_delta", "jrdb190_r_finish_peer_percentile")),
    "stable_cycle": ("入厩からの出走回数と休養明け", ("jrdb179_starts_since_entry", "jrdb179_stable_days", "jrdb179_second_in_stable", "jrdb179_stable_days_x_rest56")),
    "past_consistency": ("近走の着順と好走の安定度", ("avg_last3_finish", "best_finish_last5", "wins_last5", "top3_last5")),
    "past_market": ("過去走の事前人気と期待以上の成績", ("prev_q", "prev_popularity", "prev_beat_market", "prev_margin_sec")),
    "connections": ("騎手と厩舎の実績や組み合わせ", ("jockey_excess_365", "trainer_excess_365", "combo_starts_all", "combo_win_rate_all")),
    "conditions": ("距離・枠・斤量・叩き2走目", ("dist_change", "frame", "jockey_weight", "tataki_2")),
    "concentration": ("10時の上位人気の差と支持の集中", ("fav_q", "odds_gap12", "q_share_of_fav", "n_odds_under_10")),
    "relative_idm": ("過去走IDMの先頭との差と出走馬内順位", ("past_idm_gap_to_best", "recent_idm_percentile", "past_idm_vs_current_rank")),
    "relative_changes": ("距離変更と休養間隔を相手と比較", ("dist_change_vs_field", "days_rest_vs_field", "first_run_since_long_rest")),
    "race_context": ("開催枠・季節・若齢馬の経験差", ("race_number", "month", "age", "is_debut")),
}
DERIVED = {"past_idm_gap_to_best", "recent_idm_percentile", "past_idm_vs_current_rank", "dist_change_vs_field",
           "days_rest_vs_field", "first_run_since_long_rest", *recent.DERIVED}
EXTRA = tuple(dict.fromkeys(c for _, cols in BLOCKS.values() for c in cols))
COLUMNS = tuple(dict.fromkeys([*CONTROL_COLUMNS, *EXTRA]))
MATRIX_POS = {col: i for i, col in enumerate(COLUMNS)}
RAW_EXTRA = [c for c in COLUMNS if c not in DERIVED and c not in place.FEATURES and c not in CLOCK_COLUMNS]
DISCOVERY = tuple(sorted((pair for size in (2, 3, 4) for pair in combinations(sorted(BLOCKS), size)),
                         key=lambda b: (len(b), C.digest(b))))
_panel = None


def registration(output):
    path = output / "registration.json"
    if not path.exists():
        prev = recent.registration(recent.OUT)
        screen_file = recent.OUT / "rounds" / f"{CONTROL_ROUND:03d}" / "result.json"
        screen = C.sealed(C.read(screen_file), "result_sha")
        report_file = recent.OUT / "report.json"
        final = C.sealed(C.read(report_file), "report_sha")
        control = next(row for row in final["confirmed"] if row["round"] == CONTROL_ROUND and row["projection"] == "field_67")
        assert screen["id"] == control["id"] and screen["recipe"] == control["recipe"]
        assert control["recipe"] == {"family": "field", "blocks": ["JRDB事前指数", "市場と現行の見解差", "過去走力"],
                                     "capacity": "interactions", "window": 6}
        clocks = C.sealed(C.read(CLOCK), "inputs_sha")
        codes = (__file__, recent.__file__, previous.__file__, O.__file__, runner.__file__, place.__file__, confirm.__file__)
        C.write(path, C.seal({
            "registered_at": datetime.now(UTC).isoformat(), "rounds": ROUNDS, "block_size": BLOCK_SIZE, "workers": WORKERS,
            "sources": {**prev["sources"], "sed_place": E.as_ref(place.SED), "lagged_clocks": clocks["files"]["features"],
                        "lagged_clock_receipt": E.as_ref(CLOCK), "recent_screen": E.as_ref(screen_file), "recent_report": E.as_ref(report_file)},
            "code": {Path(p).name: E.as_ref(p) for p in codes}, "control": {"id": control["id"], "recipe": control["recipe"],
                     "columns": CONTROL_COLUMNS, "strength": STRENGTH, "projection": "field_67",
                     "dev_forecasts": screen["forecasts"], "held_forecasts": control["forecasts"]},
            "development": prev["development"], "confirmation": prev["confirmation"], "target": prev["target"],
            "bootstrap": prev["bootstrap"], "feature_inventory": BLOCKS,
            "bootstrap_method": "Shared multinomial day counts over every finalist, one-sided maximum centered error.",
            "selection": "Every candidate with lower DEV NLL than frozen features only and incumbent enters confirmation. No confirmation feedback.",
            "assumptions": "Retrospective JRDB/S+K archives, exact historical releases not proved. SED uses only the 10am quotes. Clock archive excludes same-race labels and uses a 7-day lag with no 2026 source updates.",
            "release_gate": "NLL improvement at least 0.001 versus incumbent, one-sided simultaneous 95% upper below zero and observed benefit versus frozen features; live input parity required.",
            "budget": {"max_fits": 6, "max_attempts": 10, "max_worker_seconds": 2700},
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    for ref in (*reg["sources"].values(), *reg["code"].values()):
        E.verified(ref)
    return reg


def proposals(first, history):
    seen = {t["id"] for t in history}
    leaders = sorted((t for t in history if t["score"]["feature_delta"] < 0 and len(t["blocks"]) < 4),
                     key=lambda t: (t["score"]["feature_delta"], t["id"]))[:18]
    singles = {r["blocks"][0]: r["score"]["feature_delta"] for r in history if len(r["blocks"]) == 1}
    order = sorted(BLOCKS, key=lambda key: (singles.get(key, 0), key))
    for number in range(first, min(ROUNDS + 1, first + BLOCK_SIZE)):
        singles_first = (((key,), None) for key in BLOCKS if key not in singles)
        rotated = leaders[number % len(leaders):] + leaders[:number % len(leaders)] if leaders else []
        extensions = ((tuple(sorted([*parent["blocks"], addition])), parent["id"])
                      for parent in rotated for addition in order if addition not in parent["blocks"])
        types = (singles_first, extensions, ((pair, None) for pair in DISCOVERY)) if number % 3 else (singles_first, ((pair, None) for pair in DISCOVERY))
        for options in types:
            for blocks, parent in options:
                columns = tuple(dict.fromkeys([*CONTROL_COLUMNS, *(c for key in blocks for c in BLOCKS[key][1])]))
                identity = C.digest(sorted(columns))
                if identity not in seen:
                    seen.add(identity)
                    yield {"round": number, "id": identity, "blocks": list(blocks), "parent": parent,
                           "columns": list(columns), "hypothesis": "、".join(BLOCKS[b][0] for b in blocks)}
                    break
            else:
                continue
            break
        else:
            raise RuntimeError("Feature hypotheses exhausted")


def panel_frame(reg, phase):
    last = reg[phase]["years"][-1]
    filters = [("year", ">=", 2013), ("year", "<=", last)]
    refs = reg["sources"]
    original = pd.read_parquet(refs["features"]["path"], columns=[*previous.BASE.META, *RAW_EXTRA], filters=filters)
    fixed = pd.read_parquet(refs["incumbent"]["path"], columns=META, filters=filters)
    pd.testing.assert_frame_equal(original[previous.BASE.META], fixed[previous.BASE.META], check_exact=True, check_dtype=False)
    assert not original.duplicated(["race_id", "horse_id"]).any() and fixed.current.between(0, 1, inclusive="right").all()
    original = original.assign(won=fixed.won.astype(bool), current=fixed.current)
    race = original.groupby("race_id", sort=False)
    original["morning_rank"] = race.odds.rank(method="min")
    original["band"] = np.searchsorted([3, 9], original.morning_rank, side="left")
    original["incumbent_log_share_vs_market"] = np.log(original.current / race.current.transform("sum")) - original.log_market_probability
    market = np.exp(original.log_market_probability)
    bands = [original.race_id, original.band]
    original["incumbent_log_band_share_vs_market"] = np.log(original.current / original.current.groupby(bands).transform("sum")) - np.log(market / market.groupby(bands).transform("sum"))
    original["past_idm_gap_to_best"] = original.jrdb197_s_mean3_idm - race.jrdb197_s_mean3_idm.transform("max")
    original["recent_idm_percentile"] = race.jrdb197_s_mean3_idm.rank(ascending=False, pct=True)
    original["past_idm_vs_current_rank"] = original.recent_idm_percentile - original.jrdb197_k_idm_rank_frac
    original["dist_change_vs_field"] = original.dist_change - race.dist_change.transform("median")
    original["days_rest_vs_field"] = original.days_since_last - race.days_since_last.transform("median")
    original["first_run_since_long_rest"] = original.days_since_last.ge(90).where(original.days_since_last.notna()).astype(float)
    quotes = pd.read_parquet(refs["sed_place"]["path"], columns=["race_id", "horse_id", "horse_number", "day", "odds10_win", "odds10_place"])
    keys = ["race_id", "horse_id"]
    quotes = quotes.loc[pd.MultiIndex.from_frame(quotes[keys]).isin(pd.MultiIndex.from_frame(original[keys]))]
    quotes = original[[*previous.BASE.META, "field_size"]].merge(quotes, on=keys, how="left", validate="one_to_one", suffixes=("", "_sed"))
    assert quotes.horse_number.eq(quotes.horse_number_sed).all() and pd.to_datetime(quotes.day).eq(pd.to_datetime(quotes.race_date)).all()
    np.testing.assert_array_equal(quotes.odds, quotes.odds10_win)
    prices, known = place.design_values(quotes)
    prices[~known] = np.nan
    original[list(place.FEATURES)] = prices
    clock = pd.read_parquet(refs["lagged_clocks"]["path"], columns=[*previous.BASE.META, *CLOCK_COLUMNS], filters=filters)
    pd.testing.assert_frame_equal(clock[previous.BASE.META], original[previous.BASE.META], check_dtype=False, check_exact=True)
    original[list(CLOCK_COLUMNS)] = clock[list(CLOCK_COLUMNS)]
    return original


class Panel:
    def __init__(self, frame, refs, projection):
        self.rows = frame
        self.matrix = frame[list(COLUMNS)].to_numpy(float)
        self.year = frame.year.to_numpy()
        assert not np.isinf(self.matrix).any() and not (np.diff(self.year) < 0).any()
        match = pd.concat([pd.read_parquet(E.verified(ref), columns=[*META, projection]) for ref in refs], ignore_index=True)
        assert not match.duplicated(["race_id", "horse_id"]).any()
        tracked = frame.loc[frame.year.isin(match.year.unique()), META].reset_index(drop=True)
        pd.testing.assert_frame_equal(tracked, match[META], check_exact=True, check_dtype=False)
        self.control = match.rename(columns={projection: "control"}).set_index("year", drop=False)

    @lru_cache(maxsize=10)
    def fold(self, year):
        start, cut, stop = (int(np.searchsorted(self.year, y)) for y in (year - 6, year, year + 1))
        train, held = slice(start, cut), slice(cut, stop)
        x, y = self.rows.iloc[train], self.rows.iloc[held]
        assert x.year.min() == year - 6 and x.year.max() == year - 1 and x.race_date.max() < y.race_date.min()
        sizes = O.sizes_from_ids(x.race_id)
        return train, held, sizes, np.log(x.current.to_numpy()), x.won.to_numpy(float), x.race_date.min(), x.race_date.max()


def initialize(reg, phase):
    global _panel
    source = reg["control"]
    refs = source["dev_forecasts"] if phase == "development" else source["held_forecasts"]
    _panel = Panel(panel_frame(reg, phase), refs, source["projection"])


def fit_year(job, target, trial):
    train, held, sizes, offset, label, first, last = _panel.fold(job.year)
    frame = _panel.rows.iloc[held]
    names = trial["columns"]
    cols = [MATRIX_POS[name] for name in names]
    loss = O.conditional_objective(sizes, label)
    checked = False

    def offset_loss(scores, data):
        nonlocal checked
        if not checked:
            np.testing.assert_array_equal(scores, offset)
            checked = True
        return loss(scores, data)

    xs, xt = _panel.matrix[train][:, cols], _panel.matrix[held][:, cols]
    data = lgb.Dataset(xs, label=label, init_score=offset, feature_name=names)
    settings = recent.CAPACITY["interactions"].copy()
    iterations = settings.pop("trees")
    model = lgb.train({**previous.PARAMETERS, **settings, "objective": offset_loss}, data, num_boost_round=iterations)
    assert checked and model.current_iteration() == iterations
    target.mkdir()
    native = target / "model.txt"
    model.save_model(str(native))
    raw = model.predict(xt, raw_score=True, num_threads=1)
    np.testing.assert_array_equal(raw, lgb.Booster(model_file=str(native)).predict(xt, raw_score=True, num_threads=1))
    candidate = recent.finish_probability(frame, recent.protect_mass(frame, raw, "field", "field", STRENGTH), "field")
    rows = frame[META].assign(candidate=candidate, control=_panel.control.loc[job.year].control.to_numpy())
    rows.to_parquet(target / "forecast.parquet", index=False)
    score = previous.prior.review.winner_nll
    return {"year": job.year, "train_first": first, "train_last": last, "test_first": frame.race_date.min(), "trial": trial["id"],
            "races": int(frame.won.sum()), "training_races": len(sizes), "delta_nll": score(rows, "candidate") - score(rows, "current"),
            "feature_delta": score(rows, "candidate") - score(rows, "control")}


def verify_control(reg, output):
    control = {"id": reg["control"]["id"], "columns": reg["control"]["columns"], "round": CONTROL_ROUND}
    verified = output / "control-replay.json"
    if not verified.exists():
        jobs = execute_folds(control, Path(output) / "control-replay", reg, [DEV[0], DEV[-1]])
        for fit, ref in zip(jobs[0], jobs[1], strict=True):
            rows = pd.read_parquet(E.verified(ref))
            np.testing.assert_array_equal(rows.candidate, rows.control)
            assert fit["feature_delta"] == 0
        C.write(verified, C.seal({"registration_sha": reg["registration_sha"], "years": [DEV[0], DEV[-1]],
                                  "exact_native_replay": True, "forecasts": jobs[1]}, "proof_sha"), immutable=True)
    proof = C.sealed(C.read(verified), "proof_sha")
    assert proof["registration_sha"] == reg["registration_sha"]
    return E.as_ref(verified)


def execute_folds(trial, folder, reg, years):
    jobs = [runner.Job(trial["id"], year=year, seed=1) for year in years]
    result = runner.run_jobs(jobs, trainer=lambda job, path: fit_year(job, path, trial), output=folder,
                             identity=reg["registration_sha"], budget=runner.ResourceBudget(**reg["budget"]))
    if result["status"] != "COMPLETE":
        raise RuntimeError(f"Round {trial['round']}: {result['reason']} ({result['completed']}/{len(jobs)})")
    fits, refs = [], []
    for job in result["outputs"]:
        path = folder / job["output"]
        fit = C.read(path.with_name("result.json"))
        assert runner.identity_sha(fit) == job["result_sha"] and fit["trial"] == trial["id"]
        assert fit["train_last"][:4] == str(fit["year"] - 1) and fit["train_last"] < fit["test_first"]
        fits.append(fit)
        refs.append(E.as_ref(path / "forecast.parquet"))
    return fits, refs


def summarize(fits):
    weights = [fit["races"] for fit in fits]
    return {key: float(np.average([fit[key] for fit in fits], weights=weights)) for key in ("delta_nll", "feature_delta")}


def experiment(trial, output, reg, phase):
    spot = output / "rounds" / f"{trial['round']:03d}"
    plan = C.sealed(C.read(spot / "proposal.json"), "proposal_sha")
    assert plan["id"] == trial["id"] and plan["registration_sha"] == reg["registration_sha"]
    receipt = spot / f"{phase}.json"
    if receipt.exists():
        record = C.sealed(C.read(receipt), "result_sha")
        assert record["proposal_sha"] == plan["proposal_sha"]
        return record
    first, last = reg[phase]["years"]
    fits, refs = execute_folds(trial, output / "jobs" / phase / f"{trial['round']:03d}", reg, range(first, last + 1))
    assert sum(fit["races"] for fit in fits) == reg[phase]["races"]
    result = C.seal({**plan, "phase": phase, "annual_fits": fits, "forecasts": refs,
                     "score": summarize(fits)}, "result_sha")
    C.write(receipt, result, immutable=True)
    return result


def freeze_batch(output, reg, trials, history):
    digest = C.digest([h["result_sha"] for h in history])
    for trial in trials:
        C.write(output / "rounds" / f"{trial['round']:03d}" / "proposal.json",
                C.seal({**trial, "registration_sha": reg["registration_sha"], "prior_results_sha": digest}, "proposal_sha"), immutable=True)


def development(output, reg):
    history = []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=initialize, initargs=(reg, "development")) as pool:
        proof = pool.submit(verify_control, reg, output).result()
        for first in range(1, ROUNDS + 1, BLOCK_SIZE):
            trials = list(proposals(first, history))
            freeze_batch(output, reg, trials, history)
            jobs = [pool.submit(experiment, trial, output, reg, "development") for trial in trials]
            history.extend(job.result() for job in jobs)
            best = min(history, key=lambda r: r["score"]["feature_delta"])
            print(f"DEV {len(history):03d}/{ROUNDS}; best added-feature ΔNLL {best['score']['feature_delta']:+.6f} (round {best['round']})", flush=True)
    return history, proof


def matched_scores(results, reg):
    baseline = pd.concat([pd.read_parquet(E.verified(ref), columns=[*META, reg["control"]["projection"]])
                          for ref in reg["control"]["held_forecasts"]], ignore_index=True)
    approve, daily = [], []
    ref = previous.prior.review.race_normalized_probability(baseline, "current")[baseline.won]
    for result in results:
        frame = pd.concat([pd.read_parquet(E.verified(ref)) for ref in result["forecasts"]], ignore_index=True)
        pd.testing.assert_frame_equal(frame[META], baseline[META], check_exact=True, check_dtype=False)
        np.testing.assert_array_equal(frame.control, baseline[reg["control"]["projection"]])
        p = previous.prior.review.race_normalized_probability(frame, "candidate")[frame.won]
        gaps = frame.loc[frame.won, ["race_date"]].assign(gap=np.log(ref / p))
        daily.append(gaps.groupby("race_date").gap.agg(["sum", "size"]))
        summary = previous.report_quality(frame, "candidate", {**reg["bootstrap"], "samples": 2500})
        np.testing.assert_allclose(summary["delta_nll"], result["score"]["delta_nll"], rtol=0, atol=1e-12)
        approve.append({"round": result["round"], "id": result["id"], "blocks": result["blocks"], "features": result["columns"],
                        "confirmation": summary, "vs_frozen_features_nll": result["score"]["feature_delta"],
                        "forecast_refs": result["forecasts"]})
    for arm, upper in zip(approve, simultaneous_upper(approve, daily, reg["bootstrap"]), strict=True):
        arm["upper_95_simultaneous_nll"] = float(upper)
        arm["passes"] = bool(arm["vs_frozen_features_nll"] < 0 and previous.prior.review.reaches_target(
            arm["confirmation"]["delta_nll"], upper, reg["target"]))
    return approve


def simultaneous_upper(results, daily, bootstrap):
    reference = daily[0]["size"]
    for sample in daily:
        pd.testing.assert_series_equal(sample["size"], reference, check_exact=True)
    counts = reference.to_numpy()
    gaps = np.column_stack([sample["sum"] for sample in daily])
    center = gaps.sum(axis=0) / counts.sum()
    np.testing.assert_allclose(center, [r["confirmation"]["delta_nll"] for r in results], rtol=0, atol=1e-12)
    rng = np.random.default_rng(bootstrap["seed"])
    weights = np.full(len(counts), 1 / len(counts))
    maximum = []
    for start in range(0, bootstrap["samples"], 250):
        samples = rng.multinomial(len(counts), weights, size=min(250, bootstrap["samples"] - start, 250)).astype(float)
        losses = (samples @ gaps) / (samples @ counts)[:, None]
        maximum.append((center - losses).max(axis=1))
    return center + np.quantile(np.concatenate(maximum), bootstrap["interval"])


def run(output, reg):
    history, control_proof = development(output, reg)
    assert len(history) == len({r["id"] for r in history}) == ROUNDS
    finalists = [r for r in history if r["score"]["feature_delta"] < 0 and r["score"]["delta_nll"] < 0]
    plan = C.seal({"registration_sha": reg["registration_sha"], "rounds": len(history),
                   "candidates": [{k: r[k] for k in ("round", "id", "blocks", "score", "columns")} for r in finalists],
                   "development_receipts": [r["result_sha"] for r in history]}, "finalists_sha")
    C.write(output / "finalists.json", plan, immutable=True)
    final = []
    if finalists:
        print(f"Confirmation: {len(finalists)} feature configurations", flush=True)
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=initialize, initargs=(reg, "confirmation")) as pool:
            futures = [pool.submit(experiment, trial, output, reg, "confirmation") for trial in finalists]
            for f in futures:
                final.append(f.result())
                if len(final) % 50 == 0:
                    print(f"Confirmed {len(final)}/{len(finalists)}", flush=True)
    scored = matched_scores(final, reg) if final else []
    return {"state": "COMPLETED", "registration_sha": reg["registration_sha"], "finalists_sha": plan["finalists_sha"],
            "rounds": len(history), "development_fits": sum(len(r["annual_fits"]) for r in history),
            "confirmation_fits": sum(len(r["annual_fits"]) for r in final), "tested_feature_blocks": len(BLOCKS),
            "control_replay": control_proof, "best_development": min(history, key=lambda r: r["score"]["feature_delta"]),
            "confirmed": scored, "eligible": [r["round"] for r in scored if r["passes"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with C.lock(output / ".loop.lock"):
        reg = registration(output)
        report = output / "report.json"
        if report.exists():
            assert C.sealed(C.read(report), "report_sha")["registration_sha"] == reg["registration_sha"]
        else:
            C.write(report, C.seal(run(output, reg), "report_sha"), immutable=True)
    print(report, flush=True)


if __name__ == "__main__":
    main()
