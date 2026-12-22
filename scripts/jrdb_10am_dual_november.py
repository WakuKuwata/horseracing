"""Replay frozen morning winners and purchase rules on 79 newer JRA-settled races."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import runpy

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_scrape.jra.fetch import _decode
from horseracing_scrape.jra.parse.results import parse_results_day
from horseracing_training.market_ev import market_structure
from scripts import jrdb_10am_dual_search as study
from scripts import jrdb_10am_feature_winner as winner
from scripts import jrdb_10am_purchase_live as live
from scripts import jrdb_10am_winner_lifecycle as storage
from scripts import jrdb_annual_2026_early_replay as early
from scripts import jrdb_annual_2026_nov23_replay as late
from scripts import jrdb_expected_payout_score as official
from scripts.jrdb_10am_dual_metrics import PanelMetrics
from scripts.jrdb_annual_2027_inputs import OUT as ANNUAL_ROOT, VENUE_RESULT_HORSE_LINK
from scripts.source_exclusive180 import manual, service


C, KEYS = winner.C, winner.KEYS
OUTPUT = study.OUT / "november"
EXPECTED = {"2026-11-07": 23, "2026-11-08": 24, "2026-11-22": 15, "2026-11-23": 17}
DERIVED_INPUTS = {
    "log_quote": ("odds",), "current_log_disagreement": ("current", "log_market_probability"),
    "current_margin": ("current",), "current_rank_gap": ("current", "morning_rank", "field_size"),
    "payout_market_gap": ("payout", "odds"), "market_relative_idm": ("jrdb197_s_mean3_idm", "morning_rank", "field_size"),
    "late_pace_interaction": ("jrdb181_p_mean3_finish_gain_from_final_corner_frac", "jrdb190_r_peer_front_share"),
    "relative_finish_workout": ("jrdb179_finish_index",), "workout_vs_form": ("jrdb179_workout_index", "jrdb197_s_mean3_idm"),
    "clock_peak_context": ("history_last", "history_mean3"), "clock_surface_relative": ("surface_mean3",),
    "relative_form_spread": ("avg_last3_finish", "best_finish_last5"),
    "stable_change_risk": ("days_since_last", "jrdb179_second_in_stable"),
    "relative_distance_penalty": ("dist_change", "current"), "novice_share": ("career_starts",),
    "connections_agreement": ("jockey_excess_365", "trainer_excess_365"), "current_book_top3": ("current",),
    "current_market_top3_gap": ("current", "log_market_probability", "morning_rank"),
    "tip_rank_disagreement": ("jrdb197_k_sogo_index", "morning_rank", "field_size"),
    "relative_weight": ("jockey_weight",), "coverage_idm": ("jrdb197_s_mean3_idm", "field_size"),
    "coverage_workout": ("jrdb179_finish_index", "field_size"), "coverage_clock": ("history_mean3", "field_size"),
    "coverage_aptitude": ("jrdb197_k_distance_aptitude", "field_size"),
}


def inputs_registration():
    index_path = ANNUAL_ROOT / "latest-inputs.json"
    index = C.sealed(C.read(index_path), "latest_sha")
    registration_path = winner.verified(index["registration"])
    registration = C.sealed(C.read(registration_path), "registration_sha")
    training = winner.verified(registration["sources"]["features"])
    panel = pd.read_parquet(training, filters=[("race_date", "in", list(EXPECTED))])
    assert panel.groupby("race_date").race_id.nunique().to_dict() == EXPECTED and len(panel) == 1150
    assert set(panel.race_id) == set(registration["training_lineage"]) and not panel.duplicated(KEYS).any()
    return panel, registration, index["registration"]


def early_features(training, registration):
    source, paths = early.frozen_rows(early.EXTENSION_DAYS, early.E.registration())
    prices = pd.read_parquet(winner.verified(registration["partial_sources"]["matched-outcomes-and-odds"]))
    scoped = prices[prices.race_id.isin(training.race_id)][KEYS + ["race_date", "post_time", "odds"]]
    data = early.replace_prices(source, scoped.rename(columns={"race_date": "day", "odds": "odds10_win"}))
    data["lead_minutes"] = (data.post_hhmm // 100 - 10) * 60 + data.post_hhmm % 100
    return data, {"native_frozen": paths, "match": registration["partial_sources"]["matched-outcomes-and-odds"]}


def late_features(day, reference):
    scope = late.SOURCES[day]
    record = C.sealed(C.read(winner.verified(reference)), "replay_sha")
    activation = winner.verified(record["offline_model_context"])
    path = C.ROOT / "config/source-operations.json"
    policy, _ = manual.strict_policy(path)
    runtime = service.load_runtime(activation, day=scope.day, policy=policy, clock=lambda: scope.cutoff)
    assert runtime["sk_input_status"] == "VERIFIED"
    pages, archive = late.archived_pages(scope)
    prices, receipt = late.sed_prices(scope)
    assert archive == record["pre_race_jra_archive"] and receipt == record["research_prices"]
    raw, posts = late.research_field(scope, runtime, pages, archive, prices)
    _, rows, evidence = late.production_features(scope, runtime, raw)
    assert evidence == record["feature_evidence"]
    rows["race_date"] = day
    rows["lead_minutes"] = rows.race_id.map({rid: live.lead_minutes(post, scope.cutoff) for rid, post in posts.items()})
    return rows, {"replay": reference, "policy": winner.ref(path)}


def official_returns(training, lineage):
    by_race = training[training.won].set_index("race_id").horse_number.to_dict()
    raw_results, payoffs, proof = {}, {}, {}
    for rid, rec in lineage.items():
        day = rec["day"]
        if raw := rec.get("official_raw"):
            path = winner.verified(raw)
            if path not in raw_results:
                html = VENUE_RESULT_HORSE_LINK.sub("pw01dud00", _decode(path.read_bytes(), None))
                page = parse_results_day(html, expected_date=dt.date.fromisoformat(day))
                raw_results[path] = {block.race_id: block.payload.payouts.block("win") for block in page.races if block.state == "published"}
            win = raw_results[path][rid]
            assert win.state == "complete" and len(win.lines) == 1 and win.lines[0].numbers == (by_race[rid],)
            amount, pin = win.lines[0].payout_yen, raw
        else:
            pin = rec["official_commit"]
            marker = winner.verified(pin)
            result = official.S._settlement(day, rid, marker.parent, marker.with_name("settlement-source.json"), marker, live.now_utc(), {})
            payout = next(x for x in result["source"]["official_receipts"] if x["kind"] == "payouts")
            win = payout["payouts"]["by_bet_type"]["win"]
            assert win["state"] == "complete" and len(win["lines"]) == 1 and win["lines"][0]["numbers"] == [by_race[rid]]
            amount = win["lines"][0]["payout_yen"]
        assert type(amount) is int and amount >= 100 and amount % 10 == 0
        payoffs[rid], proof[rid] = amount, pin
    return training.race_id.map(payoffs).where(training.won, 0).astype(int), proof


def equal_recovered(left, right, names):
    """Guard key identity and no changes in the already sealed inputs."""
    pd.testing.assert_frame_equal(left[KEYS], right[KEYS], check_exact=True, check_dtype=False)
    for name in names:
        np.testing.assert_allclose(left[name].to_numpy(float), right[name].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True,
                                   err_msg=f"Recovered feature {name} differs on {left.race_date.iat[0]}")


def assemble(training, registration, reg):
    by_day = {}
    rec = registration["recent_historical_replays"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = {day: pool.submit(late_features, day, record["replay"]) for day, record in rec.items() if day in EXPECTED}
        old, old_evidence = early_features(training[training.race_date.isin(early.EXTENSION_DAYS)], registration)
        by_day.update({day: (old[old.race_date.eq(day)], old_evidence) for day in early.EXTENSION_DAYS})
        by_day.update({day: future.result() for day, future in futures.items()})

    availability, evidence, pieces = {}, {}, []
    model = winner.load(winner.verified(reg["winner"]), year=2026)
    assert storage.verify_replay(model, pd.read_parquet(winner.verified(model.manifest["replay"]["inputs"]))) == model.manifest["replay"]["computed_rows_sha"]
    release = C.sealed(C.read(winner.verified(reg["active_release"])), "release_sha")
    assert release["model"] == reg["payout_model"] and release["purchase_rule"] == reg["rule"]
    payout_2026 = lgb.Booster(model_file=str(winner.verified(reg["payout_model"])))
    recipe_path = winner.verified(release["feature_code"])
    recipe = runpy.run_path(str(recipe_path))
    main_raw = list(dict.fromkeys([*KEYS, "odds", *recipe["JRDB_FEATURES"]]))
    columns = sorted({name for trial in reg["trials"] for name in trial["columns"]})
    keep = set(study.META + ["current", "payout"] + columns)
    needed = {dep for deps in DERIVED_INPUTS.values() for dep in deps}
    raw204 = [name for name in model.manifest["columns"] if name not in winner.DERIVED]
    a_a = {}
    for day in EXPECTED:
        rows = training[training.race_date.eq(day)].sort_values(KEYS).reset_index(drop=True)
        more, evidence[day] = by_day[day]
        more = more[more.race_id.isin(rows.race_id)].sort_values(KEYS).reset_index(drop=True)
        equal_recovered(rows, more, ["odds", *raw204])
        active, _ = model.predict(rows[KEYS + ["odds"]].assign(p_raw=rows.current), rows)
        more = market_structure(more.assign(current=active.p_raw))
        more["log_market_probability"] = np.log(more.q)
        more["morning_rank"] = more.odds.groupby(more.race_id, sort=False).rank(method="min")
        prices = recipe["market_matrix"](more, more.lead_minutes).join(more[recipe["JRDB_FEATURES"]])
        assert prices.columns.tolist() == release["features"] == payout_2026.feature_name() and np.isfinite(prices.to_numpy()).all()
        more["payout"] = np.maximum(1, payout_2026.predict(prices, num_threads=1))
        expected = []
        nominal = live.nominal_time(dt.date.fromisoformat(day))
        for _, group in more.groupby("race_id", sort=False):
            lead = group.lead_minutes.unique()
            assert len(lead) == 1
            post = nominal + dt.timedelta(minutes=float(lead[0]))
            p = group[KEYS + ["odds"]].assign(p_raw=group.current)
            expected.extend(live.paired_predictions(p.reset_index(drop=True), group[main_raw].reset_index(drop=True), post, nominal,
                                                   payout_2026, recipe, release["features"], release["purchase_rule"]))
        expected = pd.DataFrame(expected)
        pd.testing.assert_frame_equal(more[main_raw[:4]], expected[main_raw[:4]], check_exact=True, check_dtype=False)
        np.testing.assert_array_equal(more.current, expected.p_win)
        np.testing.assert_array_equal(more.payout, expected.predicted_payout_multiplier)
        _, _, selected = live.purchase_decisions(more, more.current * more.payout, release["purchase_rule"])
        np.testing.assert_array_equal(selected, expected.selected)
        a_a[day] = {"races": len(expected.race_id.unique()), "exact_probability_payout_and_ticket_replay": True}
        has = set(more)
        availability[day] = {name for name in keep if set(DERIVED_INPUTS.get(name, (name,))) <= has}
        missing = sorted(needed - has)
        more = study.features(more.join(pd.DataFrame(np.nan, index=more.index, columns=missing)))
        selected_columns = sorted(keep & set(more))
        pieces.append(more[selected_columns].assign(won=rows.won, year=rows.year))
    data = pd.concat(pieces, ignore_index=True)
    data["actual_return_yen"], payoff_evidence = official_returns(data, registration["training_lineage"])
    return data, availability, {"features": evidence, "settlements": payoff_evidence, "payout_feature_code": winner.ref(recipe_path)}, a_a


def scores(data, rule, probability, payout):
    value = PanelMetrics(data, rule).evaluate(probability, payout)["overall"]
    days = {}
    for day, group in data.assign(_probability=probability, _payout=payout).groupby("race_date", sort=True):
        daily = PanelMetrics(group, rule).evaluate(group._probability, group._payout)
        days[day] = daily["overall"]
    return {"overall": value, "daily": days}


def coverage(availability, names):
    return {day: {"races": EXPECTED[day], "missing_columns": sorted(set(names) - fields)}
            for day, fields in availability.items()}


def prepare(output, root, reg):
    report = output / "baseline.json"
    if report.exists():
        value = C.sealed(C.read(report), "baseline_sha")
        assert value["registration"] == winner.ref(root / "registration.json")
        return value
    sealed, registration, source = inputs_registration()
    frame, available, evidence, a_a = assemble(sealed, registration, reg)
    panel = output / "panel.parquet"
    storage.save_new_file(panel, lambda stream: frame.to_parquet(stream, index=False))
    pd.testing.assert_frame_equal(pd.read_parquet(panel), frame, check_exact=True)
    baseline = scores(frame, reg["rule"], frame.current, frame.payout)
    assert baseline["overall"]["delta_nll"] == 0 and baseline["overall"]["live"]["delta_profit_yen"] == 0
    value = C.seal({"status": "VERIFIED", "registration": winner.ref(root / "registration.json"), "input_registration": source,
                    "implementation": winner.ref(__file__), "panel": winner.ref(panel), "races": EXPECTED, "rows": len(frame),
                    "chronology": "Validation only. JRDB SED 10:00 prices with reconstructed inputs and JRA official settlements.",
                    "available_by_day": {day: sorted(names) for day, names in available.items()},
                    "feature_block_coverage": {name: coverage(available, columns) for name, columns in study.BLOCKS.items()},
                    "a_a": a_a, "baseline": baseline, "evidence": evidence}, "baseline_sha")
    C.write(report, value, immutable=True)
    return value


def forecast(rows, trial, model):
    cols, profile = trial["columns"], trial["profile"]
    assert model.feature_name() == cols and model.current_iteration() == profile["trees"]
    matrix = rows[cols].to_numpy(float)
    assert not np.isinf(matrix).any()
    if trial["family"] == "accuracy":
        baseline = rows[KEYS + ["odds"]].assign(p_raw=rows.current)
        probability, _ = winner.adjust(baseline, model.predict(matrix, raw_score=True, num_threads=1), profile["strength"])
        return probability
    ratio = model.predict(matrix, num_threads=1)
    if profile["target"] == "log_ratio":
        ratio = np.exp(np.clip(ratio, -2, 2))
    return np.maximum(1, rows.payout.to_numpy() * np.clip(ratio, 0.55, 1.65) ** profile["strength"])


def evaluate(output, root, reg, base):
    frozen_path = root / "finalists.json"
    if not frozen_path.is_file():
        return None
    chosen = C.sealed(C.read(frozen_path), "finalists_sha")
    assert chosen["registration_sha"] == reg["registration_sha"] and len(chosen["development_receipts"]) == 500
    trials = {x["round"]: x for family in ("accuracy", "roi") for x in chosen[family]}
    available = {day: set(names) for day, names in base["available_by_day"].items()}
    rows = pd.read_parquet(winner.verified(base["panel"]))
    cases = [([number], trial["family"]) for number, trial in trials.items()]
    cases += [([p["round"], q["round"]], "joint") for p in chosen["accuracy"][:2] for q in chosen["roi"][:2]]
    models, result = {}, []
    for numbers, family in cases:
        required = {c for n in numbers for c in trials[n]["columns"]}
        reviewed = coverage(available, required)
        supported_days = [day for day, case in reviewed.items() if not case["missing_columns"]]
        if not supported_days:
            result.append({"rounds": numbers, "family": family, "status": "FEATURES_MISSING", "coverage": reviewed})
            continue
        for number in numbers:
            if number in models:
                continue
            path = root / "rounds" / f"{number:03d}" / "confirmation" / "2026" / "fit.json"
            if not path.is_file():
                return None
            fit = C.sealed(C.read(path), "fit_sha")
            assert fit["trial_id"] == trials[number]["id"] and fit["registration_sha"] == reg["registration_sha"]
            assert fit["phase"] == "confirmation" and fit["year"] == 2026 and fit["train_last"] < "2026-01-01" and fit["native_reload_exact"]
            models[number] = lgb.Booster(model_file=str(winner.verified(fit["model"]))), winner.ref(path)
        sample = rows[rows.race_date.isin(supported_days)].copy()
        p = sample.current.to_numpy() if family == "roi" else forecast(sample, trials[numbers[0]], models[numbers[0]][0])
        payout = sample.payout.to_numpy() if family == "accuracy" else forecast(sample, trials[numbers[-1]], models[numbers[-1]][0])
        result.append({"rounds": numbers, "family": family, "status": "FULL_79" if len(supported_days) == len(EXPECTED) else "SUBSET_ONLY",
                       "coverage": reviewed, "fits": [models[n][1] for n in numbers], "scores": scores(sample, reg["rule"], p, payout)})
    return C.write(output / "finalist-replay.json", C.seal({"status": "VERIFIED", "baseline": winner.ref(output / "baseline.json"),
                   "selection": winner.ref(frozen_path), "rules": "Apply frozen 2026 models without fitting or selecting on November races.",
                   "comparisons": result}, "replay_sha"), immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-root", type=Path, default=study.OUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.search_root.resolve()
    output = (args.output or root / "november").resolve()
    with C.lock(output / "november.lock"):
        reg = C.sealed(C.read(root / "registration.json"), "registration_sha")
        for pin in reg["code"]:
            winner.verified(pin)
        baseline = prepare(output, root, reg)
        print(output / "baseline.json", baseline["baseline"]["overall"]["live"], flush=True)
        if replay := evaluate(output, root, reg, baseline):
            print(replay, flush=True)


if __name__ == "__main__":
    main()
