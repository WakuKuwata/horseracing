"""Historical matched-budget payout ranking using a relative-price target."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "artifacts/sk-10am-expected-settlement/roi"
KEY = ["race_id", "horse_id"]
FIELD = KEY + ["race_date", "horse_number", "odds", "won"]
JRDB_FEATURES = [
    "jrdb197_k_log_odds_over_kijun", "jrdb197_k_kijun_popularity",
    "jrdb197_k_idm_rank_frac", "jrdb197_k_sogo_rank_frac",
]
PARAMS = {
    "objective": "gamma", "learning_rate": 0.05, "num_leaves": 9,
    "min_data_in_leaf": 200, "lambda_l2": 10, "max_bin": 127,
    "deterministic": True, "force_col_wise": True, "num_threads": 1,
    "seed": 20261123, "verbosity": -1,
}
ROUNDS = 100
ARMS = ("all_market", "winner_market", "all_jrdb", "winner_jrdb")
THRESHOLD = 1.2
STAKE = 100


def ref(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": sha}


def read(path):
    return json.loads(Path(path).read_bytes())


def save(name, data):
    with (OUT / name).open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def verify(item):
    assert ref(item["path"]) == item
    return Path(item["path"])


def register():
    prior = read(PRIOR / "registration.json")
    inputs = {
        **{key: prior[key] for key in ("training", "evaluation", "fixed_probability", "canonical_final_prices")},
        "prior_predictions": read(PRIOR / "fit-complete.json")["prediction"],
    }
    for item in inputs.values():
        verify(item)
    value = {
        "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": ref(__file__), "inputs": inputs, "training_through": "2023-12-31",
        "evaluation": "fixed 6249 races, 2024 to 2026-11-01, previously inspected cohort",
        "protocol": {
            "training_target": "JRDB canonical final single-win odds / same morning odds",
            "model_definition": "four fixed small gamma regressions; all or winners crossed with market or market+four JRDB columns",
            "prediction": "purchase price equals morning odds times predicted ratio, floor 1",
            "stakes": "p_fixed and 100 JPY per ticket; each race keeps the exact number of morning p_fixed*odds>1.2 tickets",
            "sort": "descending p_fixed*price, stable ascending horse number on ties",
            "confidence_interval": "paired race-day 10000 bootstrap draws (seed 20261123)",
            "labels": "historical JRDB final-odds proxy; no JRA official payoff claim on this cohort",
            "field_check": "same race, horse ID, horse number, morning odds and fixed probability",
            "fit_uses_evaluation": False, "historical_original_feature_time_proven": False,
        },
        "arms": ARMS, "params": PARAMS, "rounds": ROUNDS, "jrdb_columns": JRDB_FEATURES,
    }
    save("registration.json", value)
    return value


def market_matrix(field, lead):
    odds = field.odds.to_numpy(float)
    assert (odds >= 1).all() and np.isfinite(odds).all()
    inverse = pd.Series(1 / odds, index=field.index)
    races = field.race_id
    overround = inverse.groupby(races, sort=False).transform("sum")
    q = inverse / overround
    counts = inverse.groupby(races, sort=False).transform("size")
    entropy = (-(q * np.log(q))).groupby(races, sort=False).transform("sum") / np.log(counts)
    return pd.DataFrame({
        "log_odds": np.log(odds),
        "log_odds_over_favorite": np.log(odds / field.odds.groupby(races, sort=False).transform("min")),
        "odds_rank_fraction": (field.odds.groupby(races, sort=False).rank(method="average") - 1) / (counts - 1),
        "q": q, "field_size": counts, "q_entropy": entropy, "overround": overround,
        "lead_minutes": lead,
    }, index=field.index)


def matrix(field, with_jrdb):
    lead = field.post_hhmm // 100 * 60 + field.post_hhmm % 100 - 600
    assert lead.ge(90).all()
    market = market_matrix(field, lead)
    return pd.concat([market, field[JRDB_FEATURES]], axis=1) if with_jrdb else market


def attach_closing(frame, close):
    joined = frame.merge(close, on=KEY, how="left", validate="one_to_one", sort=False)
    assert joined[KEY].equals(frame[KEY])
    assert joined.won.equals(joined.close_won) and joined.race_date.equals(joined.close_day)
    assert joined.close.ge(1).all() and np.isfinite(joined.close).all()
    assert joined.groupby("race_id", sort=False).won.sum().eq(1).all()
    return joined.drop(columns=["close_won", "close_day"])


def choose(frame, score, budgets):
    """Take the same number of tickets per race before looking at returns."""
    ranked = frame[["race_id", "horse_number"]].assign(score=score)
    ranked = ranked.sort_values(["race_id", "score", "horse_number"], ascending=[True, False, True])
    take = ranked.groupby("race_id", sort=False).cumcount().lt(ranked.race_id.map(budgets))
    mask = ranked.loc[take].index
    assert frame.loc[mask].race_id.value_counts().reindex(budgets.index, fill_value=0).eq(budgets).all()
    return mask


def result(frame, mask, gross, stake):
    hit = frame.loc[mask, "won"].to_numpy(bool)
    returned = np.array(gross.loc[mask], float)
    spend = int(len(mask) * stake)
    daily = pd.DataFrame({
        "race_date": frame.loc[mask, "race_date"], "return_yen": returned, "stake_yen": stake,
    }).groupby("race_date")[["return_yen", "stake_yen"]].sum()
    return {
        "bets": len(mask), "bought_races": int(frame.loc[mask, "race_id"].nunique()),
        "hits": int(hit.sum()), "stake_yen": spend, "return_yen": float(returned.sum()),
        "profit_yen": float(returned.sum() - spend), "roi": float(returned.sum() / spend) if spend else None,
        "mean_selected_odds": float(frame.loc[mask, "odds"].mean()) if spend else None,
    }, daily


def interval(delta, stake):
    support = stake > 0
    delta, stake = delta[support], stake[support]
    if len(delta) < 2:
        return None
    rng = np.random.default_rng(20261123)
    selected = rng.integers(len(delta), size=(10000, len(delta)))
    values = delta[selected].sum(axis=1) / stake[selected].sum(axis=1)
    return np.quantile(values, (0.025, 0.975)).tolist()


def score_policies(frame, prices, gross):
    budgets = (frame.p_fixed * frame.odds > THRESHOLD).groupby(frame.race_id).sum()
    output, totals = {}, {}
    for arm, price in prices.items():
        indices = choose(frame, frame.p_fixed * price, budgets)
        output[arm], totals[arm] = result(frame, indices, gross, STAKE)
    assert all(v["bets"] == output["display"]["bets"] for v in output.values())
    anchor = totals["display"]
    for arm, detail in output.items():
        other = totals[arm]
        assert anchor.stake_yen.equals(other.stake_yen)
        if detail["bets"]:
            detail["delta_roi"] = detail["roi"] - output["display"]["roi"]
            detail["delta_roi_ci95"] = interval(
                (other.return_yen - anchor.return_yen).to_numpy(), anchor.stake_yen.to_numpy()
            )
    return output


def official_early(models):
    from scripts import jrdb_expected_payout_forward as forward
    from scripts import jrdb_expected_payout_score as scorer

    reg = forward.registration()
    now, refs = dt.datetime.now(dt.UTC), {}
    rows = []
    for day in ("2026-11-22", "2026-11-23"):
        for path in sorted((forward.BASE / "pairs" / day).glob("*-90.json")):
            pair, production = scorer._validate_pair(path, forward.SERVICE, reg, now, refs)
            rid = pair["race_id"]
            receipts = []
            for marker in (forward.SERVICE / day / "automatic184").glob(f"results-{rid}-*/settlement-receipt.committed.json"):
                source = scorer.S._settlement(day, rid, marker.parent, marker.with_name("settlement-source.json"), marker, now, refs)
                assert source["source"]["entry_receipt_sha"] == production["entry_receipt_sha"]
                assert source["post"] == scorer.S.aware(pair["scheduled_post_at"])
                receipts.append(scorer._win_payout(source, pair))
            assert receipts and all(value == receipts[0] for value in receipts)
            winners, refunds = receipts[0]
            for row in pair["paired"]:
                number = row["horse_number"]
                rows.append({
                    **row, "p_fixed": row["p_win"], "race_date": day,
                    "won": number in winners, "official_return": winners.get(number, STAKE if number in refunds else 0),
                    "lead_minutes": pair["actual_quote_lead_minutes"],
                })
    frame = pd.DataFrame(rows)
    features = market_matrix(frame, frame.lead_minutes)
    prices = {"display": frame.odds.to_numpy(), "previous_full_mean": frame.predicted_payout_ratio.to_numpy()}
    for arm in ("all_market", "winner_market"):
        prices[arm] = np.maximum(1, frame.odds.to_numpy() * models[arm].predict(features, num_threads=1))
    return {
        "days": sorted(frame.race_date.unique()), "races": int(frame.race_id.nunique()),
        "lead_min_max": [int(frame.lead_minutes.min()), int(frame.lead_minutes.max())],
        "retrospective_replay_official_payouts": True,
        "result": score_policies(frame, prices, frame.official_return),
        "references": refs,
    }


def main():
    reg = register()
    paths = {key: verify(item) for key, item in reg["inputs"].items()}
    fields = FIELD + ["post_hhmm", *JRDB_FEATURES]
    train = pd.read_parquet(paths["training"], columns=fields)
    test = pd.read_parquet(paths["evaluation"], columns=fields)
    prior = pd.read_parquet(paths["prior_predictions"], columns=FIELD + ["p_fixed", "full_mean", "market_mean"])
    fixed = pd.read_parquet(paths["fixed_probability"], columns=KEY + ["current204"])
    assert test[FIELD].equals(prior[FIELD]) and test[KEY].equals(fixed[KEY])
    np.testing.assert_array_equal(prior.p_fixed, fixed.current204)
    test = test.assign(p_fixed=prior.p_fixed)
    assert train.race_date.max() <= "2023-12-31" < test.race_date.min()
    assert not set(train.race_id).intersection(test.race_id)
    assert train.race_id.nunique() == 31356 and test.race_id.nunique() == 6249 and len(test) == 85515
    close = pd.read_parquet(paths["canonical_final_prices"], columns=KEY + ["race_date", "won", "odds"])
    close = close.rename(columns={"race_date": "close_day", "won": "close_won", "odds": "close"})
    train = attach_closing(train, close)
    test = attach_closing(test, close)
    prices = {"display": test.odds.to_numpy(), "previous_full_mean": prior.full_mean.to_numpy(),
              "previous_market_mean": prior.market_mean.to_numpy()}
    models = {}
    fits = {}
    # Only morning market and JRDB columns cross into fit features.
    for with_jrdb, suffix in ((False, "market"), (True, "jrdb")):
        x, x_test = matrix(train, with_jrdb), matrix(test, with_jrdb)
        for prefix, mask in (("all", np.ones(len(train), bool)), ("winner", train.won.to_numpy(bool))):
            arm = f"{prefix}_{suffix}"
            target = train.loc[mask, "close"] / train.loc[mask, "odds"]
            model = lgb.train(PARAMS, lgb.Dataset(x.loc[mask], label=target), num_boost_round=ROUNDS)
            path = OUT / f"{arm}.txt"
            model.save_model(str(path))
            models[arm] = model
            fits[arm] = {"model": ref(path), "rows": int(mask.sum()), "features": list(x.columns)}
            ratio = model.predict(x_test, num_threads=1)
            assert np.isfinite(ratio).all() and (ratio > 0).all()
            prices[arm] = np.maximum(1, test.odds.to_numpy() * ratio)
            print(arm, "completed", flush=True)
    save("fits.json", {"registration": ref(OUT / "registration.json"), "fits": fits})
    gross = (test.close * test.won * STAKE).round().astype(int)
    periods = {"pooled": np.ones(len(test), bool)}
    for year in (2024, 2025, 2026):
        periods[str(year)] = test.race_date.str.startswith(str(year)).to_numpy()
    result_by_period = {
        period: score_policies(test.loc[mask], {key: value[mask] for key, value in prices.items()}, gross.loc[mask])
        for period, mask in periods.items()
    }
    price_accuracy = {}
    win = test.won.to_numpy(bool)
    for arm, price in prices.items():
        error = price - test.close.to_numpy()
        price_accuracy[arm] = {
            "conditional_winner_mae": float(np.abs(error[win]).mean()),
            "conditional_winner_rmse": float(np.sqrt(np.square(error[win]).mean())),
            "all_starters_mean_abs_log_error": float(np.abs(np.log(price / test.close.to_numpy())).mean()),
        }
    summary = {
        "registration": ref(OUT / "registration.json"), "fits": ref(OUT / "fits.json"),
        "historical_matched_budget": result_by_period, "historical_price_accuracy": price_accuracy,
        "official_early_diagnostic": official_early(models),
        "production_changes": 0,
    }
    save("report.json", summary)
    print(OUT / "report.json")


if __name__ == "__main__":
    main()
