"""Replay fixed-budget purchase rules and fit forward winner-only HJC payout models."""

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_closing_churn as churn
from scripts import jrdb_long_10am_predicted_closing as source

C, E, ROI = source.C, source.E, source.ROI
OUT = source.baseline.ART / "sk-10am-long-purchase-policies-hjc-20261126"
REG, INPUTS, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
KEYS = E.C.KEYS
META = source.META
YEARS = source.YEARS
FIRST_VALIDATION_YEAR = YEARS[0] - 1
MOVEMENT = {"move_25": (0.25, 0.25), "move_50": (0.50, 0.50),
            "up_25": (0.25, 1.0), "up_50": (0.50, 1.0)}
SHRINK = ("none", "100", "300", "1000")
STAKE = source.STAKE


def load_registration():
    if not REG.exists():
        previous = C.sealed(C.read(source.REPORT), "report_sha")
        initial = C.sealed(C.read(source.baseline.PREP), "inputs_sha")
        C.write(REG, C.seal({
            "created_at": dt.datetime.now(dt.UTC).isoformat(), "code": E.as_ref(__file__),
            "prior_report": E.as_ref(source.REPORT), "prior_inputs": E.as_ref(source.PREP),
            "fixed_forecasts_and_settlement": previous["predictions"], "bootstrap": initial["bootstrap_training"],
            "raw_watermark": E.as_ref(source.baseline.benchmark.PROV),
            "movement_powers_up_down": MOVEMENT, "rounds": source.PRICE["ROUNDS"], "parameters": source.PRICE["PARAMS"],
            "winner_model": "Gamma on actual HJC payout per 100 yen ticket among winners, 12 fixed morning features",
            "shrink_pseudocounts": SHRINK, "calibration_lookback_years": 3,
            "shrink_method": "Secondary sensitivity: calibrate the fitted model by the recent out-of-sample observed/predicted payout ratio. "
                             "Shrink the popularity-band mean ratio toward the overall mean ratio. "
                             "Choose the pseudocount by gamma deviance in the preceding year using only older calibration inputs. "
                             "Use no multiplier adjustment when only one historical validation season is available.",
            "evaluation_years": YEARS, "first_calibration_year": FIRST_VALIDATION_YEAR,
            "first_training_year": 2007, "training_cutoff": "Dec 31 of the preceding year for every fit and calibration",
            "purchase_rule": "Freeze original win probabilities and the number of 10am bets in each race. "
                             "Order by fixed win probability times predicted payout multiplier; tie by horse number.",
            "stake_yen": STAKE, "historical_exact_delivery_proven": False,
            "evaluation_cohort_used_for_prior_research": True,
        }, "registration_sha"), immutable=True)
    registered = C.sealed(C.read(REG), "registration_sha")
    for field in ("code", "prior_report", "prior_inputs", "raw_watermark"):
        E.verified(registered[field])
    return registered


def morning_bands(rows):
    ranks = rows.odds.groupby(rows.race_id, sort=False).rank(method="min")
    return pd.cut(ranks, [0, 1, 3, 6, 9, 12, np.inf], labels=churn.BANDS)


def prepare(reg):
    prior_inputs = C.sealed(C.read(E.verified(reg["prior_inputs"])), "inputs_sha")
    features = pd.read_parquet(E.verified(prior_inputs["features"]))
    earlier = pd.read_parquet(E.verified(reg["bootstrap"]), columns=META + ["won"])
    later = pd.read_parquet(E.verified(reg["fixed_forecasts_and_settlement"]), columns=META + ["won", "actual_return_yen"])
    assert features[META].equals(pd.concat([earlier[META], later[META]], ignore_index=True))
    assert earlier.won.groupby(earlier.race_id).sum().eq(1).all() and later.won.groupby(later.race_id).sum().eq(1).all()
    assert not features.duplicated(KEYS).any() and later.race_id.nunique() == 37605
    hjc = {}
    settled = source.baseline.payouts.read_payouts(earlier, hjc)
    water = source.baseline.watermark()
    assert len(settled) == 6764 and len(hjc) == 318
    for name, sha in hjc.items():
        day = dt.datetime.strptime(Path(name).parent.name, "%Y%m%d").date().isoformat()
        assert water["HJC", day] == sha
    early_winners = earlier.loc[earlier.won, META].merge(settled, on="race_id", validate="one_to_one")
    early_winners = early_winners.rename(columns={"win_payoff_yen": "actual_return_yen"})
    winners = pd.concat([early_winners, later.loc[later.won, META + ["actual_return_yen"]]], ignore_index=True)
    assert winners.actual_return_yen.ge(STAKE).all() and winners.actual_return_yen.mod(10).eq(0).all()
    assert not winners.race_id.duplicated().any() and len(winners) == 6764 + 37605
    features["morning_band"] = morning_bands(features)
    labels = winners[META].assign(actual_payout_multiplier=winners.actual_return_yen.div(STAKE))
    assert np.isfinite(labels.actual_payout_multiplier).all() and labels.actual_payout_multiplier.ge(1).all()
    morning, result = OUT / "morning-features.parquet", OUT / "winner-hjc-labels.parquet"
    features.to_parquet(morning, index=False)
    labels.to_parquet(result, index=False)
    C.write(INPUTS, C.seal({"registration_sha": reg["registration_sha"], "features": E.as_ref(morning),
                            "labels": E.as_ref(result), "bootstrap_hjc_sources": hjc,
                            "feature_names": prior_inputs["feature_names"],
                            "winners_by_year": {str(y): int(n) for y, n in winners.year.value_counts().items()}},
                           "inputs_sha"), immutable=True)


def read_fold(year, reg):
    folder = OUT / "fits" / str(year)
    receipt = folder / "fit.json"
    fold = C.sealed(C.read(receipt), "fit_sha")
    assert fold["registration_sha"] == reg["registration_sha"] and fold["year"] == year
    assert fold["train_last"] < fold["predict_first"] and fold["train_last"][:4] == str(year - 1)
    E.verified(fold["model"])
    return fold, pd.read_parquet(E.verified(fold["forecast"]))


def fit(year):
    reg = load_registration()
    inputs = C.sealed(C.read(INPUTS), "inputs_sha")
    assert inputs["registration_sha"] == reg["registration_sha"]
    folder = OUT / "fits" / str(year)
    if (folder / "fit.json").exists():
        read_fold(year, reg)
        return
    columns = inputs["feature_names"]
    feature_path = E.verified(inputs["features"])
    history = [("year", "<", year)]
    labels = pd.read_parquet(E.verified(inputs["labels"]), filters=history)
    past = pd.read_parquet(feature_path, filters=history)
    train = labels.merge(past, on=META, how="inner", validate="one_to_one")
    held = pd.read_parquet(feature_path, filters=[("year", "==", year)])
    assert train[META].equals(labels[META])
    assert train.year.min() == 2007 and train.year.max() == year - 1 and train.race_date.max() < held.race_date.min()
    assert set(held.race_id).isdisjoint(train.race_id)
    model = lgb.train(reg["parameters"], lgb.Dataset(train[columns], label=train.actual_payout_multiplier),
                      num_boost_round=reg["rounds"])
    assert model.current_iteration() == reg["rounds"]
    with TemporaryDirectory(dir=folder.parent, prefix=f"{year}-") as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        native, forecast = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(native))
        multiplier = lgb.Booster(model_file=str(native)).predict(held[columns], num_threads=1)
        np.testing.assert_array_equal(multiplier, model.predict(held[columns], num_threads=1))
        assert np.isfinite(multiplier).all() and (multiplier > 0).all()
        held[META + ["morning_band"]].assign(winner_payout_multiplier=np.maximum(1, multiplier)).to_parquet(forecast, index=False)
        refs = {key: {"path": str(folder / file.name), "sha256": E.sha(file)}
                for key, file in (("model", native), ("forecast", forecast))}
        C.write(stage / "fit.json", C.seal({
            "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"], "year": year,
            "train_first": train.race_date.min(), "train_last": train.race_date.max(),
            "predict_first": held.race_date.min(), "train_races": len(train), "forecast_rows": len(held),
            "winner_counts_by_band": {key: int(n) for key, n in train.morning_band.value_counts().items()},
            "native_replay_equal": True, **refs,
        }, "fit_sha"), immutable=True)
        stage.rename(folder)
    print(f"Winner payout fit {year}: {len(train):,} historical winners", flush=True)


def payout_multiplier(rows, history, pseudocount):
    prediction = rows.winner_payout_multiplier
    if pseudocount == "none":
        return prediction
    strength = int(pseudocount)
    ratios = history.actual_payout_multiplier / history.winner_payout_multiplier
    groups = ratios.groupby(history.morning_band, observed=True).agg(["sum", "size"])
    overall = float(ratios.mean())
    factors = (groups["sum"] + strength * overall) / (groups["size"] + strength)
    return prediction.mul(rows.morning_band.astype(str).map(factors).fillna(overall)).clip(lower=1)


def calibrated_forecasts(reg):
    inputs = C.sealed(C.read(INPUTS), "inputs_sha")
    labels = pd.read_parquet(E.verified(inputs["labels"]))
    history, frames, tuning = {}, [], {}
    for year in range(FIRST_VALIDATION_YEAR, YEARS[-1] + 1):
        fold, held = read_fold(year, reg)
        assert fold["inputs_sha"] == inputs["inputs_sha"] and fold["native_replay_equal"]
        if year in YEARS:
            calibration_years = list(history)[-reg["calibration_lookback_years"]:]
            assert calibration_years and max(calibration_years) < year
            available = pd.concat([history[y] for y in calibration_years], ignore_index=True)
            assert available.race_date.max() < held.race_date.min()
            best, losses = "none", {}
            if len(history) >= 2:
                validation = history[year - 1]
                older_years = list(history)[:-1][-reg["calibration_lookback_years"]:]
                older = pd.concat([history[y] for y in older_years], ignore_index=True)
                assert older.race_date.max() < validation.race_date.min()
                for strength in reg["shrink_pseudocounts"]:
                    estimate = payout_multiplier(validation, older, strength)
                    ratio = validation.actual_payout_multiplier / estimate
                    losses[strength] = float((ratio - np.log(ratio) - 1).mean())
                best = min(losses, key=losses.get)
            frames.append(held.assign(calibrated_winner_multiplier=payout_multiplier(held, available, best)))
            tuning[str(year)] = {"pseudocount": best, "calibration_years": calibration_years, "gamma_losses": losses,
                                 "last_calibration_date": available.race_date.max(), "calibration_races": len(available)}
        past_winners = labels.loc[labels.year.eq(year)].merge(held, on=META, validate="one_to_one")
        assert len(past_winners) == inputs["winners_by_year"][str(year)]
        history[year] = past_winners[["race_date", "morning_band", "actual_payout_multiplier", "winner_payout_multiplier"]]
    return pd.concat(frames, ignore_index=True), tuning


def group_stats(rows):
    return {"points": len(rows), "hits": int(rows.won.sum()), "return_yen": int(rows.actual_return_yen.sum())}


def churn_by_popularity(rows, candidate):
    baseline = rows.selected_10am
    masks = {"kept": baseline & candidate, "removed": baseline & ~candidate, "added": ~baseline & candidate}
    return {
        band: {status: group_stats(rows.loc[mask & rows.morning_band.eq(band)]) for status, mask in masks.items()}
        for band in churn.BANDS
    }


def score(rows, policies, interval=False):
    metrics, daily = {}, {}
    for name in policies:
        metrics[name], daily[name] = ROI["result"](rows, rows.index[rows[name]], rows.actual_return_yen, STAKE)
    base = metrics["selected_10am"]
    for name in policies[1:]:
        item = metrics[name]
        assert item["bets"] == base["bets"]
        bands = churn_by_popularity(rows, rows[name])
        added = sum(value["added"]["points"] for value in bands.values())
        removed = sum(value["removed"]["points"] for value in bands.values())
        delta = sum(value["added"]["return_yen"] - value["removed"]["return_yen"] for value in bands.values())
        assert added == removed and delta == item["profit_yen"] - base["profit_yen"]
        item.update({"swapped": added, "delta_profit_yen": delta, "by_morning_band": bands})
        if interval:
            origin, other = daily["selected_10am"], daily[name]
            assert origin.stake_yen.equals(other.stake_yen)
            item["paired_roi_delta_ci95"] = ROI["interval"]((other.return_yen - origin.return_yen).to_numpy(),
                                                             origin.stake_yen.to_numpy())
    return metrics


def evaluate(reg):
    estimates, tuning = calibrated_forecasts(reg)
    rows = pd.read_parquet(E.verified(reg["fixed_forecasts_and_settlement"]))
    pd.testing.assert_frame_equal(rows[META], estimates[META], check_dtype=False, check_exact=True)
    rows["morning_band"] = estimates.morning_band
    rows["winner_payout_multiplier"] = estimates.winner_payout_multiplier
    rows["calibrated_winner_multiplier"] = estimates.calibrated_winner_multiplier
    available = rows[[*META, "predicted_close", "p_win_10am", "winner_payout_multiplier", "calibrated_winner_multiplier"]]
    value = available.p_win_10am * available.odds
    anchor = value.gt(source.THRESHOLD)
    assert rows.selected_10am.equals(anchor) and rows.race_id.nunique() == 37605
    budgets = anchor.groupby(available.race_id).sum()
    example = available.predicted_close / available.odds
    scores = {name: value * example.pow(np.where(example.gt(1), up, down))
              for name, (up, down) in reg["movement_powers_up_down"].items()}
    scores["winner_hjc"] = available.p_win_10am * available.winner_payout_multiplier
    scores["winner_hjc_calibrated"] = available.p_win_10am * available.calibrated_winner_multiplier
    control = available.index.isin(ROI["choose"](available, available.p_win_10am * available.predicted_close, budgets))
    np.testing.assert_array_equal(control, rows.pred_equal)
    for name, values in scores.items():
        assert np.isfinite(values).all()
        rows[name] = available.index.isin(ROI["choose"](available, values, budgets))
    policies = ["selected_10am", *scores]
    assert rows.groupby("race_id")[policies].sum().eq(budgets, axis=0).all().all()
    paired = OUT / "paired-predictions-and-tickets.parquet"
    rows.to_parquet(paired, index=False)
    aggregate = score(rows, policies, interval=True)
    yearly = {str(y): {"races": g.race_id.nunique(), "policies": score(g, policies)} for y, g in rows.groupby("year")}
    for name in policies:
        for field in ("bets", "return_yen", "profit_yen"):
            assert aggregate[name][field] == sum(year["policies"][name][field] for year in yearly.values())
    prior = C.sealed(C.read(E.verified(reg["prior_report"])), "report_sha")
    for field in ("bets", "return_yen", "profit_yen", "roi"):
        assert aggregate["selected_10am"][field] == prior["results"]["pooled"]["10am_odds"][field]
    print(C.write(REPORT, C.seal({
        "status": "completed", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS),
        "predictions": E.as_ref(paired), "races": rows.race_id.nunique(), "runners": len(rows),
        "period": [rows.race_date.min(), rows.race_date.max()], "pooled": aggregate, "yearly": yearly,
        "calibration": tuning, "fits": {str(y): E.as_ref(OUT / "fits" / str(y) / "fit.json")
                                        for y in range(FIRST_VALIDATION_YEAR, YEARS[-1] + 1)},
    }, "report_sha"), immutable=True), flush=True)


def main():
    reg = load_registration()
    if not INPUTS.exists():
        prepare(reg)
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    (OUT / "fits").mkdir(exist_ok=True, mode=0o700)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, range(FIRST_VALIDATION_YEAR, YEARS[-1] + 1)))
    evaluate(reg)


if __name__ == "__main__":
    main()
