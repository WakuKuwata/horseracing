"""Compare year-forward closing odds and observed 10am odds with fixed win probabilities."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_settlement as baseline

C, E, W = baseline.C, baseline.E, baseline.W
ROI = baseline.prior.D.ROI
OUT = baseline.ART / "sk-10am-long-predicted-closing-20261126"
REG, PREP, REPORT = (OUT / f"{n}.json" for n in ("registration", "inputs", "report"))
TEMPLATE = baseline.ART / "sk-10am-residual-payout-20261123/experiment.py"
PRICE = runpy.run_path(str(TEMPLATE))
YEARS = baseline.YEARS
STAKE, THRESHOLD = baseline.STAKE, baseline.THRESHOLD
META = E.C.KEYS + ["race_date", "year", "horse_number", "odds"]
WORKERS = 4


def register():
    source = C.sealed(C.read(baseline.REPORT), "report_sha")
    assert source["results"]["pooled"]["races"] == 37605
    E.verified(source["paired_predictions"])
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_FITS", "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(__file__), "baseline_report": E.as_ref(baseline.REPORT),
        "fixed_predictions": source["paired_predictions"],
        "historical_input_proof": source["inputs"], "price_reference_code": E.as_ref(TEMPLATE),
        "market_registration": E.as_ref(E.REGISTRATION), "parameters": PRICE["PARAMS"], "rounds": PRICE["ROUNDS"],
        "model": "prior fixed all_jrdb Gamma regressor on final_odds / JRDB 10:00 win odds, all starters",
        "features": "8 pre-race market features from 10am and scheduled post, 4 JRDB index or benchmark features",
        "folds": {str(year): [2007, year-1] for year in YEARS}, "one_deterministic_seed_per_fold": True,
        "inference": "max(1, observed_morning_odds * predicted_mean_ratio)",
        "frozen_win_probabilities": True, "actual_closing_odds_never_used_for_purchase": True,
        "evaluation": {"equal_points": "match morning baseline number of tickets PER RACE",
                       "existing_threshold": "strict p_win*price > 1.20 on respective price basis",
                       "official_payoff": "original HJC win payouts; flat 100 yen per ticket"},
        "historical_quote_delivery_proven": False, "threshold": THRESHOLD, "stake_yen": STAKE,
    }, "registration_sha"), immutable=True)


def registration():
    r = C.sealed(C.read(REG), "registration_sha")
    registered_code = OUT / "registered-runner.py"
    if registered_code.exists():
        E.verified({**r["code"], "path": str(registered_code)})
    else:
        E.verified(r["code"])
    for k in ("baseline_report", "price_reference_code", "market_registration"):
        E.verified(r[k])
    return r


def prepare(reg):
    previous = C.sealed(C.read(E.verified(reg["historical_input_proof"])), "inputs_sha")
    fixed = pd.read_parquet(E.verified(reg["fixed_predictions"]), columns=META + ["close"])
    fields = META + ["post_hhmm", *PRICE["JRDB_FEATURES"]]
    market = E.registration()["data"]
    rows = pd.concat([pd.read_parquet(E.verified(market[k]), columns=fields) for k in ("training", "evaluation")],
                     ignore_index=True)
    assert rows[META].equals(fixed[META])
    earlier = pd.read_parquet(E.verified(previous["bootstrap_training"]), columns=fields+["close"])
    assert earlier.year.between(2007,2009).all() and earlier.race_date.max() < rows.race_date.min()
    assert earlier.race_id.nunique()==6764 and set(earlier.race_id).isdisjoint(rows.race_id)
    rows = pd.concat([earlier,rows.assign(close=fixed.close)],ignore_index=True)
    assert not rows.duplicated(E.C.KEYS).any()
    features = PRICE["matrix"](rows[fields], with_jrdb=True)
    assert len(features.columns)==12 and not set(features).intersection(META).difference({"q"})
    predictors = OUT / "morning-features.parquet"
    labels = OUT / "after-close-labels.parquet"
    rows[META].join(features).to_parquet(predictors,index=False)
    target = rows.close.div(rows.odds)
    assert target.gt(0).all() and np.isfinite(target).all()
    rows[META].assign(target=target).to_parquet(labels,index=False)
    C.write(PREP,C.seal({"registration_sha":reg["registration_sha"],"features":E.as_ref(predictors),
                         "labels":E.as_ref(labels),"feature_names":list(features.columns),
                         "backtest_races":37605,"pre_2010_training_races":6764},"inputs_sha"),immutable=True)
    W["emit"]("yearwise_closing_inputs_ready", races=37605, years=list(YEARS))


def fit(year):
    r = registration()
    p = C.sealed(C.read(PREP),"inputs_sha")
    assert p["registration_sha"]==r["registration_sha"]
    folder = OUT / "fits"
    dest = folder / str(year)
    if (dest/"fit.json").exists():
        return
    clock = monotonic()
    fields = p["feature_names"]
    source = E.verified(p["features"])
    training_filters=[("year","<",year)]
    train = pd.read_parquet(source, filters=training_filters)
    target = pd.read_parquet(E.verified(p["labels"]), filters=training_filters)
    held = pd.read_parquet(source, filters=[("year","==",year)])
    assert train[META].equals(target[META])
    assert train.year.min()==2007 and train.year.max()==year-1 and train.race_date.max()<held.race_date.min()
    assert set(train.race_id).isdisjoint(held.race_id)
    W["emit"]("yearwise_closing_fit_started",year=year,races=train.race_id.nunique())
    model = lgb.train(r["parameters"], lgb.Dataset(train[fields], label=target.target.to_numpy(float)),
                      num_boost_round=r["rounds"])
    assert model.current_iteration()==r["rounds"]
    with TemporaryDirectory(dir=folder,prefix=f"fit-{year}-") as d:
        stage = Path(d)/"complete"
        stage.mkdir()
        native, output = stage/"model.txt", stage/"forecast.parquet"
        model.save_model(str(native))
        ratio = lgb.Booster(model_file=str(native)).predict(held[fields],num_threads=1)
        np.testing.assert_array_equal(ratio,model.predict(held[fields],num_threads=1))
        assert np.isfinite(ratio).all() and (ratio>0).all()
        held[META].assign(predicted_close=np.maximum(1,held.odds.to_numpy(float)*ratio)).to_parquet(output,index=False)
        assets={k:{"path":str(dest/f.name),"sha256":E.sha(f)} for k,f in (("model",native),("forecast",output))}
        C.write(stage/"fit.json",C.seal({"registration_sha":r["registration_sha"],"inputs_sha":p["inputs_sha"],
                                         "year":year,"train_first":train.race_date.min(),"train_last":train.race_date.max(),
                                         "train_rows":len(train),"train_races":train.race_id.nunique(),
                                         "forecast_rows":len(held),"native_replay_equal":True,"seconds":monotonic()-clock,
                                         **assets},"fit_sha"),immutable=True)
        stage.rename(dest)
    W["emit"]("yearwise_closing_fit_finished",year=year,seconds=round(monotonic()-clock,2))


def replay_selections(frame):
    # Actual closing and outcome columns are absent from the decision function.
    odds_value = frame.odds * frame.p_win_10am
    forecast_value = frame.predicted_close * frame.p_win_10am
    baseline_mask = odds_value.gt(THRESHOLD)
    budget = baseline_mask.groupby(frame.race_id).sum()
    equal = ROI["choose"](frame,forecast_value,budget)
    return baseline_mask, frame.index.isin(equal), forecast_value.gt(THRESHOLD)


def metrics(rows, indices):
    item, daily = ROI["result"](rows,indices,rows.actual_return_yen,STAKE)
    item["no_bet_races"]=rows.race_id.nunique()-item["bought_races"]
    return item,daily


def summarize(rows):
    baseline_indices, equal, threshold = (rows.index[rows[c]] for c in ("selected_10am","pred_equal","pred_threshold"))
    orig, day0 = metrics(rows,baseline_indices)
    matched, day1 = metrics(rows,equal)
    original_rule,_ = metrics(rows,threshold)
    assert orig["bets"]==matched["bets"] and day0.stake_yen.equals(day1.stake_yen)
    shifts = {}
    for tag, indices in (("equal_points",equal),("existing_threshold",threshold)):
        shifts[tag] = {"added":int(len(indices.difference(baseline_indices))),
                       "removed":int(len(baseline_indices.difference(indices)))}
    actual=rows.close.to_numpy(float)
    price = {c: {"mean_absolute_log_error":float(np.abs(np.log(rows[c]/actual)).mean()),
                 "mae_odds":float(np.abs(rows[c]-actual).mean())}
             for c in ("odds","predicted_close")}
    return {"races":rows.race_id.nunique(),"10am_odds":orig,"predicted_equal_points":matched,
            "predicted_existing_threshold":original_rule,"selection_changes":shifts,"price_accuracy":price,
            "equal_points_roi_delta_ci95":ROI["interval"]((day1.return_yen-day0.return_yen).to_numpy(),day0.stake_yen.to_numpy())}


def evaluate(reg):
    source = C.sealed(C.read(E.verified(reg["baseline_report"])), "report_sha")
    fixed = pd.read_parquet(E.verified(reg["fixed_predictions"]))
    refs,frames={},[]
    for year in YEARS:
        path=OUT/"fits"/str(year)/"fit.json"
        f=C.sealed(C.read(path),"fit_sha")
        assert f["registration_sha"]==reg["registration_sha"] and f["native_replay_equal"]
        E.verified(f["model"])
        estimates=pd.read_parquet(E.verified(f["forecast"]))
        held=fixed.loc[fixed.year.eq(year)].reset_index(drop=True)
        pd.testing.assert_frame_equal(held[META], estimates[META], check_dtype=False, check_exact=True)
        assert f["train_last"] < held.race_date.min()
        frames.append(held.assign(predicted_close=estimates.predicted_close))
        refs[str(year)]=E.as_ref(path)
    rows=pd.concat(frames,ignore_index=True)
    assert rows[list(fixed)].equals(fixed) and rows.race_id.nunique()==37605
    known=rows[META+["p_win_10am","predicted_close"]]
    base,equal,threshold=replay_selections(known)
    np.testing.assert_array_equal(base,rows.selected_10am)
    rows["pred_equal"],rows["pred_threshold"]=equal,threshold
    path=OUT/"paired-predictions-and-tickets.parquet"
    rows.to_parquet(path,index=False)
    results={str(k):summarize(v) for k,v in [("pooled",rows),*rows.groupby("year")]}
    for y in ["pooled",*map(str,YEARS)]:
        orig=results[y]["10am_odds"]; saved=source["results"][y]
        for k in ("bets","hits","stake_yen","profit_yen","roi"):
            assert orig[k]==saved[k]
        assert orig["return_yen"]==saved["official_return_yen"]
    for label in ("10am_odds","predicted_equal_points","predicted_existing_threshold"):
        for measure in ("bets","stake_yen","return_yen","profit_yen"):
            assert results["pooled"][label][measure]==sum(results[str(y)][label][measure] for y in YEARS)
    print(C.write(REPORT,C.seal({"status":"COMPLETED","registration":E.as_ref(REG),"inputs":E.as_ref(PREP),
                                  "evaluator_code":E.as_ref(__file__),
                                  "predictions":E.as_ref(path),"fits":refs,"results":results,"new_fits":17,
                                  "baseline_exact_replay":True,"production_changes":0},"report_sha"),immutable=True),flush=True)


def main():
    if not REG.exists():
        register()
    r=registration()
    if not PREP.exists():
        prepare(r)
    if REPORT.exists():
        return
    (OUT/"fits").mkdir(exist_ok=True,mode=0o700)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fit,YEARS))
    evaluate(r)


if __name__=="__main__":
    main()
