"""Test closing-market supervision for the morning middle-popularity band."""

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_incumbent_residual as earlier
from scripts import jrdb_long_10am_midband_winner_replay as band


C, E, O = band.C, band.E, band.O
OUT = band.OUT.with_name("sk-10am-midband-closing-teacher-20261127")
REG, INPUTS, REPORT = (OUT / f"{kind}.json" for kind in ("registration", "inputs", "report"))
META, YEARS, CURRENT = band.META, band.YEARS, band.CURRENT
FULL, MIDDLE = "full_field_closing_teacher", "middle_band_closing_teacher"
TEACHERS = (FULL, MIDDLE)
METHODS = (CURRENT, band.PRIMARY, *TEACHERS)


def registration():
    if not REG.exists():
        prior = earlier.registration()
        refs = {"code": __file__, "incumbent_inputs": earlier.INPUTS, "incumbent_registration": earlier.REG,
                "long_settlement": band.settlement.REPORT, "midband_replay": band.REPORT,
                "metrics": band.replay.__file__, "objective": E.__file__}
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": datetime.now(UTC).isoformat(),
            "references": {key: E.as_ref(path) for key, path in refs.items()},
            "features": prior["features"], "parameters": prior["parameters"], "rounds": prior["rounds"],
            "years": list(YEARS), "first_train_year": 2010, "closing_teacher_weight": 0.75,
            "display_threshold": prior["display_threshold"], "stake": prior["stake"],
            "initial_score": "log(fold-specific incumbent raw probability)",
            "targets": "Build a whole-race target with 75% normalized inverse closing win odds and 25% official winner. "
                       "Condition that same distribution on the full race or the fixed 10am minimum-tie ranks 4–9. "
                       "Exclude singleton middle groups from training in both arms.",
            "inference": "Both teachers apply only within morning 4–9. Preserve incumbent band mass and the other runners. "
                         "No closing prices or winners from the held-out year enter inference or training.",
            "historical_exact_feature_release_proven": False,
            "retrospective": True, "bootstrap": {"samples": 5000, "seed": 179, "interval": 0.95},
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for ref in reg["references"].values():
        E.verified(ref)
    return reg


def prepare(reg):
    refs = reg["references"]
    inputs = C.sealed(C.read(E.verified(refs["incumbent_inputs"])), "inputs_sha")
    prior = C.sealed(C.read(E.verified(refs["incumbent_registration"])), "registration_sha")
    assert inputs["registration_sha"] == prior["registration_sha"]
    source = C.sealed(C.read(E.verified(refs["long_settlement"])), "report_sha")
    targets = pd.read_parquet(E.verified(source["paired_predictions"]), columns=META + ["won", "close", "p_win_10am"])
    frame = pd.read_parquet(E.verified(inputs["features"]), columns=META + ["band", "incumbent"])
    pd.testing.assert_frame_equal(frame[META], targets[META], check_exact=True, check_dtype=False)
    np.testing.assert_array_equal(frame.incumbent, targets.p_win_10am)
    assert len(frame) == 525967 and frame.race_id.nunique() == 37605
    assert np.isfinite(targets.close).all() and targets.close.ge(1).all()
    assert frame.race_id.nunique() == frame.loc[frame.band.eq("4–9"), "race_id"].nunique()
    targets = targets.drop(columns="p_win_10am")
    path = OUT / "closing-labels.parquet"
    targets.to_parquet(path, index=False)
    return C.write(INPUTS, C.seal({
        "registration_sha": reg["registration_sha"], "features": inputs["features"], "closing_labels": E.as_ref(path),
        "cohort": {"races": 37605, "rows": len(frame)}, "held_features_include_no_closing_labels": True,
    }, "inputs_sha"), immutable=True)


def closing_target(group, weight):
    inverse = 1 / group.close
    market = inverse.div(inverse.groupby(group.race_id, sort=False).transform("sum"))
    return market.mul(weight) + group.won.astype(float).mul(1 - weight)


def fit(task, reg, inputs):
    year, method = task
    folder = OUT / "fits" / str(year) / method
    if (folder / "fit.json").exists():
        return
    start = monotonic()
    source = E.verified(inputs["features"])
    past = [("year", "<", year)]
    cols = META + ["band", "incumbent"] + reg["features"]
    train = pd.read_parquet(source, columns=cols, filters=past)
    targets = pd.read_parquet(E.verified(inputs["closing_labels"]), filters=past)
    test = pd.read_parquet(source, columns=cols, filters=[("year", "==", year)])
    pd.testing.assert_frame_equal(train[META], targets[META], check_exact=True, check_dtype=False)
    assert train.year.min() == reg["first_train_year"] and train.year.max() == year - 1
    assert train.race_date.max() < test.race_date.min() and test.year.eq(year).all()
    assert not set(train.race_id).intersection(test.race_id)
    train = train.assign(won=targets.won, close=targets.close)
    assert train.won.groupby(train.race_id, sort=False).sum().eq(1).all()
    middle_counts = train.loc[train.band.eq("4–9")].groupby("race_id", sort=False).size()
    insufficient = middle_counts.index[middle_counts.lt(2)]
    train = train.loc[~train.race_id.isin(insufficient)].copy()
    train["soft_target"] = closing_target(train, reg["closing_teacher_weight"])
    all_races = train.race_id.nunique()
    if method == MIDDLE:
        train = train.loc[train.band.eq("4–9")]
    sizes = O.sizes_from_ids(train.race_id)
    assert len(sizes) == all_races
    labels = train.soft_target.div(train.soft_target.groupby(train.race_id, sort=False).transform("sum")).to_numpy(np.float32)
    objective = E.market_objective(sizes, labels)
    initial = np.log(train.incumbent.to_numpy(float))
    offset_verified = False

    def offset_loss(scores, dataset):
        nonlocal offset_verified
        if not offset_verified:
            np.testing.assert_array_equal(scores, initial)
            offset_verified = True
        return objective(scores, dataset)

    columns = reg["features"]
    dataset = lgb.Dataset(train[columns].to_numpy(float), label=labels, init_score=initial, feature_name=columns)
    model = lgb.train({**reg["parameters"], "objective": offset_loss}, dataset, num_boost_round=reg["rounds"])
    assert model.current_iteration() == reg["rounds"] and offset_verified
    held = test.loc[test.band.eq("4–9")]
    held_sizes = O.sizes_from_ids(held.race_id)
    xt = held[columns].to_numpy(float)

    with TemporaryDirectory(dir=folder.parent, prefix=f"fit-{method}-") as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        native, predicted = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(native))
        raw = model.predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(raw, lgb.Booster(model_file=str(native)).predict(xt, raw_score=True, num_threads=1))
        shares = O.probabilities(np.log(held.incumbent.to_numpy(float)) + raw, held_sizes)
        held[META].assign(**{method: shares}).to_parquet(predicted, index=False)
        receipt = {
            "year": year, "method": method, "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"],
            "training_through": train.race_date.max(), "test_first": test.race_date.min(),
            "train_races": len(sizes), "train_rows": len(train), "winner_in_training_support": int(train.won.sum()),
            "excluded_singleton_middle_races": len(insufficient),
            "offset_verified": offset_verified, "native_replay_equal": True,
            "files": {f.name: {"path": str(folder / f.name), "sha256": E.sha(f)} for f in (native, predicted)},
            "seconds": monotonic() - start,
        }
        C.write(stage / "fit.json", C.seal(receipt, "fit_sha"), immutable=True)
        stage.rename(folder)
    print(f"{year} {method}: {len(sizes):,} historical races, {receipt['seconds']:.1f}s", flush=True)


def evaluate(reg, inputs):
    previous = C.sealed(C.read(E.verified(reg["references"]["midband_replay"])), "report_sha")
    rows = pd.read_parquet(E.verified(previous["predictions"]))
    assert rows.race_id.nunique() == 30885
    mask = rows.band.eq("4–9")
    total = rows.groupby(["race_id", "band"], observed=True)[CURRENT].sum()
    forecasts, fits = {}, {}
    for method in TEACHERS:
        parts, fits[method] = [], {}
        for year in YEARS:
            path = OUT / "fits" / str(year) / method / "fit.json"
            receipt = C.sealed(C.read(path), "fit_sha")
            assert receipt["year"] == year and receipt["method"] == method
            assert receipt["registration_sha"] == reg["registration_sha"] and receipt["inputs_sha"] == inputs["inputs_sha"]
            assert receipt["training_through"][:4] == str(year - 1) and receipt["training_through"] < receipt["test_first"]
            assert receipt["offset_verified"] and receipt["native_replay_equal"]
            files = {key: E.verified(ref) for key, ref in receipt["files"].items()}
            parts.append(pd.read_parquet(files["forecast.parquet"]))
            fits[method][str(year)] = E.as_ref(path)
        forecasts[method] = pd.concat(parts, ignore_index=True)
        pd.testing.assert_frame_equal(forecasts[method][META], rows.loc[mask, META].reset_index(drop=True),
                                      check_exact=True, check_dtype=False)
        support = rows.loc[mask, "race_id"]
        cached_scores = pd.Series(forecasts[method][method].to_numpy(), index=support.index)
        np.testing.assert_allclose(cached_scores.groupby(support, sort=False).sum(), 1, rtol=0, atol=1e-12)
        cached = f"{method}_share"
        rows[cached] = cached_scores
        rows[method], invalid = band.replace_band(rows, mask, cached)
        assert not len(invalid)
        sums = rows.groupby(["race_id", "band"], observed=True)[method].sum()
        np.testing.assert_allclose(sums, total, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(rows.loc[~mask, method], rows.loc[~mask, CURRENT])
        for rule, price, cutoff in (("live", rows.payout_forecast, rows.threshold),
                                    ("display", rows.odds, reg["display_threshold"])):
            rows[f"buy_{rule}_{method}"] = rows[method].mul(price).gt(cutoff)
            np.testing.assert_array_equal(rows.loc[~mask, f"buy_{rule}_{method}"], rows.loc[~mask, f"buy_{rule}_{CURRENT}"])

    scopes = dict(**{str(y): z for y, z in rows.groupby("year")}, recent=rows.loc[rows.year.ge(2024)], pool=rows)
    results = {}
    for period, frame in scopes.items():
        wins = frame.loc[frame.won]
        comparisons = {}
        for method in METHODS:
            scores = {rule: band.replay.reproduce_stats(frame, method, frame[f"buy_{rule}_{method}"]) for rule in band.RULES}
            scores["display"]["stake_yen"] = scores["display"]["points"] * reg["stake"]
            if method in (CURRENT, band.PRIMARY):
                assert all(scores[rule] == previous["results"][period]["methods"][method][rule] for rule in band.RULES)
            delta = np.log(wins[CURRENT] / wins[method])
            np.testing.assert_array_equal(delta.loc[wins.band.ne("4–9")], 0)
            np.testing.assert_allclose(scores["live"]["nll"] - previous["results"][period]["methods"][CURRENT]["live"]["nll"],
                                       delta.mean(), rtol=0, atol=1e-12)
            comparisons[method] = scores
        stat = {"races": len(wins), "methods": comparisons}
        if period in ("pool", "recent"):
            stat["vs_current"] = {m: band.daily_comparison(frame, m, CURRENT, reg["bootstrap"]) for m in TEACHERS}
            stat["middle_vs_full_teacher"] = band.daily_comparison(frame, MIDDLE, FULL, reg["bootstrap"])
        results[period] = stat

    predictions = OUT / "paired-predictions-and-tickets.parquet"
    cols = META + ["band", "won", "actual_return_yen", "payout_forecast", "threshold", *METHODS]
    cols += [f"buy_{rule}_{method}" for method in METHODS for rule in band.RULES]
    rows[cols].to_parquet(predictions, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS), "fits": fits,
        "predictions": E.as_ref(predictions), "purchase_rule": previous["purchase_rule"], "results": results,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    reg = registration()
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    if not INPUTS.exists():
        prepare(reg)
    inputs = C.sealed(C.read(INPUTS), "inputs_sha")
    assert inputs["registration_sha"] == reg["registration_sha"]
    tasks = [(y, m) for y in YEARS for m in TEACHERS]
    for year in YEARS:
        (OUT / "fits" / str(year)).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=1) as pool:
        list(pool.map(fit, tasks, [reg] * len(tasks), [inputs] * len(tasks)))
    evaluate(reg, inputs)


if __name__ == "__main__":
    main()
