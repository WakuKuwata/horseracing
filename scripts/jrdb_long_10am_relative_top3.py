"""Compare current morning contenders with small race-relative feature additions."""

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from scripts import jrdb_long_10am_full_single_purchase_replay as replay
from scripts import jrdb_long_10am_full_single_winner as base
from scripts import jrdb_long_10am_top3_winner as previous


C, E, O = base.C, base.E, base.O
OUT = base.OUT.with_name("sk-10am-long-relative-top3-20261127")
REG, INPUTS, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
META, YEARS, CURRENT = base.META, base.YEARS, base.ANCHOR
CONTROL, CANDIDATE = "full_objective_top3", "relative_top3"
SIGNALS = ("mean3_idm", "similar_previous_finish", "workout_index")
ADDED_COLUMNS = [f"top3_{signal}_{stat}" for signal in SIGNALS for stat in ("mean_gap", "rank_share")]
RULES = ("live", "display")


def registration():
    original = base.registration()
    if not REG.exists():
        refs = {"code": __file__, "base_registration": base.REG, "base_inputs": base.INPUTS, "base_report": base.REPORT,
                "previous_top3_report": previous.REPORT, "purchase_replay_code": replay.__file__}
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": datetime.now(UTC).isoformat(),
            "references": {name: E.as_ref(path) for name, path in refs.items()},
            "numeric": original["numeric"] + ADDED_COLUMNS, "categorical": original["categorical"],
            "settings": original["settings"], "features_added": ADDED_COLUMNS,
            "signal_sources": {
                "mean3_idm": "jrdb197_s_mean3_idm",
                "similar_previous_finish": "-prev_finish_pct if previous and current surface match and distances differ by no more than 200m",
                "workout_index": "jrdb179_workout_index",
            },
            "comparison": "Morning odds rank <=3 by minimum rank, include ties. Reference only other starters in this band. "
                          "Each current starter gets own value minus valid reference mean, and fraction beaten with ties worth 0.5. "
                          "Missing own value or no valid reference stays missing.",
            "fit": "Same all-race conditional winner loss, 10am log-market offset and fixed parameters as the 235-column control.",
            "replay": "Replace top-band conditional shares only, keeping raw incumbent band totals and all other horses unchanged.",
            "evaluation_is_retrospective": True, "historical_exact_feature_release_proven": False,
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for reference in reg["references"].values():
        E.verified(reference)
    return reg


def comparison_features(frame):
    top = frame.odds.groupby(frame.race_id, sort=False).rank(method="min").le(3)
    seeds = frame.loc[top, ["race_id"]].copy()
    seeds["slot"] = seeds.groupby("race_id", sort=False).cumcount()
    slots = seeds.assign(row=seeds.index).pivot(index="race_id", columns="slot", values="row")
    locations = slots.index.get_indexer(frame.race_id)
    assert (locations >= 0).all()
    other_horse = slots.to_numpy(dtype=float)[locations] != frame.index.to_numpy()[:, None]
    similar = (frame.track_type.isin(["芝", "ダ"]) & frame.track_type.eq(frame.prev_track_type)
               & frame.distance.sub(frame.prev_distance).abs().le(200))
    signals = {
        "mean3_idm": frame.jrdb197_s_mean3_idm,
        "similar_previous_finish": frame.prev_finish_pct.mul(-1).where(similar),
        "workout_index": frame.jrdb179_workout_index,
    }
    added = {}
    for signal, values in signals.items():
        reference = seeds.assign(value=values.loc[top])
        horses = reference.pivot(index="race_id", columns="slot", values="value").reindex_like(slots)
        peers = horses.to_numpy(dtype=float)[locations]
        valid = np.isfinite(peers) & other_horse
        own = values.to_numpy(dtype=float)
        count = valid.sum(axis=1)
        known = np.isfinite(own) & (count > 0)
        summation = np.where(valid, peers, 0).sum(axis=1)
        beaten = ((own[:, None] > peers) & valid).sum(axis=1)
        ties = ((own[:, None] == peers) & valid).sum(axis=1)
        gap = own - np.divide(summation, count, out=np.full(len(frame), np.nan), where=known)
        rank = np.divide(beaten + 0.5 * ties, count, out=np.full(len(frame), np.nan), where=known)
        added[f"top3_{signal}_mean_gap"] = gap
        added[f"top3_{signal}_rank_share"] = rank
    result = pd.DataFrame(added, index=frame.index)
    assert result.columns.tolist() == ADDED_COLUMNS
    return result


def prepare(reg):
    src = C.sealed(C.read(E.verified(reg["references"]["base_inputs"])), "inputs_sha")
    frame = pd.read_parquet(E.verified(src["features"]))
    assert frame.index.equals(pd.RangeIndex(len(frame)))
    added = comparison_features(frame)
    features = OUT / "morning-features.parquet"
    frame.join(added).to_parquet(features, index=False)
    C.write(INPUTS, C.seal({
        "registration_sha": reg["registration_sha"], "features": E.as_ref(features),
        "labels": src["labels"], "field_scope": src["field_scope"],
        "nonmissing_counts": {name: int(n) for name, n in added.count().items()},
    }, "inputs_sha"), immutable=True)


def fit(year, reg, inputs):
    start = monotonic()
    folder = OUT / "fits" / str(year)
    if (folder / "fit.json").exists():
        return
    path = E.verified(inputs["features"])
    past = [("year", "<", year)]
    train = pd.read_parquet(path, filters=past)
    held = pd.read_parquet(path, filters=[("year", "==", year)])
    labels = pd.read_parquet(E.verified(inputs["labels"]), filters=past)
    pd.testing.assert_frame_equal(train[META], labels[META], check_exact=True, check_dtype=False)
    assert [train.year.min(), train.year.max()] == reg["settings"]["folds"][str(year)]
    assert train.race_date.max() < held.race_date.min() and held.year.eq(year).all()
    assert not set(train.race_id).intersection(held.race_id)
    sizes = O.sizes_from_ids(train.race_id.to_numpy())
    target = labels.won.to_numpy(float)
    initial = train.log_market_probability.to_numpy(float)
    loss = O.conditional_objective(sizes, target)
    offset_verified = False

    def objective(scores, dataset):
        nonlocal offset_verified
        if not offset_verified:
            np.testing.assert_array_equal(scores, initial)
            offset_verified = True
        return loss(scores, dataset)

    numeric, categorical = reg["numeric"], reg["categorical"]
    mappings, observed = category_maps(train, categorical)
    schema = {"numeric": numeric, "categorical": categorical, "cat_maps": mappings, "observed_categories": observed}
    data = lgb.Dataset(design_matrix(train, schema), label=target, init_score=initial,
                       feature_name=numeric + categorical,
                       categorical_feature=list(range(len(numeric), len(numeric) + len(categorical))))
    rounds = reg["settings"]["rounds"]
    print(f"{year}: fitting on {len(sizes):,} past races", flush=True)
    model = lgb.train({**reg["settings"]["parameters"], "objective": objective}, data, num_boost_round=rounds)
    assert model.current_iteration() == rounds and offset_verified

    with TemporaryDirectory(dir=folder.parent, prefix=f"fit-{year}-") as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        model_path, forecast = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(model_path))
        xt = design_matrix(held, schema)
        value = model.predict(xt, raw_score=True, num_threads=1)
        replayed = lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(value, replayed)
        shares = O.probabilities(held.log_market_probability.to_numpy() + value, O.sizes_from_ids(held.race_id))
        held[META].assign(relative_full_probability=shares).to_parquet(forecast, index=False)
        C.write(stage / "encoding.json", C.seal(schema, "schema_sha"), immutable=True)
        files = {f.name: {"path": str(folder / f.name), "sha256": E.sha(f)} for f in stage.iterdir()}
        receipt = {"year": year, "train_races": len(sizes), "train_first": train.race_date.min(),
                   "train_last": train.race_date.max(), "test_first": held.race_date.min(),
                   "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"],
                   "offset_verified": offset_verified, "native_replay_equal": True, "files": files,
                   "seconds": monotonic() - start}
        C.write(stage / "fit.json", C.seal(receipt, "fit_sha"), immutable=True)
        stage.rename(folder)
    print(f"{year}: completed in {receipt['seconds']:.1f}s", flush=True)


def daily_profit_difference(frame, reference):
    payout = frame.actual_return_yen - 100
    candidate = frame[f"buy_live_{CANDIDATE}"].astype(int)
    baseline = frame[f"buy_live_{reference}"].astype(int)
    daily = payout.mul(candidate - baseline).groupby(frame.race_date).sum()
    total = int(daily.sum())
    return {"difference_yen": total, **{
        f"excluding_best_{n}_days_yen": total - int(daily[daily.gt(0)].nlargest(n).sum()) for n in (5, 10)
    }}


def evaluate(reg, inputs):
    earlier = C.sealed(C.read(E.verified(reg["references"]["previous_top3_report"])), "report_sha")
    full = C.sealed(C.read(E.verified(reg["references"]["base_report"])), "report_sha")
    rows = pd.read_parquet(E.verified(earlier["predictions"]))
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967
    parts, fits = [], {}
    for year in YEARS:
        path = OUT / "fits" / str(year) / "fit.json"
        info = C.sealed(C.read(path), "fit_sha")
        assert info["year"] == year and info["registration_sha"] == reg["registration_sha"]
        assert info["inputs_sha"] == inputs["inputs_sha"] and info["train_last"][:4] == str(year - 1)
        assert info["train_last"] < info["test_first"] and info["offset_verified"] and info["native_replay_equal"]
        ref = C.read(E.verified(full["fits"][str(year)]))
        assert info["train_races"] == ref["train_races"] and info["train_last"] == ref["train_last"]
        artifacts = {name: E.verified(value) for name, value in info["files"].items()}
        parts.append(pd.read_parquet(artifacts["forecast.parquet"]))
        fits[str(year)] = E.as_ref(path)
    held = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(held[META], rows[META], check_exact=True, check_dtype=False)
    rows["relative_full_probability"] = held.relative_full_probability
    top = rows.band.eq("1–3")
    assert top.equals(rows.odds.groupby(rows.race_id, sort=False).rank(method="min").le(3))
    band = rows.loc[top]
    incumbent_mass = band[CURRENT].groupby(band.race_id, sort=False).transform("sum")
    predicted_mass = band.relative_full_probability.groupby(band.race_id, sort=False).transform("sum")
    rows[CANDIDATE] = rows[CURRENT].copy()
    rows.loc[top, CANDIDATE] = band.relative_full_probability.div(predicted_mass).mul(incumbent_mass)
    totals = rows.groupby(["race_id", "band"], observed=True)[[CURRENT, CANDIDATE]].sum()
    np.testing.assert_allclose(totals[CURRENT], totals[CANDIDATE], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(rows.loc[~top, CANDIDATE], rows.loc[~top, CURRENT])
    for rule, price, threshold in (
        ("live", rows.payout_forecast, rows.threshold),
        ("display", rows.odds, reg["settings"]["threshold"]),
    ):
        rows[f"buy_{rule}_{CANDIDATE}"] = rows[CANDIDATE].mul(price).gt(threshold)
        np.testing.assert_array_equal(rows.loc[~top, f"buy_{rule}_{CANDIDATE}"], rows.loc[~top, f"buy_{rule}_{CURRENT}"])

    scopes = {**{str(y): data for y, data in rows.groupby("year")}, "recent": rows.loc[rows.year.ge(2024)], "pool": rows}
    results = {}
    for name, frame in scopes.items():
        previous_scope = earlier["results"][name]
        methods = {}
        top_win = frame.won & frame.band.eq("1–3")
        for method in (CURRENT, CONTROL, CANDIDATE):
            scores = {rule: replay.reproduce_stats(frame, method, frame[f"buy_{rule}_{method}"]) for rule in RULES}
            scores["display"]["stake_yen"] = scores["display"]["points"] * reg["settings"]["stake"]
            if method in (CURRENT, CONTROL):
                assert all(scores[rule] == previous_scope["methods"][method][rule] for rule in RULES)
            loss_delta = np.log(frame.loc[top_win, CURRENT] / frame.loc[top_win, method]).mean()
            np.testing.assert_allclose(scores["live"]["nll"] - previous_scope["methods"][CURRENT]["live"]["nll"],
                                       loss_delta * top_win.sum() / previous_scope["races"], rtol=0, atol=1e-12)
            methods[method] = {**scores, "conditional_nll_delta": loss_delta}
        results[name] = {"races": previous_scope["races"], "top_band_wins": int(top_win.sum()), "methods": methods,
                         "live_profit_change": {ref: daily_profit_difference(frame, ref) for ref in (CURRENT, CONTROL)}}
    output = OUT / "paired-predictions-and-tickets.parquet"
    rows.drop(columns=["conditional_top3", "buy_live_conditional_top3", "buy_display_conditional_top3"]).to_parquet(output, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS),
        "fits": fits, "predictions": E.as_ref(output), "purchase_rule": earlier["purchase_rule"], "results": results,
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
    assert reg["registration_sha"] == inputs["registration_sha"]
    (OUT / "fits").mkdir(mode=0o700, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, YEARS, [reg] * len(YEARS), [inputs] * len(YEARS)))
    evaluate(reg, inputs)


if __name__ == "__main__":
    main()
