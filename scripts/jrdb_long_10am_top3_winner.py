"""Walk-forward winner learning conditional on the 10am top popularity band."""

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from scripts import jrdb_10am_purchase_live as live
from scripts import jrdb_long_10am_full_single_purchase_replay as replay
from scripts import jrdb_long_10am_full_single_winner as base
from scripts import jrdb_long_10am_purchase_policies as payout


C, E, O = base.C, base.E, base.O
OUT = base.OUT.with_name("sk-10am-long-top3-winner-20261127")
REG, INPUTS, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
TRAINING_ARCHIVE = OUT / "training-runner.py"
META, YEARS, CURRENT = base.META, base.YEARS, base.ANCHOR
ASSIGNMENTS = (CURRENT, "full_objective_top3", "conditional_top3")


def registration():
    if not REG.exists():
        previous = base.registration()
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING",
            "created_at": datetime.now(UTC).isoformat(),
            "references": {
                "code": E.as_ref(__file__), "base_registration": E.as_ref(base.REG),
                "base_inputs": E.as_ref(base.INPUTS), "base_report": E.as_ref(base.REPORT),
                "same_purchase_rule": E.as_ref(replay.OUTPUT), "payout_report": E.as_ref(payout.REPORT),
                "live_release": E.as_ref(live.RELEASE), "replay_code": E.as_ref(replay.__file__),
            },
            "numeric": previous["numeric"], "categorical": previous["categorical"],
            "settings": previous["settings"],
            "top_band": "10am odds minimum-tie rank <= 3",
            "objective": "Official winner conditional NLL on band starters in past races won by the band. Initial score is log(10am market q).",
            "application": "Replace only conditional shares in the top band, then multiply by its incumbent raw win-probability sum.",
            "historical_exact_feature_release_proven": False,
        }, "registration_sha"), immutable=True)
    record = C.sealed(C.read(REG), "registration_sha")
    for key, reference in record["references"].items():
        if key == "code" and TRAINING_ARCHIVE.exists():
            # The evaluation schema fix reuses existing fits from the archived runner.
            reference = {**reference, "path": str(TRAINING_ARCHIVE)}
        E.verified(reference)
    base.registration()  # Verify shared objective, metrics and encoding sources.
    return record


def prepare(reg):
    inputs = C.sealed(C.read(E.verified(reg["references"]["base_inputs"])), "inputs_sha")
    columns = list(dict.fromkeys(META + reg["numeric"] + reg["categorical"]))
    features = pd.read_parquet(E.verified(inputs["features"]), columns=columns)
    labels = pd.read_parquet(E.verified(inputs["labels"]))
    pd.testing.assert_frame_equal(features[META], labels[META], check_exact=True, check_dtype=False)
    top = features.odds.groupby(features.race_id, sort=False).rank(method="min").le(3)
    band = features.loc[top]
    assert band.race_id.nunique() == inputs["field_scope"]["races"]
    sizes = O.sizes_from_ids(band.race_id.to_numpy())
    feature_path, label_path = OUT / "band-features.parquet", OUT / "band-labels.parquet"
    band.to_parquet(feature_path, index=False)
    labels.loc[top].to_parquet(label_path, index=False)
    C.write(INPUTS, C.seal({
        "registration_sha": reg["registration_sha"],
        "features": E.as_ref(feature_path), "labels": E.as_ref(label_path),
        "races": len(sizes), "band_size_counts": pd.Series(sizes).value_counts().sort_index().to_dict(),
    }, "inputs_sha"), immutable=True)


def fit(year, reg, inputs):
    start = monotonic()
    folder = OUT / "fits" / str(year)
    if (folder / "fit.json").exists():
        return
    past = [("year", "<", year)]
    feature_path = E.verified(inputs["features"])
    train = pd.read_parquet(feature_path, filters=past)
    held = pd.read_parquet(feature_path, filters=[("year", "==", year)])
    labels = pd.read_parquet(E.verified(inputs["labels"]), filters=past)
    pd.testing.assert_frame_equal(train[META], labels[META], check_exact=True, check_dtype=False)
    assert [train.year.min(), train.year.max()] == reg["settings"]["folds"][str(year)]
    assert train.race_date.max() < held.race_date.min() and held.year.eq(year).all()
    assert not set(train.race_id).intersection(held.race_id)

    qualifying = labels.race_id.isin(labels.loc[labels.won, "race_id"])
    train, labels = train.loc[qualifying], labels.loc[qualifying]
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

    numeric, categoricals = reg["numeric"], reg["categorical"]
    mappings, observed = category_maps(train, categoricals)
    schema = {"numeric": numeric, "categorical": categoricals, "cat_maps": mappings, "observed_categories": observed}
    xs, xt = design_matrix(train, schema), design_matrix(held, schema)
    dataset = lgb.Dataset(xs, label=target, init_score=initial, feature_name=numeric + categoricals,
                          categorical_feature=list(range(len(numeric), len(numeric) + len(categoricals))))
    rounds = reg["settings"]["rounds"]
    print(f"{year}: fitting on {len(sizes):,} past top-band wins", flush=True)
    model = lgb.train({**reg["settings"]["parameters"], "objective": objective}, dataset, num_boost_round=rounds)
    assert model.current_iteration() == rounds and offset_verified

    with TemporaryDirectory(dir=folder.parent, prefix=f"fit-{year}-") as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        model_path, forecasts = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(model_path))
        value = model.predict(xt, raw_score=True, num_threads=1)
        replayed = lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(value, replayed)
        conditional = O.probabilities(held.log_market_probability.to_numpy() + value, O.sizes_from_ids(held.race_id))
        held[META].assign(conditional_share=conditional).to_parquet(forecasts, index=False)
        C.write(stage / "encoding.json", C.seal(schema, "schema_sha"), immutable=True)
        members = {p.name: {"path": str(folder / p.name), "sha256": E.sha(p)} for p in (model_path, forecasts, stage / "encoding.json")}
        receipt = {"year": year, "train_races": len(sizes), "train_first": train.race_date.min(),
                   "train_last": train.race_date.max(), "test_first": held.race_date.min(),
                   "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"],
                   "offset_verified": offset_verified, "native_replay_equal": True,
                   "files": members, "seconds": monotonic() - start}
        C.write(stage / "fit.json", C.seal(receipt, "fit_sha"), immutable=True)
        stage.rename(folder)
    print(f"{year}: completed in {receipt['seconds']:.1f}s", flush=True)


def evaluate(reg, inputs):
    refs = reg["references"]
    previous = C.sealed(C.read(E.verified(refs["base_report"])), "report_sha")
    previous_replay = C.sealed(C.read(E.verified(refs["same_purchase_rule"])), "report_sha")
    payouts = C.sealed(C.read(E.verified(refs["payout_report"])), "report_sha")
    match = META + ["won", "actual_return_yen"]
    rows = pd.read_parquet(E.verified(previous["forecasts"]), columns=match + [CURRENT, base.FULL, "band"])
    saved_payouts = pd.read_parquet(E.verified(payouts["predictions"]), columns=match + ["p_win_10am", "winner_payout_multiplier"])
    pd.testing.assert_frame_equal(rows[match], saved_payouts[match], check_exact=True)
    np.testing.assert_array_equal(rows[CURRENT], saved_payouts.p_win_10am)
    top = rows.band.eq("1–3")
    assert top.equals(rows.odds.groupby(rows.race_id, sort=False).rank(method="min").le(3))
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967

    forecasts, fits = [], {}
    for year in YEARS:
        path = OUT / "fits" / str(year) / "fit.json"
        info = C.sealed(C.read(path), "fit_sha")
        assert info["year"] == year and info["registration_sha"] == reg["registration_sha"]
        assert info["inputs_sha"] == inputs["inputs_sha"] and info["train_last"][:4] == str(year - 1)
        assert info["train_last"] < info["test_first"] and info["offset_verified"] and info["native_replay_equal"]
        artifacts = {name: E.verified(ref) for name, ref in info["files"].items()}
        forecasts.append(pd.read_parquet(artifacts["forecast.parquet"]))
        fits[str(year)] = E.as_ref(path)
    held = pd.concat(forecasts, ignore_index=True)
    pd.testing.assert_frame_equal(rows.loc[top, META].reset_index(drop=True), held[META], check_exact=True, check_dtype=False)
    band = rows.loc[top]
    mass = band[CURRENT].groupby(band.race_id, sort=False).transform("sum")
    full_mass = band[base.FULL].groupby(band.race_id, sort=False).transform("sum")
    rows["full_objective_top3"] = rows[CURRENT].copy()
    rows["conditional_top3"] = rows[CURRENT].copy()
    rows.loc[top, "full_objective_top3"] = band[base.FULL].div(full_mass).mul(mass)
    rows.loc[top, "conditional_top3"] = held.conditional_share.to_numpy() * mass
    incumbent_band_totals = rows.groupby(["race_id", "band"], observed=True)[CURRENT].sum()
    rule = live.load_release()["purchase_rule"]
    assert rule == previous_replay["purchase_rule"]
    _, rows["threshold"], _ = live.purchase_decisions(rows, rows[CURRENT], rule)
    rows["payout_forecast"] = saved_payouts.winner_payout_multiplier
    assert np.isfinite(rows.payout_forecast).all() and rows.payout_forecast.ge(1).all()
    for method in ASSIGNMENTS:
        np.testing.assert_array_equal(rows.loc[~top, method], rows.loc[~top, CURRENT])
        np.testing.assert_allclose(rows.groupby(["race_id", "band"], observed=True)[method].sum(),
                                   incumbent_band_totals, rtol=0, atol=1e-12)
        rows[f"buy_live_{method}"] = rows[method].mul(rows.payout_forecast).gt(rows.threshold)
        rows[f"buy_display_{method}"] = rows[method].mul(rows.odds).gt(reg["settings"]["threshold"])

    scopes = {**{str(y): r for y, r in rows.groupby("year")}, "recent": rows.loc[rows.year.ge(2024)], "pool": rows}
    results = {}
    for name, frame in scopes.items():
        before = previous[name] if name in ("recent", "pool") else previous["yearly"][name]
        top_win = frame.won & frame.band.eq("1–3")
        group = {"races": before["races"], "top_band_wins": int(top_win.sum()), "methods": {}}
        for method in ASSIGNMENTS:
            stats = {rule_name: replay.reproduce_stats(frame, method, frame[f"buy_{rule_name}_{method}"])
                     for rule_name in ("live", "display")}
            stats["display"]["stake_yen"] = stats["display"]["points"] * reg["settings"]["stake"]
            if method == CURRENT:
                assert stats["display"] == before["methods"][CURRENT]
                assert stats["live"] == previous_replay["same_live_purchase_rule"][name][CURRENT]
            top_loss_delta = np.log(frame.loc[top_win, CURRENT] / frame.loc[top_win, method]).mean()
            np.testing.assert_allclose(stats["live"]["nll"] - before["methods"][CURRENT]["nll"],
                                       top_loss_delta * group["top_band_wins"] / group["races"], rtol=0, atol=1e-12)
            group["methods"][method] = {**stats, "conditional_nll_delta": top_loss_delta}
        results[name] = group

    paired = OUT / "paired-predictions-and-tickets.parquet"
    rows.to_parquet(paired, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS),
        "training_code": E.as_ref(TRAINING_ARCHIVE if TRAINING_ARCHIVE.exists() else __file__),
        "evaluation_code": E.as_ref(__file__),
        "fits": fits, "predictions": E.as_ref(paired), "purchase_rule": rule, "results": results,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    reg = registration()
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    if TRAINING_ARCHIVE.exists():
        inputs = C.sealed(C.read(INPUTS), "inputs_sha")
        assert reg["registration_sha"] == inputs["registration_sha"]
        evaluate(reg, inputs)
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
