"""Train the downstream corrections on out-of-time candidate predictions only."""

import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import refit5_upper as upper
from .refit5_upper import OUT, PLAN, PAST, K, c, w, FIELDS, ri, ROUTES
from .dirt_joint_refit import V30, V32, prior, prev, cols, masks
from .gap_fit_dirt import vintage, EVENTS


def datasets():
    early = prior.replay.prepare(True)
    recent = prior.replay.prepare(False)
    tape = pd.concat(
        [early[early.race_date.lt("2021")], recent[recent.race_date.lt("2026")]],
        ignore_index=True,
    )
    hist = prior.history()
    hist = hist[hist.race_date.lt("2026")].copy()
    assert not any("odds" in col for col in tape.columns.union(hist.columns))
    assert not tape.duplicated(K).any() and tape.race_date.is_monotonic_increasing
    assert prev.upstream.BASE == ri.BASE
    target = w.source(False)
    target = target[target.race_date.lt("2026")].copy()
    history = c.sealed(c.read(prior.OUT / "replay/history.json"), "history_sha")
    final = c.sealed(c.read(w.OUT / "predictions.json"), "pred_sha")
    np.testing.assert_array_equal(
        target[K + EVENTS], hist.loc[hist.race_date.ge("2024"), K + EVENTS]
    )
    ref = pd.concat(
        [pd.read_parquet(PAST / f"dirt/{yr}.parquet") for yr in ("2024", "2025")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(target[K + EVENTS], ref[K + EVENTS])
    np.testing.assert_allclose(
        target[cols("v33")], ref[cols("control_final")], atol=1e-12, rtol=0
    )
    return tape, hist, target, ref, history, final


def inputs(arm, tape):
    path = OUT / (arm + "-upper.parquet")
    rec = c.sealed(c.read(path.with_suffix(".json")), "upper_sha")
    assert rec["code"] == c.file_sha(upper.__file__) and rec["protocol"] == c.file_sha(
        PLAN
    )
    assert rec["sha"] == c.file_sha(path) and rec["odds_invariant"]
    assert rec["root"] == upper.roots()[1]
    block = pd.read_parquet(path)
    now = tape.race_date.ge("2021")
    np.testing.assert_array_equal(tape.loc[now, K], block[K])
    tape.loc[now, FIELDS] = block[FIELDS].to_numpy(float)
    # Same pre-retention warmup as the archived production recipe.
    tape.loc[now, prev.BASE] = tape.loc[now, ri.BASE].to_numpy(float)
    for period in ("2019", "2021"):
        ix = tape.race_date.ge(period)
        err = prev.upstream.mistakes(tape.loc[ix])
        assign = ix & (
            tape.race_date.lt("2024") if period == "2019" else tape.race_date.ge("2024")
        )
        tape.loc[assign, err.columns] = err.loc[assign].to_numpy(float)
    return rec["upper_sha"]


def second_third(train):
    return dict(
        first=train.race_date.min(),
        last=train.race_date.max(),
        races=train.race_id.nunique(),
        second=prior.old.fit_second(train),
        third=prior.exact_train(train, 2),
    )


def forecast(arm, tape, hist, saved, final):
    full = arm in ("full", "matched")
    records = {}
    specialists = {}
    for day in pd.date_range("2022-01", "2025-07", freq="6MS"):
        key = str(day.date())
        tr, te = masks(tape, key)
        train = tape.loc[tr & tape.field_size.ge(8)].copy()
        test = tape.loc[te].copy()
        assert train.race_date.str[:7].nunique() == 36
        if key >= "2024" and full:
            # Use the same available history for past errors on the full training tape.
            bank = tape.loc[tape.race_date.ge("2021")]
            err = prev.upstream.mistakes(bank)
            train[err.columns] = err.loc[train.index]
        use = hist.race_date.isin(test.race_date)
        np.testing.assert_array_equal(hist.loc[use, K], test[K])
        entry = records[key] = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            races=train.race_id.nunique(),
        )
        old = saved["folds"][key]
        assert old["last"] <= str((day - pd.Timedelta(days=8)).date()) < key
        if arm in ("swap", "frozen"):
            out = vintage(test, old)
            for price in (1.1, 999.9):
                pd.testing.assert_frame_equal(
                    out, vintage(prev.parent.probe(test, price), old), check_exact=True
                )
            hist.loc[use, V30 + V32] = out[V30 + V32].to_numpy(float)
        else:
            if full:
                fit = prev.upstream.train(
                    train.sort_values("source_order") if key >= "2024" else train
                )
                entry["history"] = fit
            else:
                fit = old["params"]
            feed = prev.prediction(test, fit)
            hist.loc[use, V30] = feed[prev.BASE].to_numpy(float)
            # Train on each historical field's original forecast, never an in-sample offset.
            train[ri.BASE] = train[prev.BASE].to_numpy(float)
            model, raw = prev.fit_joint(prev.extend(train), feed)
            entry["podium"] = model
            feed[prev.parent.FULL] = raw
            prob, n = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
            entry["shrunk"] = int(n)
            hist.loc[use, V32] = prob
        if key >= "2024":
            tape.loc[te, prev.BASE] = hist.loc[use, V30].to_numpy(float)
            if full:
                hd, _ = masks(hist, key)
                learn = hist[hd & hist.field_size.ge(8)]
                entry["specialists"] = second_third(learn)
                specialists[key] = entry["specialists"]
        print(arm, key, len(test), flush=True)
    return records, specialists if full else final["models"]


def run(arm, data):
    src, original, target, ref, saved, final = data
    tape, hist = src.copy(), original.copy()
    source = inputs("podium" if arm == "frozen" else arm, tape)
    records, models = forecast(arm, tape, hist, saved, final)
    q = target.copy()
    q[V30 + V32] = hist.loc[hist.race_date.ge("2024"), V30 + V32].to_numpy(float)
    pred = w.forecast(q, models)["v33"]
    small = q.field_size.lt(8).to_numpy()
    pred[small] = q.loc[small, cols("v33")].to_numpy(float)
    raw = "control" if arm == "matched" else "locked"
    out = ref[K + EVENTS].copy()
    out[cols(arm + "_raw")] = ref[cols(raw + "_raw")]
    out[cols(arm + "_final")] = pred
    out[V30 + V32] = q[V30 + V32]
    assert (
        np.isfinite(pred).all()
        and pred.min() > 0
        and pred.max() < 1
        and np.diff(pred, axis=1).min() >= -1e-10
    )
    np.testing.assert_allclose(
        pd.DataFrame(pred).groupby(q.race_id).sum().to_numpy(float),
        q.groupby("race_id")[EVENTS].sum().to_numpy(float),
        atol=1e-9,
        rtol=0,
    )
    path = OUT / (arm + ".parquet")
    out.to_parquet(path, index=False)
    receipt = dict(
        code=c.file_sha(__file__),
        protocol=c.file_sha(PLAN),
        sha=c.file_sha(path),
        upper=source,
        history=saved["history_sha"],
        final=final["pred_sha"],
        folds=records,
        odds_invariant=True,
    )
    c.write(path.with_suffix(".json"), c.seal(receipt, "pred_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=[*ROUTES, "frozen"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        data = datasets()
        for arm in args.arms:
            run(arm, data)
