"""Push the locked 5% three-rank mixture upstream and refit the exposed layers."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_joint_refit_up import ARMS, OUT, FIELDS, masks, source, prev, ri, c, K, w
from .dirt_win33 import cols, prior

V30, V32 = prior.old.V30, prior.old.V32


def blend(z, fields):
    mask = z.race_date.ge("2023") & z.field_size.ge(8)
    before = z.loc[mask, fields].to_numpy(float)
    z.loc[mask, fields] = (
        before + (z.loc[mask, cols("pl")].to_numpy(float) - before) * 0.05
    )


def lower(tape, hist, arm, fits):
    if arm == "refit32":
        blend(hist, V32)
        return None
    if arm == "refit30":
        blend(hist, V30)
        # The initial joint training offsets use the archived pre-retention
        # generation. Apply the same substitution to it from January 2023.
        blend(tape, prev.BASE)
    else:
        file = OUT / (arm + ".parquet")
        receipt = c.sealed(c.read(file.with_suffix(".json")), "up_sha")
        assert receipt["sha"] == c.file_sha(file) and receipt["odds_invariant"]
        block = pd.read_parquet(file)
        sel = tape.race_date.ge("2023")
        np.testing.assert_array_equal(tape.loc[sel, K], block[K])
        tape.loc[sel, FIELDS] = block[FIELDS].to_numpy(float)
        small = sel & tape.field_size.lt(8)
        tape.loc[small, ri.BASE] = tape.loc[small, prev.BASE].to_numpy(float)
        before = sel & tape.race_date.lt("2024")
        tape.loc[before, prev.BASE] = tape.loc[before, ri.BASE].to_numpy(float)

    for t in pd.date_range("2023-01", "2026-07", freq="6MS"):
        key = str(t.date())
        tr, te = masks(tape, key)
        if arm != "refit30":
            # Before 2024 the archived residual history also covered 2019/20.
            keep = tape.race_date.ge("2019" if key < "2024" else "2021")
            bank = tape.loc[keep]
            errors = prev.upstream.mistakes(bank)
            tape.loc[keep, errors.columns] = errors
        train = tape.loc[tr & tape.field_size.ge(8)].copy()
        assert train.race_date.str[:7].nunique() == 36
        test = tape.loc[te].copy()
        use = hist.race_date.isin(test.race_date)
        np.testing.assert_array_equal(test[K], hist.loc[use, K])
        record = fits[key] = dict(
            start=train.race_date.min(),
            last=train.race_date.max(),
            races=train.race_id.nunique(),
        )
        if arm != "refit30":
            learn = train if key < "2024" else train.sort_values("source_order")
            record["history"] = prev.upstream.train(learn)
            feed = prev.prediction(test, record["history"])
            hist.loc[use, V30] = feed[prev.BASE].to_numpy(float)
            if key >= "2024":
                tape.loc[te, prev.BASE] = feed[prev.BASE].to_numpy(float)
        else:
            test[ri.BASE] = hist.loc[use, V30].to_numpy(float)
            feed = prev.extend(test.drop(columns=prev.EVENTS))
        train[ri.BASE] = train[prev.BASE].to_numpy(float)
        model, raw = prev.fit_joint(prev.extend(train), feed)
        record["podium"] = model
        feed[prev.parent.FULL] = raw
        prob, n = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
        record["shrunk"] = int(n)
        hist.loc[use, V32] = prob
        print(arm, key, flush=True)
    return receipt["up_sha"] if arm != "refit30" else None


def finish(hist, fits):
    blocks = []
    for t in pd.date_range("2024-01", "2026-07", freq="6MS"):
        key = str(t.date())
        tr, te = masks(hist, key)
        learn = hist.loc[tr & hist.field_size.ge(8)]
        model = dict(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            races=learn.race_id.nunique(),
            second=prior.old.fit_second(learn),
            third=prior.exact_train(learn, 2),
        )
        fits.setdefault(key, {})["specialists"] = model
        feed = hist.loc[te, prior.FEATURES + ["logit2", "logit3"]]

        def predict(x):
            mask = x.field_size.ge(8).to_numpy(bool)
            res = prior.old.predict_second(x, model["second"])
            two = res[mask, 1]
            third = prior.Field(x[mask]).exact(2, model["third"], 1 - two)
            res[mask, 2] += 0.3 * (two + third - res[mask, 2])
            return res + 0.1 * (w.direct.marginal(x, x[V32].to_numpy(float)) - res)

        p = predict(feed)
        for val in (1.1, 999.9):
            np.testing.assert_array_equal(p, predict(prev.parent.probe(feed, val)))
        blocks.append(p)
    return np.vstack(blocks)


def run():
    plan = c.sealed(c.read(OUT / "plan.json"), "plan_sha")
    assert plan["arms"] == ARMS and plan["weight"] == 0.05
    pl = source()
    early = prior.replay.prepare(True)
    recent = prior.replay.prepare(False)
    tape = pd.concat([early[early.race_date.lt("2021")], recent], ignore_index=True)
    tape = tape.merge(pl[K + cols("pl")], on=K, how="left", validate="one_to_one")
    hist = prior.history().merge(
        pl.drop(columns="field_size"), on=K, how="left", validate="one_to_one"
    )
    assert not any("odds" in col for col in tape.columns.union(hist.columns))
    z = w.source(False)
    np.testing.assert_array_equal(z[K], hist.loc[hist.race_date.ge("2024"), K])
    baseline = finish(hist, {})
    np.testing.assert_allclose(baseline, z[cols("v33")], rtol=0, atol=1e-13)
    result = z[K].copy()
    models = {}
    sources = {}
    for arm in ARMS:
        fits = models[arm] = {}
        h = hist.copy()
        sources[arm] = lower(tape.copy(), h, arm, fits)
        pred = finish(h, fits)
        small = z.field_size.lt(8).to_numpy(bool)
        pred[small] = z.loc[small, V32].to_numpy(float)
        w.direct.check(z, {arm: pred}, lock=False)
        result[cols(arm)] = pred
        print("done", arm, len(result), flush=True)
    path = OUT / "predictions.parquet"
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                plan=plan["plan_sha"],
                sha=c.file_sha(path),
                odds_invariant=True,
                arms=ARMS,
                folds=models,
                code=c.file_sha(Path(__file__)),
                up=sources,
            ),
            "pred_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
