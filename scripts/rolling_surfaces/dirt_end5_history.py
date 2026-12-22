"""Earlier chronological comparison of the frozen end5 recipe against dated v33."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_joint_refit_up as up, dirt_stability_history as mature
from .dirt_end5_history_root import OUT
from .dirt_joint_refit import prior, V30, V32
from .dirt_win33 import cols, EVENTS

K, c, ri, d, w, prev = up.K, up.c, up.ri, up.d, up.w, up.prev
DATES = [str(t.date()) for t in pd.date_range("2022-01", "2023-07", freq="6MS")]


def upper():
    cards, legacy, stock, opponent, formal = d.load()
    native, hist = ri.cv.source()
    rows = d.flat._order(
        pd.concat([ri.warmup(legacy, cards), native], ignore_index=True)
    )
    rows = rows[rows.race_date.lt("2024")].reset_index(drop=True)
    stock = stock[stock.race_date.lt("2024")].reset_index(drop=True)
    data = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    assert data["odds_invariant"] and data["sha"] == c.file_sha(prev.INPUT)
    features = ri.cv.features(rows, hist).to_numpy()
    estimates = []
    conversion = {}
    for key in ["2021-01-01", "2021-07-01", *DATES]:
        train, test = up.masks(rows, key)
        assert rows.race_date[train].str[:7].nunique() == 36
        model = ri.cv.train(rows[train], features[train], 3, False)
        assert model == data["folds"][key]["fit"]
        q = rows.loc[test, K + ri.H + ["age"]]
        estimate = ri.cv.predict(q, features[test], 3, False, model)
        for v in (1.1, 999.9):
            np.testing.assert_array_equal(
                estimate,
                ri.cv.predict(prev.parent.probe(q, v), features[test], 3, False, model),
            )
        small = q.groupby("race_id").horse_number.transform("size").lt(8).to_numpy(bool)
        estimate[small] = q.loc[small, ri.H].to_numpy(float)
        estimates.append(estimate)
        conversion[key] = dict(fit=model, last=rows.race_date[train].max())
    panel = ri.v.frame(stock, stock[d.cols("stock")].to_numpy(float))
    current = rows.race_date.ge("2021")
    np.testing.assert_array_equal(stock[K], rows.loc[current, K])

    def project(p):
        return up.g.replace_global(
            panel, cards, stock[d.cols("old")].to_numpy(float), p
        ).p

    part = stock[K + d.labels].copy()
    part[d.cols("before")] = project(rows.loc[current, ri.H].to_numpy(float))
    part[d.cols("v7")] = project(np.vstack(estimates))
    fields = K + d.labels + sum((d.cols(v) for v in d.STAGES), [])
    bank = [legacy[fields]]
    blocks = []
    fits = {}
    for key in ["2021-01-01", "2021-07-01", *DATES]:
        start, last, end = up.cuts(key)
        q = part.loc[part.race_date.between(key, end, inclusive="left")].reset_index(
            drop=True
        )
        if key in DATES:
            learn = pd.concat(bank, ignore_index=True)
            learn = learn[learn.race_date.between(start, last)].reset_index(drop=True)
            assert (
                learn.race_date.max() <= last < q.race_date.min()
                and learn.race_date.str[:7].nunique() == 36
            )
            assert not learn.duplicated(K).any()
            coef = d.fit(learn, cards, opponent, formal)
            fits[key] = dict(
                first=learn.race_date.min(),
                last=learn.race_date.max(),
                coeff=d.record(coef),
                races=learn.race_id.nunique(),
            )
        else:
            coef = d.fixed(2021)

        def revise(tag):
            x = ri.v.frame(q, q[d.cols(tag)].to_numpy(float))
            return d.revised(x, coef, cards, opponent, formal)

        after = revise("v7")
        for stage in d.STAGES[1:]:
            q[d.cols(stage)] = after[stage]
        bank.append(q[fields])
        if key in DATES:
            before = revise("before")
            b = ri.v.projections(q, before["v13"], after["v13"])
            b["opp_shift"] = after["v12"][:, 0] - after["v9"][:, 0]
            b["opp_top2_shift"] = after["v12"][:, 1] - after["v9"][:, 1]
            b["conversion_shift"] = b.new_win - b.base_win
            blocks.append(b[K + up.FIELDS])
            print("upstream", key, len(q), flush=True)
    return pd.concat(blocks, ignore_index=True).sort_values(K), dict(
        conversion=conversion, legacy=fits
    )


def source():
    pr = c.sealed(c.read(OUT / "confirm-stage.json"), "stage_sha")
    path = OUT / "confirm-stage.parquet"
    assert pr["sha"] == c.file_sha(path) and pr["odds_invariant"]
    raw = pd.read_parquet(path)
    later = w.source(True)
    logs = ["logit1", "logit2", "logit3"]
    heads = pd.concat([raw[K + logs], later[K + logs]], ignore_index=True)
    receipt = c.sealed(c.read(mature.PRE / "early.json"), "early_sha")
    assert receipt["sha"] == c.file_sha(mature.PRE / "early.parquet")
    tape = prior.history()
    tape = tape[tape.race_date.lt("2024")].copy()
    z = pd.concat(
        [pd.read_parquet(mature.PRE / "early.parquet"), tape[prior.FEATURES + EVENTS]],
        ignore_index=True,
    )
    z = z[z.race_date.ge("2019")].reset_index(drop=True)
    assert z.race_date.is_monotonic_increasing and not z.duplicated(K).any()
    x = z.merge(heads, how="left", on=K, validate="one_to_one")
    np.testing.assert_array_equal(x[K], z[K])
    assert x.loc[x.race_date.ge("2022"), logs].notna().all().all()
    assert len(heads) == len(tape)
    return x


def lower(hist, block):
    tape = prior.replay.prepare(True)
    sel = tape.race_date.ge("2022")
    np.testing.assert_array_equal(tape.loc[sel, K], block[K])
    tape.loc[sel, up.FIELDS] = block[up.FIELDS].to_numpy(float)
    small = sel & tape.field_size.lt(8)
    tape.loc[small, ri.BASE] = tape.loc[small, prev.BASE].to_numpy(float)
    errors = prev.upstream.mistakes(tape)
    tape[errors.columns] = errors
    fits = {}
    for key in DATES:
        tr, te = up.masks(tape, key)
        learn = tape.loc[tr & tape.field_size.ge(8)].copy()
        assert learn.race_date.str[:7].nunique() == 36
        test = tape.loc[te].copy()
        mask = hist.race_date.isin(test.race_date)
        np.testing.assert_array_equal(hist.loc[mask, K], test[K])
        params = prev.upstream.train(learn)
        feed = prev.prediction(test, params)
        hist.loc[mask, V30] = feed[prev.BASE].to_numpy(float)
        # The joint offset for a past field is always the historical prediction.
        tape.loc[te, prev.BASE] = feed[prev.BASE].to_numpy(float)
        learn[ri.BASE] = learn[prev.BASE].to_numpy(float)
        model, raw = prev.fit_joint(prev.extend(learn), feed)
        feed[prev.parent.FULL] = raw
        pred, n = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
        hist.loc[mask, V32] = pred
        fits[key] = dict(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            history=params,
            podium=model,
            shrunk=int(n),
        )
        print("lower", key, flush=True)
    return fits


def finish(hist):
    models = {}
    blocks = []
    for key in DATES:
        tr, te = up.masks(hist, key)
        learn = hist.loc[tr & hist.field_size.ge(8)]
        assert learn.race_date.str[:7].nunique() == 36
        params = dict(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            second=prior.old.fit_second(learn),
            third=prior.exact_train(learn, 2),
        )
        models[key] = params
        feed = hist.loc[te, prior.FEATURES + ["logit2", "logit3"]]

        def predict(x):
            mask = x.field_size.ge(8).to_numpy(bool)
            res = prior.old.predict_second(x, params["second"])
            two = res[mask, 1]
            third = prior.Field(x[mask]).exact(2, params["third"], 1 - two)
            res[mask, 2] += 0.3 * (two + third - res[mask, 2])
            return res + 0.1 * (w.direct.marginal(x, x[V32].to_numpy(float)) - res)

        pred = predict(feed)
        for v in (1.1, 999.9):
            np.testing.assert_array_equal(pred, predict(prev.parent.probe(feed, v)))
        blocks.append(pred)
    return np.vstack(blocks), models


@patch.object(up.g.dirt.parents, "_panel", d.stock._panel)
def generate():
    record = OUT / "upper.json"
    path = OUT / "upper.parquet"
    if not record.exists():
        block, info = upper()
        block.to_parquet(path, index=False)
        c.write(
            record,
            c.seal(
                dict(sha=c.file_sha(path), fits=info, odds_invariant=True), "up_sha"
            ),
        )
    rec = c.sealed(c.read(record), "up_sha")
    assert rec["sha"] == c.file_sha(path) and rec["odds_invariant"]
    hist = source()
    z = hist[hist.race_date.ge("2022")].reset_index(drop=True)
    live, basefits = finish(hist)
    after = hist.copy()
    models = lower(after, pd.read_parquet(path))
    rebuilt, newfits = finish(after)
    small = z.field_size.lt(8).to_numpy(bool)
    rebuilt[small] = live[small]

    def raw(feed):
        a = live.copy()
        a[~small, 0] = w.win(feed)[~small]
        return w.direct.marginal(feed, a)

    feed = z[K + ["field_size", "logit1", "logit2", "logit3"]]
    pl = raw(feed)
    for v in (1.1, 999.9):
        np.testing.assert_array_equal(pl, raw(prev.parent.probe(feed, v)))
    predictions = dict(
        v33=live,
        v33_joint5=live + 0.05 * (pl - live),
        zero=rebuilt,
        end5=rebuilt + 0.05 * (pl - rebuilt),
    )
    w.direct.check(z, predictions, lock=False)
    result = z[K + EVENTS + ["field_size"]].copy()
    for arm, p in predictions.items():
        result[cols(arm)] = p
    old = w.load("confirm", w.OUT, "confirm", "pred_sha")
    q = result[result.race_date.ge("2023")]
    np.testing.assert_array_equal(old[K + EVENTS], q[K + EVENTS])
    for tag in ("v33", "v33_joint5"):
        np.testing.assert_allclose(old[cols(tag)], q[cols(tag)], atol=1e-13, rtol=0)
    path = OUT / "predictions.parquet"
    result.to_parquet(path, index=False)
    c.write(
        OUT / "predictions.json",
        c.seal(
            dict(
                sha=c.file_sha(path),
                upstream=rec["up_sha"],
                basefits=basefits,
                common=models,
                refit=newfits,
                arms=list(predictions),
                odds_invariant=True,
                code=c.file_sha(Path(__file__)),
            ),
            "pred_sha",
        ),
    )
    print("complete", len(result), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        generate()
