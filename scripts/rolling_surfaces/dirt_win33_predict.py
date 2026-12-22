"""Winner marginal and evaluation inputs for locked direct_fixed_10."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import dirt_direct_predict as direct, dirt_stability as st
from .dirt_win33 import OUT, K, EVENTS, PLAN, prior, cols, c

SMOOTH = {f"ratio_{n}_{pct}": (n, pct) for n in (2, 4, 6) for pct in (50, 100)}
REF = "v33"


def load(name, source, proof, tag, **kwargs):
    info = c.sealed(c.read(source / (proof + ".json")), tag)
    p = source / (name + ".parquet")
    assert info["sha"] == c.file_sha(p)
    return pd.read_parquet(p, **kwargs)


def source(early):
    z = prior.history()
    z = z[
        z.race_date.str.startswith("2023") if early else z.race_date.ge("2024")
    ].reset_index(drop=True)
    stage = "confirm-stage" if early else "stage"
    prev = load(stage, direct.OUT, stage, "stage_sha")
    new = load("stage", OUT, "stage", "stage_sha")
    q = z.merge(prev[K + ["logit2", "logit3"]], on=K, validate="one_to_one").merge(
        new[K + ["logit1", "finish_order"]], on=K, validate="one_to_one"
    )
    assert q[K].equals(z[K])
    y = q.finish_order.fillna(4)
    np.testing.assert_array_equal(
        q[EVENTS],
        np.column_stack(
            [y.eq(1), y.le(2), np.where(q.field_size.ge(8), y.le(3), y.le(2))]
        ),
    )
    if early:
        tape = load("confirm", st.OUT, "confirm", "confirm_sha")
        tape = tape[tape.race_date.lt("2024")]
        tag = "control10"
    else:
        tape = load("predictions", direct.OUT, "fits", "fit_sha")
        tag = "direct_fixed_10"
    np.testing.assert_array_equal(q[K], tape[K])
    q[cols(REF)] = tape[cols(tag)].to_numpy(float)
    return q


def win(z):
    exp = np.exp(z.logit1 - z.logit1.groupby(z.race_id).transform("max"))
    return (exp / exp.groupby(z.race_id).transform("sum")).to_numpy(float)


def update(z, old, mass, pct):
    # A field-wide step bound keeps other marginals fixed and 1st below top2.
    step = np.full(len(z), pct / 100.0)
    delta = mass - old[:, 0]
    over = delta * step >= (old[:, 1] - old[:, 0])
    assert np.all(delta[over] > 0)
    step[over] = ((old[over, 1] - old[over, 0]) / delta[over]) * (1.0 - 1e-6)
    starts = np.flatnonzero(~z.race_id.duplicated())
    scale = np.repeat(np.minimum.reduceat(step, starts), np.diff(np.r_[starts, len(z)]))
    scale[z.field_size.lt(8).to_numpy()] = 0
    p = old.copy()
    p[:, 0] += scale * delta
    return p, int(
        ((scale[starts] < (pct / 100.0)) & z.field_size.ge(8).to_numpy()[starts]).sum()
    )


def posterior(feed, models):
    assert not set(EVENTS).intersection(feed)
    parents = feed[st.V].to_numpy(float)
    heads = direct.marginal(feed, parents)
    active = feed.field_size.ge(8).to_numpy()
    field = prior.Field(feed[active])
    latest = models[-1]

    def estimate(m):
        p = prior.old.predict_second(feed, m)
        two = p[active, 1]
        third = field.exact(2, latest["third"], 1 - two)
        p[active, 2] += (two + third - p[active, 2]) * 30 / 100
        return p + (heads - p) * 0.1

    out = {REF: estimate(latest["second"])}
    for tag, (n, pct) in SMOOTH.items():
        out[tag] = estimate(
            st.smooth([m["second"] for m in models[-n:]], ["offset"], pct)
        )
    return out


def learning():
    # Keep the exact same (initially shorter) history as the incumbent.
    z = prior.history()
    priorfit = c.sealed(c.read(st.OUT / "fits.json"), "fit_sha")
    params = {}
    for key, ref in priorfit["folds"].items():
        day = pd.Timestamp(key)
        start = str((day - pd.DateOffset(years=3)).date())
        last = str((day - pd.Timedelta(days=8)).date())
        train = z[z.field_size.ge(8) & z.race_date.between(start, last)]
        entry = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            second=prior.old.fit_second(train),
            third=prior.exact_train(train, 2),
        )
        assert entry["last"] <= last < key
        assert (
            entry["second"] == ref["orig"]["two"]
            and entry["third"] == ref["orig"]["three"]
        )
        params[key] = entry
    return params


def forecast(z, params):
    # Process complete fields in date order, never supplying the test labels.
    pieces = []
    for key in sorted(params):
        end = str((pd.Timestamp(key) + pd.DateOffset(months=6)).date())
        test = z[z.race_date.between(key, end, inclusive="left")]
        if test.empty:
            continue
        models = [params[k] for k in sorted(params) if k <= key]
        assert all(m["last"] < key for m in models)
        x = test[prior.FEATURES + ["logit2", "logit3"]]
        preds = posterior(x, models)
        for val in (1.1, 999.9):
            probe = posterior(prior.old.parent.probe(x, val), models)
            for tag, p in preds.items():
                np.testing.assert_array_equal(p, probe[tag])
        pieces.append(preds)
    return {tag: np.vstack([p[tag] for p in pieces]) for tag in pieces[0]}


def generate(early):
    z = source(early)
    params = (
        c.sealed(c.read(st.OUT / "mature.json"), "fit_sha")["folds"]
        if early
        else learning()
    )
    preds = forecast(z, params)
    diff = float(np.abs(preds[REF] - z[cols(REF)].to_numpy(float)).max())
    assert diff < 1e-13, diff
    preds[REF] = z[cols(REF)].to_numpy(float)
    raw = preds[REF].copy()
    active = z.field_size.ge(8).to_numpy()
    w = win(z)
    raw[active, 0] = w[active]
    joint = direct.marginal(z, raw)
    limits = {}
    for tag, p in list(preds.items()):
        for pct in PLAN["blends"]:
            name = f"{tag}_win{pct}"
            preds[name], limits[name] = update(z, p, w, pct)
            if pct != 100:
                preds[f"{tag}_joint{pct}"] = p + (joint - p) * pct / 100
    if not early:
        proof = c.sealed(c.read(OUT / "replay.json"), "replay_sha")
        assert proof["stage"] == c.file_sha(OUT / "stage.json")
        for pct in PLAN["upstream"]:
            path = OUT / f"up{pct}.parquet"
            assert proof["files"][str(pct)]["sha"] == c.file_sha(path)
            new = pd.read_parquet(path)
            np.testing.assert_array_equal(z[K], new[K])
            q = z.copy()
            fields = cols("v30") + cols("v32")
            q[fields] = new[fields]
            for tag, p in forecast(q, params).items():
                p[~active] = preds[REF][~active]
                preds[f"{tag}_up{pct}"] = p
    direct.check(z, preds, lock=False)
    scores = pd.DataFrame(
        {k: arr[:, j] for tag, arr in preds.items() for j, k in enumerate(cols(tag))}
    )
    out = z[K + EVENTS + ["field_size"]].join(scores)
    name = "confirm" if early else "predictions"
    path = OUT / (name + ".parquet")
    out.to_parquet(path, index=False)
    c.write(
        OUT / (name + ".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                code=c.file_sha(Path(__file__)),
                plan=c.file_sha(OUT / "plan.json"),
                stage=c.file_sha(OUT / "stage.json"),
                replay=None if early else c.file_sha(OUT / "replay.json"),
                models=params,
                limits=limits,
                arms=list(preds),
                odds_invariant=True,
                base_diff=diff,
            ),
            "pred_sha",
        ),
    )
    print(name, len(out), len(preds), diff, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        generate(True)
        generate(False)
