"""Semiannual replays for the protected cohort and alternative rank models."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_guard_fits as h

OUT, pool, inp, b, c, n, t = h.OUT, h.pool, h.inp, h.b, h.c, h.n, h.t


def predict(feed, models, rates):
    assert not set(feed) & set(inp.LABEL + ["place"])
    sizes, two, _ = b.m.structure(feed, "all")
    first = sizes.cumsum() - sizes
    off = ~np.repeat(np.logical_or.reduceat(two, first), sizes)
    small = np.repeat(sizes < 8, sizes)
    target = two & feed.promoted.eq(1).to_numpy() & feed.middle.eq(1).to_numpy()
    raw = feed[inp.RANK].to_numpy(float)
    anchor = h.paid(raw, small)

    def apply(signal):
        return h.paid(n.balance(raw, signal, feed.race_id), small)

    signals = {k: h.tilt(feed, v, two) for k, v in models.items()}
    global_s = signals["global"]
    full = apply(global_s)
    lock = anchor + 0.5 * (full - anchor)
    results = {"previous": anchor, "locked": lock}

    def add(name, proposal):
        results[name] = proposal
        for mode in ["field", "peers"]:
            results[name + "_" + mode] = h.guard(
                proposal, anchor, sizes, target, two, mode == "peers"
            )

    add("restore", lock)
    del results["restore"]
    # Exclude the protected rows before balancing and use the remaining rank totals.
    v = raw.copy()
    if target.any():
        v[~target] = n.balance(raw[~target], global_s[~target], feed.race_id[~target])
    else:
        v = full
    results["restore_before"] = anchor + 0.5 * (h.paid(v, small) - anchor)
    for method in ["nll", "brier"]:
        for group in ["2", "0"]:
            weight = rates[group][method]
            for kind, w in [("raw", weight), ("half", (weight + 0.5) / 2)]:
                add(f"experience_{group}_{method}_{kind}", anchor + w * (full - anchor))
    for key, sel in [
        ("maiden", feed.op.eq(0).to_numpy()),
        ("open", feed.op.eq(1).to_numpy()),
        ("both", np.ones(len(feed), bool)),
    ]:
        custom = np.where(
            feed.op.eq(1).to_numpy()[:, None], signals["class1"], signals["class0"]
        )
        custom = np.where(sel[:, None], custom, global_s)
        for w in [0.5, 1.0]:
            add(
                f"class_{key}_{int(w * 100)}",
                anchor + 0.5 * (apply((1 - w) * global_s + w * custom) - anchor),
            )
    for key, heads in [("winner", [0]), ("upper", [1, 2]), ("all", [0, 1, 2])]:
        custom = global_s.copy()
        for j in heads:
            custom[:, j] = signals["rank" + str(j + 1)][:, j]
        for w in [0.5, 1.0]:
            add(
                f"separate_{key}_{int(w * 100)}",
                anchor + 0.5 * (apply((1 - w) * global_s + w * custom) - anchor),
            )
    for key in ["core", "class", "full"]:
        for w in [0.25, 0.5]:
            add(
                f"young_{key}_{int(w * 100)}",
                anchor + 0.5 * (apply((1 - w) * global_s + w * signals[key]) - anchor),
            )
    for name, a in results.items():
        if name.startswith("restore") or name.endswith(("_field", "_peers")):
            np.testing.assert_array_equal(a[target], anchor[target])
        np.testing.assert_array_equal(a[off], anchor[off])
        np.testing.assert_array_equal(a[small, 1], a[small, 2])
        assert (np.diff(a, axis=1) >= 0).all() and a.min() > 0 and a.max() < 1
        np.testing.assert_allclose(
            np.add.reduceat(a - anchor, first, axis=0), 0, rtol=0, atol=1e-10
        )
    return results


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", h.PLAN)
    assert c.read(OUT / "plan.json") == h.PLAN
    parent = c.sealed(c.read(pool.OUT / "report.json"), "report_sha")
    assert parent["code"] == h.PLAN["parent"] and parent["odds_invariant"]
    source = c.sealed(c.read(pool.OUT / "inputs.json"), "input_sha")
    assert source["input_sha"] == parent["inputs"] and source["sha"] == c.file_sha(
        pool.OUT / "panel.parquet"
    )
    assert source["code"] == c.file_sha(inp.__file__) and parent["sha"] == c.file_sha(
        pool.OUT / "predictions.npz"
    )
    z = pd.read_parquet(pool.OUT / "panel.parquet")
    z["small"] = z.groupby("race_id").race_id.transform("size").lt(8)
    assert not any("odds" in k for k in h.FEED)
    hist, parts, folds = [], {}, {}
    for day, start, end, learn, test in inp.old.folds(z, 2016):
        feed = test[h.FEED]
        rank = h.global_rank(learn)
        replay = h.past_forecasts(feed, rank)
        pd.testing.assert_frame_equal(
            replay, h.past_forecasts(feed.assign(**t.h.PROBE), rank), check_exact=True
        )
        fold = dict(
            start=start, cutoff=end, last=learn.race_date.max(), global_fit=rank
        )
        if day >= "2018":
            archived = pd.concat(hist, ignore_index=True)
            past = archived[archived.race_date.between(start, end)]
            assert past.race_date.max() <= end < test.race_date.min()
            rates = h.weights(past)
            fits = h.train(learn, rank)
            pred = predict(feed, fits, rates)
            probe = predict(feed.assign(**t.h.PROBE), fits, rates)
            for name, a in pred.items():
                np.testing.assert_array_equal(a, probe[name])
                parts.setdefault(name, []).append(a)
            fold.update(rates=rates, models=fits)
            print(day, len(pred), flush=True)
        folds[day] = fold
        item = test.loc[
            replay.index, n.K + ["jump_starts", "small", *inp.RANK, *inp.LABEL]
        ].join(replay)
        hist.append(item)
    forecasts = {k: np.vstack(v) for k, v in parts.items()}
    with np.load(pool.OUT / "predictions.npz") as saved:
        np.testing.assert_array_equal(forecasts["locked"], saved[h.LOCK])
        np.testing.assert_array_equal(forecasts["previous"], saved["anchor"])
    path = OUT / "predictions.npz"
    np.savez(path, **forecasts)
    pd.concat(hist, ignore_index=True).to_parquet(OUT / "history.parquet", index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                fits_code=c.file_sha(h.__file__),
                parent=parent["report_sha"],
                plan=h.PLAN,
                folds=folds,
                history=c.file_sha(OUT / "history.parquet"),
                sha=c.file_sha(path),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
