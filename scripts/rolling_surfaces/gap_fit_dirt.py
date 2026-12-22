"""Replay archived dated v30, v32 and v33 adjustments on each retrained root."""

import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .gap_fit_dirt_root import OUT, K, H, DATES, ARMS, c, EXTRA
from . import gap_fit_dirt_root as roots, dirt_win33_predict as w
from .dirt_win33_replay import prev, ri, g, d, prior

EVENTS, cols = w.EVENTS, w.cols


def read_arm(arm):
    receipts = {}
    batches = []
    for name in DATES:
        path = OUT / arm / name / "root.parquet"
        rec = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
        assert rec["code"] == c.file_sha(roots.__file__)
        assert rec["arm"] == arm and rec["bounds"]["anchor"] == name
        assert rec["odds_invariant"] and rec["sha"] == c.file_sha(path)
        if ARMS[arm]:
            assert rec["inputs"]["extra"] == c.file_sha(EXTRA)
        receipts[name] = rec["fit_sha"]
        batches.append(pd.read_parquet(path))
    return pd.concat(batches, ignore_index=True), receipts


def vintage(z, model):
    """Use exactly the same history parameters and joint weights as the incumbent."""
    feed = prev.prediction(z, model["params"])
    sel = feed.field_size.ge(8)
    active = feed[sel]
    b = feed[prev.BASE].to_numpy(float)
    raw = b.copy()
    offset = prev.parent.joint.Podium(active.race_id).anchor(b[sel])
    raw[sel] = prev.old.forecast(active[K + prev.old.FORM], offset, model["model"])
    feed[prev.parent.FULL] = raw
    v32, _ = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
    feed[cols("v30")] = b
    feed[cols("v32")] = v32
    return feed[K + cols("v30") + cols("v32")]


def check(z, p):
    assert (p > 0).all() and (p < 1).all() and np.diff(p, axis=1).min() >= -1e-12
    group = z.race_id.to_numpy()
    np.testing.assert_allclose(
        pd.DataFrame(p).groupby(group).sum(),
        z[EVENTS].astype(float).groupby(group).sum(),
        rtol=0,
        atol=1e-10,
    )


def replay(arm, models, source, raw, rows, cards, opponent, formal, features, witness):
    root, hashes = read_arm(arm)
    np.testing.assert_array_equal(root[K], rows[K])
    if arm == "control":
        np.testing.assert_allclose(raw[H], root[H], atol=1e-12, rtol=0)
    q = raw[K + ["age"]].copy()
    q[H] = root[H].to_numpy(float)
    after = []
    for key in DATES:
        sel = q.race_date.str[5:7].lt("07").eq(key[5:7] == "01")
        feed = q[sel]
        coeff = models["conversion"][key]
        assert coeff["last"] <= str((pd.Timestamp(key) - pd.Timedelta(8, "D")).date())
        result = ri.cv.predict(feed, features[sel], 3, False, coeff["fit"])
        for val in (1.1, 999.9):
            np.testing.assert_array_equal(
                result,
                ri.cv.predict(
                    prev.parent.probe(feed, val), features[sel], 3, False, coeff["fit"]
                ),
            )
        small = (
            feed.groupby("race_id").horse_number.transform("size").lt(8).to_numpy(bool)
        )
        result[small] = feed.loc[small, H].to_numpy(float)
        after.append(result)
    panel = ri.v.frame(rows, rows[d.cols("stock")].to_numpy(float))

    def revise(values):
        mix = g.replace_global(
            panel, cards, rows[d.cols("old")].to_numpy(float), values
        )
        return d.revised(mix, models["layers"], cards, opponent, formal)

    values = q[H].to_numpy(float)
    base = revise(values)
    update = revise(np.vstack(after))
    block = ri.v.projections(rows, base["v13"], update["v13"])
    block["opp_shift"] = update["v12"][:, 0] - update["v9"][:, 0]
    block["opp_top2_shift"] = update["v12"][:, 1] - update["v9"][:, 1]
    block["conversion_shift"] = block.new_win - block.base_win
    block = block.sort_values(K)
    tape = source.copy()
    sel = tape.race_date.str.startswith("2023")
    np.testing.assert_array_equal(tape.loc[sel, K], block[K])
    fields = ri.BASE + ["opp_shift", "opp_top2_shift", "conversion_shift"]
    if arm == "control":
        np.testing.assert_allclose(
            tape.loc[sel, fields], block[fields], atol=1e-12, rtol=0
        )
    tape.loc[sel, fields] = block[fields].to_numpy(float)
    # small fields retain the pre-conversion probabilities in the paired arm.
    small = sel & tape.field_size.lt(8)
    tape.loc[small, prev.BASE] = tape.loc[small, ri.BASE].to_numpy(float)
    errors = prev.upstream.mistakes(tape)
    tape[errors.columns] = errors
    parts = []
    for key in DATES:
        chosen = sel & tape.race_date.str[5:7].lt("07").eq(key[5:7] == "01")
        feed = tape[chosen]
        model = models["v32"][key]
        assert model["last"] <= str((pd.Timestamp(key) - pd.Timedelta(8, "D")).date())
        pred = vintage(feed, model)
        for val in (1.1, 999.9):
            pd.testing.assert_frame_equal(
                pred, vintage(prev.parent.probe(feed, val), model), check_exact=True
            )
        parts.append(pred)
    joined = pd.concat(parts, ignore_index=True)
    np.testing.assert_array_equal(joined[K], witness[K])
    z = witness.copy()
    fields = cols("v30") + cols("v32")
    if arm == "control":
        np.testing.assert_allclose(joined[fields], z[fields], rtol=0, atol=1e-10)
    z[fields] = joined[fields]
    final = w.forecast(z, models["v33"])["v33"]
    parity = None
    if arm == "control":
        parity = float(np.abs(final - witness[cols("v33")].to_numpy(float)).max())
        assert parity < 1e-10, parity
    output = (
        ri.v.projections(rows, values, values).sort_values(K).reset_index(drop=True)
    )
    np.testing.assert_array_equal(output[K + EVENTS], witness[K + EVENTS])
    raw_output = output[ri.BASE].to_numpy(float)
    check(z, raw_output)
    check(z, final)
    out = z[K + EVENTS].copy()
    out[cols(arm + "_raw")] = raw_output
    out[cols(arm + "_final")] = final
    path = OUT / arm / "replayed.parquet"
    out.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                arm=arm,
                n=len(out),
                races=out.race_id.nunique(),
                parity=parity,
                code=c.file_sha(__file__),
                roots=hashes,
                odds_invariant=True,
                models=models["sha"],
            ),
            "replay_sha",
        ),
    )
    print("replayed", arm, parity, flush=True)


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def main(arms):
    results = None
    digests = {}
    shared = None
    for arm in arms:
        path = OUT / arm / "replayed.parquet"
        if not path.with_suffix(".json").exists():
            if shared is None:
                stages = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
                assert (
                    stages["sha"] == c.file_sha(ri.OUT / "inputs.parquet")
                    and stages["odds_invariant"]
                )
                lower = c.sealed(
                    c.read(prior.OUT / "replay/history.json"), "history_sha"
                )
                last = c.sealed(c.read(w.st.OUT / "mature.json"), "fit_sha")
                models = dict(
                    conversion=stages["folds"],
                    layers=d.fixed(2023),
                    v32=lower["folds"],
                    v33=last["folds"],
                    sha=dict(
                        conversion=stages["input_sha"],
                        layers=d.record(d.fixed(2023)),
                        v32=lower["history_sha"],
                        v33=last["fit_sha"],
                    ),
                )
                source = prior.replay.prepare(True)
                raw, hist = ri.cv.source()
                raw = raw[raw.race_date.str.startswith("2023")].reset_index(drop=True)
                features = ri.cv.features(raw, hist).to_numpy()
                cards, _, stock, opponent, formal = d.load()
                rows = stock[stock.race_date.str.startswith("2023")].reset_index(
                    drop=True
                )
                np.testing.assert_array_equal(rows[K], raw[K])
                shared = (
                    models,
                    source,
                    raw,
                    rows,
                    cards,
                    opponent,
                    formal,
                    features,
                    w.source(True),
                )
            replay(arm, *shared)
        receipt = c.sealed(c.read(path.with_suffix(".json")), "replay_sha")
        assert receipt["sha"] == c.file_sha(path) and receipt["code"] == c.file_sha(
            __file__
        )
        assert receipt["roots"] == read_arm(arm)[1]
        digests[arm] = receipt["replay_sha"]
        q = pd.read_parquet(path)
        if results is None:
            results = q
        else:
            np.testing.assert_array_equal(q[K + EVENTS], results[K + EVENTS])
            results = results.join(q.drop(columns=K + EVENTS))
    path = OUT / "predictions.parquet"
    results.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                arms=digests,
                odds_invariant=True,
                days=results.race_date.nunique(),
                n=len(results),
                races=results.race_id.nunique(),
            ),
            "pred_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(sys.argv[1:] or list(ARMS))
