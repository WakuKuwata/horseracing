"""Audit 2022 with the archived pre-2023 release witnesses."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_end5_history as h
from .gap_fit_dirt2022 import ARMS, OUT, DATES, reference, v
from .gap_fit_dirt import K, H, EVENTS, cols, c, ri, d, g, prior, w, prev


def witness():
    proof = c.sealed(c.read(h.OUT / "predictions.json"), "pred_sha")
    path = h.OUT / "predictions.parquet"
    assert proof["sha"] == c.file_sha(path) and proof["odds_invariant"]
    expected = pd.read_parquet(path, filters=[("race_date", "<", "2023-01-01")])
    history = h.source()
    q = history[history.race_date.str.startswith("2022")].reset_index(drop=True)
    np.testing.assert_array_equal(expected[K + EVENTS], q[K + EVENTS])
    q[cols("v33")] = expected[cols("v33")].to_numpy(float)
    return q, proof


def replay(arm, source, stocks, cards, opponent, formal, features, expected, params):
    root, hashes = v.read_arm(arm)
    np.testing.assert_array_equal(stocks[K], root[K])
    raw = root[H].to_numpy(float)
    adjusted = []
    for key in DATES:
        sel = root.race_date.str[5:7].lt("07").eq(key[5:7] == "01")
        q = root.loc[sel, K + H].assign(age=features.age[sel])
        arr = features.loc[sel].drop(columns=["age"]).to_numpy(float)
        fit = params["conv"][key]
        assert fit["last"] <= str((pd.Timestamp(key) - pd.Timedelta(days=8)).date())
        value = ri.cv.predict(q, arr, 3, False, fit["fit"])
        for val in (1.1, 999.9):
            np.testing.assert_array_equal(
                value,
                ri.cv.predict(prev.parent.probe(q, val), arr, 3, False, fit["fit"]),
            )
        small = q.groupby("race_id").horse_id.transform("size").lt(8)
        value[small.to_numpy()] = q.loc[small, H].to_numpy(float)
        adjusted.append(value)
    panel = ri.v.frame(stocks, stocks[d.cols("stock")].to_numpy(float))

    def revise(p):
        mixture = g.replace_global(
            panel, cards, stocks[d.cols("old")].to_numpy(float), p
        )
        return d.revised(mixture, params["layers"], cards, opponent, formal)

    one, two = revise(raw), revise(np.vstack(adjusted))
    corrections = ri.v.projections(stocks, one["v13"], two["v13"])
    corrections["opp_shift"] = two["v12"][:, 0] - two["v9"][:, 0]
    corrections["opp_top2_shift"] = two["v12"][:, 1] - two["v9"][:, 1]
    corrections["conversion_shift"] = corrections.new_win - corrections.base_win
    tape = source.copy()
    size = tape.race_date.str.startswith("2022")
    q = corrections.sort_values(K)
    np.testing.assert_array_equal(tape.loc[size, K], q[K])
    changes = ri.BASE + ["opp_shift", "opp_top2_shift", "conversion_shift"]
    if arm == "control":
        np.testing.assert_allclose(
            tape.loc[size, changes], q[changes], rtol=0, atol=1e-12
        )
    tape.loc[size, changes] = q[changes].to_numpy(float)
    small = size & tape.field_size.lt(8)
    tape.loc[small, prev.BASE] = tape.loc[small, ri.BASE].to_numpy(float)
    errors = prev.upstream.mistakes(tape)
    tape[errors.columns] = errors
    blocks = []
    for key in DATES:
        sample = tape[size & tape.race_date.str[5:7].lt("07").eq(key[5:7] == "01")]
        model = params["v32"][key]
        assert model["last"] <= str((pd.Timestamp(key) - pd.Timedelta(days=8)).date())
        pred = v.vintage(sample, model)
        for val in (1.1, 999.9):
            pd.testing.assert_frame_equal(
                pred, v.vintage(prev.parent.probe(sample, val), model), check_exact=True
            )
        blocks.append(pred)
    joined = pd.concat(blocks, ignore_index=True)
    np.testing.assert_array_equal(joined[K], expected[K])
    z = expected.copy()
    vc = cols("v30") + cols("v32")
    if arm == "control":
        np.testing.assert_allclose(z[vc], joined[vc], atol=1e-10, rtol=0)
    z[vc] = joined[vc]
    final = w.forecast(z, params["v33"])["v33"]
    parity = None
    if arm == "control":
        parity = float(abs(final - expected[cols("v33")].to_numpy(float)).max())
        assert parity < 1e-10, parity
    out = ri.v.projections(stocks, raw, raw).sort_values(K).reset_index(drop=True)
    np.testing.assert_array_equal(out[K + EVENTS], z[K + EVENTS])
    result = out[K + EVENTS].copy()
    for label, p in (("raw", out[ri.BASE].to_numpy(float)), ("final", final)):
        v.check(z, p)
        result[cols(arm + "_" + label)] = p
    path = OUT / arm / "replayed.parquet"
    result.to_parquet(path, index=False)
    rec = c.seal(
        dict(
            sha=c.file_sha(path),
            arm=arm,
            code=c.file_sha(__file__),
            root_script=c.file_sha(reference.__code__.co_filename),
            models=params["sha"],
            parity=parity,
            n=len(z),
            races=z.race_id.nunique(),
            roots=hashes,
            odds_invariant=True,
        ),
        "replay_sha",
    )
    c.write(path.with_suffix(".json"), rec)
    print("replayed", arm, parity, flush=True)
    return result, rec["replay_sha"]


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
@patch.multiple(v, OUT=OUT, DATES=DATES)
def main():
    expected, proof = witness()
    tape = prior.replay.prepare(True)
    tape = tape[tape.race_date.lt("2023")].copy()
    inputs = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    assert (
        inputs["sha"] == c.file_sha(ri.OUT / "inputs.parquet")
        and inputs["odds_invariant"]
    )
    upper = c.sealed(c.read(prior.OUT / "replay/history.json"), "history_sha")
    tail = c.sealed(c.read(w.st.OUT / "mature.json"), "fit_sha")
    for key in DATES:
        assert proof["basefits"][key] == tail["folds"][key]
    layers = d.fixed(2022)
    params = dict(
        layers=layers,
        conv=inputs["folds"],
        v32=upper["folds"],
        v33=tail["folds"],
        sha=dict(
            layers=d.record(layers),
            conversion=inputs["input_sha"],
            v32=upper["history_sha"],
            v33=tail["fit_sha"],
            v33_predictions=proof["pred_sha"],
        ),
    )
    source, hist = ri.cv.source()
    q = source[source.race_date.str.startswith("2022")].reset_index(drop=True)
    features = ri.cv.features(q, hist).assign(age=q.age)
    cards, _, stock, opponent, formal = d.load()
    rows = stock[stock.race_date.str.startswith("2022")].reset_index(drop=True)
    np.testing.assert_array_equal(rows[K], q[K])
    result = expected[K + EVENTS].copy()
    arms = {}
    for arm in ARMS:
        p, sha = replay(
            arm, tape, rows, cards, opponent, formal, features, expected, params
        )
        result = result.join(p.drop(columns=K + EVENTS))
        arms[arm] = sha
    path = OUT / "predictions.parquet"
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                arms=arms,
                odds_invariant=True,
                days=result.race_date.nunique(),
                n=len(result),
                races=result.race_id.nunique(),
            ),
            "pred_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
