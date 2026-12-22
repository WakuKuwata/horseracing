"""Replay locked gap-five arm 4, its ablation and conditional 2/3 hybrid."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import four_check_dirt_fit as heads
from .four_check_dirt_fit import OUT, K, H, c
from .gap_fit_dirt import EVENTS, cols, prev, ri, g, d, prior, w, vintage, check


def stages(year, raw, witness):
    pieces = []
    sources = {}
    for month in ("01", "07"):
        key = year + "-" + month + "-01"
        path = OUT / (key + ".parquet")
        rec = c.sealed(c.read(path.with_suffix(".json")), "stage_sha")
        assert rec["code"] == c.file_sha(heads.__file__) and rec["odds_invariant"]
        assert rec["source"]["extra"] == c.file_sha(OUT.parent / "inputs.parquet")
        assert rec["sha"] == c.file_sha(path) and rec["rules"]["anchor"] == key
        assert rec["calibration"] <= rec["rules"]["results_through"] < key
        for tag, info in rec["models"].items():
            artifact = OUT / (key + "-" + tag + ".txt")
            assert info["sha"] == c.file_sha(artifact)
            assert info["spec"] == c.file_sha(artifact.with_suffix(".json"))
        sources[key] = rec["stage_sha"]
        pieces.append(pd.read_parquet(path))
    tape = raw[K].merge(pd.concat(pieces), on=K, validate="1:1")
    np.testing.assert_array_equal(tape[K], raw[K])
    np.testing.assert_array_equal(
        tape.field_size, tape.groupby("race_id").horse_id.transform("size")
    )
    ref = tape.sort_values(K)
    np.testing.assert_array_equal(ref[K], witness[K])
    np.testing.assert_allclose(
        ref[["plain_1", "combo_2", "combo_3"]],
        witness[["logit1", "logit2", "logit3"]],
        atol=1e-12,
        rtol=0,
    )
    return tape, sources


def blend(tape, raw):
    before = raw[H].to_numpy(float)
    values = {"control": before}
    limits = {}
    for name in ("plain", "locked"):
        z = tape.assign(logit1=tape[name + "_1"])
        values[name], limits[name] = w.update(z, before, w.win(z), 10)
        np.testing.assert_array_equal(values[name][:, 1:], before[:, 1:])
    locked = values["locked"]
    logits = tape.assign(logit2=tape.combo_2, logit3=tape.combo_3)
    values["combo"] = locked + 0.10 * (w.direct.marginal(logits, locked) - locked)
    np.testing.assert_array_equal(values["combo"][:, 0], locked[:, 0])
    small = tape.field_size.lt(8).to_numpy()
    for score in values.values():
        np.testing.assert_array_equal(score[small], before[small])
        assert np.diff(score, axis=1).min() >= 0
    return values, limits


def replay(
    year,
    arm,
    values,
    models,
    source,
    raw,
    rows,
    cards,
    opponent,
    formal,
    features,
    witness,
):
    """Keep the existing dated v30-v33 coefficients and pre-year error history."""
    dates = [year + "-" + m + "-01" for m in ("01", "07")]
    q = raw[K + ["age"]].copy()
    q[H] = values
    after = []
    for key in dates:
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
    sel = tape.race_date.str.startswith(year)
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
    for key in dates:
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
    small = z.field_size.lt(8).to_numpy()
    if arm != "control":
        final[small] = witness.loc[small, cols("v33")].to_numpy(float)
    parity = None
    if arm == "control":
        parity = float(np.abs(final - witness[cols("v33")].to_numpy(float)).max())
        assert parity < 1e-10, parity
        final = witness[cols("v33")].to_numpy(float)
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
    return out, parity


def by_year(data, year):
    return data[data.race_date.str.startswith(year)].reset_index(drop=True)


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def main():
    first = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    lower = c.sealed(c.read(prior.OUT / "replay/history.json"), "history_sha")
    last = c.sealed(c.read(w.OUT / "predictions.json"), "pred_sha")
    assert first["sha"] == c.file_sha(ri.OUT / "inputs.parquet")
    assert (
        first["odds_invariant"] and lower["odds_invariant"] and last["odds_invariant"]
    )
    source = prior.replay.prepare(False)
    base, hist = ri.cv.source()
    cards, _, stock, opponent, formal = d.load()
    witness = w.source(False)
    path = OUT.parents[1] / "market-progress-v1/adopted.parquet"
    adopted = pd.read_parquet(path, filters=[("surface", "=", "dirt")]).sort_values(K)
    for year in ("2024", "2025"):
        target = by_year(witness, year)
        ref = by_year(adopted, year)
        np.testing.assert_array_equal(target[K + EVENTS], ref[K + EVENTS])
        np.testing.assert_allclose(
            target[cols("v33")], ref[cols("new")], atol=1e-12, rtol=0
        )
        raw = by_year(base, year)
        rows = by_year(stock, year)
        features = ri.cv.features(raw, hist).to_numpy()
        np.testing.assert_array_equal(rows[K], raw[K])
        tape, hashes = stages(year, raw, target)
        values, limits = blend(tape, raw)
        for price in (1.1, 999.9):
            probe, caps = blend(
                prev.parent.probe(tape, price), prev.parent.probe(raw, price)
            )
            assert caps == limits
            for key in values:
                np.testing.assert_array_equal(values[key], probe[key])
        params = d.fixed(2024) if year == "2024" else d.deployed()
        models = dict(
            conversion=first["folds"],
            layers=params,
            v32=lower["folds"],
            v33=last["models"],
        )
        result = target[K + EVENTS].copy()
        for arm, pred in values.items():
            out, diff = replay(
                year,
                arm,
                pred,
                models,
                source,
                raw,
                rows,
                cards,
                opponent,
                formal,
                features,
                target,
            )
            if arm == "control":
                parity = diff
            result = result.join(out.drop(columns=K + EVENTS))
            print(year, arm, diff, flush=True)
        dest = OUT / (year + ".parquet")
        result.to_parquet(dest, index=False)
        c.write(
            dest.with_suffix(".json"),
            c.seal(
                dict(
                    sha=c.file_sha(dest),
                    code=c.file_sha(__file__),
                    stages=hashes,
                    adopted=c.file_sha(path),
                    parity=parity,
                    odds_invariant=True,
                    limits=limits,
                    arms=list(values),
                    races=result.race_id.nunique(),
                    runners=len(result),
                    conversion=first["input_sha"],
                    layers=d.record(params),
                    v32=lower["history_sha"],
                    v33=last["pred_sha"],
                ),
                "pred_sha",
            ),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
