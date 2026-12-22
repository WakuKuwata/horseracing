"""Insert independent heads before the conditional win and specialist stack."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_direct import OUT, prior, c, K, cols
from .dirt_direct_predict import direct, inputs, marginal, check, save

prev = prior.replay.prev
ri = prev.ri
d, g = ri.d, ri.g
WEIGHTS = [0, 10, 20, 30, 100]


def recalculate(z):
    stages = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    assert (
        stages["sha"] == c.file_sha(ri.OUT / "inputs.parquet")
        and stages["odds_invariant"]
    )
    source = prior.replay.prepare(False)
    raw, hist = ri.cv.source()
    raw = raw[raw.race_date.ge("2024")].reset_index(drop=True)
    x = ri.cv.features(raw, hist).to_numpy()
    raw = raw.merge(
        z[K + ["logit2", "logit3", "field_size"]], on=K, validate="one_to_one"
    )
    assert len(raw) == len(z)
    old = raw[ri.H].to_numpy(float)
    full = marginal(raw, old)
    cards, _, stock, opponent, formal = d.load()
    train = c.sealed(c.read(prior.OUT / "replay/history.json"), "history_sha")["folds"]
    weights = c.sealed(c.read(prior.OUT / "fits.json"), "fit_sha")["folds"]
    for pct in WEIGHTS:
        tape = source.copy()
        mix = old + (full - old) * pct / 100
        for year in [2024, 2025, 2026]:
            params = d.fixed(year) if year < 2025 else d.deployed()
            sel = raw.race_date.str.startswith(str(year))
            rows = stock[stock.race_date.str.startswith(str(year))].reset_index(
                drop=True
            )
            pd.testing.assert_frame_equal(
                raw.loc[sel, K].reset_index(drop=True), rows[K], check_dtype=False
            )
            rawyear = raw.loc[sel]
            cards_year = rawyear[K + ["age"]].copy()
            cards_year[ri.H] = mix[sel]
            after = []
            for month in [1, 7]:
                name = f"{year}-{month:02d}-01"
                params2 = stages["folds"][name]
                assert params2["last"] < name
                sub = rawyear.race_date.str[5:7].lt("07").eq(month == 1)
                q = cards_year.loc[sub]
                corrected = ri.cv.predict(q, x[q.index], 3, False, params2["fit"])
                small = rawyear.loc[sub, "field_size"].lt(8).to_numpy()
                corrected[small] = q.loc[small, ri.H].to_numpy(float)
                after.append(corrected)

            panel = ri.v.frame(rows, rows[d.cols("stock")].to_numpy(float))

            def corrected(p):
                mixture = g.replace_global(
                    panel, cards, rows[d.cols("old")].to_numpy(float), p
                )
                return d.revised(mixture, params, cards, opponent, formal)

            before = corrected(mix[sel])
            after = corrected(np.vstack(after))
            block = ri.v.projections(rows, before["v13"], after["v13"])
            block["opp_shift"] = after["v12"][:, 0] - after["v9"][:, 0]
            block["opp_top2_shift"] = after["v12"][:, 1] - after["v9"][:, 1]
            block["conversion_shift"] = block.new_win - block.base_win
            fields = ri.BASE + ["opp_shift", "opp_top2_shift", "conversion_shift"]
            block = block.sort_values(K)
            use = tape.race_date.str.startswith(str(year))
            np.testing.assert_array_equal(tape.loc[use, K], block[K])
            if pct == 0:
                np.testing.assert_allclose(
                    tape.loc[use, fields].to_numpy(float),
                    block[fields].to_numpy(float),
                    atol=1e-12,
                    rtol=0,
                )
            tape.loc[use, fields] = block[fields].to_numpy(float)
        # Only earlier, dated residuals enter history_simple.
        mistakes = prev.upstream.mistakes(tape)
        tape[mistakes.columns] = mistakes
        blocks = []
        for name in sorted(k for k in train if k >= "2024"):
            model = train[name]
            end = str((pd.Timestamp(name) + pd.DateOffset(months=6)).date())
            test = tape[tape.race_date.between(name, end, inclusive="left")]
            assert model["last"] < name and weights[name]["last"] < name
            feed = prev.prediction(test, model["params"])
            sel = feed.field_size.ge(8)
            active = feed[sel]
            b = feed[prev.BASE].to_numpy(float)
            raw_new = b.copy()
            offset = prev.parent.joint.Podium(active.race_id).anchor(b[sel])
            raw_new[sel] = prev.old.forecast(
                active[K + prev.old.FORM], offset, model["model"]
            )
            feed[prev.parent.FULL] = raw_new
            v32, _ = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
            feed[cols("v30")] = b
            feed[cols("v32")] = v32
            anchor = prior.old.predict_second(feed, weights[name]["second"])
            res = anchor.copy()
            two = anchor[sel, 1]
            third = prior.Field(feed[sel]).exact(2, weights[name]["outside"], 1 - two)
            res[sel, 2] += 0.3 * (two + third - res[sel, 2])
            blocks.append(res)
        p = np.vstack(blocks)
        if not pct:
            np.testing.assert_allclose(
                p, z[cols("third30")].to_numpy(float), atol=1e-10, rtol=0
            )
        p[z.field_size.lt(8)] = z.loc[z.field_size.lt(8), cols("v32")].to_numpy(float)
        check(z, {"replayed": p}, lock=False)
        print("replayed", pct, flush=True)
        if pct:
            yield f"direct_replay_{pct}", p


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    z = inputs()
    refs = direct(z)
    save(z, refs, "direct")
    replay = dict(recalculate(z))
    save(z, {**refs, **replay}, "predictions")
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                stage=c.file_sha(OUT / "stage.json"),
                sha=c.file_sha(OUT / "predictions.parquet"),
                arms=list(refs) + list(replay),
                odds_invariant=True,
                baseline_parity=True,
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
