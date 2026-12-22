"""Recompute dated raw mixtures, conditional wins and optional v8-v13 fits."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_win33_predict as w
from .dirt_win33_replay import prev, ri, g, d, c, K

OUT = w.OUT.parent / "rolling-dirt-joint-v1/refit"
ARMS = ["refit32", "refit30", "refit_root", "refit_full"]
FIELDS = ri.BASE + ["opp_shift", "opp_top2_shift", "conversion_shift"]


def cuts(key):
    t = pd.Timestamp(key)
    return [
        str(v.date())
        for v in (
            t - pd.DateOffset(years=3),
            t - pd.Timedelta(days=8),
            t + pd.DateOffset(months=6),
        )
    ]


def masks(z, key):
    start, stop, end = cuts(key)
    tr = z.race_date.between(start, stop)
    te = z.race_date.between(key, end, inclusive="left")
    assert z.race_date[tr].max() <= stop < key <= z.race_date[te].min()
    return tr, te


def source():
    z = pd.concat([w.source(True), w.source(False)], ignore_index=True)
    assert not z.duplicated(K).any()
    z = z[K + ["field_size", "logit1", "logit2", "logit3"]]

    def raw(x):
        a = np.zeros((len(x), 3))
        a[:, 0] = w.win(x)
        return w.direct.marginal(x, a)

    p = raw(z)
    for val in (1.1, 999.9):
        np.testing.assert_array_equal(p, raw(prev.parent.probe(z, val)))
    z[w.cols("pl")] = p
    return z


def upfit(z, cards, legacy, stock):
    native, hist = ri.cv.source()
    rows = d.flat._order(
        pd.concat([ri.warmup(legacy, cards), native], ignore_index=True)
    )
    rows = rows.merge(z[K + w.cols("pl")], how="left", on=K, validate="one_to_one")
    np.testing.assert_array_equal(rows.race_date.ge("2023"), rows.pl_win.notna())
    x = ri.cv.features(rows, hist).to_numpy()
    active = rows.race_date.ge("2023") & rows.groupby("race_id").horse_number.transform(
        "size"
    ).ge(8)
    old = rows.loc[active, ri.H].to_numpy(float)
    rows.loc[active, ri.H] = old + 0.05 * (
        rows.loc[active, w.cols("pl")].to_numpy(float) - old
    )
    panel = ri.v.frame(stock, stock[d.cols("stock")].to_numpy(float))
    current = rows.race_date.ge("2021")
    np.testing.assert_array_equal(stock[K], rows.loc[current, K])

    def project(p):
        return g.replace_global(panel, cards, stock[d.cols("old")].to_numpy(float), p).p

    fits = {}
    pieces = []
    for t in pd.date_range("2021-01", "2026-07", freq="6MS"):
        key = str(t.date())
        tr, te = masks(rows, key)
        assert rows.race_date[tr].str[:7].nunique() == 36
        fit = ri.cv.train(rows.loc[tr], x[tr], 3, False)
        q = rows.loc[te, K + ri.H + ["age"]]
        p = ri.cv.predict(q, x[te], 3, False, fit)
        for val in (1.1, 999.9):
            np.testing.assert_array_equal(
                p, ri.cv.predict(prev.parent.probe(q, val), x[te], 3, False, fit)
            )
        small = q.groupby("race_id").horse_number.transform("size").lt(8).to_numpy(bool)
        p[small] = q.loc[small, ri.H].to_numpy(float)
        fits[key] = dict(last=rows.race_date[tr].max(), fit=fit)
        pieces.append(p)
    part = stock[K + d.labels].copy()
    part[d.cols("before")] = project(rows.loc[current, ri.H].to_numpy(float))
    part[d.cols("v7")] = project(np.vstack(pieces))
    return part, fits


def legacy_fit(part, cards, opponent, formal, rolling):
    fits = {}
    blocks = []
    bank = []
    for t in pd.date_range("2021-01", "2026-07", freq="6MS"):
        key = str(t.date())
        start, last, end = cuts(key)
        rows = part.loc[part.race_date.between(key, end, inclusive="left")].reset_index(
            drop=True
        )
        if rolling and t.year >= 2024:
            p = pd.concat(bank, ignore_index=True)
            p = p.loc[p.race_date.between(start, last)].reset_index(drop=True)
            assert (
                p.race_date.max() <= last < rows.race_date.min()
                and p.race_date.str[:7].nunique() == 36
            )
            params = d.fit(p, cards, opponent, formal)
            fits[key] = dict(
                last=p.race_date.max(),
                coeff=d.record(params),
                races=p.race_id.nunique(),
            )
        else:
            params = d.fixed(t.year) if t.year < 2025 else d.deployed()

        def revise(tag):
            panel = ri.v.frame(rows, rows[d.cols(tag)].to_numpy(float))
            return d.revised(panel, params, cards, opponent, formal)

        after = revise("v7")
        if rolling:
            for stage in d.STAGES[1:]:
                rows[d.cols(stage)] = after[stage]
            bank.append(rows[K + d.labels + sum((d.cols(v) for v in d.STAGES), [])])
        if t.year >= 2023:
            before = revise("before")
            b = ri.v.projections(rows, before["v13"], after["v13"])
            b["opp_shift"] = after["v12"][:, 0] - after["v9"][:, 0]
            b["opp_top2_shift"] = after["v12"][:, 1] - after["v9"][:, 1]
            b["conversion_shift"] = b.new_win - b.base_win
            blocks.append(b[K + FIELDS])
        print("rolling" if rolling else "vintage", key, flush=True)
    return pd.concat(blocks, ignore_index=True).sort_values(K), fits


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    data = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    assert data["odds_invariant"] and data["sha"] == c.file_sha(prev.INPUT)
    z = source()
    plan = dict(
        arms=ARMS,
        weight=0.05,
        eligible="8+ only",
        start="2024-01-01",
        warmup="PL3 from 2023, conversion from 2021, vintage legacy until 2024",
        inputs=data["input_sha"],
        code=c.file_sha(__file__),
    )
    c.write(OUT / "plan.json", c.seal(plan, "plan_sha"))
    cards, legacy, stock, opponent, formal = d.load()
    p, conversion = upfit(z, cards, legacy, stock)
    for tag in ARMS[2:]:
        b, params = legacy_fit(p, cards, opponent, formal, tag == "refit_full")
        np.testing.assert_array_equal(b[K], z[K])
        path = OUT / (tag + ".parquet")
        b.to_parquet(path, index=False)
        c.write(
            path.with_suffix(".json"),
            c.seal(
                dict(
                    sha=c.file_sha(path),
                    conversion=conversion,
                    legacy=params,
                    odds_invariant=True,
                    code=c.file_sha(Path(__file__)),
                ),
                "up_sha",
            ),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
