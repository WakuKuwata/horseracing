"""Independent calendar replay of the post-hoc podium rule. Use only historical vintages."""

import datetime as dt
from unittest.mock import patch
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from . import recheck_scores as rs
from .extension_replay import conv, K, H, ar, c, d, v, g

OUT = conv.ROOT / "conversion"
GATE = 8


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    plan = c.sealed(c.read(OUT / "field_report.json"), "evaluation_sha")
    rolling = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert rolling["code"] == c.file_sha(conv.__file__)
    cards, legacy, stock, opponent, formal = d.load()
    early = d.f.graph.upper.OUT
    assert not c.sealed(c.read(early / "registration.json"), "registration_sha")[
        "same_day_odds_used"
    ]
    assert c.sealed(c.read(early / "report.json"), "report_sha")[
        "same_day_odds_mutation_bitwise"
    ]
    tape, hist = conv.source()
    old = legacy[K + d.labels + d.cols("raw")].rename(
        columns=dict(zip(d.cols("raw"), H, strict=True))
    )
    old = old.merge(cards[K + ["age"]], on=K, how="left", validate="one_to_one")
    assert old.age.notna().all()
    frame = d.flat._order(
        pd.concat([old, tape.loc[tape.race_date.lt("2024")]], ignore_index=True)
    )
    assert not frame.duplicated(K).any()
    x = conv.features(frame, hist)
    assert list(x) == rolling["features"]
    audit = dict(
        gate=GATE,
        code=c.file_sha(__file__),
        plan=c.file_sha(OUT / "field_report.json"),
        warmup="2019-20 archived non-v24 out-of-period forecasts",
        folds={},
    )
    raw = d.witness("raw")
    frames = []
    for year in (2022, 2023):
        rows = frame.loc[frame.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        params = d.fixed(year)
        control = d.dated(year, stock, raw, cards, audit)
        pd.testing.assert_frame_equal(
            rows[K + d.labels],
            control.rows[K + d.labels].reset_index(drop=True),
            check_dtype=False,
        )
        output = []
        for month in (1, 7):
            a = dt.date(year, month, 1)
            train = frame.race_date.between(
                str(a.replace(year=year - 3)), str(a - dt.timedelta(days=8))
            )
            test = frame.race_date.between(
                str(a),
                str(a.replace(month=7) if month == 1 else dt.date(year + 1, 1, 1)),
                inclusive="left",
            )
            learn = frame.loc[train]
            assert learn.race_date.str[
                :7
            ].nunique() == 36 and learn.race_date.max() < str(a)
            fit = conv.train(learn, x.loc[train].to_numpy(), 3, False)
            query = frame.loc[test, K + H + ["age"]]
            values = conv.predict(query, x.loc[test].to_numpy(), 3, False, fit)
            probe = query.assign(**d.f.parent.ODDS_PROBES)
            xp = conv.features(probe, hist).to_numpy()
            np.testing.assert_array_equal(
                values, conv.predict(probe, xp, 3, False, fit)
            )
            mask = (
                query.groupby("race_id")
                .horse_number.transform("size")
                .lt(GATE)
                .to_numpy()
            )
            values[mask] = query.loc[mask, H].to_numpy(float)
            output.append(values)
            audit["folds"][str(a)] = dict(
                first=learn.race_date.min(),
                last=learn.race_date.max(),
                races=learn.race_id.nunique(),
                held=int(query.loc[mask].race_id.nunique()),
                model=fit,
            )
        z = stock.loc[stock.race_date.str.startswith(str(year))].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[K], z[K], check_dtype=False)
        base = v.frame(z, z[d.cols("stock")].to_numpy(float))

        def mixed(p):
            return g.replace_global(base, cards, z[d.cols("old")].to_numpy(float), p)

        np.testing.assert_allclose(
            control.p, mixed(rows[H].to_numpy(float)).p, atol=1e-12, rtol=0
        )
        new = mixed(np.vstack(output))
        before = d.revised(control, params, cards, opponent, formal)["v13"]
        after = d.revised(new, params, cards, opponent, formal)["v13"]
        frames.append(v.projections(z, before, after))
    full = pd.concat(frames, ignore_index=True)
    ref = ar.cr.controls()
    ar.cr.confirm(full, ref.loc[ref.race_date.lt("2024")], "base")
    assert full.race_id.nunique() == 3173
    p = OUT / "early.parquet"
    full.to_parquet(p, index=False)
    prices, groups, sha = rs.tables()
    assert sha == plan["prices"]
    stats, table = rs.measure(
        "podium_8plus_posthoc", full, prices, groups["early"], True
    )
    target = OUT / "early.csv"
    pd.DataFrame(table).assign(stage="final", scope="early").to_csv(target, index=False)
    audit.update(
        prices=sha,
        files={"early": c.file_sha(target)},
        predictions=c.file_sha(p),
        scores=stats,
        odds_invariant=True,
    )
    c.write(OUT / "early.json", c.seal(audit, "early_sha"))


if __name__ == "__main__":
    run()
