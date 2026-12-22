"""Rebuild the gated conditional win baseline, with no betting quotes in the tape."""

import datetime as dt
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import dirt_conversion as cv
from . import age_root

d, c, v, K, H, g = cv.d, cv.c, cv.v, cv.K, cv.H, cv.d.g
ROOT = cv.ROOT.with_name("rolling-retention-v1")
OUT = ROOT / "dirt"
PLAN = Path(__file__).with_name("retention.json")
EVENTS = v.EVENTS
BASE = ["new_" + k for k in EVENTS]
LIVE = ["base_" + k for k in EVENTS]


def witnesses():
    path = cv.OUT / "early.parquet"
    proof = c.sealed(c.read(cv.OUT / "early.json"), "early_sha")
    assert proof["predictions"] == c.file_sha(path)
    control = [pd.read_parquet(path)]
    current = c.sealed(c.read(cv.OUT / "replay.json"), "replay_sha")
    for scope in ["dated", "live"]:
        k = scope + "_podium"
        f = cv.OUT / (k + ".parquet")
        assert current["files"][k] == c.file_sha(f)
        z = pd.read_parquet(f)
        sel = z.groupby("race_id").horse_number.transform("size").lt(8)
        z.loc[sel, BASE] = z.loc[sel, LIVE].to_numpy()
        control.append(z)
    return pd.concat(control, ignore_index=True)


def warmup(legacy, cards):
    folder = d.f.graph.upper.lower.OUT
    name = "v7-2018.parquet"
    receipt = c.sealed(c.read(folder / "report.json"), "report_sha")
    assert receipt["same_day_odds_mutation_bitwise"] and receipt["files"][
        name
    ] == c.file_sha(folder / name)
    z = pd.read_parquet(
        folder / name, columns=K + d.labels + d.cols("raw_current")
    ).rename(columns=dict(zip(d.cols("raw_current"), H, strict=True)))
    prev = legacy[K + d.labels + d.cols("raw")].rename(
        columns=dict(zip(d.cols("raw"), H, strict=True))
    )
    data = pd.concat([z, prev], ignore_index=True)
    source = g.p.forecast.dirt.t.HISTORY
    reg = d.flat.production._doc(g.p.INPUT / "report.json", "report_sha", d.pins)
    early = g.sources._archive(
        source,
        reg["sources"][str(source)],
        d.pins,
        columns=K + ["age"],
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2018-01-01"),
            ("race_date", "<", "2019-01-01"),
        ],
    )
    result = data.merge(
        pd.concat([early, cards[K + ["age"]]]), how="left", on=K, validate="one_to_one"
    )
    assert result.age.notna().all()
    return result


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def build():
    OUT.mkdir(exist_ok=True, parents=True)
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    cards, legacy, stock, opponent, formal = d.load()
    root, history = cv.source()
    allrows = d.flat._order(pd.concat([warmup(legacy, cards), root], ignore_index=True))
    x = cv.features(allrows, history)
    assert not allrows.duplicated(K).any()
    witness = witnesses()
    audit = dict(
        plan=c.file_sha(PLAN),
        code=c.file_sha(__file__),
        folds={},
        parity={},
        features=list(x),
    )
    chunks = []
    for year in range(2021, 2027):
        params = d.fixed(year) if year < 2025 else d.deployed()
        rows = stock.loc[stock.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        panel = v.frame(rows, rows[d.cols("stock")].to_numpy(float))
        sel = allrows.race_date.str.startswith(str(year))
        base = allrows.loc[sel].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            base[K + d.labels], rows[K + d.labels], check_exact=True, check_dtype=False
        )
        after = []
        for month in (1, 7):
            anchor = dt.date(year, month, 1)
            training = allrows.race_date.between(
                str(anchor.replace(year=year - 3)), str(anchor - dt.timedelta(days=8))
            )
            test = sel & (allrows.race_date.str[5:7].lt("07") == (month == 1))
            learn = allrows.loc[training]
            assert learn.race_date.str[:7].nunique() == 36
            fit = cv.train(learn, x.loc[training].to_numpy(), 3, False)
            query = allrows.loc[test, K + H + ["age"]]
            values = cv.predict(query, x.loc[test].to_numpy(), 3, False, fit)
            probe = query.assign(**d.f.parent.ODDS_PROBES)
            np.testing.assert_array_equal(
                values,
                cv.predict(
                    probe, cv.features(probe, history).to_numpy(), 3, False, fit
                ),
            )
            small = query.groupby("race_id").horse_number.transform("size").lt(8)
            values[small.to_numpy()] = query.loc[small, H].to_numpy(float)
            after.append(values)
            audit["folds"][str(anchor)] = dict(
                first=learn.race_date.min(),
                last=learn.race_date.max(),
                races=learn.race_id.nunique(),
                fit=fit,
            )

        def predict(p):
            mixed = g.replace_global(
                panel, cards, rows[d.cols("old")].to_numpy(float), p
            )
            return d.revised(mixed, params, cards, opponent, formal)

        before = predict(base[H].to_numpy(float))
        new = predict(np.vstack(after))
        block = v.projections(rows, before["v13"], new["v13"])
        if year >= 2022:
            expected = witness.loc[
                witness.race_date.str.startswith(str(year))
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                block[K + EVENTS],
                expected[K + EVENTS],
                check_dtype=False,
                check_exact=True,
            )
            delta = np.abs(
                block[BASE + LIVE].to_numpy() - expected[BASE + LIVE].to_numpy()
            ).max()
            assert delta < 1e-12
            audit["parity"][str(year)] = float(delta)
        block["opp_shift"] = new["v12"][:, 0] - new["v9"][:, 0]
        block["opp_top2_shift"] = new["v12"][:, 1] - new["v9"][:, 1]
        block["conversion_shift"] = block.new_win - block.base_win
        block = block.join(x.loc[sel].reset_index(drop=True).add_prefix("form_"))
        chunks.append(block)
        print(year, len(block), flush=True)
    z = pd.concat(chunks, ignore_index=True)
    source = g.p.forecast.dirt.t.HISTORY
    reg = d.flat.production._doc(g.p.INPUT / "report.json", "report_sha", d.pins)
    fields = [
        "field_size",
        "distance",
        "age",
        "idm",
        "idm_vs_field",
        "previous_finish_order",
        "previous_days_ago",
        "form_early_pos_frac_mean3",
        "form_finish_gain_frac_mean3",
        "form_time_gap_km_mean3",
        "form_last3f_frac_mean3",
        "form_last_same_surface",
        "cyb_finish_index",
        "form_last_distance_gap",
    ]
    card = g.sources._archive(
        source,
        reg["sources"][str(source)],
        d.pins,
        columns=K + fields,
        filters=[("track_code", "=", 2), ("race_date", ">=", "2021-01-01")],
    )
    table = z.merge(card, on=K, validate="one_to_one")
    assert (
        len(table) == len(z)
        and table.groupby("race_id")
        .horse_number.transform("size")
        .eq(table.field_size)
        .all()
    )
    hist = pd.read_parquet(
        d.f.fitting.OUT / "training_full.parquet", columns=age_root.RAW
    )
    table = age_root.project(table.assign(track_code=2), hist)
    assert not set(d.f.parent.ODDS_PROBES).intersection(table.columns)
    path = OUT / "inputs.parquet"
    table.to_parquet(path, index=False)
    audit.update(sources=d.pins, sha=c.file_sha(path), odds_invariant=True)
    c.write(OUT / "inputs.json", c.seal(audit, "input_sha"))


if __name__ == "__main__":
    build()
