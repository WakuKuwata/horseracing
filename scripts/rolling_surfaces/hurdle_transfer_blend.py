"""Diagnostic interpolation of two out-of-fold class models after the main comparison."""

import numpy as np
import pandas as pd
from . import hurdle_transfer_scores as main

OUT, c, rs, t, n = main.OUT, main.c, main.rs, main.t, main.n


def run():
    fits = c.sealed(c.read(OUT / "promotion.json"), "promotion_sha")
    assert fits["parent"] == c.file_sha(OUT / "report.json")
    ev = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    names = ["lower_promoted_near", "all_promoted_near"]
    frames = {}
    for name in names:
        path = OUT / (name + ".parquet")
        assert fits["files"][name] == c.file_sha(path)
        frames[name] = pd.read_parquet(path)
    low, all_horses = frames.values()
    cols = ["new_" + k for k in n.EVENTS]
    pd.testing.assert_frame_equal(
        low.drop(columns=cols), all_horses.drop(columns=cols), check_exact=True
    )
    for proportion in [25, 50, 75]:
        z = low.copy()
        z[cols] = low[cols] + (all_horses[cols] - low[cols]) * (proportion / 100)
        frames["blend_" + str(proportion)] = z
    paths = [
        t.OUT / "archive-market.parquet",
        main.prev.prior.market.OUT / "market.parquet",
    ]
    assert ev["prices"] == [c.file_sha(path) for path in paths]
    prices = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    records = []
    for scope, (start, end) in main.prev.prior.SCOPES.items():
        frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
        for name, rows in frames.items():
            z = rows[rows.race_date.between(start, end, inclusive="left")].reset_index(
                drop=True
            )
            x, y = rs.cohorts_for(z, prices, frozen, True)
            for period, b in rs.slices(x):
                if period == "2022-23":
                    continue
                a = z.loc[b.index]
                market = y[y.race_id.isin(a.race_id)]
                changes = rs.vs.losses(a, "base_", "new_") + [rs.vs.group_loss(market)]
                row = dict(
                    model=name,
                    scope=scope,
                    period=period,
                    races=a.race_id.nunique(),
                    market_races=market.race_id.nunique(),
                    **dict(zip(main.KEYS, changes, strict=True)),
                )
                if period in ("all", "latest_year"):
                    detail = rs.score.summary(b, market, ["corrected"])
                    for k in main.KEYS:
                        if k == "market_pp":
                            r = detail["market"]["corrected"]
                            ci = np.array(r["absolute_error_macro_paired_day_95"]) * 100
                            diff = r["absolute_error_macro_delta"] * 100
                        else:
                            r = detail["proper"]["corrected"][k]
                            ci = r["paired_day_95"]
                            diff = r["candidate_minus_control"]
                        np.testing.assert_allclose(diff, row[k], rtol=0, atol=1e-12)
                        row[k + "_low"], row[k + "_high"] = ci
                records.append(row)
    data = pd.DataFrame(records)
    data.to_csv(main.DOCS / "hurdle-transfer-blend.csv", index=False)
    print(
        data.query("period=='all' or period=='latest_year'")
        .iloc[:, :9]
        .to_string(index=False)
    )
    combined = pd.concat(
        [
            pd.read_csv(main.DOCS / ("hurdle-transfer-" + key + ".csv"))
            for key in ["metrics", "promotion", "blend"]
        ],
        ignore_index=True,
    )
    compare = (
        combined[combined.model.isin(names)]
        .groupby(["model", "scope", "period"])[main.KEYS]
        .agg(lambda s: s.max() - s.min())
    )
    assert compare.abs().max().max() < 1e-12
    combined = combined.drop_duplicates(["model", "scope", "period"])
    assert combined.model.nunique() == 45
    combined["improved"] = combined[main.KEYS].max(axis=1) < 0
    decisions = combined[combined.period.eq("all")].pivot(
        index="model", columns="scope", values="improved"
    )
    assert not decisions.isna().any().any()
    decisions["eligible"] = decisions.all(axis=1)
    decisions["latest_year"] = (
        combined.query("period=='latest_year'").set_index("model").improved
    )
    decisions = decisions.join(
        combined.query("period=='all' and scope=='main'").set_index("model")[main.KEYS]
    )
    decisions.to_csv(main.DOCS / "hurdle-transfer-verdict.csv")

    # Post-selection sensitivity only. Evaluate all deletions, never tune the mix.
    z = frames["blend_25"]
    z = z[z.race_date.ge("2024")].reset_index(drop=True)
    frozen = pd.read_parquet(t.OUT / "main-groups.parquet")
    _, y = rs.cohorts_for(z, prices, frozen, True)
    sensitivity = []
    for key, keep in [("through_2026H1", z.race_date.lt("2026-07"))] + [
        (rid, z.race_id.ne(rid)) for rid in z.race_id.unique()
    ]:
        a = z[keep]
        g = y[y.race_id.isin(a.race_id)]
        changes = rs.vs.losses(a, "base_", "new_") + [rs.vs.group_loss(g)]
        sensitivity.append(
            dict(
                test=key,
                races=a.race_id.nunique(),
                market_races=g.race_id.nunique(),
                **dict(zip(main.KEYS, changes, strict=True)),
            )
        )
    pd.DataFrame(sensitivity).to_csv(
        main.DOCS / "hurdle-transfer-sensitivity.csv", index=False
    )


if __name__ == "__main__":
    run()
