"""Settle fixed rules and a separate diagnostic for the observed 13 front-running wins."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from upset_fit import SW
from upset_score import periods, summary
from upside_fit import OUT, UP, save
from upside_select import rules


def front(z, strict):
    valid = z.mid & (z.unseen if strict else z.eligible) & z.p_reach.ge(0.30)
    for gate, flag in dict(
        all=valid,
        strong=z.p_reach.ge(0.40),
        support=z.market_rank.le(5),
        outside=z.d_rank.ge(6),
        debut=z.class_name.eq("新馬"),
    ).items():
        for name, m in dict(
            price=z.odds_ev.ge(0.8),
            effort=z.fit_work,
            team=z.people.gt(0),
            weak=z.risk.ge(1),
        ).items():
            yield gate + "." + name, pick(z, valid & flag & m, "p_reach")


def main():
    check(OUT / "selection.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    presets = {}
    for scope in ["race", "strict"]:
        r = pd.read_parquet(OUT / (scope + ".parquet"))
        assert r.equals(pd.DataFrame(dict(rules(z, scope == "strict"))))
        presets[scope] = r
        presets[scope + "_front"] = pd.DataFrame(dict(front(z, scope == "strict")))
    facts = pd.read_parquet(
        SW / "settled.parquet",
        columns=KEY
        + "source low decision win paid refund dtop fav quote name s4 s3 rank_end real_finish final".split(),
    )
    x = z.merge(facts, on=KEY + ["source", "low", "decision"], validate="1:1")
    assert x[KEY].equals(z[KEY])
    x["miss"] = x.groupby("race_id").win.transform("sum").astype(int)
    x["front"] = x.s4.le(3)
    x["front_win"] = x.front & x.win
    x.to_parquet(OUT / "settled.parquet", index=False)
    old = pd.read_csv(UP / "combined-ja.csv", dtype={"レースID": str})
    assert x.prior429.equals(x.race_id.isin(old.レースID))
    assert not x.loc[x.eligible, "race_id"].isin(old.レースID).any()
    assert (
        not x.loc[x.eligible, "race_id"]
        .isin(pd.read_parquet(SW / "old.parquet", columns=["race_id"]).race_id)
        .any()
    )
    rows = []
    daily = []
    audit = []
    for scope, r in presets.items():
        assert not r.loc[~x.eligible | ~x.mid].any().any()
        if scope.startswith("strict"):
            assert not r.loc[~x.unseen].any().any()
        for k, m in r.items():
            t = x[m]
            assert t.race_id.is_unique
            for source in ["JRDB", "JRA"]:
                v = t[t.source.eq(source)]
                for period, g in periods(v):
                    rows.append(
                        dict(
                            scope=scope,
                            rule=k,
                            source=source,
                            period=period,
                            **summary(g, period in ["all", "later", "early"]),
                            front=int(g.front.sum()),
                            front_win=int(g.front_win.sum()),
                            miss=int(g.miss.sum()),
                            quote_roi=g.quote.mean(),
                            expected=g.enhanced.sum(),
                        )
                    )
                for dt, h in v.groupby("race_date"):
                    daily.append(
                        dict(
                            scope=scope,
                            rule=k,
                            source=source,
                            day=dt,
                            n=len(h),
                            hits=h.win.sum(),
                            net=(h.paid - 100).sum(),
                        )
                    )
                if source == "JRDB":
                    for tag, c in dict(
                        no_primary=~v.exclude_primary, not_picked=v.unseen
                    ).items():
                        audit.append(
                            dict(scope=scope, rule=k, tag=tag, **summary(v[c], False))
                        )
    a = pd.DataFrame(rows)
    paths = []
    for name, t in dict(scores=a, daily=daily, checks=audit).items():
        paths.append(OUT / (name + ".csv"))
        pd.DataFrame(t).to_csv(paths[-1], index=False)
    f = a.query("period=='all' & source=='JRDB' & roi>100")
    print(f.groupby("scope").size())
    print(
        f.sort_values("n", ascending=False)[
            ["scope", "rule", "n", "hits", "roi", "net"]
        ]
        .head(18)
        .to_string(index=False)
    )
    save(
        "result",
        [Path(__file__), OUT / "selection.json", OUT / "settled.parquet", *paths],
    )


if __name__ == "__main__":
    main()
