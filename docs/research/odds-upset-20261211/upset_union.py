"""Post hoc union, both priorities and controls, never used for rule selection."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from swap_score import compare
from upset_fit import OUT, SW, save
from upset_score import periods, summary


def main():
    check(OUT / "audit.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    h = flags["disagree.value"]
    j = flags["debut.price"]

    def races(mask):
        return x.race_id.isin(x.loc[mask, "race_id"])

    main = h | (j & ~races(h))
    reverse = j | (h & ~races(j))
    assert races(main).equals(races(reverse))
    data = pd.read_csv(OUT / "candidates-ja.csv", dtype={"レースID": str, "馬ID": str})
    assert data.馬ID.tolist() == x[x.fresh & x.mid].horse_id.tolist()
    out = data[main[x.fresh & x.mid].values].copy()
    out["購入案"] = out["disagree.value"].map({True: "上位不一致", False: "新馬追加"})
    assert out.レースID.is_unique and len(out) == 443
    prior = pd.read_parquet(SW / "old.parquet")
    before = pd.read_parquet(SW / "flags.parquet").any(axis=1)
    prev = pd.read_parquet(SW / "decision.parquet", columns=KEY)
    assert not out.レースID.isin(
        pd.concat([prior.race_id, prev.loc[before, "race_id"]])
    ).any()
    tables = []
    daily = []
    refs = []
    for src, g in out.groupby("オッズ出所"):
        for dt, v in g.groupby("日付"):
            daily.append(
                dict(
                    source=src,
                    date=dt,
                    n=len(v),
                    hits=v.的中.sum(),
                    paid=v.払戻円.sum(),
                    net=v.収支円.sum(),
                )
            )
        q = x[main & x.source.eq(src)]
        assert q.paid.sum() == g.払戻円.sum()
        for k, f in dict(
            primary=main,
            reverse=reverse,
            debut5=j & x.d_rank.eq(5),
            unpopular=h & x.market_rank.gt(5),
            sixseven=h & x.d_rank.ge(6),
        ).items():
            w = x[f & x.source.eq(src)]
            assert w.race_id.is_unique
            for period, t in periods(w):
                if not len(t):
                    continue
                tables.append(
                    dict(source=src, choice=k, period=period, **summary(t, True))
                )
        for c in ["d_p", "market", "share", "combo"]:
            b = x[pick(x, x.mid & races(main), c)]
            refs.append(dict(source=src, method=c, **compare(q, b)))
    files = []
    for name, t in {
        "combined-ja": out,
        "combined-daily": daily,
        "combined-results": tables,
        "combined-controls": refs,
    }.items():
        files.append(OUT / (name + ".csv"))
        pd.DataFrame(t).to_csv(files[-1], index=False, encoding="utf-8-sig")
    save("union", [Path(__file__), OUT / "audit.json", *files])


if __name__ == "__main__":
    main()
