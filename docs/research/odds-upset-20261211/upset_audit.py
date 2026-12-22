"""Policy ablations, source checks, same-race comparisons and ticket ledgers."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from rider_score import summary
from swap_score import compare
from upset_fit import OUT, PANEL, SW, save
from upset_score import periods


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    f = pd.read_parquet(OUT / "flags.parquet")
    archived = pd.read_parquet(SW / "old.parquet")
    assert not x.loc[x.fresh, "race_id"].isin(archived.race_id).any()
    panel = pd.read_parquet(
        PANEL / "panel.parquet",
        columns=KEY + ["real_finish"],
        filters=[("evaluate", "=", True)],
    )
    fact = pd.read_parquet(SW / "settled.parquet", columns=KEY + ["win"])
    proof = fact.merge(panel, on=KEY, validate="1:1")
    assert len(proof) == 59600 and (proof.win == proof.real_finish.eq(1)).all()
    rules = [
        "miss35.popular",
        "disagree.value",
        "debut.price",
        "upper.agree",
        "upper.value",
    ]
    files = []

    def write(k, t):
        files.append(OUT / (k + ".csv"))
        pd.DataFrame(t).to_csv(files[-1], index=False, encoding="utf-8-sig")

    subs = []
    comps = []
    review = []
    sens = []
    race_stats = []
    ref = x.fresh & x.mid
    primary = f["disagree.value"]
    extra = f["debut.price"]
    overlap = x.race_id.isin(x.loc[primary, "race_id"])
    for src, field in x[x.fresh].groupby("source"):
        for k, a in dict(
            all=field,
            maiden=field[field.class_name.eq("未勝利")],
            debut=field[field.class_name.eq("新馬")],
            upper=field[~field.class_name.isin(["新馬", "未勝利"])],
        ).items():
            for tag, g in dict(
                full=a, aligned=a[a.agree3.eq(3)], disagree=a[a.agree3.lt(3)]
            ).items():
                if not len(g):
                    continue
                r = g.drop_duplicates("race_id")
                winners = g[g.win]
                race_stats.append(
                    dict(
                        source=src,
                        scope=k,
                        kind=tag,
                        n=len(r),
                        miss=len(winners),
                        pred=r.upset.mean(),
                        mid=winners.mid.sum(),
                        fav5=(winners.mid & winners.fav5).sum(),
                        r4=winners.d_rank.eq(4).sum(),
                        r5=winners.d_rank.eq(5).sum(),
                        r6=winners.d_rank.eq(6).sum(),
                        r7=winners.d_rank.eq(7).sum(),
                    )
                )
        for tag, mask in dict(
            same=field.top_cond & field.best_market,
            different=field.top_cond & ~field.best_market,
        ).items():
            t = field[mask]
            if len(t):
                comps.append(
                    dict(
                        source=src,
                        label=tag,
                        miss=t.miss.sum(),
                        **summary(t, True),
                        **compare(t, field[field.best_market]),
                    )
                )
    for rule in rules + ["extra_only", "union", "overlap_main", "overlap_new"]:
        flag = {
            "extra_only": extra & ~overlap,
            "union": primary | (extra & ~overlap),
            "overlap_main": primary & x.race_id.isin(x.loc[extra, "race_id"]),
            "overlap_new": extra & overlap,
        }.get(rule, f.get(rule))
        t = x[flag]
        assert t.race_id.is_unique
        for src, g in t.groupby("source"):
            for tag, h in dict(
                all=g,
                market5=g[g.fav5],
                lower=g[~g.fav5],
                maiden=g[g.class_name.eq("未勝利")],
                debut=g[g.class_name.eq("新馬")],
                upper=g[~g.class_name.isin(["未勝利", "新馬"])],
                rank4=g[g.d_rank.eq(4)],
                rank5=g[g.d_rank.eq(5)],
                rank67=g[g.d_rank.ge(6)],
                best=g[g.top_cond & g.best_market],
                weak=g[g.ev.lt(1)],
                value=g[g.ev.ge(1)],
            ).items():
                for per, v in periods(h):
                    if not len(v) or per not in ["all", "early", "later"]:
                        continue
                    subs.append(
                        dict(
                            source=src,
                            rule=rule,
                            tag=tag,
                            period=per,
                            **summary(v, True),
                            miss=v.miss.sum(),
                            expected_miss=v.upset.sum(),
                            expected_hits=v.joint.sum(),
                            expected_on_actual=v.loc[v.miss.eq(1), "share"].sum(),
                            quote=v.quote.mean(),
                        )
                    )
    for label, p, c in [
        ("D", "base", "rest"),
        ("stage1", "upset", "rest"),
        ("stage2", "base", "share"),
        ("both", "upset", "share"),
    ]:
        ev = x[p] * x[c] * x.low
        for rule, mask in {
            "disagree.value": ref
            & x[p].ge(0.30)
            & x.agree3.lt(3)
            & x.market_rank.le(7)
            & ev.ge(1),
            "debut.price": ref & x.class_name.eq("新馬") & x.fav5 & ev.ge(0.8),
        }.items():
            flag = pick(x, mask, c)
            if label == "both":
                assert flag.equals(f[rule])
            for src, g in x[flag].groupby("source"):
                for per, v in periods(g):
                    if len(v) and per in ["all", "early", "later"]:
                        review.append(
                            dict(
                                source=src,
                                rule=rule,
                                model=label,
                                period=per,
                                **summary(v, True),
                            )
                        )
    for name, mask, bound in [
        ("debut", ref & x.class_name.eq("新馬") & x.fav5, 0.8),
        ("disagree", ref & x.upset.ge(0.30) & x.agree3.lt(3) & x.market_rank.le(7), 1),
    ]:
        for ev in [
            0,
            bound - 0.1,
            bound - 0.05,
            bound,
            bound + 0.05,
            bound + 0.1,
            bound + 0.2,
        ]:
            v = x[pick(x, mask & x.ev.ge(ev), "share") & x.source.eq("JRDB")]
            sens.append(dict(rule=name, threshold=ev, **summary(v, True)))
    w = x[ref].copy()
    ledger = pd.DataFrame(
        dict(
            日付=w.race_date,
            レースID=w.race_id,
            オッズ出所=w.source,
            判断時刻JST=pd.to_timedelta((w.decision * 60).round().astype(int), unit="s")
            .astype(str)
            .str[7:],
            クラス=w.class_name,
            馬番=w.horse_number,
            馬名=w.name,
            馬ID=w.horse_id,
            D順位=w.d_rank,
            D勝率=w.d_p,
            市場順位=w.market_rank,
            市場支持率=w.market,
            時点単勝=w.low,
            上位三頭一致数=w.agree3,
            上位敗戦元確率=w.base,
            上位敗戦予測=w.upset,
            条件付き元勝率=w.rest,
            条件付き勝率=w.share,
            二段階勝率=w.joint,
            予測回収倍率=w.ev,
            条件付き首位=w.top_cond,
            上位外市場首位=w.best_market,
            **{k: f.loc[w.index, k] for k in rules},
            上位敗戦実績=w.miss,
            的中=w.win,
            返還=w.refund,
            払戻円=w.paid,
            収支円=w.paid - 100,
        )
    )
    write("candidates-ja", ledger)
    for rule in rules[:3]:
        write(rule + "-ja", ledger[ledger[rule]])
    for k, t in dict(
        groups=subs, matched=comps, ablation=review, sensitivity=sens, flow=race_stats
    ).items():
        write(k, t)
    save("audit", [Path(__file__), OUT / "result.json", *files])


if __name__ == "__main__":
    main()
