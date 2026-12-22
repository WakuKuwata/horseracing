"""Post-hoc breakdowns of Q078, kept separate from the 100 registered tests."""

from evaluate import s, write
from learn import KEY, OUT, folder
from dual_profiles import measure
import pandas as pd


def main():
    x = pd.read_parquet(OUT / "audit.parquet")
    common = (
        x.free
        & x.valid
        & x.market_rank.le(5)
        & x.distance.le(1400)
        & x.D_rank.between(4, 7)
    )
    eligible = common & x.onlead.ge(0.05) & x.second.ge(0.1)
    both = x.both_n.ge(1)
    v = x[eligible & both].sort_values(
        ["front_paths", "horse_number"], ascending=[False, True]
    )
    assert x.Q078.equals(pd.Series(x.index.isin(v.drop_duplicates("race_id").index)))
    f = {f"rank{i}": eligible & both & x.D_rank.eq(i) for i in range(4, 8)}
    four = common & x.D_rank.eq(4)
    f.update(
        winner4=x.Q078 & x.D_rank.eq(4),
        missed4=f["rank4"] & ~x.Q078,
        nohistory4=eligible & four & ~both,
        wonboth4=f["rank4"] & x.both_success.gt(0),
        no_double_win4=f["rank4"] & ~x.both_success.gt(0),
        short_all4=four,
        positions4=eligible & four,
        history4=four & both,
        no_both4=four & ~both,
        added29=four & both & ~eligible,
        only1=four & x.head_win_n.gt(0) & x.secwin_n.eq(0),
        only2=four & x.head_win_n.eq(0) & x.secwin_n.gt(0),
        neither=four & x.head_win_n.eq(0) & x.secwin_n.eq(0),
        main4=f["rank4"] & x.first_win.ge(0.12) & x.secwin.ge(0.12),
        Q078=x.Q078,
        Q058=x.Q058,
        Q096=x.Q096,
    )
    for threshold, b in [
        (0.03, 0.10),
        (0.07, 0.10),
        (0.05, 0.08),
        (0.05, 0.12),
        (0.05, 0.15),
    ]:
        f[f"four_{threshold}_{b}"] = (
            four & both & x.onlead.ge(threshold) & x.second.ge(b)
        )
    z = pd.DataFrame(f)
    assert not z[~x.free].any().any() and z.groupby(x.race_id).sum().max().max() == 1
    origin = pd.read_parquet(
        folder("stretch") / "history.parquet", columns=KEY + ["gap", "fight", "surge"]
    )
    x = x.merge(origin, how="left", on=KEY, validate="1:1")
    x["A_high"] = x.existing
    rows = []
    stats = []
    diag = []
    for src, j in x.groupby("source"):
        for tname, t in [
            ("all", j),
            ("early", j[j.year < 2024]),
            ("late", j[j.year >= 2024]),
            ("skipped", j[j.skipped]),
        ] + list(j.groupby("year")):
            if t.empty:
                continue
            if tname in ("all", "early", "late"):
                a = s.groups(t, z.loc[t.index], ci=src == "JRDB" and tname != "early")
                stats.append(
                    a.rename_axis("rule").reset_index().assign(source=src, period=tname)
                )
            for k in z:
                p = t[z.loc[t.index, k]]
                if len(p):
                    rows.append(dict(source=src, period=tname, rule=k, **measure(p)))
        for name, a in [
            ("free", j[j.free]),
            ("Q078", j[j.Q078]),
            ("rank4", j[z.loc[j.index, "rank4"]]),
            ("history4", j[z.loc[j.index, "history4"]]),
            ("Q096", j[j.Q096]),
        ]:
            b = a[a.s4.eq(2)]
            for k, label in dict(
                fight=b.fight,
                entered=b.gap.le(0.2).where(b.fight.eq(1)),
                held_back=b.y_relax,
                passed=b.y_takeover,
                protected=b.y_defend,
                passed_and_protected=b.y_sweep2,
                position3=b.s3,
                fast=b.rank_end.le(3).where(b.rank_end.notna()),
                peers=b.y_peers,
                late=b.year.ge(2024),
                surge=b.y_controlled,
            ).items():
                for level, p in b.groupby(label):
                    diag.append(
                        dict(
                            source=src,
                            rule=name,
                            group=k,
                            level=level,
                            n=len(p),
                            hits=p.win.sum(),
                            passed=p.y_takeover.sum(),
                            defended=p.y_defend.sum(),
                            paid=p.paid.sum(),
                            expected=p.secwin.sum(),
                        )
                    )
    write(pd.DataFrame(diag), "second.csv")
    write(pd.DataFrame(rows), "explore.csv")
    write(pd.concat(stats, ignore_index=True), "stress.csv")
    cols = (
        KEY
        + "name source decision distance year D_rank D_win D_ev A_ev mean_ev market_rank low onlead second first_win secwin front_paths dual_total relax controlled takeover defend both_n head_win_n head_win_rate secwin_n secwin_rate Q078 Q058 Q096 skipped win paid s3 s4 rank_end gap fight surge y_peers y_takeover y_defend y_press2 y_controlled y_sit_out".split()
    )
    write(
        x.loc[z.history4 | x.Q078 | x.Q058, cols].assign(
            rank4=z.rank4, history4=z.history4
        ),
        "details.csv",
    )

    a = x[z.history4].copy()
    assert a.race_id.is_unique and not set(a.race_id) & set(x[x.existing].race_id)
    assert a.groupby("source").paid.agg(["size", "sum"]).to_dict("index") == {
        "JRDB": {"size": 171, "sum": 22470},
        "JRA": {"size": 8, "sum": 0},
    }
    table = pd.DataFrame(
        dict(
            源泉=a.source,
            開催日=a.race_date,
            レースID=a.race_id,
            馬番=a.horse_number,
            馬名=a.name,
            距離m=a.distance,
            判断時点JST分=a.decision,
            単勝オッズ=a.low,
            人気=a.market_rank,
            D順位=a.D_rank,
            D勝率=a.D_win,
            過去先頭回数=a.head_win_n,
            過去先頭時勝率=a.head_win_rate,
            過去2番手回数=a.secwin_n,
            過去2番手時勝率=a.secwin_rate,
            先頭確率=a.onlead,
            先頭時勝率=a.first_win,
            番手確率=a.second,
            番手時勝率=a.secwin,
            予測総合勝率=a.dual_total,
            先頭を交わす確率=a.takeover,
            後続を抑える確率=a.defend,
            位置確率の下限を満たす=z.rank4.loc[a.index],
            実3角=a.s3,
            実4角=a.s4,
            前半競り合い=a.fight,
            前半先頭差秒=a.gap,
            上がり順位=a.rank_end,
            先頭に先着=a.y_takeover,
            後続全馬に先着=a.y_defend,
            的中=a.win,
            払戻円=a.paid,
        )
    )
    for source, rows in table.groupby("源泉"):
        write(rows.sort_values(["開催日", "レースID"]), f"{source}-history4.csv")


if __name__ == "__main__":
    main()
