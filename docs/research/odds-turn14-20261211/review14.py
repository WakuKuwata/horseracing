"""Diagnostic variants chosen after inspecting the grid. Do not treat as selected."""

import pandas as pd
from turn import OUT
from settle import write, s
from explain import derive, stats


def main():
    x = derive(pd.read_parquet(OUT / "audit.parquet"))
    x["A_high"] = x.existing
    x["value"] = x.low * x.turn_total
    mask = (
        x.free
        & x.valid
        & x.distance.eq(1400)
        & x.D_rank.between(4, 7)
        & x.market_rank.le(7)
    )

    def pick(m):
        ids = (
            x[mask & m]
            .sort_values(["turn_path", "horse_number"], ascending=[False, True])
            .drop_duplicates("race_id")
            .index
        )
        return pd.Series(x.index.isin(ids))

    assert pick(x.keep.ge(0.20) & x.value.ge(1)).equals(x.T079)
    combo = x.T079 | x.T028 | x.T037
    sets = {
        "T079": x.T079,
        "T028": x.T028,
        "T037": x.T037,
        "expanded": combo,
        "no_maiden": x.T079 & x.class_name.ne("未勝利"),
        "no_debut": x.T079 & x.class_name.ne("新馬"),
        "one_and_up": x.T079 & ~x.class_name.isin(["未勝利", "新馬"]),
        "top5": x.T079 & x.market_rank.le(5),
        "six_seven": x.T079 & x.market_rank.ge(6),
        "any_odds": pick(x.keep.ge(0.2)),
        "no_position": pick(x.value.ge(1)),
        "previous": pick(x.keep.ge(0.2) & (x.low * x.dual_total >= 1)),
        "D": pick(x.keep.ge(0.2) & x.D_ev.ge(1)),
    }
    for k, v in [(0.15, 1), (0.25, 1), (0.2, 0.9), (0.2, 1.1)]:
        sets[f"position{k}_value{v}"] = pick(x.keep.ge(k) & x.value.ge(v))
    z = pd.DataFrame(sets)
    assert (
        not z.loc[~x.free].any().any() and z.groupby(x.race_id).sum().max().max() == 1
    )
    rows = []
    records = []
    for src, t in x.groupby("source"):
        for name, u in [
            ("all", t),
            ("early", t[t.year.lt(2024)]),
            ("late", t[t.year.ge(2024)]),
        ] + list(t.groupby("year")):
            if u.empty:
                continue
            f = z.loc[u.index]
            if name in ["all", "late", "early"]:
                metrics = s.groups(u, f, ci=src == "JRDB" and name != "early")
                rows.append(
                    metrics.rename_axis("rule")
                    .reset_index()
                    .assign(source=src, period=name)
                )
            for rule, m in f.items():
                v = u[m]
                if not v.empty:
                    records.append(
                        dict(
                            source=src,
                            period=name,
                            rule=rule,
                            field="all",
                            level="all",
                            **stats(v),
                        )
                    )
                if rule in ["T079", "T028", "T037"] and name in [
                    "all",
                    "early",
                    "late",
                ]:
                    for field in [
                        "D_rank",
                        "market_rank",
                        "class_name",
                        "track_code",
                        "record",
                        "venue",
                        "path",
                        "hold",
                        "history",
                        "fight_side",
                    ]:
                        for level, a in v.groupby(field, observed=True):
                            records.append(
                                dict(
                                    source=src,
                                    period=name,
                                    rule=rule,
                                    field=field,
                                    level=level,
                                    **stats(a),
                                )
                            )
    write(pd.concat(rows, ignore_index=True), "post.csv")
    write(pd.DataFrame(records), "breakdown.csv")
    t = x[combo].copy()
    t["rule"] = t[["T079", "T028", "T037"]].idxmax(axis=1)
    assert not set(t.race_id) & set(x[x.existing].race_id)
    a = pd.DataFrame(
        dict(
            条件=t.rule,
            出所=t.source,
            開催日=t.race_date,
            レースID=t.race_id,
            馬番=t.horse_number,
            馬名=t.name,
            クラス=t.class_name,
            距離=t.distance,
            判断時点JST分=t.decision,
            単勝=t.low,
            人気=t.market_rank,
            D順位=t.D_rank,
            D勝率=t.D_win,
            A倍率=t.A_ev,
            D倍率=t.D_ev,
            平均倍率=t.mean_ev,
            先頭経験=t.head_win_n,
            番手経験=t.secwin_n,
            維持経験=t.held_n,
            前半先行確率=t.rapid,
            位置維持確率=t.keep,
            維持時勝率=t.reach_win,
            その他勝率=t.other_win,
            総合勝率=t.turn_total,
            総合勝率と時点単勝の積=t.value,
            実3角=t.s3,
            実4角=t.s4,
            維持実績=t.y_keep,
            上がり順位=t.rank_end,
            的中=t.win,
            払戻円=t.paid,
        )
    )
    for src, v in a.groupby("出所"):
        write(v.sort_values(["開催日", "レースID"]), f"{src}-expanded.csv")
        write(
            v[v.条件.eq("T079")].sort_values(["開催日", "レースID"]), f"{src}-T079.csv"
        )


if __name__ == "__main__":
    main()
