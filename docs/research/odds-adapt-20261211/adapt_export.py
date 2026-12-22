"""Export pre-race ledgers, rank-adjusted diagnostics and paired net differences."""

from pathlib import Path

import pandas as pd
from adapt_diagnose import masks
from adapt_history import OUT, check, save
from adapt_score import periods
from rider_score import ci


def rank_adjusted(x):
    rows = []
    floor = x.r_adj_floor.le(3)
    for name, high, y in [
        ("duel_keep", x.pressure, x.duel_keep),
        ("duel_win", x.pressure, x.duel_win),
        ("back_top", x.chase, x.back_top),
        ("back_win", x.chase, x.back_win),
        ("fast", floor, x.win.where(x.tempo.eq(0))),
        ("level", floor, x.win.where(x.tempo.eq(1))),
        ("slow", floor, x.win.where(x.tempo.eq(2))),
        ("two", x.two, x.win),
    ]:
        v = pd.DataFrame(dict(rank=x.d_rank, high=high, y=y.astype(float))).dropna()
        by_rank = v.groupby(["rank", "high"]).y.agg(["size", "mean"]).unstack()
        assert not by_rank.isna().any().any()
        weights = by_rank["size"].sum(axis=1) / len(v)
        for flag in [True, False]:
            g = v[v.high.eq(flag)]
            rows.append(
                dict(
                    metric=name,
                    high=flag,
                    n=len(g),
                    hits=int(g.y.sum()),
                    raw=g.y.mean(),
                    adjusted=weights.dot(by_rank["mean"][flag]),
                )
            )
    return pd.DataFrame(rows)


def paired(x, m):
    rows = []
    for k in ["A", "B"]:
        for per, g in periods(x[x.source.eq("JRDB") & ~x.excluded]):
            race = g.drop_duplicates("race_id")[["race_id", "race_date"]]

            def bets(tag):
                a = g[m[tag].loc[g.index]]
                assert a.race_id.is_unique
                return race.race_id.map(a.set_index("race_id").paid - 100).fillna(0)

            a, b = bets(k), bets(k + "plain")
            lo, hi = ci(race, a - b)
            rows.append(
                dict(
                    rule=k,
                    period=per,
                    races=len(race),
                    net=a.sum(),
                    base=b.sum(),
                    diff=(a - b).sum(),
                    per_race=(a - b).mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    return pd.DataFrame(rows)


def main():
    check(OUT / "diagnosis.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    r = pd.read_parquet(OUT / "flags.parquet")
    m = masks(x, r)
    jr = x.source.eq("JRDB")
    assert (
        x.loc[m["oldA"], "race_id"].is_unique and x.loc[m["oldB"], "race_id"].is_unique
    )
    assert not (x.excluded & (m["A"] | m["B"])).any()
    files = []

    def write(name, v):
        path = OUT / (name + ".csv")
        v.round(10).to_csv(path, index=False, encoding="utf-8-sig")
        files.append(path)

    data = pd.DataFrame(
        dict(
            日付=x.race_date,
            レースID=x.race_id,
            オッズ出所=x.source,
            判断時刻JST=pd.to_timedelta(x.decision, unit="m").astype(str).str[7:],
            馬番=x.horse_number,
            馬ID=x.horse_id,
            クラス=x.class_name,
            馬場=x.track_code.map({1: "芝", 2: "ダート"}),
            距離m=x.distance,
            D順位=x.d_rank,
            D勝率=x.d_p,
            市場順位=x.market_rank,
            市場支持率=x.market,
            時点単勝=x.low,
            モデル平均勝率=x["mean"],
            平均勝率掛ける単勝=x.consensus_ev,
            利用過去走数=x.pastN,
            先行争い経験=x.duel_n,
            先行争い上がり維持回数=x.duel_kept,
            想定より後方経験=x.back_n,
            後方からの勝数=x.back_wins,
            経験ペース種類=x.tempo_types,
            予想序盤相対位置=x.expected_pos,
            争った場合の末脚維持率=x.new_duel_keep,
            末脚維持順位=x.r_new_duel_keep,
            争った場合の勝率=x.new_duel_win,
            先行争い勝率順位=x.r_new_duel_win,
            後方時の三着内率=x.new_back_top,
            後方時の勝率=x.new_back_win,
            速い場合の勝率=x.adj_fast,
            標準の場合の勝率=x.adj_level,
            遅い場合の勝率=x.adj_slowpace,
            三展開の最低勝率順位=x.r_adj_floor,
            展開総合値=x.stress,
            旧案購入馬=m["old"],
            除外レース=x.excluded,
            先行争い案候補=m["Aall"],
            最低勝率案候補=m["Ball"],
            先行争い案=m["A"],
            最低勝率案=m["B"],
        )
    )
    assert not data.馬場.isna().any()
    write("decisions-ja", data)
    realized = data.assign(
        実際のペース=x.tempo.map({0: "速い", 1: "標準", 2: "遅い"}),
        先行争いに参加=x.duelled,
        実際に末脚維持=x.duel_keep,
        想定より後方=x.late_start,
        確定単勝=x.final,
        的中=x.win,
        返還=x.refund,
        払戻円=x.paid,
        収支円=x.paid - 100,
    )
    for k, n, h, p in [
        ("A", 287, 20, 37900),
        ("B", 415, 38, 45220),
        ("oldA", 1072, 236, 144340),
        ("oldB", 1200, 254, 151660),
    ]:
        v = realized[jr & m[k]]
        assert (len(v), v.的中.sum(), v.払戻円.sum()) == (n, h, p)
        write(str(n) + "-ja", v)
    write("official-ja", realized[~jr & (m["old"] | m["A"] | m["B"])])
    write("rank-adjusted", rank_adjusted(x[jr & x.target]))
    write("paired", paired(x, m))
    save("export", [Path(__file__), OUT / "diagnosis.json", *files])


if __name__ == "__main__":
    main()
