"""Independent replay, robustness, and Japanese decision records."""

from pathlib import Path

import numpy as np
import pandas as pd
from racesim_fit import KEY, OUT, check, store
from racesim_repeat import choose
from racesim_score import ci, load, periods, stats


def contrast(v, old):
    a = old.set_index("race_id").loc[v.race_id]
    assert np.array_equal(a.decision, v.decision)
    diff = v.paid - a.paid.to_numpy()
    lo, hi = ci(v, diff)
    return dict(
        original=a.paid.mean(),
        original_hits=int(a.win.sum()),
        same=(a.horse_id.to_numpy() == v.horse_id).sum(),
        delta=diff.mean(),
        delta_lo=lo,
        delta_hi=hi,
    )


def main():
    for k in ["fit", "simulation", "selection", "score", "repeat", "analysis"]:
        check(OUT / (k + ".json"))
    z, m = load()
    first = pd.read_parquet(OUT / "first-flags.parquet")
    assert first.selected.equals(m.selected)
    assert np.array_equal(m.selected, choose(z))
    assert (m.strict_market == (z.strict & z.fav)).all()
    assert (m.all_market == z.fav).all()
    assert not z[m.selected].race_id.duplicated().any()
    assert set(z[m.selected].race_id) <= set(z[m.original].race_id)
    seeds = pd.read_parquet(OUT / "replicas.parquet")
    assert seeds[KEY].equals(z[KEY])
    pools = pd.read_parquet(OUT / "pooled.parquet")
    q = z[KEY].merge(pools, on=KEY, how="left", validate="1:1")
    out = []

    def write(k, rows):
        p = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(p, index=False, encoding="utf-8-sig")
        out.append(p)

    rows = []
    a = seeds.drop(columns=KEY)
    votes = a[[k for k in a if k.startswith("seed")]].sum(1)
    for k, flag in a.items():
        for src, b in z[flag].groupby("source"):
            for per, v in periods(b):
                if not len(v) or per not in ["all", "early", "later"]:
                    continue
                rows.append(
                    dict(
                        source=src,
                        period=per,
                        rule=k,
                        overlap=int(m.selected.loc[v.index].sum()),
                        **stats(v, k in ["seed0", "pool8"]),
                        **contrast(v, z[m.original]),
                    )
                )
    write("stability", rows)
    angles = []
    extra = z.race_id.isin(z[m.selected].race_id)
    pool = z.race_id.isin(z[a.pool8].race_id)
    for src in ["JRDB", "JRA"]:
        for k, mask in dict(
            first=m.selected,
            previous=m.original,
            previous_same=m.original & extra,
            skipped=m.original & ~extra,
            changed=m.selected & ~m.original,
            pooled=a.pool8,
            pooled_same=m.original & pool,
            pooled_skip=m.original & ~pool,
            top=m.selected & z.d_rank.le(3),
            middle=m.selected & z.d_rank.between(4, 7),
            tail=m.selected & z.d_rank.ge(8),
            low=m.selected & z.transfer.le(0.001),
            high=m.selected & z.transfer.gt(0.001),
            f_hit=m.selected & z.fav_win,
            f_bad=m.selected & z.fav_event.eq(1),
            f_other=m.selected & z.fav_event.eq(0) & ~z.fav_win,
            short=m.selected & z.distance.le(1400),
            long=m.selected & z.distance.gt(1400),
            turf=m.selected & z.track_code.eq(1),
            dirt=m.selected & z.track_code.eq(2),
            both=m.selected & z.both,
            stable=m.selected & votes.ge(6),
            unsteady=m.selected & votes.lt(6),
        ).items():
            g = z[mask & z.source.eq(src)]
            for per, v in periods(g):
                if len(v) and (
                    per in ["all", "early", "later"] or k in ["first", "pooled"]
                ):
                    angles.append(
                        dict(
                            source=src,
                            period=per,
                            rule=k,
                            avg_transfer=v.transfer.mean(),
                            avg_change=v.change.mean(),
                            avg_loss=v.fav_loss.mean(),
                            **stats(v, k in ["first", "previous", "pooled", "skipped"]),
                        )
                    )
    write("breakdown", angles)
    # Assess changes in total returns on the original race set, including skipped stakes.
    impacts = []
    for src in ["JRDB", "JRA"]:
        for label, masks in dict(first=m.selected, pooled=a.pool8).items():
            b = z[masks & z.source.eq(src)].set_index("race_id")
            for per, t in periods(z[m.original & z.source.eq(src)]):
                if not len(t) or per not in ["all", "later", "early"]:
                    continue
                v = b.reindex(t.race_id)
                difference = (v.paid - 100).fillna(0).to_numpy() - (t.paid - 100)
                lo, hi = ci(t, difference)
                impacts.append(
                    dict(
                        source=src,
                        period=per,
                        rule=label,
                        n=len(t),
                        net_change=difference.sum(),
                        avg=difference.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    write("impact", impacts)
    labels = dict(
        source="出典",
        race_date="開催日",
        race_id="レースID",
        decision="判断時刻",
        distance="距離",
        track_code="馬場",
        class_name="クラス",
        horse_number="馬番",
        horse_id="馬ID",
        low="単勝",
        market_rank="市場順位",
        d_rank="D順位",
        fav_horse_number="市場首位",
        dtop_horse_number="D首位",
        strict="市場単独で首位不一致",
        role_runs="位置記録数",
        d_p="D勝率",
        d_ev="D表示率",
        recent_pos="直近相対位置",
        wish="希望平均順位",
        place="実現予測平均順位",
        wish_front="前3頭希望率",
        front="前3頭実現率",
        displaced="前3頭を希望し後退",
        awarded="前3頭を希望せず浮上",
        crowded="前3頭に4頭以上希望",
        contest="先行争い予測",
        duel="競り参加率",
        fatigue="失速予測",
        burn="競りかつ失速",
        slot_cost="位置調整による失速率差",
        fight_cost="競りによる失速率差",
        free="独立想定勝率",
        held="位置調整後勝率",
        sim="同時予測勝率",
        slot_gain="位置調整による勝率差",
        fight_gain="競りによる勝率差",
        change="合計勝率差",
        fav_loss="市場首位対象敗戦予測",
        prior_risk="前回対象敗戦予測",
        prior_delta="前回勝機差",
        if_bad="対象敗戦時勝率",
        if_normal="他の敗戦時勝率",
        transfer="勝機差",
        n_bad="後退または消耗試行数",
        n_normal="その他試行数",
    )
    x = z[list(labels)].copy()
    x["decision"] = pd.to_timedelta(x.decision, unit="m").astype(str).str[7:15]
    x["track_code"] = x.track_code.map({1: "芝", 2: "ダート"})
    for col in list(labels)[list(labels).index("d_p") :]:
        if col not in ["wish", "place", "n_bad", "n_normal"]:
            x[col] = (x[col] * 100).round(5)
    x = x.rename(columns=labels)
    x["旧案"] = m.original
    x["主案"] = m.primary
    x["前半選択"] = m.selected
    x["同一馬選択回数"] = votes
    x["統合再計算"] = a.pool8
    for col, l in dict(
        transfer="統合勝機差", fav_loss="統合対象敗戦予測", if_bad="統合対象敗戦時勝率"
    ).items():
        x[l] = (q[col] * 100).round(5)
    for i, name in enumerate(["逃げ", "先行", "好位", "中団", "後方"]):
        x[name + "希望率"] = (100 * z["want" + str(i)]).round(4)
        x[name + "実現率"] = (100 * z["area" + str(i)]).round(4)
    x.to_csv(OUT / "forecast-ja.csv.gz", index=False, encoding="utf-8-sig")
    out.append(OUT / "forecast-ja.csv.gz")
    for k, label in dict(
        fav_event="市場首位対象敗戦実績",
        early="通過順位",
        actualduel="競り参加実績",
        fade="失速実績",
        win="的中",
        paid="払戻円",
        refund="返還",
    ).items():
        x[label] = z[k]
    write("disagree-ja", x[z.strict])
    write(
        "tickets-ja",
        x[m.selected | m.original | a.pool8 | m.primary].sort_values(
            ["開催日", "レースID", "馬番"]
        ),
    )
    store("review", [Path(__file__), OUT / "repeat.json", OUT / "analysis.json", *out])


if __name__ == "__main__":
    main()
