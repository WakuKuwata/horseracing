"""Replay frozen policies and matched alternatives, and score the joint system."""

from pathlib import Path

import numpy as np
import pandas as pd
from transfer_fit import OUT, PREV, check, key, save


def load():
    check(OUT / "selection.json")
    x = pd.read_parquet(OUT / "choice.parquet")
    marks = pd.read_parquet(OUT / "flags.parquet")
    assert x[key].equals(marks[key])
    x = x.merge(pd.read_parquet(OUT / "labels.parquet"), on=key, validate="1:1").merge(
        pd.read_parquet(
            PREV / "replay.parquet", columns=key + ["win", "paid", "refund"]
        ),
        on=key,
        validate="1:1",
    )
    assert x[key].equals(marks[key]) and x.groupby("race_id").win.sum().eq(1).all()
    x["event"] = x.f_state.isin([1, 2])
    x["fav_wins"] = x.f_state.eq(0)
    x["fast"] = x.likely.le(1)
    return x, marks.drop(columns=key)


def periods(u):
    yield "all", u
    yield "early", u[u.year.le(2023)]
    yield "later", u[u.year.ge(2024)]
    for yr, a in u.groupby("year"):
        yield str(yr), a


def bootstrap(a, values):
    d = values.groupby(a.race_date).agg(["sum", "size"])
    n = len(d)
    if n < 4:
        return None, None
    w = np.random.default_rng(1211).multinomial(n, np.full(n, 1 / n), 10000)
    return np.quantile((w @ d["sum"].values) / (w @ d["size"].values), [0.025, 0.975])


def stats(a, interval=False):
    if not len(a):
        return dict(n=0, hits=0, net=0)
    d = (a.paid - 100).groupby(a.race_date).sum()
    lo, hi = bootstrap(a, a.paid) if interval else (None, None)
    return dict(
        n=len(a),
        hits=int(a.win.sum()),
        roi=a.paid.mean(),
        hit=a.win.mean(),
        net=int(d.sum()),
        days=len(d),
        red=int(d.lt(0).sum()),
        zero=(a.paid.sum() - a.paid.max()) / len(a),
        omit=int(d.sum() - d.max()),
        lo=lo,
        hi=hi,
        events=int(a.event.sum()),
        event_hits=int((a.event & a.win).sum()),
        spent=int(a.f_state.eq(2).sum()),
        duel=int(a.f_duel.sum()),
        f_wins=int(a.fav_wins.sum()),
        unknown=int(a.f_state.lt(0).sum()),
        return_ev=a.d_ev.mean(),
        refunds=int(a.refund.sum()),
    )


def scores(x, flags):
    rows = []
    paired = []
    daily = []
    ids = {k: x[m] for k, m in flags.items()}
    for src in ["JRDB", "JRA"]:
        for pool in ["fresh", "old", "full"]:
            for k, b in ids.items():
                a = b[b.source.eq(src)]
                if pool != "full":
                    a = a[a.fresh.eq(pool == "fresh")]
                if not len(a):
                    rows.append(
                        dict(source=src, pool=pool, period="all", rule=k, **stats(a))
                    )
                    continue
                for per, z in periods(a):
                    if per not in ["early", "later", "all"] and (
                        pool != "fresh" or "_same_" in k
                    ):
                        continue
                    if not len(z):
                        continue
                    rows.append(
                        dict(
                            source=src,
                            pool=pool,
                            period=per,
                            rule=k,
                            **stats(
                                z,
                                k
                                in [
                                    "selected",
                                    "primary",
                                    "shift",
                                    "all",
                                    "duel",
                                    "behind",
                                    "strong",
                                    "middle",
                                    "pressure",
                                ],
                            ),
                        )
                    )
                if k in [
                    "primary",
                    "selected",
                    "shift",
                    "all",
                    "duel",
                    "behind",
                    "pressure",
                ]:
                    if pool == "fresh":
                        for date, g in a.groupby("race_date"):
                            daily.append(
                                dict(source=src, rule=k, date=date, **stats(g))
                            )
                    for alt in ["market", "d_p", "normal", "plain"]:
                        y = (
                            ids[k + "_same_" + alt]
                            .set_index("race_id")
                            .loc[a.race_id]
                            .reset_index()
                        )
                        assert np.array_equal(y.decision, a.decision)
                        diff = a.paid - y.paid.to_numpy()
                        lo, hi = bootstrap(a, diff)
                        paired.append(
                            dict(
                                source=src,
                                pool=pool,
                                rule=k,
                                alt=alt,
                                n=len(a),
                                same=int((a.horse_id == y.horse_id.to_numpy()).sum()),
                                roi=a.paid.mean(),
                                ref=y.paid.mean(),
                                delta=diff.mean(),
                                lo=lo,
                                hi=hi,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "matched.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "daily.csv", index=False)
    df = pd.DataFrame(rows)
    print(
        df[
            (df.source == "JRDB")
            & (df.pool == "fresh")
            & (df.period == "all")
            & ~df.rule.str.contains("same|favorite")
        ]["rule n hits roi net zero events event_hits".split()]
        .round(2)
        .to_string(index=False)
    )


def export(x, flags):
    out = x.copy()
    out["decision"] = pd.to_timedelta(out.decision, unit="m").astype(str).str[7:15]
    out["reason"] = out.f_state.map(
        {
            -1: "欠測",
            0: "勝利",
            1: "位置後退で敗戦",
            2: "競りと失速で敗戦",
            3: "その他の敗戦",
        }
    )
    names = "source race_date race_id decision track_code distance class_name f_horse_number f_low f_d_rank f_recent_pos f_rival_fast f_matched f_clash f_drain p_hold p_lost p_spent p_other risk horse_number horse_id isfav low market_rank d_rank d_p d_ev likely drain normal behind duel conditional delta change adverse combined plain joint_win".split()
    ja = "出典 開催日 レースID 判断時刻 馬場 距離 クラス 人気馬番 人気単勝 人気D順位 人気近走相対位置 先行型相手数 速度の近い相手数 競り予測 人気失速予測 人気勝率 後退敗戦予測 消耗敗戦予測 その他敗戦予測 対象敗戦予測 馬番 馬ID 人気馬 単勝 人気順 D順位 D勝率 D表示率 予測位置 失速予測 通常敗戦時勝率 後退敗戦時勝率 消耗敗戦時勝率 対象敗戦時勝率 勝機差 勝率変化 同時確率 統合勝率 敗因不問相手内勝率 木モデル勝率".split()
    out["likely"] = out.likely.map(
        dict(enumerate(["逃げ", "先行", "好位", "中団", "後方"]))
    )
    out["track_code"] = out.track_code.map({1: "芝", 2: "ダート"})
    for c in "f_recent_pos f_clash f_drain p_hold p_lost p_spent p_other risk d_p d_ev drain normal behind duel conditional delta change adverse combined plain joint_win".split():
        out[c] = (100 * out[c]).round(4)
    u = out[names].rename(columns=dict(zip(names, ja, strict=True)))
    for k, label in dict(
        primary="主案",
        selected="前半選択",
        shift="上積み",
        behind="後退重視",
        duel="消耗重視",
        pressure="高リスク",
        strong="上位",
        middle="中位",
        all="全レース相手",
        primary_same_market="主案市場対照",
        primary_same_d_p="主案D対照",
    ).items():
        u[label] = flags[k]
    u["新規"] = x.fresh
    u.to_csv(OUT / "pregame-ja.csv.gz", index=False, encoding="utf-8-sig")
    for k, label in dict(
        reason="人気馬結果",
        f_back="人気位置後退",
        f_duel="人気先行争い",
        f_fade="人気失速",
        win="的中",
        paid="払戻円",
        refund="返還",
    ).items():
        u[label] = out[k]
    v = u[x.fresh].sort_values(["開催日", "レースID", "馬番"])
    v.to_csv(OUT / "fresh-ja.csv", index=False, encoding="utf-8-sig")
    v[
        v["全レース相手"] | v["主案"] | v["前半選択"] | v["消耗重視"] | v["後退重視"]
    ].to_csv(OUT / "picks-ja.csv", index=False, encoding="utf-8-sig")


def main():
    x, flags = load()
    export(x, flags)
    scores(x, flags)
    save(
        "score",
        [
            Path(__file__),
            OUT / "selection.json",
            *[
                OUT / n
                for n in [
                    "scores.csv",
                    "matched.csv",
                    "daily.csv",
                    "pregame-ja.csv.gz",
                    "fresh-ja.csv",
                    "picks-ja.csv",
                ]
            ],
        ],
    )


if __name__ == "__main__":
    main()
