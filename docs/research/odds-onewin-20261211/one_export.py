"""Japanese ledgers. Horse names read only after the bets are settled."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from one_audit import selections
from one_history import OLD, OUT, check, s, save


def names(x):
    names = {}
    pins = s.eh.read(s.OUT / "receipts.json")["days"]
    days = set(x.race_date)
    for day, raw, _ in s.eh.members():
        if day not in days:
            continue
        assert hashlib.sha256(raw).hexdigest() == pins[day]["sha"]
        for b in raw.splitlines():
            if len(b) < 316 or not b[8:10].isdigit():
                continue
            rid = s.eh.race_id_from_key(b[:8].decode("ascii"), file_year=int(day[:4]))
            if rid:
                names[(rid, int(b[8:10]))] = (
                    b[26:62].decode("cp932", errors="replace").strip()
                )
    return [names.get((race, no)) for race, no in zip(x.race_id, x.horse_number)]


def main():
    check(OUT / "audit.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    m, h = selections(x)
    jr = x.source.eq("JRDB")
    files = []

    def write(k, v):
        path = OUT / (k + "-ja.csv")
        v.round({k: 10 for k in v.select_dtypes(include="number")}).to_csv(
            path, index=False, encoding="utf-8-sig"
        )
        files.append(path)

    data = pd.DataFrame(
        dict(
            日付=x.race_date,
            レースID=x.race_id,
            オッズ出所=x.source,
            判断時刻JST=pd.to_timedelta(x.decision, unit="m").astype(str).str[7:],
            馬番=x.horse_number,
            馬ID=x.horse_id,
            芝ダ=x.track_code.map({1: "芝", 2: "ダート"}),
            距離m=x.distance,
            年齢=x.age,
            D順位=x.d_rank,
            D勝率=x.d_p,
            時点単勝=x.low,
            市場支持率=x.market,
            モデル平均勝率=x["mean"],
            平均勝率掛ける単勝=x.consensus_ev,
            勝ち上がり種別=np.select(
                [x.broke, x.debut_win.eq(1)], ["未勝利", "新馬"], default="記録なし"
            ),
            勝ち上がり日=x.win_day,
            勝ち上がりまでの走数=x.attempt,
            勝利秒差=x.win_margin,
            勝利時先行=x.win_front,
            勝利時上がり相対順位=x.win_kick,
            勝利時相手次走確認数=x.win_observed,
            勝利時相手次走勝数=x.win_winners,
            同級経験数=x.n_one,
            直近同級日=x.l_day,
            直近同級成績利用日=x.l_known,
            直近同級着順=x.l_finish,
            直近同級着差秒=x.l_gap,
            直近同級展開不利推定=x.l_hard,
            直近同級着順以上候補=x.l_credit,
            同級相手次走確認数=x.l_observed,
            同級相手次走勝数=x.l_winners,
            前回同級相手上位IDM=x.l_top,
            今回相手上位IDM=x.opp_top,
            上位弱化幅=x.ease,
            全体弱化幅=x.ease_mean,
            基本版勝率=x.base,
            履歴追加勝率=x.full,
            勝率変化=x.delta,
            先行耐性上位=x.pressure,
            展開総合値=x.stress,
            総合選択値=x.mix,
            過去走あり=x.history_ok,
            旧案レース除外=x.skip,
            旧案購入馬=x.old1072,
            分析対象104=x.focus,
            対応比較=m["matched"],
            先行80案=m["A"],
            先行芝案=m["B"],
            弱化芝案=m["C"],
            三案併用=m["ABC"],
            先行70案=m["wide"],
            拡張併用=m["union"],
        )
    )
    write("decisions", data)
    y = data.assign(
        馬名=names(x),
        実際序盤=x.early,
        最終通過=x.final_corner,
        確定単勝=x.final,
        三着内=x.placed,
        的中=x.win,
        返還=x.refund,
        払戻円=x.paid,
        収支円=x.paid - 100,
    )
    print("names missing", y.馬名.isna().sum())
    for k, n, hits, pay in [
        ("old104", 104, 12, 20920),
        ("wide", 195, 36, 29090),
        ("ABC", 346, 45, 41890),
        ("union", 393, 56, 50770),
    ]:
        v = y[jr & m[k]]
        assert v.レースID.is_unique and (len(v), v.的中.sum(), v.払戻円.sum()) == (
            n,
            hits,
            pay,
        )
        if k != "old104":
            assert not v.旧案レース除外.any()
        write(str(n), v)
    write(
        "matched",
        y.loc[h.control].assign(比較元レースID=y.loc[h.subject, "レースID"].to_numpy()),
    )
    write("official", y[~jr & (m["union"] | m["ABC"] | x.focus)])
    old = pd.read_csv(OLD / "1072-ja.csv", dtype={"レースID": str, "馬ID": str})
    fields = "日付 レースID オッズ出所 判断時刻JST 馬番 馬ID D順位 D勝率 時点単勝 市場支持率 モデル平均勝率 平均勝率掛ける単勝 確定単勝 的中 返還 払戻円 収支円".split()
    for name, n in [("wide", 1267), ("union", 1465)]:
        v = pd.concat(
            [
                old[fields].assign(区分="旧1072"),
                y.loc[jr & m[name], fields].assign(区分="追加"),
            ]
        ).sort_values(["日付", "レースID"])
        assert len(v) == n and v.レースID.is_unique
        write(str(n), v)
    save("export", [Path(__file__), OUT / "audit.json", *files])


if __name__ == "__main__":
    main()
