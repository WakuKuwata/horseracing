"""Japanese pre-race scores and separate settlement ledgers."""

from pathlib import Path

import pandas as pd
from bend_analysis import masks
from bend_raw import KEY, OUT, PREV, check, save


def main():
    check(OUT / "calibration.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    c = pd.read_parquet(OUT / "recalibrated.parquet")
    assert x[KEY].equals(c[KEY])
    m = masks(x)
    files = []

    def write(name, d):
        dest = OUT / (name + "-ja.csv")
        d.sort_values(["日付", "レースID", "馬番"]).to_csv(
            dest, encoding="utf-8-sig", index=False, float_format="%.12g"
        )
        files.append(dest)

    pre = pd.DataFrame(
        dict(
            日付=x.race_date,
            レースID=x.race_id,
            オッズ出所=x.source,
            判断時刻JST=pd.to_timedelta(x.decision, unit="m").astype(str).str[7:],
            馬番=x.horse_number,
            馬ID=x.horse_id,
            クラス=x.class_name,
            芝ダ=x.track_code.map({1: "芝", 2: "ダート"}),
            距離m=x.distance,
            D順位=x.d_rank,
            D勝率=x.d_p,
            市場順位=x.market_rank,
            市場支持率=x.market,
            時点単勝=x.low,
            モデル平均勝率=x["mean"],
            平均勝率掛ける単勝=x.consensus_ev,
            過去走数=x.n_history,
            過去4角記録数=x.reach_n,
            過去4角好位数=x.reach_hits,
            過去好位勝ち数=x.convert_hits,
            過去中盤進出機会=x.middle_n,
            過去中盤進出数=x.middle_hits,
            過去3角以降進出機会=x.sweep_n,
            過去3角以降進出数=x.sweep_hits,
            前半最速差02秒以内率=x.p_fast,
            前半速度順位=x.r_fast,
            序盤3番手以内率=x.p_start,
            中盤進出条件付率=x.p_middle,
            中盤進出順位=x.r_middle,
            三角四角進出条件付率=x.p_sweep,
            三角四角進出順位=x.r_sweep,
            三角好位率=x.p_three,
            好位維持条件付率=x.p_hold,
            三角後方から好位条件付率=x.p_jump,
            四角好位率=x.p_reach,
            四角好位率順位=x.r_reach,
            好位時勝率=x.p_convert,
            好位時勝率順位=x.r_convert,
            非好位時勝率=x.p_behind,
            好位かつ勝利確率=x.p_joint,
            好位かつ勝利順位=x.r_joint,
            推定総勝率=x.p_total,
            補正後四角好位率=c.reach_cal,
            補正後好位時勝率=c.convert_cal,
            補正後総勝率=c.total_cal,
            旧案購入馬=x.old1465,
            除外レース=x.skip,
            上級条件A=m["A"],
            ダート進出B=m["B"],
            上級先行C=m["C"],
            併用AB=m["AB"],
            併用ABC=m["ABC"],
        )
    )
    write("decisions", pre)
    y = pre.assign(
        馬名=x.name,
        通過1=x.s1,
        通過2=x.s2,
        三角=x.s3,
        四角=x.s4,
        実際の好位=x.reach,
        好位から勝利=x.joint,
        確定単勝=x.final,
        的中=x.win,
        返還=x.refund,
        払戻円=x.paid,
        収支円=x.paid - 100,
    )
    old = pd.read_csv(PREV / "1465-ja.csv", dtype={"レースID": str, "馬ID": str})
    fields = "日付 レースID オッズ出所 判断時刻JST 馬番 馬ID D順位 D勝率 時点単勝 市場支持率 モデル平均勝率 平均勝率掛ける単勝 確定単勝 的中 返還 払戻円 収支円".split()
    for k, n, h, pay in [
        ("A", 146, 16, 20040),
        ("B", 397, 31, 47720),
        ("C", 169, 18, 21710),
        ("AB", 524, 46, 66430),
        ("ABC", 552, 49, 69560),
    ]:
        v = y[x.source.eq("JRDB") & m[k]]
        assert (len(v), v.的中.sum(), v.払戻円.sum()) == (n, h, pay)
        assert v.レースID.is_unique and not v.レースID.isin(old.レースID).any()
        write(str(n), v)
        if k in ["A", "ABC"]:
            both = pd.concat(
                [old[fields].assign(区分="旧1465"), v[fields].assign(区分=k)]
            )
            assert len(both) == 1465 + n and both.レースID.is_unique
            write(str(n + 1465), both)
    write("official", y[x.source.eq("JRA") & (m["A"] | m["B"] | m["C"])])
    write("target", y[x.target])
    save("export", [Path(__file__), OUT / "calibration.json", *files])


if __name__ == "__main__":
    main()
