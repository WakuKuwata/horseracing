"""Keep pre-race decisions apart from settlement data and diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
from home_analysis import masks
from home_raw import BEND, KEY, OUT, check, save


def main():
    check(OUT / "analysis.json")
    x = pd.read_parquet(OUT / "decision.parquet")
    m = masks(x)
    files = []

    def write(name, d):
        dest = OUT / (name + "-ja.csv")
        d.sort_values(["日付", "レースID", "馬番"]).to_csv(
            dest, index=False, encoding="utf-8-sig", float_format="%.12g"
        )
        files.append(dest)

    d = pd.DataFrame(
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
            時点単勝=x.low,
            市場支持率=x.market,
            モデル平均勝率=x["mean"],
            平均勝率掛ける単勝=x.consensus_ev,
            直線m=x.straight,
            坂4場=x.hill,
            想定馬場=x.state,
            想定馬場出所=x.state_src,
            末脚警戒頭数=x.threats,
            過去走数=x.usable_runs,
            過去四角記録数=x.reach_n,
            過去好位時伸び率=x.power_attack_avg,
            過去接戦先着率=x.hold_resist_avg,
            過去順位回復率=x.rally_recovery_avg,
            前回好位時勝率=x.p_convert,
            四角好位率=x.p_reach,
            好位時勝率=x.new_convert,
            好位時勝率順位=x.rank_convert,
            好位かつ勝利=x.new_joint,
            後方時勝率=x.new_behind,
            総勝率=x.new_total,
            好位時相対伸び率=x.new_attack,
            接戦時先着率=x.new_resist,
            好位維持率=x.new_sustain,
            順位回復率=x.new_recovery,
            順位回復率順位=x.rank_recovery,
            順位低下後好位時勝率=x.new_reverse_run,
            後方かつ上がり上位率=x.new_chaser,
            旧案購入馬=x.old1465 | x.old552,
            除外レース=x.blocked,
            前半選出45=m["front"],
            前半選出47=m["wide"],
            事後A=m["A"],
            事後B=m["B"],
            事後C=m["C"],
            併用AB=m["AB"],
            併用ABC=m["ABC"],
        )
    )
    write("decisions", d)
    v = pd.read_parquet(OUT / "settled.parquet")
    assert v[KEY].equals(x[KEY])
    y = d.assign(
        馬名=v.name,
        三角=v.s3,
        四角=v.s4,
        前後半の換算差秒=v.acc,
        レース中央値との差秒=v.surge,
        相対伸び=v.attack,
        接戦先着=v.resist,
        順位回復=v.recovery,
        確定単勝=v.final,
        的中=v.win,
        返還=v.refund,
        払戻円=v.paid,
        収支円=v.paid - 100,
    )
    write("target", y[x.focus])
    old = pd.read_csv(BEND / "2017-ja.csv", dtype={"レースID": str, "馬ID": str})
    for k, n, h, p in [
        ("A", 66, 13, 10470),
        ("B", 89, 13, 14070),
        ("C", 194, 13, 22930),
        ("AB", 114, 17, 17330),
        ("ABC", 308, 30, 40260),
    ]:
        g = y[m[k] & x.source.eq("JRDB")]
        assert (len(g), g.的中.sum(), g.払戻円.sum()) == (n, h, p)
        assert g.レースID.is_unique and not g.レースID.isin(old.レースID).any()
        write(str(n), g)
        if k == "ABC":
            a = g.assign(
                区分=np.select(
                    [g.事後A, g.併用AB], ["伸びA", "回復B"], default="未勝利C"
                )
            )
            both = pd.concat([old, a[old.columns]], ignore_index=True)
            assert (
                both.レースID.is_unique
                and len(both) == 2325
                and both.払戻円.sum() == 304930
            )
            write("2325", both)
    official = y[x.source.eq("JRA") & m["ABC"]]
    assert (len(official), official.的中.sum(), official.払戻円.sum()) == (17, 2, 2450)
    write("official", official)
    save(
        "export", [Path(__file__), OUT / "analysis.json", BEND / "2017-ja.csv", *files]
    )


if __name__ == "__main__":
    main()
