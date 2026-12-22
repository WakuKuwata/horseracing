"""Horse-level scorecard before settlement, plus separate Japanese ledgers."""

from pathlib import Path

import pandas as pd
from home_raw import KEY, check
from run_panel import OUT, PREV, save
from run_rules import MAIN, masks


def main():
    check(OUT / "compare.json")
    x = pd.read_parquet(OUT / "decision.parquet")
    m = masks(x)
    files = []

    def write(name, d):
        f = OUT / (name + "-ja.csv")
        d.sort_values(["日付", "レースID", "馬番"]).to_csv(
            f, index=False, encoding="utf-8-sig", float_format="%.12g"
        )
        files.append(f)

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
            旧案購入馬=x.old2530,
            除外レース=x.blocked,
            過去後方走数=x.late_passwin_n,
            過去後方最速率=x.late_back_fast_avg,
            過去後方勝率=x.late_passwin_avg,
            過去入着最大間隔スコア=x.max_catchable,
            過去勝利最大間隔スコア=x.max_caught_gap,
            過去入着最大残600差秒=x.max_clock_top,
            四角後方率=1 - x.p_reach,
            上がり最速率=x.p_late_fastest,
            最速率順位=x.pos_fastest,
            後方時最速率=x.p_late_back_fast,
            先行時三着外率=x.p_late_fail_front,
            先行時四つ以上順位低下率=x.p_late_stall,
            前崩れ率=x.p_cleared,
            後方時小差率=x.weight_near,
            後方時中差率=x.weight_mid,
            後方時大差率=x.weight_far,
            小差時勝率=x.p_late_near_win,
            中差時勝率=x.p_late_mid_win,
            大差時勝率=x.p_late_far_win,
            後方時勝率=x.p_late_passwin,
            前崩れ後方時勝率=x.p_late_sweepwin,
            前残り後方時勝率=x.p_late_normalwin,
            前回後方勝利率=x.p_late_prior,
            間隔別後方勝利率=x.p_late_bygap,
            展開別後方勝利率=x.p_late_byfront,
            直接後方勝利率=x.p_late_behind_win,
            差し切りスコア=x.p_late_combined,
            差し切り順位=x.pos_combined,
            過去瞬発型率=x.hist_burst_avg,
            過去持続型率=x.hist_sustained_avg,
            過去対象展開三着内率=x.hist_route_top_avg,
            後方時瞬発型率=x.p_run_burst,
            後方時持続型率=x.p_run_sustained,
            瞬発型順位=x.rr_burst,
            持続型順位=x.rr_sustained,
            上がり二から四位率後方時=x.p_run_second_wave,
            最速候補に対する好位確率差=x.ahead,
            対象展開率=x.p_run_route_ok,
            対象展開時勝率=x.p_run_route_win,
            対象勝利スコア=x.p_run_pick,
            対象勝利順位=x.rr_pick,
        )
    )
    for k, b in m.items():
        if not k.startswith("test_"):
            d["選出_" + k] = b
    write("decisions", d)
    z = pd.read_parquet(OUT / "settled.parquet")
    assert z[KEY].equals(x[KEY])
    y = d.assign(
        馬名=z.name,
        三角=z.s3,
        四角=z.s4,
        着順=z.real_finish,
        上がり順位=z.rank_end,
        実瞬発型=z.burst,
        実持続型=z.sustained,
        実対象展開=z.route_ok,
        実対象勝利=z.specific,
        実間隔スコア=z.space,
        実馬群番号=z.pack,
        残600差秒=z.deficit,
        実最速=z.fastest,
        実前崩れ=z.cleared,
        実後方勝利=z.behind_win,
        確定単勝=z.final,
        的中=z.win,
        返還=z.refund,
        払戻円=z.paid,
        収支円=z.paid - 100,
    )
    write("target", y[x.focus])
    write("specific", y[x.focus & z.specific.eq(1)])
    old = pd.read_csv(PREV / "combined-ja.csv", dtype={"レースID": str, "馬ID": str})
    for k, b in m.items():
        if k.startswith("test_"):
            continue
        v = y[b & x.source.eq("JRDB")]
        assert v.レースID.is_unique and not v.レースID.isin(old.レースID).any()
        write(k, v)
        if k == MAIN:
            u = pd.concat(
                [old, v.assign(区分="検証限定" + k)[old.columns]], ignore_index=True
            )
            assert u.レースID.is_unique and u.払戻円.sum() == 332690 + v.払戻円.sum()
            write("reference", u)
    write("official", y[m[MAIN] & x.source.eq("JRA")])
    save(
        "export",
        [Path(__file__), OUT / "compare.json", PREV / "combined-ja.csv", *files],
    )


if __name__ == "__main__":
    main()
