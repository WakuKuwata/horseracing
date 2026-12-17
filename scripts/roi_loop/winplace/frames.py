"""判断時点の対象(レースと馬)と、精算。対象は、出馬表の全馬にその時点の価格があることだけで決める。

対象を決めるのに読む列は DECISION だけ。確定オッズ・払戻・着順・出走の有無は読まない
(第 6 回の base() は確定オッズ > 0・勝ち馬の払戻ありで絞っていたので、後で取消になった馬が判断の前に消えていた)。
価格の無い馬が 1 頭でもいるレースは、レースごと対象から外す。価格が無い理由(取消済みか、記録の欠けか)は当時の記録で
証明できないため。TYB の取消の旗も、いつ立ったかが分からず、旗があるのに出走した馬もいるので使わない。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_number"]
TPS = ("prev", "t10", "tyb")
LEAD = {"t10": (30, np.inf), "tyb": (3, 45)}  # 第 6 回と同じ幅(分)
MIN_HORSES = 5
DECISION = {
    "prev": ["prev_win", "prev_place"],
    "t10": ["t10_win", "t10_place", "t10_lead"],
    "tyb": ["tyb_win", "tyb_place", "tyb_lead"],
}
COMMON = KEYS + ["race_date", "year", "jump"]
RESULT = ["fin_win", "fin_place", "res_win", "res_place", "sed_win_pay", "sed_place_pay", "finish_order", "abnormal",
          "started", "started_n", "head_count", "hjc_win_n", "hjc_place_n", "in_sed", "tyb_cancelled"]


def universe(h: pd.DataFrame, tp: str) -> pd.DataFrame:
    """時点 tp の対象の馬の行。列は COMMON・Ow・Op・lead・n(出馬表の頭数)・qw・qp(レース内で合計 1 にした市場の比)。"""
    d = h[COMMON + DECISION[tp]].copy()
    d["Ow"], d["Op"] = d[f"{tp}_win"], d[f"{tp}_place"]
    d["lead"] = d[f"{tp}_lead"] if tp in LEAD else 0.0
    g = d.groupby("race_id")
    d["n"] = g.horse_number.transform("size")
    ok = d.Ow.gt(0) & d.Op.gt(0) & ~d.jump
    if tp in LEAD:  # 取得の時刻はレースで 1 つ・幅の中
        ok &= d.lead.between(*LEAD[tp]) & g.lead.transform("nunique").eq(1)
    d = d[ok.groupby(d.race_id).transform("all") & (d.n >= MIN_HORSES)].copy()
    for a, b in (("Ow", "qw"), ("Op", "qp")):
        inv = 1 / d[a]
        d[b] = inv / inv.groupby(d.race_id).transform("sum")
    return d[COMMON + ["Ow", "Op", "lead", "n", "qw", "qp"]].sort_values(KEYS).reset_index(drop=True)


def status(r: pd.DataFrame, kind: pd.Series) -> np.ndarray:
    """1 点ごとの券の状態。no_sale = その券種の発売なし(払戻ファイルに単勝はあり、複勝が 1 つも無い)・
    refund = 発売後に取消・除外・valid = 有効な購入。払戻ファイルが無いレースは unknown(精算を止める)。"""
    place = kind.eq("place")
    return np.select([r.hjc_win_n.fillna(0).eq(0), place & r.hjc_place_n.eq(0), ~r.started.astype(bool)],
                     ["unknown", "no_sale", "refund"], "valid")


def settle(h: pd.DataFrame, bets: pd.DataFrame) -> pd.DataFrame:
    """買い目(KEYS・kind = win / place・stake 円)を公式払戻で精算する。

    主な回収率 = Σpaid ÷ Σcost。cost は有効な購入だけ(返還と発売なしは賭け金にも払戻にも数えない)。
    返還を含む額で見るときは、refund_yen を両側に足す。"""
    r = h[KEYS + ["race_date", "started", "res_win", "res_place", "hjc_win_n", "hjc_place_n"]]
    if not bets.kind.isin(["win", "place"]).all() or not bets.stake.gt(0).all():
        raise ValueError("BET_KIND_OR_STAKE")
    b = bets.merge(r, on=KEYS, how="left", validate="many_to_one", indicator=True)
    if not b._merge.eq("both").all():
        raise ValueError("BET_NOT_IN_PANEL")
    b["status"] = status(b, b.kind)
    if b.status.eq("unknown").any():
        raise ValueError("RESULT_UNKNOWN")
    pay = pd.Series(np.where(b.kind.eq("win"), b.res_win, b.res_place), index=b.index)
    v = b.status.eq("valid")
    if pay[v].isna().any():
        raise ValueError("RESULT_UNKNOWN")
    b["cost"] = b.stake.where(v, 0.0)
    b["paid"] = (pay * b.stake / 100.0).where(v, 0.0)
    b["refund_yen"] = b.stake.where(b.status.eq("refund"), 0.0)
    return b.drop(columns=["_merge", "hjc_win_n", "hjc_place_n"])
