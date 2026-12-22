"""Readable Japanese ticket ledger, preserving source and overlapping rule membership."""

from pathlib import Path

import pandas as pd
from forward_fit import OUT, check, record


def main():
    check(OUT / "verified.json")
    tr = pd.read_csv(OUT / "post_tickets.csv", dtype={"race_id": str, "horse_id": str})
    w = tr[tr.group47 | tr.joint84].copy()
    for k in "d_ev d_p p_switch p_hold p_back joint mix".split():
        w[k] = w[k].mul(100).round(3)
    w["gain"] = w.adv.mul(100).round(3)
    w["previous"] = w.prev_surface.map({1: "芝", 2: "ダート"})
    w["change"] = w.distance - w.prev_meters
    w["decision"] = pd.to_timedelta(w.decision, unit="m").astype(str).str[7:15]
    w["lead"] = w.early.le(3).where(w.early.notna())
    cols = "source race_date race_id decision venue surface class_name distance frame horse_number horse_id d_rank d_p low d_ev previous prev_meters change prev_position other_fast p_switch gain p_hold p_back joint mix group47 joint84 joint84_other early lead final_corner finish win paid refund".split()
    labels = "出典 開催日 レースID 判断時刻 競馬場 馬場 クラス 距離 枠番 馬番 馬ID D順位 D勝率％ 単勝倍 D表示％ 前走馬場 前走距離 距離増減m 前走最初通過 先行型相手数 先行確率％ 基礎版との差pt 先行時勝率％ 非先行時勝率％ 先行かつ勝利％ 混合勝率％ 前半選択111 事後探索84 うち未勝利戦以外61 今回最初通過 今回先行 今回最終通過 着順 的中 払戻円 返還".split()
    assert not w.duplicated(["race_id", "horse_number"]).any()
    out = (
        w[cols]
        .rename(columns=dict(zip(cols, labels, strict=True)))
        .sort_values(["開催日", "レースID", "馬番"])
    )
    j = out[out.出典.eq("JRDB")]
    assert (j.前半選択111.sum(), j.事後探索84.sum(), j.うち未勝利戦以外61.sum()) == (
        111,
        84,
        61,
    )
    ledger = OUT / "candidates-ja.csv"
    out.to_csv(ledger, index=False, encoding="utf-8-sig")
    record("export.json", [Path(__file__), OUT / "verified.json", ledger])
    print(j[j.事後探索84].レースID.isin(j[j.前半選択111].レースID).sum())


if __name__ == "__main__":
    main()
