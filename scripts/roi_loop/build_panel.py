"""回収率ループ: 検証用の表を 1 回だけ作る(研究用・DB は読むだけ)。

出力 artifacts/roi_loop/panel/
  horses.parquet  馬行(確定オッズ・人気・着順・単勝/複勝の公式払戻・JRDB KYI 前日指数・v5 OOS p)
  exotic.parquet  確定配当(race_id, bet_type, key, payout_yen)。key は無順序券種なら昇順の "a-b-c"
  races.parquet   レース行(期間・被覆率の分母)
  build.json      件数と結合率
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/roi_loop/panel"
DSN = "postgresql://aiuma:aiuma@localhost:15432/horseracing_jrdb"
START, END = "2010-01-01", "2026-11-08"
KYI = ROOT / "artifacts/jrdb-loop-probe197/features/kyi_raw.parquet"
PRED = ROOT / "artifacts/roi_explore/results/armC_binary_drop-sameday+weightlive_from2007_ens15jrdb5/predictions.parquet"
UNORDERED = {"quinella", "wide", "trio", "place"}


def q(cur, sql, params=()):
    cur.execute(sql, params)
    cols = [d.name for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(DSN) as con, con.cursor() as cur:
        races = q(cur, """
            select race_id, race_date, venue_code, race_number, distance, track_type, going, race_class, grade
            from races where race_date between %s and %s""", (START, END))
        horses = q(cur, """
            select rh.race_id, rh.horse_id, rh.horse_number, rh.frame, rh.sex, rh.age, rh.weight, rh.weight_diff,
                   rh.jockey_id, rh.trainer_id, rh.odds::float8 as odds, rh.popularity, rh.entry_status,
                   rr.finish_order, rr.result_status
            from race_horses rh join races r using (race_id)
            left join race_results rr on rr.race_id = rh.race_id and rr.horse_id = rh.horse_id
            where r.race_date between %s and %s""", (START, END))
        win = q(cur, """
            select o.race_id, o.horse_number, o.payout_yen::float8 as payout_yen
            from official_win_payouts o join races r using (race_id) where r.race_date between %s and %s""", (START, END))
        exo = q(cur, """
            select e.race_id, e.bet_type, e.selection, e.odds::float8 as odds
            from exotic_odds e join races r using (race_id) where r.race_date between %s and %s""", (START, END))

    races["race_date"] = pd.to_datetime(races.race_date)
    started = horses[horses.entry_status.eq("started")].copy()
    started["field_size"] = started.groupby("race_id").horse_id.transform("size")
    races = races.merge(started.groupby("race_id").size().rename("field_size").reset_index(), on="race_id", how="left")

    # 確定配当: exotic_odds.odds は 100 円あたりの倍率
    exo["payout_yen"] = (exo.odds * 100).round()
    exo["key"] = [
        "-".join(str(x) for x in (sorted(s) if bt in UNORDERED else s)) for bt, s in zip(exo.bet_type, exo.selection)
    ]
    exo = exo[["race_id", "bet_type", "key", "payout_yen"]]
    win["key"] = win.horse_number.astype(str)
    exotic = pd.concat([exo, win.assign(bet_type="win")[["race_id", "bet_type", "key", "payout_yen"]]], ignore_index=True)
    dup = exotic.duplicated(["race_id", "bet_type", "key"])
    exotic = exotic[~dup]

    # 馬行に単勝・複勝の払戻
    started["key"] = started.horse_number.astype(str)
    for bt, col in (("win", "win_payout"), ("place", "place_payout")):
        part = exotic[exotic.bet_type.eq(bt)][["race_id", "key", "payout_yen"]].rename(columns={"payout_yen": col})
        started = started.merge(part, on=["race_id", "key"], how="left")
        started[col] = started[col].fillna(0.0)
    started = started.drop(columns="key")

    kyi = pd.read_parquet(KYI)
    kyi = kyi.add_prefix("k_").rename(columns={"k_race_id": "race_id", "k_horse_id": "horse_id"})
    started = started.merge(kyi, on=["race_id", "horse_id"], how="left", indicator="kyi_join")

    pred = pd.read_parquet(PRED, columns=["race_id", "horse_id", "odds", "pred"]).rename(columns={"odds": "pred_odds"})
    pred["p_v5"] = (pred.pred / 100.0 + 1.0) / pred.pred_odds
    started = started.merge(pred[["race_id", "horse_id", "p_v5", "pred_odds"]], on=["race_id", "horse_id"], how="left")

    started = started.merge(races[["race_id", "race_date", "venue_code", "race_number", "distance", "track_type",
                                   "going", "race_class", "grade"]], on="race_id", how="left")
    started["kyi_join"] = started.kyi_join.eq("both")

    # 払戻が全く無いレース(取消のみ等)を記録
    has_pay = exotic.groupby("race_id").size()
    races["has_payout"] = races.race_id.map(has_pay).fillna(0).gt(0)

    started.to_parquet(OUT / "horses.parquet", index=False)
    exotic.to_parquet(OUT / "exotic.parquet", index=False)
    races.to_parquet(OUT / "races.parquet", index=False)
    v = started.race_date.ge("2023-11-09")
    audit = {
        "races": len(races),
        "races_with_payout": int(races.has_payout.sum()),
        "horses_started": len(started),
        "kyi_join_rate": float(started.kyi_join.mean()),
        "kyi_join_rate_V": float(started.kyi_join[v].mean()),
        "p_v5_rate": float(started.p_v5.notna().mean()),
        "p_v5_rate_V": float(started.p_v5[v].notna().mean()),
        "pred_odds_eq_odds_V": float(np.isclose(started.pred_odds[v], started.odds[v]).mean()),
        "win_payout_sum_check": float(started.win_payout.gt(0).groupby(started.race_id).sum().mean()),
        "exotic_rows_by_type": exotic.bet_type.value_counts().to_dict(),
    }
    (OUT / "build.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps(audit, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
