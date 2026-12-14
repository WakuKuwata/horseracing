"""展開・脚質(PACE 群)の確定市場への上積みが、どの条件のレースで出ているかの内訳(探索・記述のみ・採否に使わない)。

  training/.venv/bin/python scripts/roi_loop/pace_where.py   # → docs/roi-loop-20261211/pace-where.json

学習はしない。group_contrib.py が保存したレースごとの損失(seed 平均)をそのまま使う。
- 足す効果: (F0 + PACE) − F0
- 抜く効果: ALL − (ALL − PACE)  (負 = PACE が効いている)
条件はすべて発走前に分かるもの(場・芝ダ・距離帯・頭数・クラス・馬場・KYI の予想ペース・逃げ予想の頭数)。
区間は開催日ブロックの再標本化(未補正の 95%)。条件を多数見ているので、個々の区間を有意性の主張に使わない。
V と F2 で向きがそろうかを頑健さの目安にする。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

IN = C.ROOT / "artifacts/roi_loop/group_contrib"
DOC = C.ROOT / "docs/roi-loop-20261211/pace-where.json"
VENUE = {1: "札幌", 2: "函館", 3: "福島", 4: "新潟", 5: "東京", 6: "中山", 7: "中京", 8: "京都", 9: "阪神", 10: "小倉"}
PACE = {1.0: "H", 0.0: "M", -1.0: "S"}


def race_attrs() -> pd.DataFrame:
    h = pd.read_parquet(C.PANEL / "horses.parquet",
                        columns=["race_id", "venue_code", "distance", "track_type", "going", "race_class", "field_size",
                                 "k_predicted_style", "k_pred_pace", "entry_status"])
    g = h.groupby("race_id")
    r = g[["venue_code", "distance", "track_type", "going", "race_class", "field_size"]].first()
    r["n_nige"] = h.k_predicted_style.eq(1.0).groupby(h.race_id).sum()
    r["pred_pace"] = g.k_pred_pace.agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    r["venue"] = pd.to_numeric(r.venue_code, errors="coerce").map(VENUE).fillna("その他")
    r["dist_band"] = pd.cut(r.distance, [0, 1400, 1800, 2200, 10000], right=False,
                            labels=["〜1399", "1400〜1799", "1800〜2199", "2200〜"]).astype(str)
    r["field_band"] = pd.cut(r.field_size, [0, 10, 14, 30], right=False, labels=["〜9", "10〜13", "14〜"]).astype(str)
    r["nige_band"] = pd.cut(r.n_nige, [-1, 0, 1, 99], labels=["0", "1", "2〜"]).astype(str)
    r["pred_pace"] = r.pred_pace.map(PACE).fillna("不明")
    return r.reset_index()


SEGS = ["track_type", "dist_band", "field_band", "race_class", "going", "venue", "pred_pace", "nige_band"]


def fold(name: str, attrs: pd.DataFrame) -> dict:
    d = IN / name
    races = pd.read_parquet(d / "races.parquet")
    loss = {k: pd.read_parquet(d / f"{k}.parquet")["mean"].to_numpy() for k in ("F0", "F0+PACE", "ALL", "ALL-PACE")
            if (d / f"{k}.parquet").exists()}
    r = races.merge(attrs, on="race_id", how="left", validate="one_to_one")
    if r.track_type.isna().any():
        raise SystemExit("RACE_ATTR_MISSING")
    diffs = {}
    if "F0+PACE" in loss:
        diffs["add"] = loss["F0+PACE"] - loss["F0"]
    diffs["drop"] = loss["ALL"] - loss["ALL-PACE"]
    days = r.race_date.to_numpy()
    out = {"races": int(len(r)), "overall": {k: N.boot(v, days) for k, v in diffs.items()}, "by": {}}
    for s in SEGS:
        out["by"][s] = {}
        for val, idx in r.groupby(s).indices.items():
            if len(idx) < 300:
                continue
            out["by"][s][str(val)] = {"races": int(len(idx)),
                                      **{k: [round(x, 5) for x in N.boot(v[idx], days[idx])] for k, v in diffs.items()}}
    return out


def main() -> None:
    attrs = race_attrs()
    rep = {"what": "PACE 群の上積みの条件別内訳(探索・記述のみ・未補正 95%・seed 平均の損失)",
           "folds": {f: fold(f, attrs) for f in ("V", "F2")}}
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for f, o in rep["folds"].items():
        print(f, o["races"], {k: [round(x, 5) for x in v] for k, v in o["overall"].items()})
        for s, vals in o["by"].items():
            for val, x in vals.items():
                print(f"  {f} {s:10s} {val:12s} n={x['races']:5d} " + " ".join(f"{k}={x[k]}" for k in ("add", "drop") if k in x))


if __name__ == "__main__":
    main()
