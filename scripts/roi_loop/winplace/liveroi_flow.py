"""流れの 18 列を足した補正(第 14 回)で、画面の「過去の回収率」の帯の表を作り直す(specs/233)。説明の表で、採否ではない。

  training/.venv/bin/python scripts/roi_loop/winplace/liveroi_flow.py win      # 単勝の表
  training/.venv/bin/python scripts/roi_loop/winplace/liveroi_flow.py place    # 複勝の表
  training/.venv/bin/python scripts/roi_loop/winplace/liveroi_flow.py freeze <置き場>   # 画面の JSON 2 本の差し替え案

計算は liveroi.py・liveroi_place.py をそのまま使い、補正 f だけを第 14 回の f(毎年学び直し・その年を学習に使っていない)に替える。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "info_screen")]
import liveroi as L
import liveroi_place as P
import r14

SRC = r14.OUT / "oos_tyb_flow.parquet"
WIN, PLACE = L.D.DOC / "live-roi-table-flow-20261222.json", L.D.DOC / "live-roi-place-flow-20261222.json"


def source() -> None:
    o = pd.read_parquet(L.SRC)
    o = o[(o.year >= 2003) & (o.lead <= 30)]
    h = pd.read_parquet(r14.WP / "panel.parquet", columns=[*r14.WK, "horse_id"])
    x = o.merge(h, on=r14.WK, how="left", validate="one_to_one").merge(r14.both_f(2026), on=r14.KEYS, how="left", validate="one_to_one")
    if len(x) != len(o) or x[["f_old", "f_new"]].isna().any().any():
        raise SystemExit("F_MISSING")
    print("今の表の f と第 13 回の f の最大の差", float((x.f - x.f_old).abs().max()))
    x.assign(f=x.f_new).drop(columns=["horse_id", "f_old", "f_new"]).to_parquet(SRC, index=False)


def place() -> None:
    """複勝は liveroi_place.main を通さない: 設計書に後から結果が書き足され、登録時の sha との照合が通らないため。
    代わりに、同じ関数で 2026-12-16 の表を計算し直して公表済みの数字と完全に一致することを確かめ、その後で f だけを替える。"""
    def table() -> dict:
        o = P.frame()
        return {"rows": len(o), "races": int(o.race_id.nunique()), "all": L.cell(o), "ev": {str(k): L.cell(g) for k, g in o.groupby("evb", observed=True)},
                "checks": {"at_final_odds": P.checks(o)["at_final_odds"]}}

    new_src, L.SRC = L.SRC, OLD
    old, want = json.loads(json.dumps(table(), default=float)), json.loads(P.OUT.read_text())
    if any(old[k] != want[k] for k in ("rows", "races", "all", "ev")) or old["checks"]["at_final_odds"] != want["checks"]["at_final_odds"]:
        raise SystemExit("OLD_TABLE_NOT_REPRODUCED")
    L.SRC = new_src
    PLACE.write_text(json.dumps({"reproduced_old_table": True, **table()}, ensure_ascii=False, indent=1, default=float) + "\n")
    print("2026-12-16 の表を完全に再現。新しい補正の表を保存")


def freeze(out: Path) -> None:
    """今の画面の JSON(live_roi_v1・live_roi_place_v1)と同じ形で、値だけを新しい表から写す。"""
    for name, src in (("live_roi_v1.json", WIN), ("live_roi_place_v1.json", PLACE)):
        now, rep = json.loads((L.D.ROOT / "api/src/horseracing_api" / name).read_text()), json.loads(src.read_text())
        final = (rep.get("checks") or rep)["at_final_odds"]["ev"]
        if [f"[{b['lower']}, {'inf' if b['upper'] is None else b['upper']})" for b in now["bands"]] != list(rep["ev"]):
            raise SystemExit("BANDS_DIFFER")
        bands = [{"lower": b["lower"], "upper": b["upper"], "bets": x["bets"], "hit_rate": x["hit_rate"], "roi": x["roi"], "roi_lower95": x["lower95"],
                  "roi_since_2019": x["period"]["2019-2026"]["roi"], "roi_at_final_odds": final[k]["roi"], "reference": x["reference"]}
                 for b, (k, x) in zip(now["bands"], rep["ev"].items(), strict=True)]
        new = {**now, "source": str(src.relative_to(L.D.ROOT)), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
               "all_horses_roi": rep["all"]["roi"], "bands": bands}
        (out / name).write_text(json.dumps(new, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    if not SRC.exists():
        source()
    OLD, L.SRC = L.SRC, SRC
    if sys.argv[1] == "freeze":
        freeze(Path(sys.argv[2]))
    elif sys.argv[1] == "win":
        L.OUT = WIN
        L.main()
    else:
        place()
