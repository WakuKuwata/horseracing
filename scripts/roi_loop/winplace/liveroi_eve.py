"""第 20 回の補正(馬体重なし)で、画面の前日の「過去の回収率」の帯の表を作る(specs/242)。説明の表で、採否ではない。

  live/.venv/bin/python scripts/roi_loop/winplace/liveroi_eve.py              # 前日の表(今の補正で公表済みの表を再現してから)
  live/.venv/bin/python scripts/roi_loop/winplace/liveroi_eve.py freeze <置き場>

計算は liveroi_morning.py の前日の表と同じで、補正 f だけを第 20 回の f(毎年学び直し・その年を学習に使っていない)に替える。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "info_screen")]
import liveroi_morning as M
import r20_score as T

OUT = M.D.DOC / "live-ev-eve-20261223.json"
SRC = T.r20.OUT / "table"


def main() -> None:
    old = json.loads(json.dumps(M.prev_check(), default=float))
    if old != json.loads(M.PREV_OUT.read_text()):
        raise SystemExit("OLD_TABLE_NOT_REPRODUCED")
    f = T.r20.ready()[0]
    o = pd.read_parquet(M.T / "oos_prev.parquet")
    h = pd.read_parquet(T.R.WP / "panel.parquet", columns=[*T.WK, "horse_id"])
    o = o[o.year.between(2003, 2026)].merge(h, on=T.WK, how="left", validate="one_to_one").merge(f[[*T.KEYS, "now", "deep"]], on=T.KEYS, how="left", validate="one_to_one")
    lost = o[["now", "deep"]].isna().any(axis=1).groupby(o.race_id).transform("any")
    print("補正が無いレース", int(o.race_id[lost].nunique()), "今の表の f と第 20 回の比べる相手の最大の差", float((o.f - o.now)[~lost].abs().max()))
    SRC.mkdir(exist_ok=True)
    o[~lost].assign(f=o.deep).drop(columns=["horse_id", "now", "deep"]).to_parquet(SRC / "oos_prev.parquet", index=False)
    M.T = SRC
    rep = M.prev_check()
    rep.pop("calibrated_ab")  # 211 の係数 a・b は今の補正のためのもの
    OUT.write_text(json.dumps({"reproduced_old_table": True, "races_without_f": int(o.race_id[lost].nunique()), **rep}, ensure_ascii=False, indent=1, default=float) + "\n")
    for k, x in rep["ev"].items():
        print(k, x["bets"], round(x["roi"], 3), round(x["lower95"], 3), {p: round(v["roi"], 3) for p, v in x["period"].items()}, x["reference"], "今", round(old["ev"][k]["roi"], 3))


def freeze(out: Path) -> None:
    M.PREV_OUT = OUT
    p = out / "live_ev_eve_v1.json"
    M.freeze_prev(p)
    d = json.loads(p.read_text())
    p.write_text(json.dumps({**d, "table": "live-ev-eve-v1", "model": "limited-eve-v1 の補正 f(馬体重なし・第 20 回)× JRDB 基準オッズ"}, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    freeze(Path(sys.argv[2])) if sys.argv[1:2] == ["freeze"] else main()
