"""第 6 回(時点別の参考の買い): 毎年の補正の予測 f を 2001〜2026 年について作る(past-cycle-r6-prereg.json の model)。

limited-v1 と同じ型を past_r3.fit で回す。学習表は limited/table.py で作った 1999〜2026-11-08 の表
(1999〜2025 年の行は本番 limited-v1 の表と全列一致・table-2026/parity_prev.json)。
  training/.venv/bin/python scripts/roi_loop/timed/fit.py <seed>          # 馬体重あり(30 分前・10 分前に使う)
  training/.venv/bin/python scripts/roi_loop/timed/fit.py <seed> nw       # 馬体重なし(前日・10 時に使う・追補 1)
馬体重は当日に各レースの発走前に公表されるので、前日と 10 時の判断には使えない(Codex 指摘・2026-12-14)。
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import old_period as O  # noqa: E402
import past_r3 as R  # noqa: E402

TABLE = O.ROOT / "artifacts/roi_loop/timed/root/artifacts/roi_loop/limited/table-2026"
OUT = O.ROOT / "artifacts/roi_loop/timed/f"
OUT_NW = O.ROOT / "artifacts/roi_loop/timed/f_nw"

if __name__ == "__main__":
    nw = sys.argv[2:] == ["nw"]
    O.OUT, R.OUT, R.FIRST, R.LAST = TABLE, (OUT_NW if nw else OUT), 2001, 2026
    if nw:
        R.W = []  # past_r3.load は ref + W を返す(W は呼んだときの値)
    R.fit(int(sys.argv[1]))
