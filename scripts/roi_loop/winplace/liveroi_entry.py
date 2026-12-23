"""出走条件と実績まで足した補正(第 18 回)で、画面の「過去の回収率」の帯の表を作り直す(specs/239)。説明の表で、採否ではない。

  live/.venv/bin/python scripts/roi_loop/winplace/liveroi_entry.py win | place | freeze <置き場>

計算は liveroi_flow.py と同じで、補正 f だけを第 18 回の f(毎年学び直し・その年を学習に使っていない)に替える。
"""
from __future__ import annotations

import sys
from pathlib import Path

import liveroi_flow as F
import r18_score as T

F.SRC = T.r18.OUT / "oos_tyb_final.parquet"
F.WIN, F.PLACE = F.L.D.DOC / "live-roi-table-entry-20261223.json", F.L.D.DOC / "live-roi-place-entry-20261223.json"


def final_f():
    f = T.ready()[0]
    return f[[*T.KEYS, "base", "final"]].rename(columns={"base": "f_old", "final": "f_new"})


if __name__ == "__main__":
    if not F.SRC.exists():
        made = final_f()  # 先に作ってから差し替える(作る途中でも r14.both_f を使うため)
        F.r14.both_f = lambda _last: made
        F.source()
    F.OLD, F.L.SRC = F.L.SRC, F.SRC
    if sys.argv[1] == "freeze":
        F.freeze(Path(sys.argv[2]))
    elif sys.argv[1] == "win":
        F.L.OUT = F.WIN
        F.L.main()
    else:
        F.place()
