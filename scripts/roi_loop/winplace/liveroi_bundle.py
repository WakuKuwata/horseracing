"""3 つの情報をまとめた補正(第 16 回)で、画面の「過去の回収率」の帯の表を作り直す(specs/234)。説明の表で、採否ではない。

  live/.venv/bin/python scripts/roi_loop/winplace/liveroi_bundle.py win | place | freeze <置き場>

計算は liveroi_flow.py と同じで、補正 f だけを第 16 回の f(毎年学び直し・その年を学習に使っていない)に替える。
"""
from __future__ import annotations

import sys
from pathlib import Path

import liveroi_flow as F
import r16_score as S

F.SRC = S.Y.OUT / "oos_tyb_bundle.parquet"
F.WIN, F.PLACE = F.L.D.DOC / "live-roi-table-bundle-20261222.json", F.L.D.DOC / "live-roi-place-bundle-20261222.json"


def bundle_f():
    f = S.Y.with_text(S.r16.trees(S.corrections()), "tree", "text_bundle", "bundle")
    return f[[*S.KEYS, "base", "bundle"]].rename(columns={"base": "f_old", "bundle": "f_new"})


if __name__ == "__main__":
    if not F.SRC.exists():
        made = bundle_f()  # 先に作ってから差し替える(作る途中でも r14.both_f を使うため)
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
