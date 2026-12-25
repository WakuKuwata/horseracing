"""合格と判定した第 16・18・19・20 回の物差しを、第 25 回で替えた審判(重みを採点期間のほかの年で決める)で出し直す(2026-12-25・記述だけ)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r25_recheck.py 16 | 18 | 19 | prev | t10

判定は変えない。before = 採点のときの審判、inside = r25_score.inside。before が当時の記録と一致することも確かめる。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]


def main(which: str) -> None:
    from r25_score import inside
    if which == "16":
        import r16_score as S
        y, new, old = S.ready()[1], "bundle", "base"
    elif which == "18":
        import r18_score as S
        y, new, old = S.ready()[1], "final", "bundle"
    elif which == "19":
        import r19_score as S
        y, new, old = S.ready()[1], "deep", "final"
    else:
        import r20_score as S
        y, new, old = S.r20.Timed(S.r20.ready()[0], which), "deep", "now"
    out = {"round": which, "new": new, "old": old, "bets": y.n, "paid": y.paid(new, old, y.pay)}
    for k, full in (("before", y.judge(y.y)), ("inside", inside(y, y.y))):
        v = y.value(*full, new, old)
        out[k] = {**v, "range": [v["diff"] - 1.96 * v["se"], v["diff"] + 1.96 * v["se"]]}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
