"""前夜の補正の値 f の、3 つの確率への足し方。f の読み取りは specs/243 の miss.py をそのまま使う。オッズも馬体重も過去走も読まない。

- v50 と同じ作り:**v44 の値**から、1 着の点数に s·log(v44 の 1 着) + a·能力の点数 + b·騎手と調教師を切り離した点数 + c·f、
  着内の点数も同じ形(着内の分は 2 着以内と 3 着以内の両方を動かす)。重みは確認の前に固定した 1 組。
- 期間内に走った馬が 1 頭もいないレースは、過去走の点数がないので、別に固定した重みで s·log(v44 の 1 着) + c·f だけを足す。
- f がないレース・過去走が読めなかった日・確率の順序が崩れるレースは、v50 の値のまま。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_people_stage.people import HEADS
from scripts.stable_text_stage import formula

NO_RUNS = "ABILITY_NO_PAST_RUNS"  # what v48 and v50 write for a race in which nobody has run in the period


def reason(people, miss):
    """Why nothing is added to a race, or None. `people`: v50's own record of it; `miss`: this version's."""
    return miss["reason"] or (people["reason"] if people["reason"] != NO_RUNS else None)


def displayed(parent, base, people, miss, weights):
    """(the race's horses, kept as the parent?). `parent`: v50's or v51's horses, what stays when nothing is moved; `base`: v44's or v45's,
    which every term is added to; `weights`: {"runs", "alone"}, each {"win", "top3"} -> [scale, *scores, f]."""
    ids = [h["horse_id"] for h in parent]
    require(all(ids == [h["horse_id"] for h in t] for t in (base, people["horses"], miss["horses"])), "MISS_HEADS_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(base)
    win = now[HEADS[0]].to_numpy(float)
    if reason(people, miss) or win.min() <= 0:
        return same, True
    f, ran = [h["f"] for h in miss["horses"]], any(h["runs"] for h in people["horses"])
    x = np.array([[h["ability"], h["people"], v] for h, v in zip(people["horses"], f, strict=True)] if ran else [[v] for v in f])
    w, p = weights["runs" if ran else "alone"], np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    score = {k: w[k][0] * v + x @ np.asarray(w[k][1:]) for k, v in (("win", np.log(win)), ("top3", np.log(p / (1 - p))))}
    out, stats = formula.apply(now.assign(race_id="race"), score, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
