"""前夜の補正の値 f の、3 つの確率への足し方。f の読み取りは specs/243 の miss.py をそのまま使う。オッズも馬体重も過去走も読まない。

- v56 と同じ作り:**v44 の値**から、1 着の点数に s·log(v44 の 1 着) + a·能力 + b·騎手と調教師を切り離した点数 + c·f + d·旧モデル + e·ネット、
  着内の点数も同じ形(着内の分は 2 着以内と 3 着以内の両方を動かす)。重みは確認の前に固定した 1 組(form = "net")。
- 旧モデルの記録がないレース(v56 も v50 の値のまま)は、f だけの確認で固定した重みで、能力・切り離した点数・f を足す("runs")。
- 期間内に走った馬が 1 頭もいないレースは、過去走の点数がないので、別に固定した重みで s·log(v44 の 1 着) + c·f だけを足す("alone")。
- f がないレース・過去走が読めなかった日・ネットだけがないレース・確率の順序が崩れるレースは、v56 の値のまま。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_people_stage.people import HEADS
from scripts.stable_text_stage import formula

NO_RUNS = "ABILITY_NO_PAST_RUNS"  # what v48 and v50 write for a race in which nobody has run in the period


def choice(people, mix, net, miss):
    """(which weights move the race, why nothing is added): one of the two is None. The races' own records: v50's, v54's, v56's and this version's."""
    if miss["reason"]:
        return None, miss["reason"]
    if people["reason"] == NO_RUNS:
        return "alone", None
    if people["reason"]:
        return None, people["reason"]
    if mix["reason"]:
        return "runs", None
    return (None, net["reason"]) if net["reason"] else ("net", None)


def displayed(parent, base, people, mix, net, miss, weights):
    """(the race's horses, kept as the parent?). `parent`: v56's or v57's horses, what stays when nothing is moved; `base`: v44's or v45's,
    which every term is added to; `weights`: {"net", "runs", "alone"}, each {"win", "top3"} -> [scale, *scores]."""
    ids = [h["horse_id"] for h in parent]
    require(all(ids == [h["horse_id"] for h in t] for t in (base, *(v["horses"] for v in (people, mix, net, miss)))), "MISS_HEADS_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(base)
    win, (form, _) = now[HEADS[0]].to_numpy(float), choice(people, mix, net, miss)
    if form is None or win.min() <= 0:
        return same, True
    a, p, f, m, n = (np.array([h[k] for h in v["horses"]], float)
                     for v, k in ((people, "ability"), (people, "people"), (miss, "f"), (mix, "mix"), (net, "net")))
    x = np.column_stack({"net": [a, p, f, m, n], "runs": [a, p, f], "alone": [f]}[form])
    w, top = weights[form], np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    score = {k: w[k][0] * v + x @ np.asarray(w[k][1:]) for k, v in (("win", np.log(win)), ("top3", np.log(top / (1 - top))))}
    out, stats = formula.apply(now.assign(race_id="race"), score, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
