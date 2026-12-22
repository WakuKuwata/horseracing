"""過去走の文章の点数(v36)の足し方。研究のモジュールは読み込まない。

点数をレースの中で平均 0 にし、1 着は対数に、2 着以内・3 着以内はロジットに weight 倍して足す(着内は 3 着以内用の点数)。
レースの合計は足す前に戻す。ちょうど 0・1 の値、点数が全頭 0 のレース、weight 0 は、足す前とビット一致。
順序(1 着 <= 2 着以内 <= 3 着以内)が崩れるレースは v35 の値に戻す。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_base2007 import second_stage as S

HEADS = S.HEADS


def apply(now, score, weight):
    """`now`: race_id and v35's three heads; `score`: {"win", "top3"} per row, 0 where the horse has no text.

    Returns the v36 heads and how many races kept v35's values."""
    race = now.race_id.to_numpy()
    base = now[list(HEADS)].to_numpy(float)
    require(set(score) == {"win", "top3"} and np.isfinite(base).all() and (base >= 0).all() and (base <= 1).all()
            and all(len(v) == len(base) and np.isfinite(np.asarray(v, float)).all() for v in score.values()),
            "TEXT_STAGE_APPLY_INPUT")
    shift = {}
    for k, v in score.items():
        v = pd.Series(np.asarray(v, float))
        moved = v.groupby(race).transform(lambda g: g.nunique() > 1).to_numpy(bool)
        shift[k] = np.where(moved, weight * (v - v.groupby(race).transform("mean")).to_numpy(), 0.0)
    still = {k: ~pd.Series(v != 0).groupby(race).transform("any").to_numpy() for k, v in shift.items()}
    out = base.copy()
    with np.errstate(divide="ignore"):
        logs = pd.Series(np.log(base[:, 0]) + shift["win"])
    e = np.exp(logs - logs.groupby(race).transform("max"))
    total = pd.Series(base[:, 0]).groupby(race).transform("sum").to_numpy()
    out[:, 0] = np.where(still["win"], base[:, 0], (e / e.groupby(race).transform("sum")).to_numpy() * total)
    for i in (1, 2):
        p = base[:, i]
        free = (p > 0) & (p < 1) & ~still["top3"]
        if free.any():
            raised = 1 / (1 + np.exp(-(np.log(p[free] / (1 - p[free])) + shift["top3"][free])))
            out[free, i] = S.keep_sum(raised, race[free], pd.Series(p[free]).groupby(race[free]).sum())
    same = pd.Series(base[:, 1] == base[:, 2]).groupby(race).transform("all").to_numpy()
    out[same, 2] = out[same, 1]
    crossed = (out[:, 0] > out[:, 1] + S.LIFT_LIMIT) | (out[:, 1] > out[:, 2] + S.LIFT_LIMIT)
    back = pd.Series(crossed).groupby(race).transform("any").to_numpy()
    out[:, 1] = np.maximum(out[:, 1], out[:, 0])
    out[:, 2] = np.maximum(out[:, 2], out[:, 1])
    out[back] = base[back]
    require(np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all(), "TEXT_STAGE_APPLY_RANGE")
    return pd.DataFrame(out, columns=list(HEADS), index=now.index), {
        "races": int(pd.unique(race).size), "races_kept_as_parent": int(pd.unique(race[back]).size)}
