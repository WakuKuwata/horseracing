"""着内専用の段(v35)の式:学習・足し方。研究のモジュールは読み込まない。

- fit:土台の着内のロジットを出発点に、着内(2 着以内・3 着以内)の 0/1 を当てる二値の木を学ぶ。
- apply:v33 の着内のロジットに a × 勝ち馬の段の点数 + b × 専用の段の点数 を足し、レースの合計を足す前に戻す。
  1 着は v34 の値のまま。7 頭以下で 3 着以内 = 2 着以内 と出すレースは、足した後も同じ値にする。
  順序(1 着 <= 2 着以内 <= 3 着以内)が崩れるレースは v34 の値に戻す。a = 0.8・b = 0 なら v34 とビット一致。

検証の道具(stable_base2007.place_stage.move)と同じ値になることは release の check で確かめる。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_base2007 import second_stage as S

HEADS, PLACE = S.HEADS, ("top2", "top3")
ROUNDS = 200
PARAMS = {**S.PARAMS, "objective": "binary", "num_threads": 4}


def fit(material, columns, head, label, *, earlier=None):
    """`material`: one row per horse with the foundation's `head` (predicted before the race), `label` (0/1), `columns`."""
    use = np.ones(len(material), bool) if earlier is None else np.asarray(earlier, bool)
    p, y = material.loc[use, head].to_numpy(float), material.loc[use, label].to_numpy(float)
    require(len(p) > 0 and (p > 0).all() and (p < 1).all() and np.isin(y, (0, 1)).all(), "PLACE_STAGE_MATERIAL")
    sample = lgb.Dataset(S.matrix(material, columns).loc[use], y, init_score=np.log(p / (1 - p)))
    return lgb.train(PARAMS, sample, ROUNDS)


def apply(parent, now, score, mix):
    """`parent`: race_id and the three heads of v33; `now`: v34's heads, same rows; `score`: {"win", "top2", "top3"}.

    Returns the v35 heads and how many races kept v34's values."""
    require(len(parent) == len(now) and set(score) == {"win", *PLACE} and set(mix) == set(PLACE), "PLACE_STAGE_APPLY_INPUT")
    race = parent.race_id.to_numpy()
    base = parent[list(HEADS)].to_numpy(float)
    out = now[list(HEADS)].to_numpy(float).copy()
    kept = out.copy()
    s = {k: np.asarray(v, float) for k, v in score.items()}
    require(np.isfinite(base).all() and (base >= 0).all() and (base <= 1).all()
            and all(len(v) == len(base) and np.isfinite(v).all() for v in s.values()), "PLACE_STAGE_APPLY_VALUES")
    for i, label in enumerate(PLACE, 1):
        p = base[:, i]
        free = (p > 0) & (p < 1)
        new = p.copy()
        if free.any():
            moved = np.log(p[free] / (1 - p[free])) + mix[label]["a"] * s["win"][free] + mix[label]["b"] * s[label][free]
            new[free] = S.keep_sum(1 / (1 + np.exp(-moved)), race[free], pd.Series(p[free]).groupby(race[free]).sum())
        out[:, i] = new
    same = pd.Series(base[:, 1] == base[:, 2]).groupby(race).transform("all").to_numpy()
    out[same, 2] = out[same, 1]
    crossed = (out[:, 0] > out[:, 1] + S.LIFT_LIMIT) | (out[:, 1] > out[:, 2] + S.LIFT_LIMIT)
    back = pd.Series(crossed).groupby(race).transform("any").to_numpy()
    out[:, 1] = np.maximum(out[:, 1], out[:, 0])
    out[:, 2] = np.maximum(out[:, 2], out[:, 1])
    out[back] = kept[back]
    require(np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all(), "PLACE_STAGE_APPLY_RANGE")
    return pd.DataFrame(out, columns=list(HEADS), index=parent.index), {
        "races": int(pd.unique(race).size), "races_kept_as_parent": int(pd.unique(race[back]).size)}
