"""229: 障害の補正の段(O11)の本番用の式:3 本の段の学習・点数・足し方。研究のモジュールは読み込まない。

- 1 着の段:土台の 1 着の確率の対数から始めるレース内 softmax で勝ち馬を学ぶ(`second_stage.fit` の式)。
- 2 着以内・3 着以内の段:それぞれのラベルの二値。土台のロジットから始める。
- 足し方(`apply`):1 着は log p + 0.6 × s(レース内で平均を引いた点数)をレース内 softmax に。着内は logit + 0.5 × s の後、
  レースの合計を足す前に戻す。最後に 1 着 ≤ 2 着以内 ≤ 3 着以内 を下から持ち上げる。足した値を v2〜v7 の補正に渡す。

検証の道具(`stable_base1999.obstacle_stage`・`obstacle_stage_display`)と同じ値になることは、o11_release の照合 1 で確かめる。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_base2007 import second_stage

HEADS = ("win_probability", "top2_probability", "top3_probability")
LABELS = ("win", "top2", "top3")
ROUNDS = 100
PARAMS = {**second_stage.PARAMS, "num_leaves": 7, "min_data_in_leaf": 50}
WEIGHTS = {"win_probability": 0.6, "top2_probability": 0.5, "top3_probability": 0.5}
# 本番の検査は 1 着 <= 2 着以内 <= 3 着以内 を誤差なしで求める。確認の形どおり下から持ち上げる。


def matrix(frame, columns):
    return second_stage.matrix(frame, columns)


def fit(material, columns):
    """`material`: one row per horse (race rows together) with race_id, the labels, the foundation's three heads and
    `columns`. Returns {head: booster}."""
    material = material.reset_index(drop=True)
    require(material[list(HEADS)].gt(0).all().all() and material[list(HEADS[1:])].lt(1).all().all(), "O11_STAGE_MATERIAL_RANGE")
    win = material.assign(log_p=np.log(material[HEADS[0]] / material.groupby("race_id")[HEADS[0]].transform("sum")))
    models = {HEADS[0]: second_stage.fit(win, columns, rounds=ROUNDS, params=PARAMS)}
    x = matrix(material, columns)
    for head, label in zip(HEADS[1:], LABELS[1:], strict=True):
        p = material[head].to_numpy(float)
        sample = lgb.Dataset(x, material[label].astype(float).to_numpy(), init_score=np.log(p / (1 - p)))
        models[head] = lgb.train({**PARAMS, "objective": "binary"}, sample, ROUNDS)
    return models


def scores(models, frame, columns):
    """Per horse: the win score centred within the race, the place scores as they are."""
    x = matrix(frame, columns)
    out = {}
    for head in HEADS:
        raw = pd.Series(models[head].predict(x, raw_score=True), index=frame.index)
        require(np.isfinite(raw.to_numpy()).all(), "O11_STAGE_SCORE")
        out[head] = raw - raw.groupby(frame.race_id.to_numpy()).transform("mean") if head == HEADS[0] else raw
    return {h: v.to_numpy(float) for h, v in out.items()}


def apply(values, race, score, weights=None):
    """`values`: n x 3 (the foundation's win, top2, top3), `race`: race ids, `score`: {head: n scores}.
    Returns the adjusted n x 3 and counts. A head whose weighted shift is zero in a race keeps the parent's values
    bit for bit (weight 0 gives the foundation back)."""
    weights = WEIGHTS if weights is None else weights
    values = np.asarray(values, float)
    race = np.asarray(race)
    require(values.ndim == 2 and values.shape[1] == 3 and len(race) == len(values)
            and np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all(), "O11_STAGE_APPLY_INPUT")
    out = values.copy()
    shift = weights[HEADS[0]] * score[HEADS[0]]
    with np.errstate(divide="ignore"):
        total = pd.Series(values[:, 0]).groupby(race).transform("sum").to_numpy()
        moved = pd.Series(np.log(values[:, 0] / total) + shift)  # as the stage was fitted and checked
    peak = moved.groupby(race).transform("max")
    e = np.exp(moved - peak)
    win = (e / e.groupby(race).transform("sum")).to_numpy()
    out[:, 0] = np.where(second_stage._still(shift, race), values[:, 0], win)
    for i, head in enumerate(HEADS[1:], start=1):
        p = values[:, i]
        shift = weights[head] * score[head]
        free = (p > 0) & (p < 1)
        new = p.copy()
        if free.any():
            moved = 1 / (1 + np.exp(-(np.log(p[free] / (1 - p[free])) + shift[free])))
            new[free] = second_stage.keep_sum(moved, race[free], pd.Series(p[free]).groupby(race[free]).sum())
        out[:, i] = np.where(second_stage._still(shift, race), p, new)
    lifted = int(((out[:, 1] < out[:, 0]) | (out[:, 2] < np.maximum(out[:, 1], out[:, 0]))).sum())
    out[:, 1] = np.maximum(out[:, 1], out[:, 0])
    out[:, 2] = np.maximum(out[:, 2], out[:, 1])
    require(np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all(), "O11_STAGE_APPLY_RANGE")
    return out, {"races": int(pd.unique(race).size), "runners": len(values), "lifted_runners": lifted}
