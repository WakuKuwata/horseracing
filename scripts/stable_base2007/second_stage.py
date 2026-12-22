"""着順で学ぶ補正の段(228)の本番用の式:学習・点数・足し方。研究のモジュールは読み込まない。

- fit:土台の予測の対数を出発点にしたレース内 softmax で、勝ち馬を当てる木を学ぶ(確認で固定した形)。
- scores:当日の行から馬ごとの点数を出し、レースの中で平均を引く。
- apply:画面の値に足す。1 着は対数に、2 着以内・3 着以内はロジットに足し、1 レースの合計を足す前に戻す。

検証の道具(market_gap.second_stage・second_stage_confirm.adjust)と同じ値になることは、x28_release の照合 1 で確かめる。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require

HEADS = ("win_probability", "top2_probability", "top3_probability")
CATEGORIES = ("venue_code", "track_code", "joken_code", "grade_code", "sex_code")
ROUNDS = 100
PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200, "lambda_l2": 10.0,
          "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 20261220,
          "verbose": -1, "num_threads": 6}
# 本番の検査(validate_forecast)は 1 着 <= 2 着以内 <= 3 着以内 を誤差なしで、合計を 1e-8 以内で求める。
# これより小さい食い違いは下から持ち上げる(18 頭でも合計のずれは 2e-9 以下)。大きい食い違いのレースは親の値に戻す。
LIFT_LIMIT = 1e-10
MAX_UNSEEN_CATEGORY_SHARE = 0.05


def matrix(frame, columns):
    """The stage's inputs: the five small categories as string categories, everything else float32."""
    x = frame[list(columns)].copy()
    for name in columns:
        if name in CATEGORIES:
            x[name] = x[name].astype("string").astype("category")
        else:
            x[name] = pd.to_numeric(x[name], errors="coerce").astype("float32")
    return x


def fit(material, columns, *, rounds=ROUNDS, params=None):
    """`material`: one row per horse with race_id, win (0/1), log_p (the foundation's log win probability, fitted
    before the race) and `columns`; the rows of a race must be together. Races without exactly one winner are left out."""
    material = material.reset_index(drop=True)
    material = material.loc[material.win.groupby(material.race_id).transform("sum").eq(1)].reset_index(drop=True)
    race = material.race_id.to_numpy()
    _, starts, counts = np.unique(race, return_index=True, return_counts=True)
    order = np.argsort(starts)
    starts, counts = starts[order], counts[order]
    require(len(material) > 0 and np.array_equal(starts, np.r_[0, counts.cumsum()[:-1]]), "SECOND_STAGE_RACES_NOT_TOGETHER")
    require(np.isfinite(material.log_p.to_numpy(float)).all(), "SECOND_STAGE_LOG_P")
    target = material.win.astype(float).to_numpy()

    def loss(scores, _dataset):
        peak = np.repeat(np.maximum.reduceat(scores, starts), counts)
        e = np.exp(scores - peak)
        prob = e / np.repeat(np.add.reduceat(e, starts), counts)
        return prob - target, np.maximum(prob * (1 - prob), 1e-6)

    sample = lgb.Dataset(matrix(material, columns), target, init_score=material.log_p.to_numpy(float))
    return lgb.train({**(PARAMS if params is None else params), "objective": loss}, sample, rounds)


def scores(model, frame, columns):
    """The stage's score per horse, centred within the race. Unseen category values count as missing."""
    x = matrix(frame, columns)
    known = dict(zip([n for n in columns if n in CATEGORIES], model.pandas_categorical, strict=True))
    unseen = {n: float((x[n].notna() & ~x[n].astype("string").isin(known[n])).mean()) for n in known}
    require(max(unseen.values()) <= MAX_UNSEEN_CATEGORY_SHARE, f"SECOND_STAGE_CATEGORY_FORMAT: {unseen}")
    raw = pd.Series(model.predict(x, raw_score=True), index=frame.index)
    require(np.isfinite(raw.to_numpy()).all(), "SECOND_STAGE_SCORE")
    return raw - raw.groupby(frame.race_id.to_numpy()).transform("mean"), unseen


def keep_sum(p, race, total):
    """Add one constant per race to every logit so that the race's probabilities sum to `total[race]`."""
    logit = np.log(p / (1 - p))
    codes, uniques = pd.factorize(race)
    target = pd.Series(total).reindex(uniques).to_numpy(float)
    n = len(uniques)
    low, high = np.full(n, -40.0), np.full(n, 40.0)
    for _ in range(80):
        middle = (low + high) / 2
        total_now = np.bincount(codes, weights=1 / (1 + np.exp(-(logit + middle[codes]))), minlength=n)
        up = total_now < target
        low, high = np.where(up, middle, low), np.where(up, high, middle)
    return 1 / (1 + np.exp(-(logit + ((low + high) / 2)[codes])))


def _still(shift, race):
    """True on the rows of every race whose shift is zero for all its runners."""
    return ~pd.Series(shift != 0).groupby(race).transform("any").to_numpy()


def apply(values, score, weights, *, keep_sums=True):
    """`values`: race_id and the three heads (the parent's displayed values). Returns the adjusted heads and counts.

    win: softmax within race of log p + w * score. top2/top3: logit + w * score, then (keep_sums) the race's sum is
    put back to what it was. Values that were exactly 0 or 1 stay, and so does every value of a race whose shift is
    zero for all its runners (weight 0 gives the parent back bit for bit). The order win <= top2 <= top3 holds exactly
    in the result: a crossing of at most LIFT_LIMIT is lifted from below, a race with a larger one keeps the parent's values."""
    require(len(values) == len(score) and set(weights) == set(HEADS), "SECOND_STAGE_APPLY_INPUT")
    race = values.race_id.to_numpy()
    s = np.asarray(score, float)
    parent = {h: values[h].to_numpy(float) for h in HEADS}
    require(all(np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all() for v in parent.values())
            and np.isfinite(s).all(), "SECOND_STAGE_APPLY_VALUES")
    out = {}
    with np.errstate(divide="ignore"):
        moved = pd.Series(np.log(parent[HEADS[0]]) + weights[HEADS[0]] * s)
    peak = moved.groupby(race).transform("max")
    e = np.exp(moved - peak)
    win = (e / e.groupby(race).transform("sum")).to_numpy() * pd.Series(parent[HEADS[0]]).groupby(race).transform("sum").to_numpy()
    out[HEADS[0]] = np.where(_still(weights[HEADS[0]] * s, race), parent[HEADS[0]], win)
    for head in HEADS[1:]:
        p = parent[head]
        free = (p > 0) & (p < 1)
        new = p.copy()
        shifted = 1 / (1 + np.exp(-(np.log(p[free] / (1 - p[free])) + weights[head] * s[free])))
        if keep_sums and free.any():
            totals = pd.Series(p[free]).groupby(race[free]).sum()
            shifted = keep_sum(shifted, race[free], totals)
        new[free] = shifted
        out[head] = np.where(_still(weights[head] * s, race), p, new)
    win, top2, top3 = (out[h] for h in HEADS)
    if keep_sums:
        crossed = (win > top2 + LIFT_LIMIT) | (top2 > top3 + LIFT_LIMIT)
        broken = pd.Series(crossed).groupby(race).transform("any").to_numpy()
    else:  # the verified form: lift from below, whatever the size
        broken = np.zeros(len(win), bool)
    out[HEADS[1]] = top2 = np.maximum(top2, win)
    out[HEADS[2]] = np.maximum(top3, top2)
    for head in HEADS:
        out[head] = np.where(broken, parent[head], out[head])
    frame = pd.DataFrame(out, index=values.index)
    require(np.isfinite(frame.to_numpy()).all() and (frame.to_numpy() >= 0).all() and (frame.to_numpy() <= 1).all(),
            "SECOND_STAGE_APPLY_RANGE")
    return frame, {"races": int(pd.unique(race).size), "runners": len(values),
                   "races_kept_as_parent": int(pd.unique(race[broken]).size)}
