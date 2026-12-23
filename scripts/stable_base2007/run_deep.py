"""過去走 8 走を 1 走ずつ読む点数(run_pool)の次の形の材料と学習(研究用・本番では使わない)。

1 走の中身を増やす(NEW):
- 流れ(SRB の 9 つ・第 14 回と同じ値)/ 馬体重の増減と、その日の相手との差 / 短評の語 13 / 1 角の位置と 4 角からの上げ幅 / そのレースの相手の強さ
- 相手のその後:同じレースを走ったほかの馬が、対象の 7 日以上前までに走った「次の 1 走」で、IDM と着順の残差がどれだけ良かったか(自分の次走は除く)

組み合わせを読む(tree):
- 1 行 = 対象の馬 × 過去走 1 つ。値はその走の中身・近さ・今回の条件。木の出力を、run_pool が学んだ走の重みで平均して馬の点数にする。
- 損失は run_pool と同じ(1 着は勝ち馬の対数損失、着内は 2 値の損失)。勾配を走の重みで各行に配る。
- 木の本数は、学習期間の最後の 1 年(2020-01 だけは最後の半年)で決めてから、学習期間全部で学び直す。

    live/.venv/bin/python -m scripts.stable_base2007.run_deep   # 材料を作り、未来を見ていないことを確かめる(着順の残差以外の結果は使わない)
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.validation_ledger import ROOT

from . import place_stage as P
from . import run_pool as RP
from . import skb_text as K
from .build import require

HOME = ROOT / "artifacts/stable-base2007/run-deep"
FLOW = ["gap4", "lane", "move", "shape", "ag_pace", "ag_race", "ag_day", "ag_lane4", "ag_straight"]
WORDS = ["skb_r_slow_start", "skb_r_pulled", "skb_r_blocked", "skb_r_wide", "skb_r_faded", "skb_r_held_on", "skb_r_kick", "skb_r_no_room_to_spare",
         "skb_r_dull", "skb_r_position", "skb_against_pace", "skb_p_not_ready", "skb_p_nervous"]
BODY, PLACE, RIVALS = ["bw_diff", "bw_field"], ["early", "gain"], ["rival_idm", "rival_residual"]
OWN = [*FLOW, *WORDS, *BODY, *PLACE, "strength"]  # what one run itself carries; RIVALS also depends on today's date
NEW = [*OWN, *RIVALS]
TODAY = ["longer", "today_distance", "today_turf", "today_size", "runs"]
SOURCES = {"flow": ROOT / "artifacts/roi_loop/info_screen/srb/runs.parquet", "body": ROOT / "artifacts/stable-base2007/body-weight/runs.parquet",
           "words": K.HOME / "runs.parquet"}
SHRINK = 2.0  # rivals are averaged as if two more had shown nothing
TREE = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 2000, "lambda_l2": 10.0, "feature_fraction": 0.7, "bagging_fraction": 0.7,
        "bagging_freq": 1, "max_bin": 127, "seed": 7, "deterministic": True, "force_row_wise": True, "verbosity": -1}
ROUNDS = 150


def table(data):
    """run_pool's own table with the new contents of each run beside it (same order)."""
    r = RP.runs(data)
    key = ["race_id", "horse_id"]
    race = r.race_id
    mean = lambda x: x.groupby(race).transform("mean")  # noqa: E731
    r["early"] = (0.5 - (r.corner_1.where(r.corner_1.gt(0)).fillna(r.corner_2.where(r.corner_2.gt(0))).fillna(r.corner_3.where(r.corner_3.gt(0)))
                         - 1) / (r.n - 1).clip(lower=1))
    r["gain"] = (r.corner_4.where(r.corner_4.gt(0)) - r.finish_order) / (r.n - 1).clip(lower=1)
    r["strength"] = r.level
    flow = pd.read_parquet(SOURCES["flow"], columns=[*key, *FLOW])
    body = pd.read_parquet(SOURCES["body"], columns=[*key, "weight", "diff"])
    words = pd.read_parquet(SOURCES["words"])
    words = pd.concat([words[key], K.item_values(words)[WORDS]], axis=1)
    for t in (flow, body, words):
        r = r.merge(t.astype({k: str for k in key}), on=key, how="left", validate="one_to_one")
    r["bw_diff"], r["bw_field"] = r["diff"].clip(-20, 20), r.weight - mean(r.weight)
    require((race.to_numpy() == r.race_id.to_numpy()).all(), "RUN_DEEP_ORDER")
    return r


def at(data, r):
    """n x RUNS row numbers of the runs in `r` (run_pool's own choice) and whether there is one."""
    first = K.link(data.reset_index(drop=True), r)[:, 0]
    horse, own = r.horse_id.astype(str).to_numpy(), data.horse_id.astype(str).to_numpy()
    i = np.where(first[:, None] >= 0, first[:, None] - np.arange(RP.RUNS), -1)
    there = i >= 0
    there[there] = horse[i[there]] == np.broadcast_to(own[:, None], i.shape)[there]
    return np.where(there, i, 0), there


def rivals(r, i, there, cut):
    """n x RUNS x 2: how much better the other runners of each past race did in their next run, known by `cut` (days as numbers)."""
    day = r.day.to_numpy().astype("datetime64[D]").astype(int)
    horse, code = r.horse_id.astype(str).to_numpy(), pd.factorize(r.race_id)[0].astype(np.int64)
    after = np.r_[horse[1:] == horse[:-1], False]
    follow = np.where(after, np.minimum(np.arange(len(r)) + 1, len(r) - 1), 0)
    when = np.where(after, day[follow], 10 ** 7 - 1).astype(np.int64)
    idm, residual = r.idm.to_numpy(float), r.residual.to_numpy(float)
    better = np.column_stack([np.clip(idm[follow] - idm, -30, 30) / 10, residual[follow]])
    better[~after] = np.nan
    order = np.lexsort((when, code))
    keys, sums = code[order] * 10 ** 7 + when[order], np.zeros((len(r) + 1, 4))
    v = better[order]
    sums[1:, :2], sums[1:, 2:] = np.cumsum(np.nan_to_num(v), 0), np.cumsum(np.isfinite(v), 0)
    begin, end = np.searchsorted(keys, code[i] * 10 ** 7), np.searchsorted(keys, code[i] * 10 ** 7 + cut[:, None], side="right")
    total = sums[end] - sums[begin]
    mine = (when[i] <= cut[:, None])[..., None]
    own = np.nan_to_num(better)[i] * mine
    count = total[..., 2:] - np.isfinite(better)[i] * mine
    value = (total[..., :2] - own) / (count + SHRINK)
    return np.where(there[..., None] & (count > 0.5), value, np.nan)


def contents(data, r):
    """(scaled values with 0 where unknown, known, today's conditions) of the new contents, n x RUNS x columns."""
    i, there = at(data, r)
    cut = pd.to_datetime(data.race_date).to_numpy().astype("datetime64[D]").astype(int) - K.LAG_DAYS
    raw = r[OWN].to_numpy(float)
    raw = np.concatenate([raw[i], rivals(r, i, there, cut)], axis=2)
    raw[~there] = np.nan
    flat = raw.reshape(-1, len(NEW))
    raw = np.clip((raw - np.nanmean(flat, 0)) / np.nanstd(flat, 0), -4, 4)
    known = np.isfinite(raw)
    distance = data.distance.to_numpy(float)[:, None]
    wide = lambda x: np.broadcast_to(np.asarray(x, float)[:, None], i.shape)  # noqa: E731
    today = np.stack([np.log(distance / r.distance.to_numpy(float)[i]), wide(data.distance), wide(data.track_code.eq(1)),
                      wide(data.groupby("race_id").horse_id.transform("size")), wide(there.sum(1))], axis=2)
    return np.where(known, raw, 0).astype("float32"), known, today.astype("float32")


def shares(w, t):
    """n x RUNS: how much each run counts in the learned pooling (mean of the two heads)."""
    theta, kappa, _ = RP.split(w, t[2].shape[2], t[0].shape[2])
    out = 0
    for h in range(RP.HEADS):
        e = np.exp(np.clip(t[2] @ theta[h].astype("float32"), -15, 15)) * t[3]
        out = out + e / (e.sum(1, keepdims=True) + np.exp(kappa[h]))
    return (out / RP.HEADS).astype(float)


def pairs(t, today, there):
    """One row per (horse, past run): the run's contents (missing where unknown), its closeness and today's conditions."""
    row, run = np.nonzero(there)
    value = np.where(t[1][row, run] > 0, t[0][row, run], np.nan)
    return row, run, np.concatenate([value, t[2][row, run], today[row, run]], axis=1).astype("float32")


class Tree:
    """Boosted trees over the pairs; a horse's score is the sum of its runs' outputs by their share."""

    def __init__(self, rows, share, n):
        self.rows, self.share, self.n = rows, share, n
        self.weight = np.maximum(share * np.bincount(rows, share, n)[rows], 1e-12)  # runs of one horse move together: a bound on the curvature

    def score(self, f):
        return np.bincount(self.rows, self.share * f, self.n)

    def objective(self, loss, curve, size):
        """`loss` is a mean over `size` observations; `curve` is each horse's own curvature of one observation's loss."""
        def call(f, _):
            g = loss(self.score(f))[1] * size
            return g[self.rows] * self.share, curve[self.rows] * self.weight
        return call


def boost(x, tree, loss, curve, size, rounds, watch=None, threads=4):
    """`watch`: (pairs, Tree, loss) of later rows -> also the loss there after 0, 1, 2, ... rounds."""
    step, seen = tree.objective(loss, curve, size), []
    model = lgb.Booster({**TREE, "objective": "none", "num_threads": threads}, lgb.Dataset(x, label=np.zeros(len(x))))
    if watch is not None:
        f = np.zeros(len(watch[0]))
        seen.append(watch[2](watch[1].score(f))[0])
    for k in range(rounds):
        model.update(fobj=step)
        if watch is not None:
            f += model.predict(watch[0], start_iteration=k, num_iteration=1, raw_score=True, num_threads=threads)
            seen.append(watch[2](watch[1].score(f))[0])
    return model, seen


def check(data, r):
    """Every value of a day's rows must stay the same when all runs from 7 days before it on are replaced."""
    for d in ("2015-05-31", "2021-06-06", "2024-11-03"):
        day = pd.Timestamp(d)
        some = data.loc[pd.to_datetime(data.race_date).eq(day)].reset_index(drop=True)
        require(len(some) > 100, "RUN_DEEP_CHECK_DAY")
        late = r.day.gt(day - pd.Timedelta(days=K.LAG_DAYS)).to_numpy()
        other = r.copy()
        order = np.random.default_rng(3).permutation(np.flatnonzero(late))
        for c in (*OWN, "idm", "residual", "distance"):
            v = other[c].to_numpy(copy=True)
            v[late] = v[order]
            other[c] = v
        i, there = at(some, r)
        cut = np.full(len(some), (day - pd.Timedelta(days=K.LAG_DAYS)).to_datetime64().astype("datetime64[D]").astype(int))
        for a, b in ((r[OWN].to_numpy(float)[i], other[OWN].to_numpy(float)[i]), (rivals(r, i, there, cut), rivals(other, i, there, cut))):
            # running sums also pass over the later runs: only their rounding (about 1e-12) may differ
            require(np.allclose(np.where(there[..., None], a, 0), np.where(there[..., None], b, 0), rtol=0, atol=1e-9, equal_nan=True), "RUN_DEEP_SEES_THE_FUTURE")


def build():
    require(not HOME.exists(), "RUN_DEEP_EXISTS")
    data, _ = P.frame()
    r = table(data)
    check(data, r)
    i, there = at(data, r)
    with np.load(RP.HOME / "tensors.npz") as z:
        require(np.array_equal(there, z["there"] > 0), "RUN_DEEP_OTHER_RUNS")
    value, known, today = contents(data, r)
    HOME.mkdir(parents=True)
    np.savez(HOME / "contents.npz", value=value, known=known, today=today)
    return {"rows": len(data), "runs": len(r), "known": dict(zip(NEW, (known.sum((0, 1)) / there.sum()).round(3).tolist(), strict=True))}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))
