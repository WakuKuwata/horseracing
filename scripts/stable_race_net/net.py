"""小さなニューラルネットの点数の計算と、v44 の 3 つの確率への足し方。研究のモジュール(race_net)は読み込まない。当日のオッズは読まない。

- 入力 1(馬ごと):v34 の段が読む 156 列のうち、数の 151 列(学習の年だけで決めた目盛りで順位を正規分布の値に直す)と、その馬とレースの平均との差、
  欠けの印、競馬場・条件・グレード・性・芝ダートの 0/1。
- 入力 2(過去 8 走):v42・v44 と同じ 40 項目 + 今回との近さ 9 + 今回の条件 5(7 日以上前の平地の走だけ)。
- 種の違う 3 本の点数の平均から、レースの平均を引いたもの = net。
- 足し方は v54 と同じ:**v44(か v45)の値**から、1 着の点数に s·log(1 着) + a·能力 + b·騎手と調教師を切り離した点数 + c·旧モデル + d·net、着内の点数も同じ形。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import ndtri

from scripts.jrdb_morning184 import common as c
from scripts.stable_old_mix import old
from scripts.stable_people_stage.people import HEADS
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import reading
from scripts.stable_text_stage import formula

ITEMS = len(reading.ITEMS) + len(runs.CONTEXT) + len(reading.TODAY)
WEIGHTS = ("run", "run0", "look", "horse", "horse0", "race", "race0", "out", "line")
MAX_UNSEEN = 0.5  # the share of a day's runners whose category value was never learned: then the format has changed


# ---------------------------------------------------------------- the columns of the runners
def text(rows, column):
    return rows[column].astype("string").fillna("?")


def unseen(rows, kinds):
    """The share of the rows with a value of each category that the learning rows never had."""
    return {k: float((~text(rows, k).isin(values) & rows[k].notna()).mean()) for k, values in kinds}


def columns(rows, spec):
    """One race: every column as the net reads it (n x wide). `spec`: {"numbers", "kinds", "scale"} fixed with the nets."""
    x = np.column_stack([pd.to_numeric(rows[k], errors="coerce").to_numpy(dtype="float32", na_value=np.nan) for k in spec["numbers"]])
    flags = np.column_stack([(text(rows, k) == v).to_numpy("float32") for k, some in spec["kinds"] for v in some])
    out, gone = np.zeros(x.shape, "float32"), np.isnan(x)
    for j, (kind, g) in enumerate(spec["scale"]["columns"]):
        if kind == "scale":
            out[:, j] = (x[:, j] - g[0]) / g[1]
        elif kind == "rank":
            out[:, j] = ndtri(np.interp(x[:, j], g, np.linspace(.002, .998, len(g))))
    out[gone] = 0
    np.clip(out, -4, 4, out=out)
    away = out - np.add.reduceat(out, [0], axis=0) / np.float32(len(x))
    return np.concatenate([out, away, gone[:, spec["scale"]["missing"]].astype("float32"), flags], axis=1)


# ---------------------------------------------------------------- their past runs
def tensor(people, race, day, past, scale):
    """(n x RUNS x ITEMS, n x RUNS of 1 where there is a run, the days of the runs). `past`: Followers.past; `scale`: v42's own."""
    own = dict(tuple(past.loc[past.horse_id.isin(people.horse_id)].groupby("horse_id", sort=False)))
    r, there, days = np.zeros((len(people), runs.RUNS, ITEMS), "float32"), np.zeros((len(people), runs.RUNS), "float32"), []
    for i, horse in enumerate(people.to_dict("records")):
        t = own.get(horse["horse_id"])
        days.append([] if t is None else [str(d.date()) for d in t.day])
        if t is None:
            continue
        k, value = len(t), np.nan_to_num(reading.scaled(t, scale))
        today = np.column_stack([np.log(race["distance"] / t.distance.to_numpy(float)), *(np.full(k, float(v)) for v in (
            (race["distance"] - 1600) / 400, race["track_code"] == 1, (race["size"] - 14) / 3, (k - 4) / 3))])
        r[i, :k], there[i, :k] = np.concatenate([value, runs.closeness(horse, race, day, t), today], axis=1), 1
    return r, there, days


# ---------------------------------------------------------------- the net
def forward(w, x, r, there):
    """The score of every runner of one race by one net."""
    n, k, items = r.shape
    e = np.maximum(r.reshape(-1, items) @ w["run"] + w["run0"], 0)
    look, on = (e @ w["look"]).reshape(n, k, -1), there[..., None] > 0
    look = np.where(on, look, -1e9)
    share = np.exp(look - look.max(1, keepdims=True)) * on
    share = (share / np.maximum(share.sum(1, keepdims=True), 1e-9)).astype(e.dtype)
    z = np.concatenate([x, (share.transpose(0, 2, 1) @ e.reshape(n, k, -1)).reshape(n, -1)], axis=1)
    h = np.maximum(z @ w["horse"] + w["horse0"], 0)
    u = np.concatenate([h, np.repeat(np.add.reduceat(h, [0], axis=0) / np.float32(n), n, axis=0)], axis=1)
    return (np.maximum(u @ w["race"] + w["race0"], 0) @ w["out"] + z @ w["line"])[:, 0]


def score(nets, x, r, there):
    v = np.mean([forward(w, x, r, there).astype(float) for w in nets], axis=0)
    c.require(np.isfinite(v).all(), "RACE_NET_SCORE")
    return v - math.fsum(v) / len(v)


# ---------------------------------------------------------------- the form
def reason(people, mix, own):
    """Why nothing is added to a race, or None: v50's record of it, v54's and this version's."""
    return own["reason"] or old.reason(people, mix)


def displayed(parent, base, people, mix, own, weights):
    """(the race's horses, kept as the parent?). `parent`: v54's or v55's horses, what stays when nothing is moved; `base`: v44's or v45's,
    which every term is added to; `weights`: {"win", "top3"} -> [scale, ability, people, mix, net]."""
    ids = [h["horse_id"] for h in parent]
    c.require(all(ids == [h["horse_id"] for h in t] for t in (base, people["horses"], mix["horses"], own["horses"])), "RACE_NET_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(base)
    win = now[HEADS[0]].to_numpy(float)
    if reason(people, mix, own) or win.min() <= 0:
        return same, True
    x = np.array([[h["ability"], h["people"], m["mix"], v["net"]] for h, m, v in zip(people["horses"], mix["horses"], own["horses"], strict=True)])
    p = np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    moved = {k: weights[k][0] * v + x @ np.asarray(weights[k][1:]) for k, v in (("win", np.log(win)), ("top3", np.log(p / (1 - p))))}
    out, stats = formula.apply(now.assign(race_id="race"), moved, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
