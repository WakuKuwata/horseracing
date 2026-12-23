"""過去走を 1 走ずつ並べ、「今回の条件にどれだけ近いか」で決まる重みで平均した点数(2026-12-23)。当日のオッズは読まない。

- 対象のレースの 7 日以上前の平地の過去走を、新しい順に最大 8 走。取消・中止は数えない。
- 1 走の値(ITEMS):IDM・素点・テン/上がり/ペース指数(SED)・着順の割合・1km あたりのタイム差・上がり 3F の差・
  そのレースの人気(確定オッズの確率の対数・レース内の平均との差)・市場と予測の食い違い(2011-01 から)・着順の残差(3 着以内 − その時点の予測)。
- 今回との近さ(CONTEXT):芝ダートが同じ・距離の差・同じ競馬場・日数・何走前か・相手の強さの差・同じ騎手・出遅れや不利・頭数の差。
- 重み = exp(近さ × θ)。2 種類の重みの付け方(HEADS)を同時に学ぶ。値の平均には「まだ分からない」分(κ)を足して 0 に縮める。
- 係数は始めの値のまわりに縮める(SPREAD・最初に置いた値のまま)。
- 点数 = 平均した値 × β の和(レースの中の差だけが効く)。θ・κ・β はどれも着順から学ぶ(1 着はレース内の対数損失・3 着以内は 2 値の損失)。

    live/.venv/bin/python -m scripts.stable_base2007.run_pool build    # 表を作り、7 日前より後を見ていないことを確かめる
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts.validation_ledger import ROOT

from . import market_carry as C
from . import market_gap as G
from . import place_stage as P
from . import skb_text as K
from .build import require

HOME = ROOT / "artifacts/stable-base2007/run-pool"
FORM = ROOT / "artifacts/stable-base1999/v1/form/form.parquet"
CARD = ROOT / "artifacts/stable-base1999/v1/ability/historical.parquet"
SED = ROOT / "artifacts/stable-base2007/x27/x27-staging-v4/sed-history-base.parquet"
RUNS, HEADS = 8, 2
ITEMS = ["idm", "soten", "ten", "agari", "pace", "finish", "time_gap", "last3f", "popularity", "gap", "residual"]
CONTEXT = ["same_surface", "distance", "same_venue", "days", "order", "class_gap", "same_jockey", "trouble", "field_gap"]
SPREAD = {"theta": 0.5, "beta": 0.1}  # how far a weight may lie from its start (a normal prior); set once, not tuned


def runs(data):
    """One row per flat start since 2007, with what became known about it (sorted by horse, day)."""
    f = pd.read_parquet(FORM)
    f = f.loc[f.race_date.ge("2007-01-01") & f.finish_order.gt(0) & f.abnormal_code.eq(0)].copy()
    sed = pd.read_parquet(SED).drop(columns="race_date")
    panel = pd.read_parquet(G.PANEL, columns=["race_id", "horse_number", "fin_win", "head_count"])
    card = pd.read_parquet(CARD, columns=["race_id", "horse_id", "idm"]).rename(columns={"idm": "card"})
    f = f.merge(sed, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    f = f.merge(panel, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    f = f.merge(card, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    race = f.race_id
    mean = lambda x: x.groupby(race).transform("mean")  # noqa: E731
    price = np.log(1 / f.fin_win.where(f.fin_win >= 1))
    f["level"], f["n"] = mean(f.card), f.groupby(race).horse_id.transform("size")
    f["finish"] = 0.5 - (f.finish_order - 1) / (f.n - 1).clip(lower=1)
    f["time_gap"] = -((f.finish_time - f.finish_time.groupby(race).transform("min")) / f.distance * 1000).clip(upper=3)
    f["last3f"] = (mean(f.last_3f) - f.last_3f).clip(-3, 3)
    f["popularity"] = price - mean(price)
    f["trouble"] = ((f.deokure.fillna(0) > 0) | (f.furi.fillna(0) > 0)).astype(float)
    f = f.rename(columns={"ten_index": "ten", "agari_index": "agari", "pace_index": "pace"})
    known = data[["race_id", "horse_id"]].astype(str).assign(
        gap=C.gap(data, C.prices(data)), residual=data.top3.to_numpy(float) - data.top3_probability.to_numpy(float))
    f = f.merge(known, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    f["day"] = pd.to_datetime(f.race_date)
    return f.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)


def tensors(data, r):
    """(values n x RUNS x items with 0 where unknown, known the same shape, context n x RUNS x contexts, there n x RUNS)."""
    first = K.link(data.reset_index(drop=True), r)[:, 0]
    horse = r.horse_id.astype(str).to_numpy()
    at = np.where(first[:, None] >= 0, first[:, None] - np.arange(RUNS), -1)
    own = data.horse_id.astype(str).to_numpy()
    there = at >= 0
    there[there] = horse[at[there]] == np.broadcast_to(own[:, None], at.shape)[there]
    at = np.where(there, at, 0)
    scale = {"idm": 10, "soten": 10, "ten": 10, "agari": 10, "pace": 10}
    raw = np.stack([(r[i].to_numpy(float) - (45 if i in ("idm",) else 0)) / scale.get(i, 1) for i in ITEMS], axis=1)
    raw = (raw - np.nanmean(raw, 0)) / np.nanstd(raw, 0)
    value = np.clip(raw, -4, 4)[at]
    known = np.isfinite(value) & there[:, :, None]
    col = lambda name: r[name].to_numpy()[at]  # noqa: E731
    day = pd.to_datetime(data.race_date).to_numpy()
    level = data.idm.astype(float).groupby(data.race_id).transform("mean").to_numpy()
    size = data.groupby("race_id").horse_id.transform("size").to_numpy()
    venue = lambda x: pd.Series(x).astype(str).str[4:6].to_numpy()  # noqa: E731
    days = (day[:, None] - r.day.to_numpy()[at]) / np.timedelta64(1, "D")
    context = np.stack([
        (col("track_code") == data.track_code.to_numpy()[:, None]).astype(float),
        -np.abs(np.log(col("distance").astype(float) / data.distance.to_numpy(float)[:, None])) * 5,
        (venue(r.race_id)[at] == venue(data.race_id.to_numpy())[:, None]).astype(float),
        -np.log(np.clip(days, 7, 1500) / 60),
        -np.broadcast_to(np.arange(RUNS) / 3.0, at.shape),
        -np.abs(np.nan_to_num(col("level").astype(float) - level[:, None])) / 10,
        (r.jockey_id.astype(str).to_numpy()[at] == data.jockey_id.astype(str).to_numpy()[:, None]).astype(float),
        col("trouble").astype(float),
        -np.abs(col("n").astype(float) - size[:, None]) / 5,
    ], axis=2)
    require(np.isfinite(context[there]).all() and (days[there] >= K.LAG_DAYS).all(), "RUN_POOL_CONTEXT")
    return (np.where(known, value, 0).astype("float32"), known.astype("float32"), np.where(there[:, :, None], context, 0).astype("float32"),
            there.astype("float32"))


def start(contexts, items):
    """Head 0 begins at the newest runs, head 1 at the runs like today's race; no item counts yet."""
    theta = np.zeros((HEADS, contexts))
    theta[0, 3:5], theta[1, 0:3] = 0.5, 0.5
    return np.r_[theta.ravel(), np.zeros(HEADS), np.zeros(HEADS * items)]


def split(w, contexts, items):
    a, b = HEADS * contexts, HEADS * contexts + HEADS
    return w[:a].reshape(HEADS, contexts), w[a:b], w[b:].reshape(HEADS, items)


def pooled(theta, kappa, t):
    """[(weights, denominators, pooled values)] of the heads."""
    value, known, context, there = t
    out = []
    for h in range(HEADS):
        e = np.exp(np.clip(context @ theta[h].astype("float32"), -15, 15)) * there
        below = np.einsum("nr,nrk->nk", e, known) + np.exp(kappa[h])
        out.append((e, below, np.einsum("nr,nrk->nk", e, value) / below))
    return out


def predict(w, t):
    theta, kappa, beta = split(w, t[2].shape[2], t[0].shape[2])
    return sum(p @ b for (_, _, p), b in zip(pooled(theta, kappa, t), beta, strict=True))


def fit(t, extra, loss, size, *, conditional=True, iterations=150):
    """Weights of the pooled score and of `extra` columns (the market carry), by `loss(score) -> (value, d/dscore)`,
    the mean over `size` observations.
    `conditional=False`: every run weighs by its age and order only (the control for the matching)."""
    value, known, context, _ = t
    c, m, e = context.shape[2], value.shape[2], extra.shape[1]
    free = np.ones(HEADS * c, bool)
    if not conditional:
        free = np.tile(np.isin(CONTEXT, ("days", "order")), HEADS)
    begin = start(c, m)
    begin[:HEADS * c] *= free
    prior = np.r_[np.full(HEADS * c + HEADS, SPREAD["theta"]), np.full(HEADS * m, SPREAD["beta"])] ** -2 / (2 * size)

    def total(w):
        theta, kappa, beta = split(w[e:], c, m)
        heads = pooled(theta, kappa, t)
        s = extra @ w[:e] + sum(p @ b for (_, _, p), b in zip(heads, beta, strict=True))
        f, g = loss(s)
        grads, g32 = [], g.astype("float32")
        gt, gk, gb = np.zeros((HEADS, c)), np.zeros(HEADS), np.zeros((HEADS, m))
        for h, (a, below, p) in enumerate(heads):
            gb[h] = g @ p
            q = beta[h].astype("float32") / below
            gk[h] = -(g @ (p * q).sum(1)) * np.exp(kappa[h])
            per = (np.einsum("nk,nrk->nr", q, value) - np.einsum("nk,nrk->nr", q * p, known)) * a * g32[:, None]
            gt[h] = np.einsum("nr,nrc->c", per, context)
        away = w[e:] - begin
        grads = np.r_[extra.T @ g, np.r_[gt.ravel() * free, gk, gb.ravel()] + 2 * prior * away]
        return f + (prior * away ** 2).sum(), grads

    r = minimize(total, np.r_[np.zeros(e), begin], jac=True, method="L-BFGS-B", options={"maxiter": iterations})
    return r.x


def winner_loss(p, won, race):
    """Mean winner log loss of p moved by exp(score); races without exactly one winner do not count (rows of a race together)."""
    code = pd.factorize(race)[0]
    first = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    require(len(first) == code[-1] + 1, "RUN_POOL_RACE_ORDER")
    good = np.add.reduceat(won, first) == 1
    lp, y, use, n = np.log(p), won * good[code], good[code], good.sum()

    def loss(s):
        z = lp + s
        e = np.exp(z - np.maximum.reduceat(z, first)[code])
        q = e / np.add.reduceat(e, first)[code]
        return -np.log(q[y == 1]).sum() / n, (q * use - y) / n

    return loss


def place_loss(p, y, race):
    """Mean two-valued loss of p moved by the score on the logit, the score centred within the race as it is applied."""
    z, code = P._logit(np.clip(p, 1e-9, 1 - 1e-9)), pd.factorize(race)[0]
    n = np.bincount(code)
    centred = lambda x: x - (np.bincount(code, x) / n)[code]  # noqa: E731

    def loss(s):
        v = z + centred(s)
        return np.mean(np.logaddexp(0, v) - y * v), centred(1 / (1 + np.exp(-v)) - y) / len(y)

    return loss


def check(data, r, t):
    """Changing every run less than 7 days old or later must not move one day's rows."""
    day = pd.Timestamp("2021-06-06")
    some = pd.to_datetime(data.race_date).eq(day).to_numpy()
    require(some.sum() > 100, "RUN_POOL_CHECK_DAY")
    noise = r.copy()
    late = noise.day.gt(day - pd.Timedelta(days=K.LAG_DAYS)).to_numpy()
    # the scale of the items comes from every run: compare the raw rows picked instead of the scaled values
    a, b = K.link(data.loc[some].reset_index(drop=True), r), K.link(data.loc[some].reset_index(drop=True), noise.loc[~late].reset_index(drop=True))
    key = lambda q, i: [(q.race_id[j], q.horse_id[j]) if j >= 0 else None for j in i.ravel()]  # noqa: E731
    require(key(r, a) == key(noise.loc[~late].reset_index(drop=True), b), "RUN_POOL_SEES_THE_FUTURE")
    return int(some.sum())


def build():
    require(not (HOME / "tensors.npz").exists(), "RUN_POOL_EXISTS")
    data, _ = P.frame()
    r = runs(data)
    t = tensors(data, r)
    checked = check(data, r, t)
    HOME.mkdir(parents=True, exist_ok=True)
    np.savez(HOME / "tensors.npz", value=t[0], known=t[1], context=t[2], there=t[3])
    data[["race_id", "horse_id", "horse_number"]].astype(str).to_parquet(HOME / "rows.parquet", index=False)
    return {"rows": len(data), "runs": len(r), "checked_rows": checked, "mean_runs": round(float(t[3].sum(1).mean()), 2),
            "known": dict(zip(ITEMS, (t[1].sum((0, 1)) / t[3].sum()).round(3).tolist(), strict=True)),
            "context_mean": dict(zip(CONTEXT, (t[2].sum((0, 1)) / t[3].sum()).round(2).tolist(), strict=True))}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))
