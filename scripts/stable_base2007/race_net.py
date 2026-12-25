"""レースの相手全体と、各馬の過去 8 走を読む小さなニューラルネット(2026-12-24・研究用・numpy だけ)。当日のオッズは読まない。

- 入力 1(馬ごと):平地の土台 + S+K の入力(second_stage_confirm.inputs と同じ列)。数の列は順位を正規分布の値に直し、欠けは 0 と印。
  同じレースの平均との差も並べる。競馬場・条件・グレード・性・芝ダートは 0/1 の列。
- 入力 2(過去 8 走):run_pool・run_deep と同じ 40 項目 + 今回との近さ 9 + 今回の条件 5(7 日以上前の平地の走だけ)。尺度も同じ。
- 形:過去走を 1 走ずつ読む層 → 4 通りの注意で平均 → 馬ごとの層 → レースの平均を足した層 → 1 頭 1 つの点数。
- 学び方:1〜3 着の順の損失(PL・重み 1 / 0.5 / 0.25)。その年より前の年(2007 年から)だけで学ぶ。種の違う SEEDS 本の点数を平均する。
- 大きさ・長さは 2021 年だけを見て決めた(2022 年以降は見ていない)。

    live/.venv/bin/python -m scripts.stable_base2007.race_net build                 # 材料
    live/.venv/bin/python -m scripts.stable_base2007.race_net fit --year 2021 --seed 1
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri

from scripts.jrdb_morning184.common import file_sha
from scripts.validation_ledger import ROOT

from . import candidates, develop
from . import place_stage as P
from . import run_deep as D
from . import run_pool as RP
from . import second_stage_confirm as SC
from .build import require

HOME = ROOT / "artifacts/stable-base2007/race-net"
KEY = ["race_id", "horse_id"]
FIRST, SEEDS = 2007, 3
CATEGORIES = {"venue_code": 10, "joken_code": 14, "grade_code": 10, "sex_code": 3, "track_code": 2}  # column: most values kept
LEFT_OUT = {"jockey_id", "trainer_id", "sire_line", "damsire_line", *CATEGORIES}
SHAPE = {"run": 128, "heads": 4, "horse": 384, "race": 96, "drop_in": 0.1, "drop": 0.25}
LEARN = {"epochs": 14, "rate": 1.5e-3, "decay": 0.02, "races": 256, "warm": 200}
ORDER = (1.0, 0.5, 0.25)
PARTS = ("x", "c", "r", "t")


# ---------------------------------------------------------------- the material
def rows():
    """Every flat runner of a finished race since 2007 with the foundation's inputs, races together in time order."""
    m = candidates.CANDIDATES["jrdb_sk"].make(develop._load(SC.ROWS)[0])
    return m.assign(race_id=m.race_id.astype(str), horse_id=m.horse_id.astype(str)).sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)


def numbers():
    return [c for c in SC.inputs() if c not in LEFT_OUT]


def table(frame):
    """n x columns of the numeric inputs, missing as nan."""
    return np.column_stack([pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype="float32", na_value=np.nan) for c in numbers()])


def text(frame, column):
    return frame[column].astype("string").fillna("?")


def kinds(frame):
    """{column: its most frequent values}, by which `flags` makes its 0/1 columns."""
    return {c: [str(v) for v in text(frame, c).value_counts().index[:n]] for c, n in CATEGORIES.items()}


def flags(frame, values):
    return np.column_stack([(text(frame, c) == v).to_numpy("float32") for c, some in values.items() for v in some])


def today(frame, distance, there):
    """n x RUNS x 5: run_deep's conditions of today, on the scale of the net."""
    wide = lambda x: np.broadcast_to(np.asarray(x, float)[:, None], there.shape)  # noqa: E731
    size = frame.groupby("race_id").race_id.transform("size")
    here = np.log(frame.distance.to_numpy(float)[:, None] / distance)
    out = np.stack([here, wide((frame.distance.astype(float) - 1600) / 400), wide(frame.track_code.eq(1)), wide((size - 14) / 3), wide((there.sum(1) - 4) / 3)], axis=2)
    return np.where(there[..., None], out, 0)


def build(home=HOME):
    require(not home.exists(), "RACE_NET_EXISTS")
    data, _ = P.frame()
    r, m = D.table(data), rows()
    value, _, context, there = RP.tensors(m, r)
    i, seen = D.at(m, r)
    require(np.array_equal(seen, there > 0), "RACE_NET_RUNS")
    cut = pd.to_datetime(m.race_date).to_numpy().astype("datetime64[D]").astype(int) - D.K.LAG_DAYS
    raw = np.concatenate([r[D.OWN].to_numpy(float)[i], D.rivals(r, i, seen, cut)], axis=2)
    raw[~seen] = np.nan
    flat = raw[m.race_date.astype(str).ge("2011-01-01").to_numpy()].reshape(-1, len(D.NEW))  # the scale of the present material
    scaled = np.clip((raw - np.nanmean(flat, 0)) / np.nanstd(flat, 0), -4, 4)
    home.mkdir(parents=True)
    out = np.lib.format.open_memmap(home / "r.npy", "w+", "float32", (len(m), RP.RUNS, value.shape[2] + len(D.NEW) + context.shape[2] + 5))
    a, b, c = value.shape[2], value.shape[2] + len(D.NEW), value.shape[2] + len(D.NEW) + context.shape[2]
    out[:, :, :a], out[:, :, a:b], out[:, :, b:c] = value, np.where(np.isfinite(scaled) & seen[..., None], scaled, 0), context
    out[:, :, c:] = today(m, r.distance.to_numpy(float)[i], seen)
    out.flush()
    np.save(home / "t.npy", there)
    np.save(home / "x.npy", table(m))
    values = kinds(m)
    np.save(home / "c.npy", flags(m, values))
    m[["race_date", *KEY, "horse_number", "finish_order", "win", "top3"]].astype({"race_date": str}).to_parquet(home / "rows.parquet", index=False)
    note = {"rows": len(m), "races": int(m.race_id.nunique()), "columns": numbers(), "kinds": values, "files": {p: file_sha(home / f"{p}.npy") for p in PARTS} | {"rows": file_sha(home / "rows.parquet")}}
    (home / "material.json").write_text(json.dumps(note, ensure_ascii=False, indent=1))
    return {k: note[k] for k in ("rows", "races")}


# ---------------------------------------------------------------- the columns as the net reads them
def knots(x):
    """How each numeric column becomes a number near a standard normal one; from the learning rows only."""
    out = []
    for v in x.T:
        v = v[~np.isnan(v)]
        g = np.unique(np.quantile(v, np.linspace(0, 1, 201))) if len(v) else np.zeros(1)
        if len(g) < 2:
            out.append(("none", []))
        elif len(g) < 12:
            out.append(("scale", [float(v.mean(dtype=float)), float(v.std(dtype=float))]))
        else:
            out.append(("rank", g.tolist()))
    return {"columns": out, "missing": np.flatnonzero(np.isnan(x).mean(0) > 0.01).tolist()}


def read(x, c, first, how):
    """(columns, their distance from the mean of the race, missing marks, flags) as float32."""
    out, gone = np.zeros(x.shape, "float32"), np.isnan(x)
    for j, (kind, g) in enumerate(how["columns"]):
        if kind == "scale":
            out[:, j] = (x[:, j] - g[0]) / g[1]
        elif kind == "rank":
            out[:, j] = ndtri(np.interp(x[:, j], g, np.linspace(.002, .998, len(g))))
    out[gone] = 0
    np.clip(out, -4, 4, out=out)
    size = np.diff(np.r_[first, len(x)])
    away = out - np.repeat(np.add.reduceat(out, first, axis=0) / size[:, None].astype("float32"), size, axis=0)
    return np.concatenate([out, away, gone[:, how["missing"]].astype("float32"), c], axis=1)


def races(ids):
    first = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    require(len(first) == len(pd.unique(ids)), "RACE_NET_ORDER")
    return first, np.diff(np.r_[first, len(ids)])


# ---------------------------------------------------------------- the net
def order_loss(score, rank, first, size):
    """(mean loss of the order of the first three, its slope); a place that not exactly one horse holds does not count."""
    e = np.exp((score - np.repeat(np.maximum.reduceat(score, first), size)).astype(float))
    left, slope, loss = np.ones(len(e)), np.zeros(len(e)), 0.0
    for place, weight in enumerate(ORDER, 1):
        y = (rank == place).astype(float)
        good = np.repeat(np.add.reduceat(y, first) == 1, size)
        p = e * left / np.repeat(np.add.reduceat(e * left, first), size)
        slope += weight * good * (p - y)
        loss -= weight * np.log(p[(y > 0) & good]).sum()
        left = left * (1 - y)
    return loss / len(first), slope / len(first)


def chances(score, first, size):
    e = np.exp(score - np.repeat(np.maximum.reduceat(score, first), size))
    return e / np.repeat(np.add.reduceat(e, first), size)


class Net:
    """score = dense(race(horse(columns, attention over the past runs))) + a linear part."""

    NAMES = ("run", "run0", "look", "horse", "horse0", "race", "race0", "out", "line")

    def __init__(self, columns, items, seed, shape=SHAPE):
        s, self.shape, self.rng = shape, shape, np.random.default_rng(seed)
        wide = columns + s["run"] * s["heads"]
        make = lambda a, b, g=1.0: (self.rng.standard_normal((a, b)) * np.sqrt(2 / a) * g).astype("float32")  # noqa: E731
        zero = lambda *n: np.zeros(n, "float32")  # noqa: E731
        self.w = dict(zip(self.NAMES, (make(items, s["run"]), zero(s["run"]), make(s["run"], s["heads"], .1), make(wide, s["horse"]), zero(s["horse"]),
                                       make(2 * s["horse"], s["race"]), zero(s["race"]), make(s["race"], 1, .1), zero(wide, 1)), strict=True))
        self.m, self.v, self.steps, self.columns = {k: np.zeros_like(a) for k, a in self.w.items()}, {k: np.zeros_like(a) for k, a in self.w.items()}, 0, columns

    def _kept(self, shape, drop):
        return (self.rng.random(shape, dtype="float32") > drop) / np.float32(1 - drop)

    def forward(self, x, r, t, first, size, learn=False):
        w, s, c = self.w, self.shape, {}
        n, runs, items = r.shape
        r = r.reshape(-1, items)
        if learn and s["drop_in"]:
            x, r = x * self._kept(x.shape, s["drop_in"]), r * self._kept(r.shape, s["drop_in"])
        a = r @ w["run"] + w["run0"]
        e = np.maximum(a, 0)
        look = (e @ w["look"]).reshape(n, runs, -1)
        there = t[..., None] > 0
        look = np.where(there, look, -1e9)
        share = np.exp(look - look.max(1, keepdims=True)) * there
        share = (share / np.maximum(share.sum(1, keepdims=True), 1e-9)).astype(e.dtype)
        e3 = e.reshape(n, runs, -1)
        pooled = share.transpose(0, 2, 1) @ e3
        z = np.concatenate([x, pooled.reshape(n, -1)], axis=1)
        b = z @ w["horse"] + w["horse0"]
        h = np.maximum(b, 0)
        if learn and s["drop"]:
            c["h"] = self._kept(h.shape, s["drop"])
            h = h * c["h"]
        mean = np.add.reduceat(h, first, axis=0) / size[:, None].astype(h.dtype)
        u = np.concatenate([h, np.repeat(mean, size, axis=0)], axis=1)
        d = u @ w["race"] + w["race0"]
        g = np.maximum(d, 0)
        if learn and s["drop"]:
            c["g"] = self._kept(g.shape, s["drop"])
            g = g * c["g"]
        c |= {"r": r, "a": a, "e3": e3, "share": share, "z": z, "b": b, "u": u, "d": d, "gate": g}
        return (g @ w["out"] + z @ w["line"])[:, 0], c

    def slopes(self, x, r, t, rank, first, size):
        """(loss, {weight: slope}) of one batch."""
        w, s = self.w, self.shape
        score, c = self.forward(x, r, t, first, size, learn=True)
        loss, slope = order_loss(score, rank, first, size)
        top = slope.astype(score.dtype)[:, None]
        dd = (top @ w["out"].T) * c.get("g", 1) * (c["d"] > 0)
        du, k = dd @ w["race"].T, s["horse"]
        back = np.add.reduceat(du[:, k:], first, axis=0) / size[:, None].astype(du.dtype)
        db = (du[:, :k] + np.repeat(back, size, axis=0)) * c.get("h", 1) * (c["b"] > 0)
        dz = db @ w["horse"].T + top @ w["line"].T
        n, runs, e = c["e3"].shape
        dp = dz[:, self.columns:].reshape(n, s["heads"], e)
        share, e3 = c["share"], c["e3"]
        q = e3 @ dp.transpose(0, 2, 1)
        dlook = share * (q - (q * share).sum(1, keepdims=True))
        da = ((share @ dp).reshape(-1, e) + dlook.reshape(-1, s["heads"]) @ w["look"].T) * (c["a"] > 0)
        return loss, {"run": c["r"].T @ da, "run0": da.sum(0), "look": e3.reshape(-1, e).T @ dlook.reshape(-1, s["heads"]), "horse": c["z"].T @ db, "horse0": db.sum(0),
                      "race": c["u"].T @ dd, "race0": dd.sum(0), "out": c["gate"].T @ top, "line": c["z"].T @ top}

    def step(self, slopes, rate, decay):
        self.steps += 1
        for k, g in slopes.items():
            m, v, w = self.m[k], self.v[k], self.w[k]
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            move = m * np.float32(rate / (1 - .9 ** self.steps)) / (np.sqrt(v * np.float32(1 / (1 - .999 ** self.steps))) + np.float32(1e-8))
            if w.ndim == 2:
                move += np.float32(rate * decay) * w
            w -= move

    def score(self, x, r, t, first, size, some=400):
        out = []
        for i in range(0, len(first), some):
            j = min(i + some, len(first))
            at = slice(first[i], first[j - 1] + size[j - 1])
            out.append(self.forward(np.asarray(x[at]), np.asarray(r[at]), np.asarray(t[at]), first[i:j] - first[i], size[i:j])[0])
        return np.concatenate(out).astype(float)


def learned(x, r, t, rank, first, size, seed, learn=LEARN, shape=SHAPE):
    net, rng = Net(x.shape[1], r.shape[2], seed, shape), np.random.default_rng(seed + 1)
    batches = len(first) // learn["races"]
    total = learn["epochs"] * batches
    for _ in range(learn["epochs"]):
        order = rng.permutation(len(first))
        for b in range(batches):
            g = np.sort(order[b * learn["races"]:(b + 1) * learn["races"]])
            n = size[g]
            begin = np.r_[0, np.cumsum(n)[:-1]]
            at = np.repeat(first[g] - begin, n) + np.arange(n.sum())
            _, slopes = net.slopes(x[at], r[at], t[at], rank[at], begin, n)
            k = net.steps + 1
            net.step(slopes, learn["rate"] * min(1, k / learn["warm"]) * .5 * (1 + np.cos(np.pi * k / total)), learn["decay"])
    return net


# ---------------------------------------------------------------- one year
def fold(year, home=HOME):
    """(rows since 2007 up to the year, whether they may be learned from)."""
    q = pd.read_parquet(home / "rows.parquet")
    y = q.race_date.str[:4].astype(int).to_numpy()
    q = q.loc[y <= year].reset_index(drop=True)
    require(q.race_date.is_monotonic_increasing, "RACE_NET_ORDER")
    return q, y[:len(q)] < year


def fit(year, seed, home=HOME):
    path = home / "fits" / f"{year}-{seed}"
    require(not path.with_suffix(".parquet").exists(), "RACE_NET_FIT_EXISTS")
    began, (q, past) = time.monotonic(), fold(year, home)
    a, n = {p: np.load(home / f"{p}.npy", mmap_mode="r")[:len(q)] for p in PARTS}, int(past.sum())
    first, size = races(q.race_id.to_numpy(str))
    how = knots(np.asarray(a["x"][:n]))
    x = read(np.asarray(a["x"]), np.asarray(a["c"]), first, how)
    rank = q.finish_order.fillna(0).to_numpy(int)
    old = first < n
    net = learned(x[:n], a["r"], a["t"], rank, first[old], size[old], seed)
    late, begin = slice(n, len(q)), first[~old] - n
    score = net.score(x[late], a["r"][late], a["t"][late], begin, size[~old])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), **net.w)
    note = {"year": year, "seed": seed, "learned_through": q.race_date[n - 1], "races_learned": int(old.sum()), "how": how, "shape": SHAPE, "learn": LEARN, "order": ORDER,
            "code_sha": file_sha(__file__), "material_sha": file_sha(home / "material.json"), "seconds": round(time.monotonic() - began)}
    path.with_suffix(".json").write_text(json.dumps(note))
    q.loc[~past, KEY].assign(score=score).to_parquet(path.with_suffix(".parquet"), index=False)
    told = {k: note[k] for k in ("year", "seed", "learned_through", "races_learned", "seconds")}
    if year == 2021:  # the year the shape was chosen on; the other years are scored only by the frozen steps
        told["winner_nll"] = round(float(-np.log(chances(score, begin, size[~old])[rank[late] == 1]).mean()), 4)
    return told


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    f = sub.add_parser("fit")
    f.add_argument("--year", type=int, required=True)
    f.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    print(json.dumps(build() if a.command == "build" else fit(a.year, a.seed)), flush=True)


if __name__ == "__main__":
    main()
