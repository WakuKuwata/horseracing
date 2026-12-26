"""race_net の第 2 版(2026-12-25・研究用・numpy だけ)。当日のオッズは入力に使わない。

race_net(v56 のネット)から変えられるところ(SHAPE・LEARN で選ぶ。形は 2019〜21 年だけを見て決める):
- 相手との比べ方:馬ごとの層のあとで、同じレースの相手 1 頭ずつに注意を向ける(rivals)
- 過去走の相手の強さ:全馬の過去走を一度に解いた力(ability の plain)を、対象の日の 7 日前までの走りだけで解き直し、
  過去走 1 つずつに、相手の今の見方での強さと、それで直した自分の値を付ける(LEVEL)
- 過去走の読み方:前の走との並び(pair)、馬の今日の列で決まる注意(ask)、最大 12 走
- 学び方:着差・着順の割合を当てる副の問題(margin)、過去のレースの確定オッズを当てる副の問題(market)。どちらも学習の答えだけに使い、入力には無い

    live/.venv/bin/python -m scripts.stable_base2007.race_net2 build
    live/.venv/bin/python -m scripts.stable_base2007.race_net2 try --name base --year 2021 --seed 1 --set '{"rivals": 0}'
"""

from __future__ import annotations

import argparse
import json
import os
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import file_sha
from scripts.validation_ledger import ROOT

from . import ability as A
from . import market_gap as G
from . import place_stage as P
from . import race_net as N
from . import run_deep as D
from . import run_pool as RP
from . import tape as t_
from .build import require
from .tape import T

HOME = ROOT / "artifacts/stable-base2007/race-net2"
KEY, RUNS = N.KEY, 12
LEVEL = ["rival_mean", "rival_best3", "own_value"]  # of one past run, as the solve of the target day sees it
PARTS = ("x", "c", "r", "t")
SHAPE = {"runs": 8, "level": 0, "ability": 0, "run": 128, "pair": 0, "heads": 4, "ask": 0, "horse": 384, "rivals": 0, "race": 96, "drop_in": .1, "drop": .25}
LEARN = {"epochs": 14, "rate": 1.5e-3, "decay": .02, "races": 256, "warm": 200, "margin": 0.0, "market": 0.0, "since": 2007}


# ---------------------------------------------------------------- the material
def levels(m, r, i, seen, a=None):
    """(n x RUNS x LEVEL, the horse's own solved strength): every past run seen from 7 days before the target day."""
    a = A.runs() if a is None else a
    x, blocks = A.design(a, "plain")
    setting = json.loads((A.HOME / "setting.json").read_text())["chosen"]
    held = np.concatenate([np.full(n, setting.get(k, A.LOOSE)) for k, n in blocks])
    day, y, code = a.day.to_numpy(), a.gap.to_numpy(float), pd.factorize(a.race_id)[0]
    row = pd.Series(np.arange(len(a)), index=pd.MultiIndex.from_frame(a[KEY]))
    of_run = row.reindex(pd.MultiIndex.from_frame(r[KEY].astype(str))).fillna(-1).to_numpy(int)
    of_card = row.reindex(pd.MultiIndex.from_frame(m[KEY])).fillna(-1).to_numpy(int)
    runs = np.where(seen, of_run[i], -1)
    out, own, b = np.full((*i.shape, len(LEVEL)), np.nan), np.full(len(m), np.nan), np.zeros(x.shape[1])
    target = A.days(m.race_date)
    for d in np.unique(target):
        first, last = np.searchsorted(day, [d - A.LAG - A.SPAN + 1, d - A.LAG + 1])
        use = first + np.flatnonzero(np.isfinite(y[first:last]))
        if not len(use):
            continue
        b = A.solve(x[use], y[use], code[use], .5 ** ((d - day[use]) / setting["half"]), held, b, True)
        q = pd.DataFrame({"race": code[first:last], "h": x[first:last] @ b, "y": y[first:last]})
        g = q.groupby("race")
        total, n = g.h.transform("sum"), g.h.transform("size")
        level = (q.y - q.h).groupby(q.race).transform("mean")
        rank = g.h.rank(method="first", ascending=False)
        best4, h4 = q.h.where(rank.le(4)).groupby(q.race).transform("sum"), q.h.where(rank.eq(4)).groupby(q.race).transform("sum")
        three = np.where(rank.le(3), best4 - q.h, best4 - h4) / 3  # the best three of the others (four runners at least)
        value = np.column_stack([(total - q.h) / (n - 1).where(n > 1), np.where(n >= 5, three, np.nan), q.y - level])
        on = np.flatnonzero(target == d)
        at = runs[on]
        ok = (at >= first) & (at < last)
        out[on] = np.where(ok[..., None], value[np.where(ok, at - first, 0)], np.nan)
        k = of_card[on]
        own[on] = np.where(k >= 0, x[np.where(k >= 0, k, 0)] @ b, np.nan)
    return out, own


def answers(m):
    """What the side questions are asked about: today's margin, place and final odds. Never an input."""
    f = pd.read_parquet(RP.FORM, columns=["race_id", "horse_id", "finish_time", "distance"]).astype(dict.fromkeys(KEY, str))
    q = m[[*KEY, "horse_number", "finish_order"]].merge(f, on=KEY, how="left", validate="one_to_one")
    p = pd.read_parquet(G.PANEL, columns=["race_id", "horse_number", "fin_win"]).astype({"race_id": str})
    q = q.merge(p, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    ran = q.finish_order.gt(0) & q.finish_time.gt(0)
    time_ = q.finish_time.where(ran)
    n = ran.groupby(q.race_id).transform("sum")
    return pd.DataFrame({"gap": -((time_ - time_.groupby(q.race_id).transform("min")) / q.distance * 1000).clip(upper=3), "place": (.5 - (q.finish_order - 1) / (n - 1).clip(lower=1)).where(ran),
                         "price": (1 / q.fin_win).where(q.fin_win.ge(1))}).astype("float32")


def build(home=HOME):
    require(not home.exists(), "RACE_NET2_EXISTS")
    data, _ = P.frame()
    r, m = D.table(data), N.rows()
    with patch.object(RP, "RUNS", RUNS):
        value, _, context, there = RP.tensors(m, r)
        i, seen = D.at(m, r)
        require(np.array_equal(seen, there > 0), "RACE_NET2_RUNS")
        cut = A.days(m.race_date) - D.K.LAG_DAYS
        raw = np.concatenate([r[D.OWN].to_numpy(float)[i], D.rivals(r, i, seen, cut)], axis=2)
    level, own = levels(m, r, i, seen)
    raw = np.concatenate([raw, level], axis=2)
    raw[~seen] = np.nan
    flat = raw[m.race_date.astype(str).ge("2011-01-01").to_numpy()].reshape(-1, raw.shape[2])
    mean, width = np.nanmean(flat, 0), np.nanstd(flat, 0)
    scaled = np.clip((raw - mean) / width, -4, 4)
    new = np.where(np.isfinite(scaled) & seen[..., None], scaled, 0)
    k = len(D.NEW)
    home.mkdir(parents=True)
    r_ = np.concatenate([value, new[..., :k], context, N.today(m, r.distance.to_numpy(float)[i], seen), new[..., k:]], axis=2).astype("float16")
    np.save(home / "r.npy", r_)
    np.save(home / "t.npy", there)
    np.save(home / "x.npy", np.column_stack([N.table(m), own.astype("float32")]))
    values = N.kinds(m)
    np.save(home / "c.npy", N.flags(m, values))
    pd.concat([m[["race_date", *KEY, "horse_number", "finish_order", "win", "top3"]].astype({"race_date": str}), answers(m)], axis=1).to_parquet(home / "rows.parquet", index=False)
    note = {"rows": len(m), "races": int(m.race_id.nunique()), "columns": [*N.numbers(), "ability"], "kinds": [[c, v] for c, v in values.items()],
            "scale": [mean.tolist(), width.tolist()], "level_known": np.isfinite(level[seen]).mean(0).round(4).tolist(), "ability_known": float(np.isfinite(own).mean()),
            "files": {p: file_sha(home / f"{p}.npy") for p in PARTS} | {"rows": file_sha(home / "rows.parquet")}}
    (home / "material.json").write_text(json.dumps(note, ensure_ascii=False, indent=1))
    return {k: note[k] for k in ("rows", "races", "level_known", "ability_known")}


# ---------------------------------------------------------------- the net
class Net:
    def __init__(self, columns, items, seed, s, sides=(), kind="float32"):
        self.s, self.rng, self.columns, self.kind = s, np.random.default_rng(seed), columns, kind
        self.w = {}
        e, h = s["run"], s["horse"]
        make = lambda a, b, g=1.0: (self.rng.standard_normal((a, b)) * np.sqrt(2 / a) * g).astype(kind)  # noqa: E731
        zero = lambda *n: np.zeros(n, kind)  # noqa: E731
        w = {"run": make(items, e), "run0": zero(e), "look": make(e, s["heads"], .1)}
        if s["pair"]:
            w |= {"pair": make(2 * e, e, .5), "pair0": zero(e)}
        if s["ask"]:
            w |= {"ask": make(columns, s["heads"] * s["ask"], .1), "told": make(e, s["ask"], .5)}
        wide = columns + e * s["heads"]
        w |= {"horse": make(wide, h), "horse0": zero(h)}
        if s["rivals"]:
            w |= {"q": make(h, s["rivals"] * 4, .5), "k": make(h, s["rivals"] * 4, .5), "v": make(h, s["rivals"] * 4, .5)}
        w |= {"race": make(2 * h + 4 * s["rivals"], s["race"]), "race0": zero(s["race"]), "out": make(s["race"], 1, .1), "line": zero(wide, 1)}
        for a in sides:
            w |= {f"{a}_out": make(s["race"], 2 if a == "margin" else 1, .1), f"{a}_line": zero(wide, 2 if a == "margin" else 1)}
        self.w, self.sides = w, tuple(sides)
        self.m, self.v, self.steps = {k: np.zeros_like(a) for k, a in w.items()}, {k: np.zeros_like(a) for k, a in w.items()}, 0

    def _kept(self, a, drop, learn):
        if not learn or not drop:
            return a
        return t_.times(a, ((self.rng.random(a.v.shape, dtype="float32") > drop) / np.float32(1 - drop)).astype(self.kind))

    def forward(self, x, r, t, first, size, learn=False):
        """({output: T}, the weights as T)."""
        s, w = self.s, {k: T(a) for k, a in self.w.items()}
        n, runs, _ = r.shape
        there = t > 0
        x, r = self._kept(T(x), s["drop_in"], learn), self._kept(T(r), s["drop_in"], learn)
        e = t_.relu(t_.plus(t_.dot(r, w["run"]), w["run0"]))
        if s["pair"]:
            e = t_.times(e, there[..., None])
            e = t_.plus(e, t_.relu(t_.plus(t_.dot(t_.beside(e, t_.older(e)), w["pair"]), w["pair0"])))
        look = t_.turn(t_.dot(e, w["look"]), 0, 2, 1)
        if s["ask"]:
            ask = t_.shape(t_.dot(x, w["ask"]), n, s["heads"], s["ask"])
            look = t_.plus(look, t_.inner(ask, t_.turn(t_.dot(e, w["told"]), 0, 2, 1)))
        pooled = t_.inner(t_.shares(look, there[:, None, :]), e)
        z = t_.beside(x, t_.shape(pooled, n, -1))
        h = self._kept(t_.relu(t_.plus(t_.dot(z, w["horse"]), w["horse0"])), s["drop"], learn)
        parts = [h, t_.mean_of(h, first, size)]
        if s["rivals"]:
            at, k = t_.seats(first, size), s["rivals"]
            g, wide = at[2].shape
            q, key, v = (t_.turn(t_.shape(t_.seated(t_.dot(h, w[a]), at), g, wide, 4, k), 0, 2, 1, 3) for a in "qkv")
            share = t_.shares(t_.times(t_.inner(q, t_.turn(key, 0, 1, 3, 2)), np.asarray(k ** -.5, self.kind)), at[2][:, None, None, :])
            parts.append(t_.unseated(t_.shape(t_.turn(t_.inner(share, v), 0, 2, 1, 3), g, wide, 4 * k), at))
        top = self._kept(t_.relu(t_.plus(t_.dot(t_.beside(*parts), w["race"]), w["race0"])), s["drop"], learn)
        out = {"score": t_.plus(t_.dot(top, w["out"]), t_.dot(z, w["line"]))}
        for a in self.sides:
            out[a] = t_.plus(t_.dot(top, w[f"{a}_out"]), t_.dot(z, w[f"{a}_line"]))
        return out, w

    def slopes(self, x, r, t, y, first, size, learn, on=True):
        """(loss, {weight: slope}); y: {"rank", "gap", "place", "price"}."""
        out, w = self.forward(x, r, t, first, size, learn=on)
        loss, g = N.order_loss(out["score"].v[:, 0], y["rank"], first, size)
        tops = [(out["score"], g.astype(self.kind)[:, None])]
        if "margin" in out:
            a, b = margin_loss(out["margin"].v, np.column_stack([y["gap"], y["place"] * 2]), first, size)
            loss, tops = loss + learn["margin"] * a, [*tops, (out["margin"], (learn["margin"] * b).astype(self.kind))]
        if "market" in out:
            a, b = market_loss(out["market"].v[:, 0], y["price"], first, size)
            loss, tops = loss + learn["market"] * a, [*tops, (out["market"], (learn["market"] * b).astype(self.kind)[:, None])]
        t_.back(tops)
        return loss, {k: v.g for k, v in w.items()}

    step = N.Net.step

    def score(self, x, r, t, first, size, some=400):
        out = {}
        for i in range(0, len(first), some):
            j = min(i + some, len(first))
            at = slice(first[i], first[j - 1] + size[j - 1])
            for k, v in self.forward(np.asarray(x[at]).astype(self.kind), np.asarray(r[at]).astype(self.kind), np.asarray(t[at]), first[i:j] - first[i], size[i:j])[0].items():
                out.setdefault(k, []).append(v.v)
        return {k: np.concatenate(v).astype(float) for k, v in out.items()}


def margin_loss(v, y, first, size):
    """Mean squared distance, both seen from the mean of the race over the horses that finished."""
    ok = np.isfinite(y)
    n = np.repeat(np.maximum(np.add.reduceat(ok, first, axis=0), 1), size, axis=0)
    centred = lambda a: np.where(ok, a - np.repeat(np.add.reduceat(np.where(ok, a, 0), first, axis=0), size, axis=0) / n, 0)  # noqa: E731
    away = centred(v.astype(float)) - centred(np.nan_to_num(y))
    return .5 * (away ** 2).sum() / len(v), away / len(v)


def market_loss(v, price, first, size):
    """Cross entropy to the shares of the final odds; a race with a missing price does not count."""
    good = np.repeat(np.add.reduceat(~np.isfinite(price), first) == 0, size)
    q = np.where(good, np.nan_to_num(price), 1).astype(float)
    q = q / np.repeat(np.add.reduceat(q, first), size)
    p = N.chances(v.astype(float), first, size)
    return -(good * q * np.log(p)).sum() / len(first), good * (p - q) / len(first)


def learned(x, r, t, y, first, size, seed, learn, shape):
    sides = [a for a in ("margin", "market") if learn[a]]
    net, rng = Net(x.shape[1], r.shape[2], seed, shape, sides), np.random.default_rng(seed + 1)
    batches = len(first) // learn["races"]
    total = learn["epochs"] * batches
    for _ in range(learn["epochs"]):
        order = rng.permutation(len(first))
        for b in range(batches):
            g = np.sort(order[b * learn["races"]:(b + 1) * learn["races"]])
            n = size[g]
            begin = np.r_[0, np.cumsum(n)[:-1]]
            at = np.repeat(first[g] - begin, n) + np.arange(n.sum())
            _, slopes = net.slopes(x[at].astype("float32"), r[at].astype("float32"), t[at], {k: v[at] for k, v in y.items()}, begin, n, learn)
            k = net.steps + 1
            net.step(slopes, learn["rate"] * min(1, k / learn["warm"]) * .5 * (1 + np.cos(np.pi * k / total)), learn["decay"])
    return net


# ---------------------------------------------------------------- one year
def chosen(shape, items):
    """Which items of a past run the shape reads."""
    return np.arange(items - (0 if shape["level"] else len(LEVEL)))


def as_read(a, first, n, which, home):
    """The columns as the net reads them, kept in a file (half precision) that every fit of the year shares."""
    path = home / "read" / "-".join(map(str, which))
    if not path.with_suffix(".json").exists():
        raw = np.asarray(a["x"])
        raw = raw if which[2] else raw[:, :-1]
        how = N.knots(raw[:n])
        path.parent.mkdir(parents=True, exist_ok=True)
        own = path.with_name(f"{path.name}-{os.getpid()}")
        np.save(own.with_suffix(".npy"), N.read(raw, np.asarray(a["c"]), first, how).astype("float16"))
        os.replace(own.with_suffix(".npy"), path.with_suffix(".npy"))
        own.write_text(json.dumps(how))
        os.replace(own, path.with_suffix(".json"))
    return json.loads(path.with_suffix(".json").read_text()), np.load(path.with_suffix(".npy"), mmap_mode="r")


def fit(name, year, seed, changes=None, home=HOME, folder="tries"):
    path = home / folder / name / f"{year}-{seed}"
    require(not path.with_suffix(".parquet").exists(), "RACE_NET2_FIT_EXISTS")
    changes = changes or {}
    require(set(changes) <= {*SHAPE, *LEARN}, "RACE_NET2_SETTING")
    shape, learn = ({k: changes.get(k, v) for k, v in z.items()} for z in (SHAPE, LEARN))
    began, (q, past) = time.monotonic(), N.fold(year, home)
    begin_at = int((q.race_date.str[:4].astype(int) < learn["since"]).sum())
    a = {p: np.load(home / f"{p}.npy", mmap_mode="r")[begin_at:len(q)] for p in PARTS}
    q, past = q.iloc[begin_at:].reset_index(drop=True), past[begin_at:]
    n = int(past.sum())
    first, size = N.races(q.race_id.to_numpy(str))
    how, x = as_read(a, first, n, (year, learn["since"], shape["ability"]), home)
    items = chosen(shape, a["r"].shape[2])
    r, t = a["r"][:, :shape["runs"], :len(items)], np.asarray(a["t"][:, :shape["runs"]])
    y = {"rank": q.finish_order.fillna(0).to_numpy(int), **{k: q[k].to_numpy(float) for k in ("gap", "place", "price")}}
    old = first < n
    net = learned(x[:n], r, t, {k: v[:n] for k, v in y.items()}, first[old], size[old], seed, learn, shape)
    late, begin = slice(n, len(q)), first[~old] - n
    out = net.score(x[late], r[late], t[late], begin, size[~old])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), **net.w)
    note = {"year": year, "seed": seed, "learned_through": q.race_date[n - 1], "races_learned": int(old.sum()), "how": how, "shape": shape, "learn": learn, "order": N.ORDER,
            "code_sha": {f: file_sha(f) for f in (__file__, t_.__file__, N.__file__)}, "material_sha": file_sha(home / "material.json"), "seconds": round(time.monotonic() - began)}
    path.with_suffix(".json").write_text(json.dumps(note))
    q.loc[~past, KEY].assign(**{(k if v.shape[1] == 1 else f"{k}{i}"): v[:, i] for k, v in out.items() for i in range(v.shape[1])}).to_parquet(path.with_suffix(".parquet"), index=False)
    told = {"name": name, "year": year, "seed": seed, "seconds": note["seconds"]}
    if year <= 2021:  # the years the shape is chosen on
        told["winner_nll"] = round(float(-np.log(N.chances(out["score"][:, 0], begin, size[~old])[y["rank"][late] == 1]).mean()), 4)
    return told


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    f = sub.add_parser("try")
    f.add_argument("--name", required=True)
    f.add_argument("--year", type=int, required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--set", type=json.loads, default={})
    a = p.parse_args(argv)
    require(a.command == "build" or a.year <= 2021, "RACE_NET2_LATER_YEARS_ARE_NOT_TRIED")
    print(json.dumps(build() if a.command == "build" else fit(a.name, a.year, a.seed, a.set)), flush=True)


if __name__ == "__main__":
    main()
