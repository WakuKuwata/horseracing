"""第 19 回: 第 18 回の形に、過去走 8 走を 1 走ずつ読む点数を足して物差しで比べる(2026-12-23)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r19.py scan                 # 後付けの値の検査(2003〜2018 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/r19.py learn [YEAR …]        # 年ごとに、それより前の年だけで学ぶ(2005〜2018 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/r19.py simulate WORLD N0 N1  # 正解のわかる模擬(結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r19.py dev                   # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r19-prereg.json。2019 年以降は読まない。
- pool = 走ごとの 26 項目を「今回との近さ」の重みで平均し、足し算で読む。deep = pool + 走ごとに組み合わせを読む木。
- 学ぶのは、確定の市場 × 第 18 回の補正でもまだ外れる分(1 着の対数損失)。点数の重み b は、それより前の年の、学習に使っていない年の点数だけで決める。
- 木の本数(10 本刻み・150 本まで)も、それより前の年の、学習に使っていない年の損失だけで決める。
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import r15
import r18
import reads as D

from scripts.stable_base2007 import run_deep as RD
from scripts.stable_base2007 import run_pool as RP

r17, Y, R, KEYS, OUT = r18.r17, r18.Y, r18.R, r18.KEYS, D.OUT
ARMS = ("pool", "deep")
NAMES = {"pool": "1 走ずつの足し算", "deep": "足し算 + 木"}
START, STEP, STEPS, THREADS = 2005, 10, 15, 6  # 点数は 2005 年から・b と本数は 2007 年から
HEADS, M, C = RP.HEADS, len(D.ITEMS), len(D.NEAR)


# ---------- 材料 ----------
def final() -> pd.DataFrame:
    """第 18 回の形(45 列入りの木 + 文章)と、審判に入れる補正の全部。"""
    f = Y.with_text(r17.r16.trees(Y.with_text(Y.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    r17.OUT, keep = r18.OUT, Y.OUT
    f = r17.with_arms(f, ("both",))
    Y.OUT = r18.OUT
    f = Y.with_text(f, "both", "text_both", "final")
    Y.OUT = keep
    return f


class Pairs:
    """馬 × 過去走 1 つを 1 行にした表(馬の順)。"""

    def __init__(self, at: np.ndarray):
        there = np.load(OUT / "there.npy", mmap_mode="r")[at]
        self.n = len(at)
        self.row, run = np.nonzero(there)
        self.ptr = np.r_[0, np.cumsum(there.sum(1))]
        load = lambda name: np.load(OUT / f"{name}.npy", mmap_mode="r")  # noqa: E731
        self.x, self.near, self.today = (np.empty((len(run), w), "float32") for w in (M, C, len(D.TODAY)))
        value, near, today = load("value"), load("near"), load("today")
        for a in range(0, self.n, 50000):  # 一度に全部を読まない
            b = min(a + 50000, self.n)
            s, i, j = slice(self.ptr[a], self.ptr[b]), at[self.row[self.ptr[a] : self.ptr[b]]], run[self.ptr[a] : self.ptr[b]]
            lo, hi = at[a:b].min(), at[a:b].max() + 1
            for out, v in ((self.x, value), (self.near, near), (self.today, today)):
                out[s] = v[lo:hi][i - lo, j]
        self.known = np.isfinite(self.x).astype("float32")

    def blocks(self, n: int) -> list[tuple[int, int]]:
        cut = np.linspace(0, n, THREADS + 1).astype(int)
        return list(zip(cut[:-1], cut[1:], strict=True))

    def one(self, theta, kappa, a: int, b: int):
        """a〜b 行目の馬の (重みの行列, 分母, 平均した値)。"""
        s = slice(self.ptr[a], self.ptr[b])
        e = np.exp(np.clip(self.near[s] @ theta.astype("float32"), -15, 15))
        w = csr_matrix((e, np.arange(len(e)), self.ptr[a : b + 1] - self.ptr[a]), shape=(b - a, len(e)))
        below = w @ self.known[s] + np.exp(kappa).astype("float32")
        return e, below, (w @ self.filled[s]) / below

    @property
    def filled(self) -> np.ndarray:
        if not hasattr(self, "_filled"):
            self._filled = np.nan_to_num(self.x)
        return self._filled


def score(p: Pairs, w: np.ndarray) -> np.ndarray:
    theta, kappa, beta = RP.split(w, C, M)
    with ThreadPoolExecutor(THREADS) as ex:
        return np.concatenate(list(ex.map(lambda q: sum(p.one(theta[h], kappa[h], *q)[2] @ beta[h] for h in range(HEADS)), p.blocks(p.n))))


def pool(p: Pairs, n: int, loss, size: int, begin: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """RP.fit と同じ目的(前提の中心も同じ)。先頭 n 頭で学ぶ。begin は計算を始める場所だけ。"""
    centre = RP.start(C, M)
    prior = np.r_[np.full(HEADS * C + HEADS, RP.SPREAD["theta"]), np.full(HEADS * M, RP.SPREAD["beta"])] ** -2 / (2 * size)
    blocks = p.blocks(n)

    def total(w):
        theta, kappa, beta = RP.split(w, C, M)
        kept = list(ex.map(lambda q: [p.one(theta[h], kappa[h], *q) for h in range(HEADS)], blocks))
        f, g = loss(np.concatenate([sum(k[h][2] @ beta[h] for h in range(HEADS)) for k in kept]))
        g = g.astype("float32")

        def back(i):
            a, b = blocks[i]
            s, own = slice(p.ptr[a], p.ptr[b]), p.row[p.ptr[a] : p.ptr[b]] - a
            out = np.zeros((HEADS, C + 1 + M))
            for h in range(HEADS):
                e, below, v = kept[i][h]
                q = beta[h].astype("float32") / below * g[a:b, None]
                out[h, C + 1 :], out[h, C] = g[a:b] @ v, -(v * q).sum(dtype=float) * np.exp(kappa[h])
                per = np.einsum("ij,ij->i", p.filled[s], q[own]) - np.einsum("ij,ij->i", p.known[s], (q * v)[own])
                out[h, :C] = (per * e) @ p.near[s]
            return out

        t = sum(ex.map(back, range(len(blocks))))
        away = w - centre
        return f + float((prior * away**2).sum()), np.r_[t[:, :C].ravel(), t[:, C], t[:, C + 1 :].ravel()] + 2 * prior * away

    with ThreadPoolExecutor(THREADS) as ex:
        r = minimize(total, centre if begin is None else begin, jac=True, method="L-BFGS-B", options={"maxiter": 150})
    return r.x, r.nit


def share(p: Pairs, w: np.ndarray) -> np.ndarray:
    """1 頭の中で、どの走をどれだけ読むか(2 つの重みの平均)。"""
    theta, kappa, _ = RP.split(w, C, M)
    out = 0
    for h in range(HEADS):
        e = np.exp(np.clip(p.near @ theta[h].astype("float32"), -15, 15))
        out = out + e / (np.bincount(p.row, e, p.n) + np.exp(kappa[h]))[p.row]
    return out / HEADS


def table(p: Pairs) -> np.ndarray:
    return np.concatenate([p.x, p.near, p.today], axis=1)


# ---------- 学習 ----------
def material():
    f = final()
    d = R.rows(R.panel(Y.LAST), f.assign(f_old=f.final, f_new=f.final), "fin_win")
    d = d[d.year >= Y.FIRST].sort_values(R.WK, kind="stable").reset_index(drop=True)
    rows = pd.read_parquet(OUT / "rows.parquet", columns=[*KEYS, "day"])
    place = pd.Series(np.arange(len(rows)), index=pd.MultiIndex.from_frame(rows[KEYS]))
    at = place.reindex(pd.MultiIndex.from_frame(d[KEYS]))
    if at.isna().any() or not d.year.is_monotonic_increasing:
        raise SystemExit("ROWS_DIFFER")
    return d, at.to_numpy().astype(int), rows


def learn(years) -> None:
    (OUT / "scores").mkdir(exist_ok=True)
    d, at, rows = material()
    p = Pairs(at)
    x = table(p)
    offset, y = (d.lq + d.f_old).to_numpy(), d.y.to_numpy()
    begin = None
    for k in years:
        out = OUT / f"scores/{k}.parquet"
        if out.exists():
            begin = np.array(json.loads(out.with_suffix(".json").read_text())["w"])
            continue
        t0 = time.time()
        n = int((d.year < k).sum())  # 年の順に並んでいるので、先頭 n 頭 = それより前の年
        race = d.race_id.to_numpy()[:n]
        size = pd.factorize(race)[0][-1] + 1
        base = R.r6._softmax(offset[:n], d.race_id[:n])
        w, nit = pool(p, n, RP.winner_loss(base, np.where(y[:n] > 0, 1.0, 0.0), race), size, begin)
        begin, m = w, int(p.ptr[n])
        s = score(p, w)[:n]
        now = R.r6._softmax(offset[:n] + s, d.race_id[:n])
        tree = RD.Tree(p.row[:m], share(p, w)[:m], n)
        own = np.flatnonzero(rows.day.dt.year.eq(k))
        q = Pairs(own)
        z = q.row, share(q, w), table(q)
        res = rows.loc[own, KEYS].assign(pool=score(q, w))
        model, _ = RD.boost(x[:m], tree, RP.winner_loss(now, np.where(y[:n] > 0, 1.0, 0.0), race), now * (1 - now), size, STEP * STEPS, threads=THREADS)
        f = np.zeros(len(q.row))
        for i in range(STEPS):
            f += model.predict(z[2], start_iteration=i * STEP, num_iteration=STEP, raw_score=True, num_threads=THREADS)
            res[f"t{(i + 1) * STEP}"] = np.bincount(z[0], z[1] * f, q.n)
        out.with_suffix(".json").write_text(json.dumps({"w": w.tolist(), "iterations": nit, "rows": n, "pairs": m, "gain": model.feature_importance("gain").round(1).tolist()}))
        res.to_parquet(out, index=False)
        print(k, n, m, "回数", nit, round(time.time() - t0), "秒", flush=True)


# ---------- 足す ----------
def arms(f: pd.DataFrame, shuffle: bool = False) -> tuple[pd.DataFrame, dict]:
    """final に b × 点数を足す。b と木の本数は、それより前の年だけで決める。shuffle はレースの中で点数を入れ替えた対照。"""
    s = pd.concat([pd.read_parquet(OUT / f"scores/{k}.parquet") for k in range(START, Y.LAST + 1)], ignore_index=True)
    s["t0"] = 0.0
    ts = [f"t{i * STEP}" for i in range(STEPS + 1)]
    if shuffle:
        s = s.sort_values("race_id", kind="stable").reset_index(drop=True)
        key = np.random.default_rng(19).random(len(s))
        s[["pool", *ts]] = s[["pool", *ts]].to_numpy()[np.lexsort((key, pd.factorize(s.race_id)[0]))]
    d = R.rows(R.panel(Y.LAST), f[[*KEYS, "final"]].rename(columns={"final": "f_old"}).assign(f_new=lambda x: x.f_old), "fin_win")
    d = d[d.year >= START].merge(s, on=KEYS, how="left", validate="one_to_one").sort_values(R.WK, kind="stable").reset_index(drop=True)
    if d.pool.isna().any():
        raise SystemExit("SCORES_MISSING")
    seen = {}
    for c in ts:
        v = np.log(R.r6._softmax((d.lq + d.f_old + d.pool + d[c]).to_numpy(), d.race_id))
        seen[c] = -(d.y * v).groupby(d.year).sum()
    seen = pd.DataFrame(seen).cumsum()
    info, year = {}, f.race_id.str[:4].astype(int)
    f = f.assign(**{a: f.final for a in ARMS})
    at = pd.MultiIndex.from_frame(s[KEYS])
    for k in range(START + 2, Y.LAST + 1):
        c, old, m = seen.loc[k - 1].idxmin(), d.year < k, (year == k).to_numpy()
        info[k] = {"trees": int(c[1:])}
        for a in ARMS:
            read = lambda t, a=a, c=c: t.pool + (t[c] if a == "deep" else 0.0)
            b = r15.weight(d[old].assign(s=read(d[old])).reset_index(drop=True))
            v = pd.Series(read(s).to_numpy(), index=at).reindex(pd.MultiIndex.from_frame(f.loc[m, KEYS])).fillna(0.0)
            f.loc[m, a] = f.final[m].to_numpy() + b * v.to_numpy()
            info[k]["b_" + a] = round(b, 3)
    return f, info


def ready(shuffle: bool = False) -> tuple[Y.Yardstick, dict]:
    f, info = arms(final(), shuffle)
    return Y.Yardstick(f, ("base", *Y.ARMS, "tree", "bundle", "both", *ARMS), base="final"), info


def scan() -> None:
    """leak_scan.py と同じ検査を、読む 26 項目の「いちばん新しい走」と「8 走の平均」に行う。"""
    from scipy.stats import chi2
    d, at, _ = material()
    p = Pairs(at)
    q = np.exp(d.lq)
    b0 = pd.DataFrame({"y": d.year, "r": (d.y - q).to_numpy(), "s": (q * (1 - q)).to_numpy()})
    newest = np.full((p.n, M), np.nan)
    has = np.flatnonzero(np.diff(p.ptr))
    newest[has] = p.x[p.ptr[has]]
    with np.errstate(invalid="ignore"):
        mean = np.add.reduceat(p.filled, p.ptr[has]) / np.add.reduceat(p.known, p.ptr[has])
    every = np.full((p.n, M), np.nan)
    every[has] = mean
    rows = []
    for name, v in (("前走", newest), ("平均", every)):
        for i, c in enumerate(D.ITEMS):
            b = pd.qcut(pd.Series(v[:, i]), 12, duplicates="drop", labels=False)
            g = b0.assign(b=b.fillna(-1)).groupby(["y", "b"])[["r", "s"]].sum()
            g = g[g.s > 5]
            z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
            rows += [{"col": f"{c}({name})", "year": int(k), "ratio": round(w["sum"] / w["size"], 2), "p": float(chi2.sf(w["sum"], w["size"]))} for k, w in z.iterrows()]
    t = pd.DataFrame(rows).sort_values("p")
    print("検査した組", len(t), "線 1e-6 を超えた組", int((t.p < 1e-6).sum()))
    print(t.head(10).to_string(index=False))


def dev() -> None:
    target = R.once("r19-dev.json")
    y, info = ready()
    full = y.judge(y.y)
    late = range(2016, 2019)
    rep = {"bets": y.n, "now": Y.level(y, "final", full[0]), "weights": info, "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True)), "arms": {}}
    mixed, _ = arms(final(), shuffle=True)
    lost = y.d[KEYS].merge(mixed[[*KEYS, *ARMS]], on=KEYS, how="left", validate="one_to_one")
    for a in ARMS:
        r = Y.compare(y, a, "final", 2.241, full)  # 2 つ同時に見るので 97.5% の幅
        d = y.d.assign(f_old=y.d.final, f_new=y.d[a])
        acc = R.accuracy(d, Y.DEV)
        r["conditions"]["3_accuracy_2016_2018_better"] = R.accuracy(d, late)["diff"] < 0
        rep["arms"][a] = {"name": NAMES[a], **r, "pass": all(r["conditions"].values()), "level": Y.level(y, a, full[0]), "accuracy": acc,
                          "shuffled_accuracy_diff": R.accuracy(d.assign(f_new=lost[a].to_numpy()), Y.DEV)["diff"]}
    rep["pass"] = [a for a in ARMS if rep["arms"][a]["pass"]]
    v = y.value(*full, "deep", "pool")
    rep["deep_vs_pool"] = v
    rep["choose"] = "deep" if "deep" in rep["pass"] and ("pool" not in rep["pass"] or v["diff"] > 0) else (rep["pass"] or [None])[0]
    p, m = full[0], y.year[y.dev]
    rep["by_year"] = {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (m == k)].mean()), 4), round(float(y.pay[y.pick[c] & (m == k)].mean()), 4)] for c in ("final", *ARMS)} for k in Y.DEV}
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "scan":
        scan()
    elif a[0] == "learn":
        learn([int(k) for k in a[1:]] or range(START, Y.LAST + 1))
    elif a[0] == "simulate":
        kept = ready()[0]
        Y.OUT, Y.load = OUT, lambda: kept
        Y.simulate(a[1], int(a[2]), int(a[3]))
    elif a[0] == "dev":
        dev()
