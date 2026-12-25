"""第 25 回の採点の道具: 2019-01-01〜2026-11-08 で 1 回だけ(2026-12-25・準備中)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py fit YEAR SEED       # 2019〜2026 年のネット(年ごとに、それより前の年だけ)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py check               # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py simulate build 0 0     # 模擬の材料を 1 回だけ作る
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py simulate WORLD N0 N1   # 正解のわかる模擬(2019 年以降の本当の結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py leaks               # 列の検査の道具だけを、引き直した勝ち馬で試す
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py rehearse            # 採点の手順の予行(引き直した勝ち馬・何も書かない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_score.py score               # 1 回だけ

決まりは docs/roi-loop-20261211/r25-prereg.json と r25-addendum-1.json。点数と重みの作り方は開発と同じ(r25.py・r25_net.py)。
模擬の世界: none = ネットは無価値・full = 2012〜18 年に合わせた価値がそのまま続く・half / quarter = 2018 年までは full で、2019 年から当たりやすさの上積みが半分 / 4 分の 1 に縮む。
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import yardstick as Y0

SIM = HERE.parents[2] / "artifacts/roi_loop/info_screen/r25/sim_score"


FULL = {"none": 0.0, "quarter": 0.5, "half": 0.5**0.5, "full": 1.0}  # 上積みは重みの 2 乗に比例する
ALPHA, LEAK_LINE = 0.05 / 506, 1e-6
ALPHA_Z = 3.89  # α = 0.05/506(片側)の正規近似。模擬だけで使う


def ready():
    """開発と同じ計算(r25.Net)を、採点の年へ延ばす。"""
    import r20_score as T  # Y.LAST = 2026 にし、今の形を 2026 年まで延ばす(r25 より先に読む)
    import r25
    r25.DEV, r25.SCORES, r25.ARMS = range(2019, 2027), ("clean",), {"clean_free": ("clean", True)}

    def scores() -> pd.DataFrame:
        at = lambda y, k: pd.read_parquet(r25.OUT / f"net/no_cyb/{y}-{k}.parquet").set_index(r25.KEYS).score  # noqa: E731
        return pd.concat([pd.concat([at(y, k) for k in (1, 2, 3)], axis=1).mean(axis=1, skipna=False) for y in range(r25.FROM, 2027)]).rename("clean").reset_index().astype({k: str for k in r25.KEYS})

    r25.scores = scores
    if r25.Y is not T.Y or r25.Y.LAST != 2026:
        raise SystemExit("ORDER")
    return r25, r25.Net(r25.r20.ready()[0])


def check() -> None:
    r25, y = ready()
    Y, a = r25.Y, "clean_free"
    fake = np.zeros(len(y.d))
    z = pd.Series(y.d.lq.to_numpy() + np.random.default_rng([Y.SEED, 2501]).gumbel(size=len(y.d)))
    fake[(z == z.groupby(y.d.race_id).transform("max")).to_numpy()] = 1
    old = np.where(y.year < 2019, y.y, fake)  # 2018 年までは本当の勝ち馬・2019 年以降は引き直したもの
    w = y.learn(old, (a,))
    dev = json.loads((Y.ROOT / "docs/roi-loop-20261211/r25-dev.json").read_text())["weights"][a]
    n, st = y.missing, r25.WK
    e, bad = y.d.loc[y.dev, st].reset_index(drop=True), 0.0
    key = {k: i for i, k in enumerate(zip(e.race_id, e.horse_number, strict=True))}
    raw = y.u[r25.KEYS].merge(r25.scores(), on=r25.KEYS, how="left").clean.to_numpy(float)
    for (yr, _), g in y.u.assign(s=raw).groupby(["year", "race_id"]):
        b, q = w[a, yr] if g.s.notna().any() else np.zeros(3), (1 / g.Ow) / (1 / g.Ow).sum()
        t = np.exp(np.log(q) * (1 + b[1]) + g.w_deep * (1 + b[2]) + b[0] * (g.s - g.s.mean()).fillna(0))
        for h, v in zip(g.horse_number, t / t.sum() * g.Ow, strict=True):
            i = key.get((g.race_id.iloc[0], h))
            bad = max(bad, abs(v - y.ev[a][i])) if i is not None else bad
    k = y.dev
    on = y.d[k].groupby("year").apply(lambda g: round(1 - g.groupby("race_id").z_clean.any().mean(), 3), include_groups=False)
    print({"bets_now": y.n, "recorded_r19": json.loads((Y.ROOT / "docs/roi-loop-20261211/r19.json").read_text())["described"]["level"]["deep"]["ev_100"]["bets"], "by_hand_max_diff": bad, "missing": n,
           "last_day": str(y.d.race_date.max().date()), "weight_2019": np.round(w[a, 2019], 4).tolist(), "weight_2018_in_dev": dev["2018"], "races_without_score_by_year": on.to_dict()}, flush=True)


def lean(y) -> None:
    """重い表を 1 つの .npy にまとめ、並べて流す模擬どうしで共有する(行は年の順なので、年より前 = 先頭からの行)。"""
    SIM.mkdir(parents=True, exist_ok=True)
    x = y.d[y.x_cols].to_numpy(float)
    if (np.diff(y.year) < 0).any():
        raise SystemExit("YEAR_ORDER")
    np.save(SIM / "x.npy", x)
    race = pd.factorize(y.d.race_id)[0]
    e = {k: getattr(y, k) for k in ("year", "dev", "y", "off", "dx", "ux", "now_z", "x_cols", "start", "to", "hit", "odds", "pay", "day", "n", "pick", "line", "ev", "arms", "base")}
    e |= {"race": race, "lq": y.d.lq.to_numpy(float), "w_deep": y.d.w_deep.to_numpy(float), "u_race": pd.factorize(y.u.race_id)[0], "u_year": y.u.year.to_numpy(), "u_Ow": y.u.Ow.to_numpy(float)}
    (SIM / "net.pkl").write_bytes(pickle.dumps(e, protocol=5))


def loaded():
    import r25
    Y, e = r25.Y, pickle.loads((SIM / "net.pkl").read_bytes())
    r25.DEV, r25.ARMS, Y.DEV = range(2019, 2027), {"clean_free": ("clean", True)}, range(2019, 2027)
    x, y = np.load(SIM / "x.npy", mmap_mode="r"), object.__new__(r25.Net)
    y.__dict__ |= e
    y.d, y.u = pd.DataFrame({"race_id": y.race, "lq": y.lq, "w_deep": y.w_deep}), pd.DataFrame({"race_id": y.u_race, "year": y.u_year, "Ow": y.u_Ow})
    part = lambda a, b: Lean(y.race[a:b], x[a:b])  # noqa: E731
    at = {k: int(np.searchsorted(y.year, k)) for k in range(2003, 2028)}
    y.train = {k: part(0, at[k]) for k in r25.DEV}
    y.test = {k: part(at[k], at[k + 1]) for k in r25.DEV}
    y.learn_on = {k: Y.Races(y.race[(y.year < k) & (y.year >= r25.FROM)], np.zeros((0, 1))) for k in r25.DEV}
    y.pick, y.line, y.ev = dict(y.pick), dict(y.line), dict(y.ev)
    return r25, y, part(0, len(x))


class Lean(Y0.Races):
    """Y.Races と同じ計算を、表を小分けに読んで行う。"""

    def fit(self, y, th, prior, steps: int = 25):
        at = np.searchsorted(self.st, np.arange(60000, len(y), 60000))
        cut = np.unique(np.r_[0, self.st[at[at < len(self.st)]], len(y)]).astype(int)
        for _ in range(steps):
            p, hess, m2, grad = self.prob(th), np.eye(len(th)), 0.0, -(th - prior)
            for a, b in itertools.pairwise(cut):
                x = np.asarray(self.x[a:b])
                xp = x * p[a:b, None]
                m = np.add.reduceat(xp, self.st[(self.st >= a) & (self.st < b)] - a)
                hess, m2, grad = hess + xp.T @ x, m2 + m.T @ m, grad + x.T @ (y[a:b] - p[a:b])
            hess = hess - m2
            d = np.linalg.solve(hess, grad)
            th = th + d
            if np.abs(d).max() < 1e-7:
                break
        return th, np.linalg.inv(hess)


def inside(y, won: np.ndarray, races=None) -> tuple:
    """もう 1 つの審判: 重みを、採点期間のほかの 7 年だけで決める(効き目が 2018 年までと違っていても引きずられない)。"""
    p, th, cov, d = [], {}, {}, y.year >= 2019
    rows, won, yr = y.d.race_id.to_numpy()[d], won[d], y.year[d]
    x = np.concatenate([np.asarray(y.test[k].x) for k in range(2019, 2027)])
    for k in range(2019, 2027):
        a, b = Y0.Races(rows[yr != k], x[yr != k]), y.test[k]
        th[k], cov[k] = a.fit(won[yr != k], y.start, y.start)
        q = b.prob(th[k])
        p.append(q)
        m = np.add.reduceat(b.x * q[:, None], b.st)
        th[(k, "grad")] = (b.x - np.repeat(m, b.size, axis=0)) * q[:, None]
    return np.concatenate(p), th, cov


def simulate(world: str, n0: int, n1: int) -> None:
    if world == "build":  # 重い読み込みを 1 回で済ませる
        return lean(ready()[1])
    r25, y, x = loaded()
    a, kept = "clean_free", SIM / "truth.npy"
    base = np.zeros(len(y.x_cols))
    base[[0, 1, y.x_cols.index("d_w_deep")]] = 1.0
    if not kept.exists():
        lo, hi = int(np.searchsorted(y.year, r25.FROM)), int(np.searchsorted(y.year, 2019))  # 本当の結果は 2018 年までしか使わない
        np.save(kept, Lean(y.race[lo:hi], x.x[lo:hi]).fit(y.y[lo:hi], y.start, y.start)[0])
    fit = np.load(kept)
    part = lambda s: x.prob(base + s * (fit - base))  # noqa: E731
    truth = np.where(y.year < 2019, part(1.0 if world != "none" else 0.0), part(FULL[world]))
    late, day = truth[y.dev], y.day
    now = np.asarray(r25.R.r6._softmax(y.lq + y.w_deep, y.d.race_id))[y.dev]
    races = y.d.race_id[y.dev].nunique()
    for i in range(n0, n1):
        out = SIM / f"{world}_{i}.json"
        if out.exists():
            continue
        z = np.log(truth) + np.random.default_rng([r25.Y.SEED, 2525, i]).gumbel(size=len(truth))
        won = (z == np.repeat(np.maximum.reduceat(z, x.st), x.size)).astype(float)
        y.learn(won, (a,))
        v, v2, r = y.value(*y.judge(won), a, "now"), y.value(*inside(y, won), a, "now"), y.paid(a, "now", won[y.dev] * y.odds)
        new = np.asarray(r25.R.r6._softmax(y.lq + y.g[a], y.d.race_id))[y.dev]
        line, back = y.line[a], won[y.dev] * y.odds
        level = back[line].mean()
        low = level - ALPHA_Z * np.sqrt((np.bincount(day, (back - level) * line) ** 2).sum()) / line.sum()
        c = [v["diff"] - 1.96 * v["se"] > 0, low >= 0.90, r["diff"] + 1.96 * r["se"] > 0]
        t = late * y.odds
        row = {"world": world, "i": i, "true": ((y.pick[a].astype(float) - y.pick["now"]) * t).sum() / y.n, "acc": (late * np.log(now / new)).sum() / races, "yard": v["diff"], "yard_se": v["se"],
               "yard2": v2["diff"], "yard2_se": v2["se"], "paid": r["diff"], "paid_se": r["se"], "level": t[line].mean(), "level_now": t[y.line["now"]].mean(), "bets": line.sum(), "low": low,
               "c1": c[0], "c1b": v2["diff"] - 1.96 * v2["se"] > 0, "c2": c[1], "c4": c[2]}
        out.write_text(json.dumps({k: q if isinstance(q, (str, int)) else float(q) for k, q in row.items()}))


def leaks(seed: int | None = None) -> list[dict]:
    """ネットが読む列(調教分析の 8 列を除く)に、2019〜2026 年で後付けの値の疑いがないか。r25_net.scan と同じ計算。seed があれば勝ち馬を引き直す。"""
    import r14 as R
    import r25_net as M
    from scipy.stats import chi2
    N = M.N
    q = pd.read_parquet(N.HOME / "rows.parquet", columns=["race_date", *N.KEY])
    x = np.load(N.HOME / "x.npy", mmap_mode="r")
    at = np.flatnonzero((q.race_date >= "2019-01-01").to_numpy())
    h = R.panel(2026)
    h = h[h.started.astype(bool) & ~h.jump & h.fin_win.gt(0) & (h.year >= 2019)]
    inv = 1 / h.fin_win
    p = inv / inv.groupby(h.race_id).transform("sum")
    won = h.res_win > 0
    if seed is not None:
        z = np.log(p) + np.random.default_rng(seed).gumbel(size=len(p))
        won = z == z.groupby(h.race_id).transform("max")
    d = h[N.KEY].astype(str).assign(y=h.year, r=won * 1.0 - p, s=p * (1 - p)).merge(q.iloc[at].assign(row=np.arange(len(at)))[[*N.KEY, "row"]], on=N.KEY, validate="one_to_one")
    x, out = np.asarray(x[at[0]: at[-1] + 1])[at - at[0]][d.row], []
    for j, c in enumerate(M.COLUMNS):
        if c in M.CYB:
            continue
        v = pd.Series(x[:, j])
        b = (v if v.nunique() <= 20 else pd.qcut(v, 12, duplicates="drop", labels=False)).fillna(-1)
        g = d[["y", "r", "s"]].assign(b=b).groupby(["y", "b"])[["r", "s"]].sum()
        g = g[g.s > 5]
        z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
        out += [{"col": c, "year": int(k), "ratio": round(float(w["sum"] / w["size"]), 2), "p": float(chi2.sf(w["sum"], w["size"]))} for k, w in z.iterrows()]
    return sorted(out, key=lambda r: r["p"])


def score(seed: int | None = None) -> None:
    """seed があれば予行: 2019 年以降の勝ち馬を引き直して同じ手順を通し、何も書かない(本当の結果は使わない)。"""
    import r20_score as T
    r25, y = ready()
    Y, R, a = r25.Y, r25.R, "clean_free"
    target, h = R.once("r25.json"), R.panel(Y.LAST)
    if seed is not None:
        z = pd.Series(y.d.lq.to_numpy() + np.random.default_rng([Y.SEED, seed]).gumbel(size=len(y.d)))
        y.y = np.where(y.year < 2019, y.y, (z == z.groupby(y.d.race_id).transform("max")).to_numpy(float))
        y.pay = y.y[y.dev] * y.odds
        new = h[r25.WK].merge(y.d.loc[y.dev, r25.WK].assign(v=y.pay * 100), on=r25.WK, how="left", validate="one_to_one").v.fillna(0).to_numpy()
        h["res_win"] = np.where(h.year >= 2019, new, h.res_win)
    w, full = y.learn(y.y, (a,)), y.judge(y.y)
    rule = json.loads((Y.ROOT / "docs/roi-loop-20261211/r25-addendum-1.json").read_text())["judge"] if seed is None else "inside"
    judges = {"before": full, "inside": inside(y, y.y)}  # 条件 1 に使うのは rule の 1 つだけ。もう 1 つは記述
    p, yr = judges[rule][0] * y.odds, y.year[y.dev]
    v, r, leak = y.value(*judges[rule], a, "now"), y.paid(a, "now", y.pay), leaks(seed)
    B = T.B  # 開催日ごと 100,000 回の引き直し(第 20 回と同じ)
    roi = B.summary(*(B.settle(y.d.loc[y.dev, [*r25.WK, "year"]][y.line[c]], h) for c in (a, "now")), ALPHA)
    lo, hi, n = v["diff"] - 1.96 * v["se"], v["diff"] + 1.96 * v["se"], roi["new"]
    rep = {"alpha": ALPHA, "judge": rule, "bets_same_count": y.n, "yard": v["diff"], "yard_se": v["se"], "yard_range": [lo, hi], "paid": r["diff"], "paid_se": r["se"], "roi_ev_100": roi, "leak_top": leak[:8],
           "conditions": {"1_yard_lower_positive": lo > 0, "2_lower_ge_090": n["lower"] >= 0.90, "3_bets_300_hits_30": n["bets"] >= 300 and n["hits"] >= 30,
                          "4_paid_not_contradicting": r["diff"] + 1.96 * r["se"] > 0, "5_no_hindsight_column": leak[0]["p"] >= LEAK_LINE}}
    rep["conditions"] = {k: bool(c) for k, c in rep["conditions"].items()}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    # ここから下は記述だけ

    def cell(q: np.ndarray) -> list:
        return [int(q.sum()), round(float(p[q].mean()), 4), round(float(y.pay[q].mean()), 4), round(float((y.pay[q] > 0).mean()), 4)] if q.any() else [0]

    d, odds = y.d.assign(f_old=y.d[r25.F], f_new=y.g[a]), pd.cut(pd.Series(y.now_odds), [0, 3, 5, 10, 20, 50, 100000])
    rep["described"] = {"yard_by_judge": {k: y.value(*q, a, "now") for k, q in judges.items()}, "swapped": int((y.pick[a] & ~y.pick["now"]).sum()), "missing": y.missing, "weights": {k: np.round(w[a, k], 4).tolist() for k in r25.DEV},
                        "accuracy": R.accuracy(d, r25.DEV), "accuracy_2024_2026": R.accuracy(d, [2024, 2025, 2026]),
                        "bets_yard_paid_hitrate": {k: {c: cell(m) for c, m in t.items() if c in (a, "now")} for k, t in (("same_count", y.pick), ("ev_100", y.line))},
                        "by_year": {k: {int(i): {c: cell(t[c] & (yr == i)) for c in ("now", a)} for i in r25.DEV} for k, t in (("same_count", y.pick), ("ev_100", y.line))},
                        "same_count_by_odds": {c: {str(b): cell(y.pick[c] & (odds == b).to_numpy()) for b in odds.cat.categories} for c in ("now", a)},
                        "judge_weights_2026": dict(zip(y.x_cols, np.round(full[1][2026], 3).tolist(), strict=True))}
    if seed is not None:
        print({"rehearsal": rep["conditions"], "bets": [y.n, n["bets"], roi["old"]["bets"]], "roi_vs_pay": [n["roi"], float(y.pay[y.line[a]].mean())], "size": len(str(rep))}, flush=True)
        return
    R.dump(target, rep)


def fit(year: int, seed: int) -> None:
    """r25_net.fit の no_cyb と同じ計算。年の範囲だけが違う。"""
    import r25_net as M
    N = M.N
    path, began = M.OUT / "no_cyb" / f"{year}-{seed}.parquet", time.monotonic()
    if path.exists() or not 2012 <= year <= 2026:
        raise SystemExit("NOT_NEEDED")
    q, past = N.fold(year)
    a, n = {p: np.load(N.HOME / f"{p}.npy", mmap_mode="r")[: len(q)] for p in N.PARTS}, int(past.sum())
    raw = np.asarray(a["x"])[:, [i for i, c in enumerate(M.COLUMNS) if c not in M.CYB]]
    first, size = N.races(q.race_id.to_numpy(str))
    x = N.read(raw, np.asarray(a["c"]), first, N.knots(raw[:n]))
    rank, old, late = q.finish_order.fillna(0).to_numpy(int), first < n, slice(n, len(q))
    net = N.learned(x[:n], a["r"], a["t"], rank, first[old], size[old], seed)
    score = net.score(x[late], a["r"][late], a["t"][late], first[~old] - n, size[~old])
    q.loc[~past, N.KEY].assign(score=score).to_parquet(path, index=False)
    print(year, seed, raw.shape[1], round(time.monotonic() - began), flush=True)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"score": score, "rehearse": lambda: score(2503), "leaks": lambda: print(leaks(25)[:4]), "fit": lambda: fit(int(a[0]), int(a[1])), "check": check, "simulate": lambda: simulate(a[0], int(a[1]), int(a[2]))}[c]()
