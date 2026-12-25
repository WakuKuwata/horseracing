"""第 25 回: 過去 8 走とレースの相手全体を読むニューラルネットの点数を補正に足すと、単勝の回収率が上がるか(2026-12-25)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r25.py accuracy                 # 点検: 確定の市場 × 補正の上の当たりやすさ(回収率は見ない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25.py check                    # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r25.py simulate WORLD N0 N1     # 正解のわかる模擬(WORLD = none | full・回収率の本当の値は見ない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25.py dev                      # 2013〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r25-prereg.json。2019 年以降は読まない。
- net = scripts/stable_base2007/race_net.py の点数(種 3 本の平均)。年ごとに、その年より前(2007 年から)だけで学ぶ。当日のオッズは読まない。
- stable = v56 の形の 1 着の確率の log(木の土台・能力の点数・旧 6 モデル平均・net を混ぜたもの)。混ぜる重みだけは 2022〜25 年で決めた固定値。
- clean = net と同じで、調教分析(CYB)の列とそこから作った列を抜いて学び直したもの(r25_net.py)。CYB の仕上がり指数は 2012〜16 年に後から付いた値の疑いがある。
- 点数があるのは 2012 年から。重みは 2012 年〜前の年だけで決め、2013〜2018 年を見る。
- 今の形 = 第 19 回の補正 f(馬体重あり)。買う点数は、今の形が期待値 1.00 以上で買う点数にそろえる。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import r20

Y, R, KEYS, WK = r20.Y, r20.R, r20.KEYS, r20.WK
OUT, F, FROM = Y.INFO / "r25", "w_deep", 2012
DEV = range(2013, 2019)
HOME = Y.ROOT / "artifacts/stable-base2007/race-net"
SCORES = ("net", "stable", "clean")
# 案: (点数, 市場と補正の強さも決め直すか)。free_only は対照(点数なし)
ARMS = {"net": ("net", False), "net_free": ("net", True), "stable": ("stable", False), "stable_free": ("stable", True), "free_only": (None, True), "clean_free": ("clean", True)}
Z = {1: 1.960, 2: 2.241}


def scores() -> pd.DataFrame:
    n = pd.read_parquet(HOME / "net-2012-2018.parquet").rename(columns={"score": "net"})
    v = pd.read_parquet(HOME / "confirm-v1/values.parquet", columns=[*KEYS, "period", "net_win"])
    v = v[v.period == "old"].assign(stable=lambda x: np.log(x.net_win))[[*KEYS, "stable"]]
    out = n.astype({k: str for k in KEYS}).merge(v.astype({k: str for k in KEYS}), on=KEYS, how="outer", validate="one_to_one")
    c = pd.concat([pd.concat([pd.read_parquet(OUT / f"net/no_cyb/{y}-{k}.parquet").set_index(KEYS).score for k in (1, 2, 3)], axis=1).mean(axis=1, skipna=False) for y in range(FROM, Y.LAST + 1)])
    out = out.merge(c.rename("clean").reset_index().astype({k: str for k in KEYS}), on=KEYS, how="outer", validate="one_to_one")
    if out.race_id.str[:4].astype(int).max() > Y.LAST:
        raise SystemExit("FUTURE_ROWS")
    return out


def filled(d: pd.DataFrame, s: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """行ごとの点数(レースの平均を引く)。取り消した馬は 0 = レースの平均。1 頭も無いレースは nan のまま = 今の形を使う。"""
    m = d[KEYS].merge(s, on=KEYS, how="left", validate="one_to_one")
    x = (m[list(SCORES)] - m.groupby("race_id")[list(SCORES)].transform("mean")).to_numpy(float)
    late = m.race_id.str[:4].astype(int).to_numpy() >= FROM
    gone = {c: [int((np.isnan(x[:, i]) & late).sum()), int(m.race_id[late][np.isnan(m[c][late].groupby(m.race_id[late]).transform("mean"))].nunique())] for i, c in enumerate(SCORES)}
    some = m.groupby("race_id")[list(SCORES)].transform("count").to_numpy() > 0
    return np.where(np.isnan(x) & some, 0.0, x), gone


def weights(st: np.ndarray, size: np.ndarray, off: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """off(市場 + 補正)からのずれの重み。前提は 0・標準偏差 1。"""
    b = np.zeros(x.shape[1])
    for _ in range(40):
        z = off + x @ b
        p = np.exp(z - np.repeat(np.maximum.reduceat(z, st), size))
        p /= np.repeat(np.add.reduceat(p, st), size)
        m = np.add.reduceat(x * p[:, None], st)
        d = np.linalg.solve((x * p[:, None]).T @ x - m.T @ m + np.eye(len(b)), x.T @ (y - p) - b)
        b += d
        if np.abs(d).max() < 1e-8:
            return b
    raise SystemExit("NOT_CONVERGED")


class Net(Y.Yardstick):
    def __init__(self, f: pd.DataFrame, s: pd.DataFrame | None = None):
        Y.DEV = DEV
        super().__init__(f, r20.JUDGE, base="now")
        s, h, d = scores() if s is None else s, R.panel(Y.LAST), self.d
        u = R.W.universe(h, "tyb")
        u = u[u.lead <= 30].merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f[[*KEYS, F]], on=KEYS, how="left")
        u = u[u[F].notna().groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
        u["m"] = np.log(u.qw)
        d = d.merge(u[[*WK, "m"]], on=WK, how="left", validate="one_to_one")
        u = u[u.year.isin(list(DEV))].reset_index(drop=True)
        (dz, g1), (uz, g2) = filled(d, s), filled(u, s)
        self.missing = {"judge_rows": g1, "decision_rows": g2}
        d["d_m"] = (d.m - d.lq).fillna(0.0)
        # 審判: 点数のある行だけで効く「点数・市場・補正」を足す(点数の無い 2011 年までの強さに引きずられないように)
        on = ~np.isnan(dz[:, SCORES.index("clean")])
        d["z_clean"], d["on_lq"], d["on_now"] = np.nan_to_num(dz[:, SCORES.index("clean")]), d.lq * on, d[F] * on
        extra = ["d_m", "z_clean", "on_lq", "on_now"]
        self.d, self.x_cols, self.start = d, [*self.x_cols, *extra], np.r_[self.start, np.zeros(len(extra))]
        race, x = d.race_id.to_numpy(), d[self.x_cols].to_numpy(float)
        self.train = {y: Y.Races(race[self.year < y], x[self.year < y]) for y in DEV}
        self.test = {y: Y.Races(race[self.year == y], x[self.year == y]) for y in DEV}
        self.off = (d.lq + d[F]).to_numpy(float)

        def design(q: np.ndarray, f0: np.ndarray, z: np.ndarray) -> dict:
            out = {}
            for a, (c, free) in ARMS.items():
                v = z[:, SCORES.index(c or "net")]
                cols = ([v] if c else []) + ([q, f0] if free else [])
                out[a] = np.where(np.isnan(v)[:, None], 0.0, np.column_stack(cols))  # 点数の無いレースは 0 = 今の形のまま
            return out

        self.dx = design(d.lq.to_numpy(float), d[F].to_numpy(float), dz)
        self.ux = design(u.m.to_numpy(float), u[F].to_numpy(float), uz)
        self.learn_on = {k: Y.Races(race[(self.year < k) & (self.year >= FROM)], np.zeros((0, 1))) for k in DEV}
        e = d.loc[self.dev, WK].reset_index(drop=True)
        at = u[WK].reset_index().merge(e.reset_index(), on=WK, how="left", suffixes=("_u", "_e"))
        self.u, self.hit = u, at.index_e.notna().to_numpy()
        self.to = at.index_e[self.hit].to_numpy(int)
        now = u.m.to_numpy(float) + u[F].to_numpy(float)
        self.ev = {"now": self.values(now)}
        self.line = {"now": self.ev["now"] >= 1}
        self.n = int(self.line["now"].sum())
        self.pick = {"now": self.top(self.ev["now"])}
        self.now_z = now
        self.now_odds = np.full(len(e), np.nan)
        self.now_odds[self.to] = u.Ow.to_numpy(float)[self.hit]

    def values(self, z: np.ndarray) -> np.ndarray:
        ev = R.r6._softmax(z, self.u.race_id) * self.u.Ow.to_numpy(float)
        out = np.full(int(self.dev.sum()), -1.0)
        out[self.to] = np.asarray(ev)[self.hit]
        return out

    def top(self, ev: np.ndarray) -> np.ndarray:
        m = np.zeros(len(ev), bool)
        m[np.argsort(-ev, kind="stable")[: self.n]] = True
        return m

    def learn(self, y: np.ndarray, arms: tuple[str, ...] = tuple(ARMS)) -> dict:
        w, self.g = {}, {}
        for a in arms:
            z, self.g[a] = self.now_z.copy(), self.d[F].to_numpy(float).copy()  # g = log 市場からのずれの全部
            for k in DEV:
                b, r = (self.year < k) & (self.year >= FROM), self.learn_on[k]
                w[a, k] = weights(r.st, r.size, self.off[b], self.dx[a][b], y[b])
                q, t = self.u.year.to_numpy() == k, self.year == k
                z[q] += self.ux[a][q] @ w[a, k]
                self.g[a][t] += self.dx[a][t] @ w[a, k]
            self.ev[a] = self.values(z)
            self.pick[a], self.line[a] = self.top(self.ev[a]), self.ev[a] >= 1
        return w


def late_loss(y: Net, won: np.ndarray, arms: tuple[str, ...]) -> dict:
    q = y.year >= 2016
    race, lq = y.d.race_id[q], y.d.lq.to_numpy(float)[q]
    loss = lambda g: -(won[q] * np.log(np.asarray(R.r6._softmax(lq + g[q], race)))).sum() / won[q].sum()  # noqa: E731
    now = loss(y.d[F].to_numpy(float))
    return {a: float(loss(y.g[a]) - now) for a in arms}


def verdict(y: Net, full: tuple, pay: np.ndarray, late: dict, arms: tuple[str, ...]) -> dict:
    p, th, cov = full
    out, z = {"diffs": {}, "conditions": {}}, Z[len(arms)]
    for a in arms:
        v, r = y.value(p, th, cov, a, "now"), y.paid(a, "now", pay)
        lo, hi = v["diff"] - z * v["se"], v["diff"] + z * v["se"]
        out["diffs"][a] = {"yard": v["diff"], "yard_se": v["se"], "yard_range": [lo, hi], "paid": r["diff"], "paid_se": r["se"], "swapped": int((y.pick[a] & ~y.pick["now"]).sum()), "late_loss": late[a]}
        out["conditions"][a] = {"1_better_at_same_count": lo > 0, "2_paid_not_contradicting": r["diff"] + 1.96 * r["se"] > 0, "3_2016_2018_accuracy_better": late[a] < 0}
    out["pass"] = [a for a, c in out["conditions"].items() if all(c.values())]
    return out


def accuracy() -> None:
    """結果を使うが、回収率は見ない点検。"""
    y = Net(r20.ready()[0])
    w = y.learn(y.y)
    for a in ARMS:
        print(a, {k: v for k, v in R.accuracy(y.d.assign(f_old=y.d[F], f_new=y.g[a]), DEV).items() if k != "old"}, np.round(w[a, 2018], 3).tolist(), flush=True)
    print({"bets_now": y.n, "missing": y.missing}, flush=True)


def simulate(world: str, n0: int, n1: int, arms: tuple[str, ...]) -> None:
    y = Net(r20.ready()[0])
    x = Y.Races(y.d.race_id.to_numpy(), y.d[y.x_cols].to_numpy(float))
    th = np.zeros(len(y.x_cols))
    th[[0, 1, y.x_cols.index("d_" + F)]] = 1.0
    if world == "full":  # 重みは点数のある 2012 年以降で合わせる
        q = y.year >= FROM
        th = Y.Races(y.d.race_id.to_numpy()[q], x.x[q]).fit(y.y[q], y.start, y.start)[0]
    truth, rows = x.prob(th), []
    for i in range(n0, n1):
        z = np.log(truth) + np.random.default_rng([Y.SEED, 25, i]).gumbel(size=len(truth))
        won = (z == np.repeat(np.maximum.reduceat(z, x.st), x.size)).astype(float)
        w = y.learn(won, arms)
        v, t = verdict(y, y.judge(won), won[y.dev] * y.odds, late_loss(y, won, arms), arms), truth[y.dev] * y.odds
        for a in arms:
            rows.append({"world": world, "i": i, "arm": a, "true": float(((y.pick[a].astype(float) - y.pick["now"]) * t).sum() / y.n), "pass": a in v["pass"],
                         "b_2018": float(w[a, 2018][0]), **{c: v["diffs"][a][c] for c in ("yard", "yard_se", "paid", "paid_se")}})
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"sim/{world}_{n0}.parquet", index=False)


def check(arms: tuple[str, ...]) -> None:
    y = Net(r20.ready()[0])

    def draw(seed: int) -> np.ndarray:
        z = pd.Series(y.d.lq.to_numpy() + np.random.default_rng([Y.SEED, 2500, seed]).gumbel(size=len(y.d)))
        return (z == z.groupby(y.d.race_id).transform("max")).to_numpy(float)

    fake = draw(1)
    w = y.learn(fake, arms)
    e, bad = y.d.loc[y.dev, WK].reset_index(drop=True), {}
    key = {k: i for i, k in enumerate(zip(e.race_id, e.horse_number, strict=True))}
    for a in arms:  # 買い目を 1 レースずつ素朴に計算し直す
        c, free = ARMS[a]
        raw = y.u[KEYS].merge(scores()[[*KEYS, c]], on=KEYS, how="left")[c].to_numpy(float)
        want = np.full(len(e), -1.0)
        for (yr, rid), g in y.u.assign(s=raw).groupby(["year", "race_id"]):
            b, mean = w[a, yr] if g.s.notna().any() else np.zeros(3), g.s.mean()  # 点数の無いレースは今の形
            s = []
            for f, si, o in zip(g[F], g.s, g.Ow, strict=True):
                q, n = (1 / o) / (1 / g.Ow).sum(), 0.0 if np.isnan(si) else si - mean
                s.append(np.exp(np.log(q) * (1 + (b[1] if free else 0)) + f * (1 + (b[2] if free else 0)) + b[0] * n))
            for n, si, o in zip(g.horse_number, s, g.Ow, strict=True):
                if (rid, n) in key:
                    want[key[rid, n]] = si / sum(s) * o
        bad[a] = float(np.abs(want - y.ev[a]).max())
    late = fake.copy()
    late[y.year >= 2015] = draw(2)[y.year >= 2015]
    w2 = y.learn(late, arms)
    old = json.loads((Y.ROOT / "docs/roi-loop-20261211/r24-dev.json").read_text())["ev_100_by_year"]
    print({"bets_now": y.n, "recorded_r24_2013_2018": sum(old[str(k)]["now"][0] for k in DEV), "missing": y.missing, "by_hand_max_diff": bad,
           "weights_until_2015_same": all(np.array_equal(w[a, k], w2[a, k]) for a in arms for k in range(2013, 2016)),
           "weights_after_differ": all(not np.array_equal(w[a, k], w2[a, k]) for a in arms for k in range(2016, 2019))})


def dev(arms: tuple[str, ...]) -> None:
    target = R.once("r25-dev.json")
    if tuple(json.loads((Y.ROOT / "docs/roi-loop-20261211/r25-prereg.json").read_text())["judged_arms"]) != arms:
        raise SystemExit("ARMS_DIFFER")
    y = Net(r20.ready()[0])
    w = y.learn(y.y, arms)
    full = y.judge(y.y)
    p, yr = full[0] * y.odds, y.year[y.dev]

    def cell(q: np.ndarray) -> list:
        return [int(q.sum()), round(float(p[q].mean()), 4), round(float(y.pay[q].mean()), 4), round(float((y.pay[q] > 0).mean()), 4)] if q.any() else [0]

    acc = {a: R.accuracy(y.d.assign(f_old=y.d[F], f_new=y.g[a]), DEV) for a in arms}
    v = verdict(y, full, y.pay, late_loss(y, y.y, arms), arms)
    odds = pd.cut(pd.Series(y.now_odds), [0, 3, 5, 10, 20, 50, 100000])
    R.dump(target, {**v, "accuracy": acc, "weights": {a: {k: np.round(w[a, k], 4).tolist() for k in DEV} for a in arms},
                    "same_count_bets_yard_paid_hitrate": {a: cell(m) for a, m in y.pick.items()}, "ev_100": {a: cell(m) for a, m in y.line.items()},
                    "same_count_by_year": {int(k): {a: cell(m & (yr == k)) for a, m in y.pick.items()} for k in DEV},
                    "ev_100_by_year": {int(k): {a: cell(m & (yr == k)) for a, m in y.line.items()} for k in DEV},
                    "same_count_by_odds": {a: {str(b): cell(m & (odds == b).to_numpy()) for b in odds.cat.categories} for a, m in y.pick.items()},
                    "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True))})


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "accuracy":
        accuracy()
    elif c == "simulate":
        simulate(a[0], int(a[1]), int(a[2]), tuple(a[3:]))
    else:
        {"check": check, "dev": dev}[c](tuple(a))
