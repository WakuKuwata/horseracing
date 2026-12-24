"""第 24 回: 全部の馬の過去走を一度に解いた「能力の点数」を補正に足すと、単勝の回収率が上がるか(2026-12-24)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r24.py build                    # 2003〜2018 年の点数を作る
  live/.venv/bin/python scripts/roi_loop/info_screen/r24.py check                    # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r24.py simulate WORLD N0 N1     # 正解のわかる模擬(WORLD = none | full・結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r24.py dev                      # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r24-prereg.json。2019 年以降は読まない。
- 点数 = scripts/stable_base2007/ability.py の plain。1 走の着差を「レースの差 + 馬の力 + 芝/ダートのずれ」に分け、対象の 7 日以上前・過去 3 年の平地を一度に解く。オッズは読まない。
- 今の形 = 第 19 回の補正 f(馬体重あり)。one: f + b × 点数。surface: 芝とダートで b を分ける。
- b は、確定の市場 × exp(f) の上で、判断する年より前の年(2003 年〜)だけで決める。
- 買う点数は、今の形が期待値 1.00 以上で買う点数にそろえる。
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

from scripts.stable_base2007 import ability as A

Y, R, KEYS, WK = r20.Y, r20.R, r20.KEYS, r20.WK
OUT, Z, F = Y.INFO / "r24", 2.241, "w_deep"  # 案が 2 つなので 97.5% の幅
ARMS = {"one": "1 つの重み", "surface": "芝とダートで重みを分ける"}
TABLE = Y.ROOT / "artifacts/roi_loop/timed/root/artifacts/roi_loop/limited/table-2026/horses.parquet"


# ---------- 点数 ----------
def material() -> pd.DataFrame:
    """1999〜2018 年の平地の全走 + 点数を付ける馬(取り消した馬は着差が空の行として足す)。"""
    r = A.runs(since="1999-01-01")
    r = r[r.race_date < "2019-01-01"]
    t = r20.trees()[KEYS].astype(str)
    race = pd.read_parquet(TABLE, columns=["race_id", "race_date", "distance", "track_code"]).drop_duplicates("race_id")
    t = t[t.race_id.str[:4].astype(int).between(Y.FIRST, Y.LAST)].merge(race.astype({"race_id": str}), on="race_id")
    t = t[t.track_code.isin([1, 2])].merge(r[KEYS], on=KEYS, how="left", indicator=True)
    t = t[t._merge == "left_only"].drop(columns="_merge")
    t["day"], t["gap"] = A.days(t.race_date), np.nan
    print({"runs": len(r), "added_without_result": len(t)}, flush=True)
    return pd.concat([r, t], ignore_index=True).sort_values(["day", "race_id", "horse_id"], kind="stable").reset_index(drop=True)


def setting() -> dict:
    return json.loads((A.HOME / "setting.json").read_text())["chosen"]


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r = material()
    on = r.day >= A.days(pd.Series([f"{Y.FIRST}-01-01"]))[0]
    s = A.scores(r, "plain", setting(), r.day[on])
    k = np.isfinite(s)
    r.loc[k, KEYS].assign(s=s[k]).to_parquet(OUT / "plain.parquet", index=False)
    print(int(k.sum()), flush=True)


# ---------- 物差し ----------
def weights(st: np.ndarray, size: np.ndarray, off: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """市場と f はそのまま(係数 1)にして、点数の重みだけを決める。前提は 0・標準偏差 1。"""
    b = np.zeros(x.shape[1])
    for _ in range(25):
        z = off + x @ b
        p = np.exp(z - np.repeat(np.maximum.reduceat(z, st), size))
        p /= np.repeat(np.add.reduceat(p, st), size)
        m = np.add.reduceat(x * p[:, None], st)
        d = np.linalg.solve((x * p[:, None]).T @ x - m.T @ m + np.eye(len(b)), x.T @ (y - p) - b)
        b += d
        if np.abs(d).max() < 1e-8:
            return b
    raise SystemExit("NOT_CONVERGED")


def by_surface(s: np.ndarray, dirt: np.ndarray) -> np.ndarray:
    return np.c_[s * (1 - dirt), s * dirt]


class Ability(Y.Yardstick):
    def __init__(self, f: pd.DataFrame):
        super().__init__(f, r20.JUDGE, base="now")
        s = pd.read_parquet(OUT / "plain.parquet")
        h, d = R.panel(Y.LAST), self.d
        track = pd.read_parquet(TABLE, columns=["race_id", "track_code"]).drop_duplicates("race_id").set_index("race_id").track_code
        u = R.W.universe(h, "tyb")
        u = u[u.lead <= 30].merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f[[*KEYS, F]], on=KEYS, how="left")
        u = u[u[F].notna().groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
        u["m"] = np.log(u.qw)
        d = d.merge(u[[*WK, "m"]], on=WK, how="left", validate="one_to_one").merge(s, on=KEYS, how="left", validate="one_to_one")
        u = u[u.year.isin(list(Y.DEV))].merge(s, on=KEYS, how="left", validate="one_to_one").reset_index(drop=True)
        self.missing = int(d.s.isna().sum()), int(u.s.isna().sum())
        self.z = by_surface(d.s.to_numpy(float), d.race_id.map(track).eq(2).to_numpy(float))
        self.uz = by_surface(u.s.to_numpy(float), u.race_id.map(track).eq(2).to_numpy(float))
        d["d_m"], d["z_turf"], d["z_dirt"] = (d.m - d.lq).fillna(0.0), self.z[:, 0], self.z[:, 1]
        extra = ["d_m", "z_turf", "z_dirt"]
        self.d, self.x_cols, self.start = d, [*self.x_cols, *extra], np.r_[self.start, np.zeros(len(extra))]
        race, x = d.race_id.to_numpy(), d[self.x_cols].to_numpy(float)
        self.train = {y: Y.Races(race[self.year < y], x[self.year < y]) for y in Y.DEV}
        self.test = {y: Y.Races(race[self.year == y], x[self.year == y]) for y in Y.DEV}
        self.off = (d.lq + d[F]).to_numpy(float)
        # 判断の時点の出走表(後で取り消した馬も含む)と、審判の行との対応
        e = d.loc[self.dev, WK].reset_index(drop=True)
        at = u[WK].reset_index().merge(e.reset_index(), on=WK, how="left", suffixes=("_u", "_e"))
        self.u, self.hit = u, at.index_e.notna().to_numpy()
        self.to = at.index_e[self.hit].to_numpy(int)
        self.ev = {"now": self.values(u[F].to_numpy(float))}
        self.line = {"now": self.ev["now"] >= 1}
        self.n = int(self.line["now"].sum())
        self.pick = {"now": self.top(self.ev["now"])}
        self.now_odds = np.full(len(e), np.nan)
        self.now_odds[self.to] = u.Ow.to_numpy(float)[self.hit]

    def values(self, g: np.ndarray) -> np.ndarray:
        ev = R.r6._softmax(self.u.m.to_numpy(float) + g, self.u.race_id) * self.u.Ow.to_numpy(float)
        out = np.full(int(self.dev.sum()), -1.0)
        out[self.to] = np.asarray(ev)[self.hit]
        return out

    def top(self, ev: np.ndarray) -> np.ndarray:
        m = np.zeros(len(ev), bool)
        m[np.argsort(-ev, kind="stable")[: self.n]] = True
        return m

    def learn(self, y: np.ndarray) -> dict:
        """年ごとの重みと、それで決めた買い目。y = 勝ち馬(模擬では引き直したもの)。"""
        w, ux = {}, {"one": self.uz.sum(1, keepdims=True), "surface": self.uz}
        dx = {"one": self.z.sum(1, keepdims=True), "surface": self.z}
        self.g = {a: self.d[F].to_numpy(float).copy() for a in ARMS}
        for a in ARMS:
            g = self.u[F].to_numpy(float).copy()
            for k in Y.DEV:
                b, r = self.year < k, self.train[k]
                w[a, k] = weights(r.st, r.size, self.off[b], dx[a][b], y[b])
                q, t = self.u.year.to_numpy() == k, self.year == k
                g[q] += ux[a][q] @ w[a, k]
                self.g[a][t] += dx[a][t] @ w[a, k]
            self.ev[a] = self.values(g)
            self.pick[a], self.line[a] = self.top(self.ev[a]), self.ev[a] >= 1
        return w


def verdict(y: Ability, full: tuple, pay: np.ndarray, late: dict) -> dict:
    """late = 2016〜18 年の当たりやすさの差(案ごと)。"""
    p, th, cov = full
    out = {"diffs": {}, "conditions": {}}
    for a in ARMS:
        v, r = y.value(p, th, cov, a, "now"), y.paid(a, "now", pay)
        lo, hi = v["diff"] - Z * v["se"], v["diff"] + Z * v["se"]
        out["diffs"][a] = {"yard": v["diff"], "yard_se": v["se"], "yard_range": [lo, hi], "paid": r["diff"], "paid_se": r["se"], "swapped": int((y.pick[a] & ~y.pick["now"]).sum()), "late_loss": late[a]}
        out["conditions"][a] = {"1_better_at_same_count": lo > 0, "2_paid_not_contradicting": r["diff"] + 1.96 * r["se"] > 0, "3_2016_2018_accuracy_better": late[a] < 0}
    out["pass"] = [a for a, c in out["conditions"].items() if all(c.values())]
    return out


def late_loss(y: Ability, won: np.ndarray) -> dict:
    q = y.year >= 2016
    race, lq = y.d.race_id[q], y.d.lq.to_numpy(float)[q]
    loss = lambda g: -(won[q] * np.log(np.asarray(R.r6._softmax(lq + g[q], race)))).sum() / won[q].sum()  # noqa: E731
    now = loss(y.d[F].to_numpy(float))
    return {a: float(loss(y.g[a]) - now) for a in ARMS}


# ---------- 正解のわかる模擬 ----------
def simulate(world: str, n0: int, n1: int) -> None:
    """none = 今の形がそのまま本当の確率(点数は無価値)・full = 審判に入れた情報の全部に、実データに合わせた価値がある。"""
    y = Ability(r20.ready()[0])
    x = Y.Races(y.d.race_id.to_numpy(), y.d[y.x_cols].to_numpy(float))
    th = np.zeros(len(y.x_cols))
    th[[0, 1, y.x_cols.index("d_" + F)]] = 1.0  # log 市場 + now + (w_deep − now)
    truth = x.prob(th if world == "none" else x.fit(y.y, y.start, y.start)[0])
    rows = []
    for i in range(n0, n1):
        z = np.log(truth) + np.random.default_rng([Y.SEED, 24, i]).gumbel(size=len(truth))
        won = (z == np.repeat(np.maximum.reduceat(z, x.st), x.size)).astype(float)
        w = y.learn(won)
        v, t = verdict(y, y.judge(won), won[y.dev] * y.odds, late_loss(y, won)), truth[y.dev] * y.odds
        for a in ARMS:
            rows.append({"world": world, "i": i, "arm": a, "true": float(((y.pick[a].astype(float) - y.pick["now"]) * t).sum() / y.n), "pass": a in v["pass"],
                         "b_2018": float(w[a, 2018].mean()), **{c: v["diffs"][a][c] for c in ("yard", "yard_se", "paid", "paid_se")}})
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"sim/{world}_{n0}.parquet", index=False)


# ---------- 確認と判定 ----------
def check_scores() -> None:
    """別の作業で作った点数との一致と、7 日前より後の着差を書き換えても値が変わらないこと。"""
    r, new = material(), pd.read_parquet(OUT / "plain.parquet")
    old = pd.read_parquet(A.HOME / "plain.parquet").astype({k: str for k in KEYS})
    m = new.merge(old, on=KEYS)
    m = m[m.race_id.str[:4] <= "2018"]
    print({"same_as_other_work": [len(m), float((m.s - m.ability).abs().max())]}, flush=True)
    at = pd.MultiIndex.from_frame(new[KEYS])
    for day in ("2004-05-02", "2010-10-10", "2017-12-02"):
        d = A.days(pd.Series([day]))[0]
        d = r.day[r.day >= d].iloc[0]
        x = r.copy()
        late = x.day > d - A.LAG
        x.loc[late, "gap"] = np.where(x.gap[late].notna(), -np.random.default_rng(1).random(int(late.sum())) * 3, np.nan)
        s = A.scores(x, "plain", setting(), [d])
        k = np.isfinite(s)
        was = pd.Series(new.s.to_numpy(), index=at).reindex(pd.MultiIndex.from_frame(x.loc[k, KEYS])).to_numpy()
        print({day: [int(k.sum()), int(late.sum()), float(np.abs(s[k] - was).max())]}, flush=True)


def check() -> None:
    y = Ability(r20.ready()[0])
    old = json.loads((Y.ROOT / "docs/roi-loop-20261211/r19-dev.json").read_text())["arms"]["deep"]["level"]["ev_100"]["bets"]

    def draw(seed: int) -> np.ndarray:
        z = pd.Series(y.d.lq.to_numpy() + np.random.default_rng([Y.SEED, 2400, seed]).gumbel(size=len(y.d)))
        return (z == z.groupby(y.d.race_id).transform("max")).to_numpy(float)

    fake = draw(1)
    w = y.learn(fake)
    e, bad = y.d.loc[y.dev, WK].reset_index(drop=True), {}
    key = {k: i for i, k in enumerate(zip(e.race_id, e.horse_number, strict=True))}
    for a in ARMS:  # 買い目を 1 レースずつ素朴に計算し直す
        want = np.full(len(e), -1.0)
        for (yr, rid), g in y.u.assign(dirt=(y.uz[:, 1] != 0)).groupby(["year", "race_id"]):
            b = w[a, yr]
            b = b[0] if a == "one" else b[1] if g.dirt.any() else b[0]
            s = [np.exp(f + b * z) / o for f, z, o in zip(g[F], g.s, g.Ow, strict=True)]
            for n, si, o in zip(g.horse_number, s, g.Ow, strict=True):
                if (rid, n) in key:
                    want[key[rid, n]] = si / sum(s) * o
        bad[a] = float(np.abs(want - y.ev[a]).max())
    late = fake.copy()
    late[y.year >= 2014] = draw(2)[y.year >= 2014]
    w2 = y.learn(late)
    print({"bets_now": y.n, "recorded_r19": old, "scores_missing": y.missing, "by_hand_max_diff": bad,
           "weights_until_2014_same": all(np.array_equal(w[a, k], w2[a, k]) for a in ARMS for k in range(2010, 2015)),
           "weights_after_differ": all(not np.array_equal(w[a, k], w2[a, k]) for a in ARMS for k in range(2015, 2019))})


def dev() -> None:
    target = R.once("r24-dev.json")
    f = r20.ready()[0]
    y = Ability(f)
    w = y.learn(y.y)
    full = y.judge(y.y)
    p, yr = full[0] * y.odds, y.year[y.dev]

    def cell(q: np.ndarray) -> list:
        return [int(q.sum()), round(float(p[q].mean()), 4), round(float(y.pay[q].mean()), 4), round(float((y.pay[q] > 0).mean()), 4)] if q.any() else [0]

    acc = {a: R.accuracy(y.d.assign(f_old=y.d[F], f_new=y.g[a]), Y.DEV) for a in ARMS}
    v = verdict(y, full, y.pay, late_loss(y, y.y))
    odds = pd.cut(pd.Series(y.now_odds), [0, 3, 5, 10, 20, 50, 100000])
    dirt = y.z[y.dev, 1] != 0
    R.dump(target, {**v, "accuracy": acc, "weights": {a: {k: np.round(w[a, k], 4).tolist() for k in Y.DEV} for a in ARMS},
                    "same_count_bets_yard_paid_hitrate": {a: cell(m) for a, m in y.pick.items()}, "ev_100": {a: cell(m) for a, m in y.line.items()},
                    "ev_100_by_year": {int(k): {a: cell(m & (yr == k)) for a, m in y.line.items()} for k in Y.DEV},
                    "same_count_by_surface": {a: {"turf": cell(m & ~dirt), "dirt": cell(m & dirt)} for a, m in y.pick.items()},
                    "same_count_by_odds": {a: {str(b): cell(m & (odds == b).to_numpy()) for b in odds.cat.categories} for a, m in y.pick.items()},
                    "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True))})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "simulate":
        simulate(a[1], int(a[2]), int(a[3]))
    else:
        {"build": build, "check": check, "check-scores": check_scores, "dev": dev}[a[0]]()
