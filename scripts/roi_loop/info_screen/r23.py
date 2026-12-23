"""第 23 回: 期待値の出し方(補正の効かせ方)を、過去の結果に合わせて直すと単勝の回収率が上がるか(2026-12-24)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r23.py check                    # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r23.py simulate WORLD N0 N1     # 正解のわかる模擬(WORLD = none | full・結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r23.py dev                      # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r23-prereg.json。2019 年以降は読まない。木の学び直しも新しい列も無い。
- 今の形: p ∝ 市場 × exp(f)。f = 第 19 回の補正(馬体重あり)・市場 = 発走 30 分前以内のオッズ・期待値 = p × そのオッズ。
- scale: p ∝ 市場 × exp(b f)。odds: p ∝ 市場 × exp(f (b + c × (log 市場の確率 − log 0.1)))。
- b と c は、確定の市場の上で、判断する年より前の年(2003 年〜)だけで決める。
- 買う点数は、今の形が期待値 1.00 以上で買う点数にそろえる(線を上げ下げしただけの効き目と区別するため)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r20

Y, R, KEYS, WK = r20.Y, r20.R, r20.KEYS, r20.WK
OUT, Z, F, MID = Y.INFO / "r23", 2.241, "w_deep", float(np.log(0.1))  # 案が 2 つなので 97.5% の幅
ARMS = {"scale": 1, "odds": 2}  # 使う重みの数
BANDS = [0, 3, 5, 10, 20, 50, 100000]


def shape(f: np.ndarray, lq: np.ndarray, n: int) -> np.ndarray:
    return np.c_[f, f * (lq - MID)][:, :n]


def weights(r: Y.Races, lq: np.ndarray, y: np.ndarray) -> np.ndarray:
    """市場の重みを 1 に固めて、補正の重みだけを決める。前提は (1, 0)・標準偏差 1。"""
    n = r.x.shape[1]
    prior = np.r_[1.0, np.zeros(n - 1)]
    s, th = object.__new__(Y.Races), np.r_[1.0, prior]
    s.st, s.size, s.x = r.st, r.size, np.c_[lq, r.x]
    for _ in range(25):
        p = s.prob(th)
        m = np.add.reduceat(r.x * p[:, None], r.st)
        hess = (r.x * p[:, None]).T @ r.x - m.T @ m + np.eye(n)
        d = np.linalg.solve(hess, r.x.T @ (y - p) - (th[1:] - prior))
        th[1:] += d
        if np.abs(d).max() < 1e-8:
            return th[1:]
    raise SystemExit("NOT_CONVERGED")


class Shaped(Y.Yardstick):
    def __init__(self, f: pd.DataFrame):
        super().__init__(f, r20.JUDGE, base="now")
        h, d = R.panel(Y.LAST), self.d
        u = R.W.universe(h, "tyb")
        u = u[u.lead <= 30].merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f[[*KEYS, F]], on=KEYS, how="left")
        u = u[u[F].notna().groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
        u["m"] = np.log(u.qw)
        d = d.merge(u[[*WK, "m"]], on=WK, how="left", validate="one_to_one")
        # 審判に、案が使う情報(補正 × オッズの高低)と、判断の時点の市場のずれも教える
        d["d_m"] = (d.m - d.lq).fillna(0.0)
        c = d.lq - MID
        d["g_fc"], d["g_cc"], d["g_ff"], d["g_fcc"] = d[F] * c, c * c / 4, d[F] ** 2, d[F] * c * c / 4
        extra = ["d_m", "g_fc", "g_cc", "g_ff", "g_fcc"]
        self.d, self.x_cols = d, [*self.x_cols, *extra]
        self.start = np.r_[self.start, np.zeros(len(extra))]
        race, x, lq = d.race_id.to_numpy(), d[self.x_cols].to_numpy(float), d.lq.to_numpy(float)
        own = shape(d[F].to_numpy(float), lq, 2)
        self.train = {y: Y.Races(race[self.year < y], x[self.year < y]) for y in Y.DEV}
        self.test = {y: Y.Races(race[self.year == y], x[self.year == y]) for y in Y.DEV}
        self.past = {(a, y): Y.Races(race[self.year < y], own[self.year < y, :n]) for a, n in ARMS.items() for y in Y.DEV}
        self.lq, self.own = lq, own
        # 判断の時点の出走表(後で取り消した馬も含む)と、審判の行との対応
        u = u[u.year.isin(list(Y.DEV))].reset_index(drop=True)
        e = d.loc[self.dev, WK].reset_index(drop=True)
        at = u[WK].reset_index().merge(e.reset_index(), on=WK, how="left", suffixes=("_u", "_e"))
        hit = at.index_e.notna().to_numpy()
        self.u, self.hit, self.to = u, hit, at.index_e[hit].to_numpy(int)
        self.u_own = shape(u[F].to_numpy(float), u.m.to_numpy(float), 2)
        self.ev = {"now": self.values(u[F].to_numpy(float))}
        self.line = {"now": self.ev["now"] >= 1}
        self.n = int(self.line["now"].sum())
        self.pick = {"now": self.top(self.ev["now"])}
        self.now_odds = np.full(len(e), np.nan)
        self.now_odds[self.to] = u.Ow.to_numpy(float)[hit]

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
        w = {}
        for a, n in ARMS.items():
            g = np.zeros(len(self.u))
            for k in Y.DEV:
                b = self.year < k
                w[a, k] = weights(self.past[a, k], self.lq[b], y[b])
                q = self.u.year.to_numpy() == k
                g[q] = self.u_own[q, :n] @ w[a, k]
            self.ev[a] = self.values(g)
            self.pick[a], self.line[a] = self.top(self.ev[a]), self.ev[a] >= 1
        return w


def verdict(y: Shaped, full: tuple, pay: np.ndarray) -> dict:
    p, th, cov = full
    late, out = y.year[y.dev] >= 2016, {"diffs": {}, "conditions": {}}
    for a in ARMS:
        v, r = y.value(p, th, cov, a, "now"), y.paid(a, "now", pay)
        w = y.pick[a].astype(float) - y.pick["now"]
        s = float(((w * p * y.odds)[late]).sum() / y.n)
        out["diffs"][a] = {"yard": v["diff"], "yard_se": v["se"], "yard_range": [v["diff"] - Z * v["se"], v["diff"] + Z * v["se"]], "yard_2016_2018_part": s,
                           "paid": r["diff"], "paid_se": r["se"], "swapped": int((w > 0).sum())}
        out["conditions"][a] = {"1_better_at_same_count": v["diff"] - Z * v["se"] > 0, "2_paid_not_contradicting": r["diff"] + 1.96 * r["se"] > 0, "3_2016_2018_same_sign": s > 0}
    out["pass"] = [a for a, c in out["conditions"].items() if all(c.values())]
    return out


def simulate(world: str, n0: int, n1: int) -> None:
    """none = 今の形がそのまま本当の確率(直す必要が無い)・full = 審判に入れた情報の全部に、実データに合わせた価値がある。"""
    y = Shaped(r20.ready()[0])
    x = Y.Races(y.d.race_id.to_numpy(), y.d[y.x_cols].to_numpy(float))
    th = np.zeros(len(y.x_cols))
    th[[0, 1, y.x_cols.index("d_" + F)]] = 1.0  # log 市場 + now + (w_deep − now)
    truth = x.prob(th if world == "none" else x.fit(y.y, y.start, y.start)[0])
    rows = []
    for i in range(n0, n1):
        z = np.log(truth) + np.random.default_rng([Y.SEED, 23, i]).gumbel(size=len(truth))
        won = (z == np.repeat(np.maximum.reduceat(z, x.st), x.size)).astype(float)
        w = y.learn(won)
        v, t = verdict(y, y.judge(won), won[y.dev] * y.odds), truth[y.dev] * y.odds
        for a in ARMS:
            rows.append({"world": world, "i": i, "arm": a, "true": float(((y.pick[a].astype(float) - y.pick["now"]) * t).sum() / y.n), "pass": a in v["pass"],
                         "b_2018": float(w[a, 2018][0]), **{c: v["diffs"][a][c] for c in ("yard", "yard_se", "paid", "paid_se")}})
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"sim/{world}_{n0}.parquet", index=False)


def check() -> None:
    f, _ = r20.ready()
    y = Shaped(f)
    old = json.loads((Y.ROOT / "docs/roi-loop-20261211/r19-dev.json").read_text())["arms"]["deep"]["level"]["ev_100"]["bets"]
    y.learn(y.y)
    # 市場の確率で引いた架空の勝ち馬で重みを決め、買い目を 1 レースずつ素朴に計算し直す
    def draw(seed: int) -> np.ndarray:
        z = pd.Series(y.lq + np.random.default_rng([Y.SEED, 2300, seed]).gumbel(size=len(y.lq)))
        return (z == z.groupby(y.d.race_id).transform("max")).to_numpy(float)

    fake = draw(1)
    w = y.learn(fake)
    e, bad = y.d.loc[y.dev, WK].reset_index(drop=True), {}
    for a in ARMS:
        want = np.full(len(e), -1.0)
        key = {k: i for i, k in enumerate(zip(e.race_id, e.horse_number, strict=True))}
        for (yr, rid), g in y.u.groupby(["year", "race_id"]):
            b = w[a, yr]
            s = [np.exp(fi * (b[0] + (b[1] * (np.log(q) - np.log(0.1)) if len(b) > 1 else 0))) * q for fi, q in zip(g[F], g.qw, strict=True)]
            for n, si, o in zip(g.horse_number, s, g.Ow, strict=True):
                if (rid, n) in key:
                    want[key[rid, n]] = si / sum(s) * o
        bad[a] = float(np.abs(want - y.ev[a]).max())
    # 2014 年以降の勝ち馬を入れ替えても、2014 年までの重みは同じ
    late = fake.copy()
    late[y.year >= 2014] = draw(2)[y.year >= 2014]
    w2 = y.learn(late)
    print({"bets_now": y.n, "recorded_r19": old, "by_hand_max_diff": bad, "weights_until_2014_same": all(np.array_equal(w[a, k], w2[a, k]) for a in ARMS for k in range(2010, 2015)),
           "weights_after_differ": all(not np.array_equal(w[a, k], w2[a, k]) for a in ARMS for k in range(2015, 2019))})
    print({"races_by_year": y.u.groupby("year").race_id.nunique().to_dict(), "train_races_before_2010": int(y.d[y.year < 2010].race_id.nunique())})


def right(y: Shaped, w: dict) -> dict:
    """値の正しさ: 当たりやすさと、今の形で買う馬の「画面の期待値」と実際の払戻のずれ。"""
    d, out, m = y.d[y.dev], {}, y.line["now"]
    band = pd.cut(pd.Series(y.now_odds[m]), BANDS)
    day = pd.Series(y.day, index=d.index)
    st = np.flatnonzero(np.r_[True, d.race_id.to_numpy()[1:] != d.race_id.to_numpy()[:-1]])
    loss = {}
    for a in ("now", *ARMS):
        g = d[F].to_numpy(float).copy() if a == "now" else np.zeros(len(d))
        for k in Y.DEV if a != "now" else ():
            q = (d.year == k).to_numpy()
            g[q] = y.own[y.dev][q, : ARMS[a]] @ w[a, k]
        p = np.asarray(R.r6._softmax(d.lq.to_numpy(float) + g, d.race_id))
        loss[a] = np.add.reduceat(-d.y.to_numpy() * np.log(p), st)
        t = pd.DataFrame({"band": band, "ev": y.ev[a][m], "pay": y.pay[m]})
        by = t.groupby("band", observed=True).agg(n=("ev", "size"), ev=("ev", "mean"), pay=("pay", "mean"))
        out[a] = {"mean_ev": float(t.ev.mean()), "paid": float(t.pay.mean()), "gap_by_band": float((by.n * (by.ev - by.pay).abs()).sum() / by.n.sum()),
                  "bands": {str(i): [int(r.n), round(r.ev, 4), round(r.pay, 4)] for i, r in by.iterrows()}}
    dy, yr = day.to_numpy()[st], d.year.to_numpy()[st]
    for a in ARMS:
        z = loss[a] - loss["now"]
        g = np.c_[np.bincount(dy, z), np.bincount(dy)]
        x = np.random.default_rng(Y.SEED).multinomial(len(g), np.full(len(g), 1 / len(g)), Y.BOOT).astype(float) @ g
        ci = [float(v) for v in np.quantile(x[:, 0] / x[:, 1], [0.0125, 0.9875])]
        out[a] |= {"loss_diff": float(z.mean()), "loss_ci975": ci, "years_better": int(sum(z[yr == k].mean() < 0 for k in Y.DEV)),
                   "value_ok": ci[1] < 0 and abs(out[a]["mean_ev"] - out[a]["paid"]) < abs(out["now"]["mean_ev"] - out["now"]["paid"]) and out[a]["gap_by_band"] < out["now"]["gap_by_band"]}
    return out


def dev() -> None:
    target = R.once("r23-dev.json")
    y = Shaped(r20.ready()[0])
    w = y.learn(y.y)
    full = y.judge(y.y)
    p, yr = full[0] * y.odds, y.year[y.dev]

    def cell(q: np.ndarray) -> list:
        return [int(q.sum()), round(float(p[q].mean()), 4), round(float(y.pay[q].mean()), 4), round(float((y.pay[q] > 0).mean()), 4)] if q.any() else [0]

    v = verdict(y, full, y.pay)
    ok = right(y, w)
    for a in ARMS:  # 値を直しても、同じ点数の回収率が 1 ポイントを超えて下がらないこと
        ok[a]["value_ok"] = bool(ok[a]["value_ok"] and v["diffs"][a]["yard_range"][0] > -0.01)
    odds = pd.cut(pd.Series(y.now_odds), BANDS)
    R.dump(target, {**v, "value": ok, "weights": {a: {k: np.round(w[a, k], 4).tolist() for k in Y.DEV} for a in ARMS},
                    "same_count_bets_yard_paid_hitrate": {a: cell(m) for a, m in y.pick.items()}, "ev_100": {a: cell(m) for a, m in y.line.items()},
                    "ev_100_by_year": {int(k): {a: cell(m & (yr == k)) for a, m in y.line.items()} for k in Y.DEV},
                    "same_count_by_odds": {a: {str(b): cell(m & (odds == b).to_numpy()) for b in odds.cat.categories} for a, m in y.pick.items()},
                    "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True))})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "simulate":
        simulate(a[1], int(a[2]), int(a[3]))
    else:
        {"check": check, "dev": dev}[a[0]]()
