"""配当の運を除いた回収率の物差し(2026-12-22)。補正に足す情報を、実際の払戻でなく「審判の確率 × 確定オッズ」で比べる。

  live/.venv/bin/python scripts/roi_loop/info_screen/yardstick.py text              # 文章の点数を今の補正の上で作る(〜2018 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/yardstick.py simulate WORLD N0 N1   # 正解のわかる模擬で物差しを試す(WORLD = none | full)
  live/.venv/bin/python scripts/roi_loop/info_screen/yardstick.py singles           # 2010〜2018 年: 情報を 1 つずつ
  live/.venv/bin/python scripts/roi_loop/info_screen/yardstick.py bundle            # 2010〜2018 年: まとめた補正

決まりは docs/roi-loop-20261211/r16-prereg.json。2019 年以降は読まない。
- 買い方 = 判断が発走 30 分前以内の単勝・p ∝ 市場 × exp(補正)・期待値の高い順に、今の補正が期待値 1.00 以上で買う点数と同じ数。
- 審判 = 確定の市場と、比べる補正すべてを足した勝つ確率(条件付きロジット)。重みは採点する年より前の年だけで決める。
  役に立たない情報は重みが 0 に近づくので、審判に入っていても得をしない(simulate で確かめる)。
- 誤差 = 開催日ごとのぶれ + 審判の重みの誤差。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r14 as R

KEYS, WK, ROOT = R.KEYS, R.WK, R.B.ROOT
INFO = ROOT / "artifacts/roi_loop/info_screen"
OUT = INFO / "r16"
LAST, FIRST, DEV = 2018, 2003, range(2010, 2019)
SEEDS = R.SEEDS
SOURCE = {"C": INFO / "C/f_w", "K": INFO / "K/f_w", "E": INFO / "E/f_w", "YX": INFO / "cyb/YX/f_w"}
NAMES = {"C": "調教の時計と指数", "K": "馬場", "E": "回数・成績の集計", "YX": "調教分析の指数", "flow": "過去走の流れ", "text": "過去走の文章"}
ARMS = tuple(NAMES)
BOOT, SEED = 4000, 20261222


# ---------- 補正の値 ----------
def corrections() -> pd.DataFrame:
    """base = 今の補正・C/K/E/YX/flow = 列を足して学び直した補正(5 本の平均)。"""
    f = R.both_f(LAST).rename(columns={"f_old": "base", "f_new": "flow"}).set_index(KEYS)
    for k, p in SOURCE.items():
        parts = [pd.read_parquet(p / f"f_{s}.parquet").set_index(KEYS).f for s in SEEDS]
        f[k] = sum(x.reindex(f.index) for x in parts) / len(parts)
        if f[k].isna().any():
            raise SystemExit("ROWS_DIFFER:" + k)
    return f.reset_index()


def text_scores(f: pd.DataFrame, name: str) -> None:
    """第 15 回と同じ作り方の文章の点数を、補正 f_old の上で作る。"""
    import r15
    r15.OUT, r15.base_f = OUT / name, lambda last: f
    r15.text(LAST)


def with_text(f: pd.DataFrame, col: str, name: str, new: str) -> pd.DataFrame:
    """new = col + b × 点数(b はそれより前の年だけで決める)。"""
    import r15
    e = pd.read_parquet(OUT / name / f"score_{LAST}.parquet")[[*KEYS, "s"]]
    d = R.rows(R.panel(LAST), f[[*KEYS, col]].rename(columns={col: "f_old"}).assign(f_new=lambda x: x.f_old), "fin_win")
    d = d[d.year >= FIRST].merge(e, on=KEYS, validate="one_to_one")
    b = {y: r15.weight(d[d.year < y]) for y in range(FIRST + 2, LAST + 1)}
    f = f.merge(e, on=KEYS, how="left", validate="one_to_one")
    y = f.race_id.str[:4].astype(int)
    f[new] = f[col] + y.map(b).fillna(0.0) * f.s.fillna(0.0)
    return f.drop(columns="s")


# ---------- 審判 ----------
class Races:
    """レースごとに並んだ行。x = [log 確定の市場, 補正…]。"""

    def __init__(self, race: np.ndarray, x: np.ndarray):
        self.st = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
        self.size = np.diff(np.r_[self.st, len(race)])
        self.x = x

    def prob(self, th: np.ndarray) -> np.ndarray:
        z = self.x @ th
        z = np.exp(z - np.repeat(np.maximum.reduceat(z, self.st), self.size))
        return z / np.repeat(np.add.reduceat(z, self.st), self.size)

    def fit(self, y: np.ndarray, th: np.ndarray, prior: np.ndarray, steps: int = 25) -> tuple[np.ndarray, np.ndarray]:
        """重みは prior を平均・標準偏差 1 の弱い前提とする(まだ値の無い年の情報は重み 0 のまま)。"""
        for _ in range(steps):
            p = self.prob(th)
            m = np.add.reduceat(self.x * p[:, None], self.st)
            hess = (self.x * p[:, None]).T @ self.x - m.T @ m + np.eye(len(th))
            d = np.linalg.solve(hess, self.x.T @ (y - p) - (th - prior))
            th = th + d
            if np.abs(d).max() < 1e-7:
                break
        return th, np.linalg.inv(hess)


class Yardstick:
    def __init__(self, f: pd.DataFrame, arms: tuple[str, ...], base: str = "base"):
        self.arms, self.base, self.cols = arms, base, [base, *arms]
        h = R.panel(LAST)
        d = R.rows(h, f.assign(f_old=f[base], f_new=f[base]), "fin_win")
        d = d[d.year.between(FIRST, LAST)].reset_index(drop=True)
        for a in arms:
            d["d_" + a] = d[a] - d[base]
        self.x_cols = ["lq", base, *["d_" + a for a in arms]]
        self.d, self.year = d, d.year.to_numpy()
        self.train = {y: Races(d.race_id.to_numpy()[self.year < y], d.loc[self.year < y, self.x_cols].to_numpy(float)) for y in DEV}
        self.test = {y: Races(d.race_id.to_numpy()[self.year == y], d.loc[self.year == y, self.x_cols].to_numpy(float)) for y in DEV}
        self.dev = self.year >= DEV[0]
        self.start = np.r_[1.0, 1.0, np.zeros(len(arms))]
        # 買い目(判断の時点の市場と補正だけで決まる。結果は使わない)
        u = R.W.universe(h, "tyb")
        u = u[u.year.isin(list(DEV)) & (u.lead <= 30)].merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f[[*KEYS, *self.cols]], on=KEYS, how="left")
        u = u[u[self.cols].notna().all(axis=1).groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
        for c in self.cols:
            u["ev_" + c] = R.r6._softmax((np.log(u.qw) + u[c]).to_numpy(), u.race_id) * u.Ow
        e = d.loc[self.dev, WK].merge(u[[*WK, *["ev_" + c for c in self.cols]]], on=WK, how="left", validate="one_to_one")
        ev = {c: e["ev_" + c].fillna(-1.0).to_numpy() for c in self.cols}
        self.n = int((ev[base] >= 1).sum())
        self.pick, self.line = {}, {}
        for c in self.cols:
            m = np.zeros(len(e), bool)
            m[np.argsort(-ev[c], kind="stable")[: self.n]] = True
            self.pick[c], self.line[c] = m, ev[c] >= 1
        self.odds = d.fin_win.to_numpy(float)[self.dev]
        self.pay = d.res_win.to_numpy(float)[self.dev] / 100
        self.day = pd.factorize(d.race_date[self.dev].dt.normalize())[0]
        self.y = d.y.to_numpy()

    def judge(self, y: np.ndarray, skip: tuple[str, ...] = ()) -> tuple[np.ndarray, dict, dict]:
        """2010〜2018 年の審判の確率。重みは採点する年より前だけ。skip の情報は使わない。"""
        use = [i for i, c in enumerate(self.x_cols) if c not in {"d_" + a for a in skip}]
        p, th, cov, t = [], {}, {}, self.start[use]
        for k in DEV:
            a, b = self.train[k], self.test[k]
            a2, b2 = object.__new__(Races), object.__new__(Races)
            a2.st, a2.size, a2.x = a.st, a.size, a.x[:, use]
            b2.st, b2.size, b2.x = b.st, b.size, b.x[:, use]
            t, cov[k] = a2.fit(y[self.year < k], t, self.start[use])
            th[k] = t
            q = b2.prob(t)
            p.append(q)
            m = np.add.reduceat(b2.x * q[:, None], b2.st)
            th[(k, "grad")] = (b2.x - np.repeat(m, b2.size, axis=0)) * q[:, None]
        return np.concatenate(p), th, cov

    def value(self, p: np.ndarray, th: dict, cov: dict, arm: str, against: str) -> dict:
        """同じ点数で比べた、審判の確率での回収率の差と誤差。"""
        w = (self.pick[arm].astype(float) - self.pick[against]) / self.n
        v = w * self.odds
        by = np.bincount(self.day, v * p)
        se_day = float(np.sqrt(len(by) * by.var()))
        yr = self.year[self.dev]
        g = {k: v[yr == k] @ th[(k, "grad")] for k in DEV}
        var = sum(float(g[a] @ cov[max(a, b)] @ g[b]) for a in DEV for b in DEV)
        return {"diff": float((v * p).sum()), "se": float(np.sqrt(se_day**2 + max(var, 0.0)))}

    def paid(self, arm: str, against: str, pay: np.ndarray) -> dict:
        by = np.bincount(self.day, (self.pick[arm].astype(float) - self.pick[against]) * pay) / self.n
        return {"diff": float(by.sum()), "se": float(np.sqrt(len(by) * by.var()))}


# ---------- 正解のわかる模擬 ----------
def simulate(world: str, n0: int, n1: int) -> None:
    """本当の確率を決めて勝ち馬を引き直し、物差しと実際の払戻が、本当の差をどれだけ当てるかを比べる。
    none = 市場と今の補正だけが本当(足す情報はどれも無価値)・full = 足す情報にも、実データに合わせた重みの価値がある。"""
    y = load()
    allx = Races(y.d.race_id.to_numpy(), y.d[y.x_cols].to_numpy(float))
    use = [0, 1] if world == "none" else list(range(len(y.x_cols)))
    part = Races(y.d.race_id.to_numpy(), allx.x[:, use])
    truth = part.prob(part.fit(y.y, y.start[use], y.start[use])[0])
    st, size, rows = allx.st, allx.size, []
    for i in range(n0, n1):
        rng = np.random.default_rng([SEED, i])
        z = np.log(truth) + rng.gumbel(size=len(truth))
        won = (z == np.repeat(np.maximum.reduceat(z, st), size)).astype(float)
        p, th, cov = y.judge(won)
        for a in y.arms:
            w = (y.pick[a].astype(float) - y.pick[y.base]) / y.n
            t = float((w * y.odds * truth[y.dev]).sum())
            m, r = y.value(p, th, cov, a, y.base), y.paid(a, y.base, won[y.dev] * y.odds)
            rows.append({"world": world, "i": i, "arm": a, "true": t, "yard": m["diff"], "yard_se": m["se"], "paid": r["diff"], "paid_se": r["se"]})
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"sim/{world}_{n0}.parquet", index=False)


def load() -> Yardstick:
    f = with_text(corrections(), "base", "text_base", "text")
    return Yardstick(f, ARMS)


# ---------- 本物のデータ ----------
def compare(y: Yardstick, arm: str, against: str, z: float, full: tuple) -> dict:
    p, th, cov = full
    v, r = y.value(p, th, cov, arm, against), y.paid(arm, against, y.pay)
    blind = y.judge(y.y, skip=(arm,)) if arm in y.arms else full
    lo, hi = v["diff"] - z * v["se"], v["diff"] + z * v["se"]
    return {"yard": v["diff"], "yard_se": v["se"], "yard_range": [lo, hi], "yard_without_own_info": y.value(*blind, arm, against)["diff"],
            "paid": r["diff"], "paid_se": r["se"],
            "conditions": {"1_yard_lower_positive": lo > 0, "2_paid_not_contradicting": r["diff"] + 1.96 * r["se"] > 0}}


def level(y: Yardstick, c: str, p: np.ndarray) -> dict:
    """買った馬全体の回収率: 物差しと実際。審判が買った馬の上でも合っているかを見る。"""
    out = {}
    for name, m in (("same_count", y.pick[c]), ("ev_100", y.line[c])):
        res = (y.pay - p * y.odds) * m
        by = np.bincount(y.day, res)
        out[name] = {"bets": int(m.sum()), "yard": float((p * y.odds)[m].mean()), "paid": float(y.pay[m].mean()),
                     "z_paid_minus_yard": float(by.sum() / np.sqrt(len(by) * by.var()))}
    return out


def singles() -> None:
    target = R.once("r16-singles.json")
    y = load()
    full = y.judge(y.y)
    d = y.d.assign(f_old=y.d[y.base])
    rep = {"bets": y.n, "base": level(y, y.base, full[0]), "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True)), "arms": {}}
    for a in y.arms:
        r = compare(y, a, y.base, 2.638, full)  # 6 つ同時に見るので 99.2% の幅
        acc = R.accuracy(d.assign(f_new=y.d[a]), DEV)
        rep["arms"][a] = {"name": NAMES[a], **r, "pass": all(r["conditions"].values()), "level": level(y, a, full[0]),
                          "accuracy_diff": acc["diff"], "accuracy_ci95": acc["ci95"], "accuracy_years_negative": acc["years_negative"]}
    rep["pass"] = [a for a in y.arms if rep["arms"][a]["pass"]]
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "text":
        text_scores(corrections()[[*KEYS, "base"]].rename(columns={"base": "f_old"}), "text_base")
    elif a[0] == "simulate":
        simulate(a[1], int(a[2]), int(a[3]))
    elif a[0] == "singles":
        singles()
