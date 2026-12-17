"""モデルの優位の推移(docs/roi-loop-20261211/edge-trend-20261216.md)。2003〜2018 年だけ。採否は決めない。

  training/.venv/bin/python scripts/roi_loop/winplace/trend.py edge | optimism | window | power
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402
import dev_r1 as R  # noqa: E402
import r6  # noqa: E402
import r7  # noqa: E402

OUT = D.OUT / "trend"
KEYS = D.KEYS
FROM, TO = 2003, 2018
REPS = 5000


def load(tp: str) -> pd.DataFrame:
    """全馬(取消になる馬を含む)の q・f・結果。fin = 確定オッズ(出走馬だけ)。"""
    o = pd.read_parquet(D.OUT / ("dev_r1/base_prev.parquet" if tp in ("prev", "fin") else f"dev/base_{tp}.parquet"))
    if tp in ("prev", "fin"):  # 2002 年以前の行は frame から取る
        o = R.frame()
    else:
        o = pd.concat([D.frame(tp).query("year < 2002"), o], ignore_index=True)
    if tp == "fin":
        o = o.drop(columns="qw").merge(D.panel()[KEYS + ["fin_win"]], on=KEYS, how="left", validate="one_to_one")
        o = o[o.started.astype(bool)]
        o = o[(o.fin_win > 0).groupby(o.race_id).transform("all")]
        inv = 1 / o.fin_win
        o["qw"] = inv / inv.groupby(o.race_id).transform("sum")
        o["n"] = o.groupby("race_id").horse_number.transform("size")
    if o.year.max() > TO:
        raise SystemExit("LATER_YEARS_READ")
    o = o.sort_values(KEYS).reset_index(drop=True)
    hit = (o.U_win > 0).astype(float)
    o["y"] = hit / hit.groupby(o.race_id).transform("sum")
    return o[o.y.notna()].reset_index(drop=True)


def _x(d: pd.DataFrame, m: str) -> np.ndarray:
    return np.log(d.qw).to_numpy()[:, None] if m == "M00" else np.c_[np.log(d.qw), d.f]


def _fit(d: pd.DataFrame, m: str) -> np.ndarray:
    return r6._clogit(_x(d, m), d.y.to_numpy(), np.flatnonzero(np.r_[True, d.race_id.to_numpy()[1:] != d.race_id.to_numpy()[:-1]]))


def loss(d: pd.DataFrame, th: np.ndarray, m: str) -> pd.Series:
    p = r6._softmax(_x(d, m) @ th, d.race_id)
    return pd.Series(-d.y.to_numpy() * np.log(np.clip(p, 1e-12, 1))).groupby(d.race_id.to_numpy()).sum()


def slope(v: np.ndarray, year: np.ndarray, day: np.ndarray, seed: int = 3) -> list[float]:
    """1 年ごとの平均を年に回帰した、10 年あたりの傾き。年の中で開催日を再標本化する(年の数は変えない)。"""
    g = pd.DataFrame({"y": year, "d": day, "v": v}).groupby(["y", "d"]).v.agg(["sum", "size"]).reset_index()
    ys = np.sort(g.y.unique())
    x = (ys - ys.mean()) / 10
    rng, est = np.random.default_rng(seed), np.empty((REPS, len(ys)))
    for j, y in enumerate(ys):
        a = g.loc[g.y == y, ["sum", "size"]].to_numpy()
        w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), REPS) @ a
        est[:, j] = w[:, 0] / w[:, 1]
    point = pd.Series(v).groupby(year).mean().reindex(ys).to_numpy()
    s = est @ x / (x @ x)
    return [float(point @ x / (x @ x)), *map(float, np.quantile(s, [0.025, 0.975]))]


def edge() -> None:
    rep = {}
    for tp in ("prev", "t10", "tyb", "fin"):
        o = load(tp)
        rows, within = [], {}
        for y in range(FROM, TO + 1):
            tr, te = o[o.year < y], o[o.year == y]
            a, b = (loss(te, _fit(tr, m), m) for m in ("M00", "M1"))
            first = te.groupby("race_id")[["race_date", "year", "n"]].first()
            rows.append(first.assign(m00=a, m1=b))
            th = _fit(te, "M1")
            within[y] = [round(float(z), 3) for z in th]
        r = pd.concat(rows)
        r["gain"] = r.m00 - r.m1
        r["m00_n"] = r.m00 - np.log(r.n)
        by = r.groupby("year").agg(races=("gain", "size"), gain=("gain", "mean"), market=("m00_n", "mean"), m1=("m1", "mean"))
        rho = {}
        for y, g in o[o.year.between(FROM, TO)].groupby("year"):
            z = g.assign(a=g.groupby("race_id").qw.rank(), b=g.groupby("race_id").f.rank())
            rho[int(y)] = round(float((z.a - z.groupby("race_id").a.transform("mean")).corr(z.b - z.groupby("race_id").b.transform("mean"))), 3)
        yy, dd = r.year.to_numpy(), r.race_date.to_numpy()
        rep[tp] = {"gain_per_decade": slope(r.gain.to_numpy(), yy, dd), "market_loss_per_decade": slope(r.m00_n.to_numpy(), yy, dd),
                   "by_year": {int(y): {k: round(float(v), 4) for k, v in x.items()} for y, x in by.iterrows()}, "within_year_coef_logq_f": within, "rank_corr_market_f": rho}
        half = r.year <= 2010
        rep[tp]["gain_2003_2010"], rep[tp]["gain_2011_2018"] = float(r.gain[half].mean()), float(r.gain[~half].mean())
        print(tp, json.dumps({k: v for k, v in rep[tp].items() if k != "by_year"}))
        print(by.round(4).to_string())
    # 第 7 回の規則(前日)の推移
    o = pd.read_parquet(D.OUT / "dev_r1/base_prev.parquet")
    b, t = r7.daily(o, {"plan": r7.masks(o)["plan"]})
    p = t["plan"]
    rep["rule"] = {int(y): {"bets": int(p["n"][b.day_year == y].sum()), "roi": round(float(p["paid"][b.day_year == y].sum() / p["cost"][b.day_year == y].sum()), 3)} for y in range(FROM, TO + 1)}
    ev = (o.M1_p_win * o.M1_r_win * o.Ow)
    rep["ev_quantiles"] = {int(y): [round(float(q), 3) for q in g.quantile([0.5, 0.9, 0.99])] for y, g in ev.groupby(o.year)}
    print(json.dumps(rep["rule"]), json.dumps(rep["ev_quantiles"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "edge.json").write_text(json.dumps(rep, indent=1))


def optimism() -> None:
    """9 年(2010〜2018)から 4 年を選ぶ 126 通りの全部で、4 年で選んだ買い方の、その 4 年と残りの 5 年の回収率を比べる。"""
    from itertools import combinations
    D.DEV, D.STAKES, D.W.TPS = D.OUT / "dev_r1", ("flat",), ("prev",)
    o = D.oos("prev")
    b = D.Book(o)
    books = [((m, p, "flat"), b.policy(m, p, "flat")) for m in D.MODELS for p in D.POLICIES]
    years = range(2010, 2019)
    cost = np.array([[t["cost"][b.day_year == y].sum() for y in years] for _, t in books])
    paid = np.array([[t["paid"][b.day_year == y].sum() for y in years] for _, t in books])
    rows = []
    for c in combinations(range(9), 4):
        inn = np.isin(b.day_year, [2010 + i for i in c])
        i = D.choose(books, b, inn)
        if i is None:
            continue
        k = np.zeros(9, bool)
        k[list(c)] = True
        fixed = [j for j, (q, _) in enumerate(books) if q == ("M1", ("win", 1.2, 20, None, "top1"), "flat")][0]
        rows.append((paid[i, k].sum() / cost[i, k].sum(), paid[i, ~k].sum() / cost[i, ~k].sum(), paid[fixed, ~k].sum() / cost[fixed, ~k].sum(), str(books[i][0][:2])))
    r = pd.DataFrame(rows, columns=["inside", "outside", "fixed_outside", "policy"])
    rep = {"splits": len(r), "inside": float(r.inside.mean()), "outside": float(r.outside.mean()), "optimism": float((r.inside - r.outside).mean()),
           "outside_q10_q90": [float(x) for x in r.outside.quantile([0.1, 0.9])], "distinct": int(r.policy.nunique()), "most": r.policy.value_counts().head(5).to_dict()}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "optimism.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


def window() -> None:
    rep = {}
    for tp in ("prev", "t10", "tyb"):
        o, rows = load(tp), []
        for y in range(2009, TO + 1):
            te = o[o.year == y]
            x = te.groupby("race_id")[["race_date", "year"]].first().assign(all=loss(te, _fit(o[o.year < y], "M1"), "M1"))
            for k in (3, 5, 8):
                x[f"last{k}"] = loss(te, _fit(o[(o.year < y) & (o.year >= y - k)], "M1"), "M1")
            rows.append(x)
        r = pd.concat(rows)
        rep[tp] = {f"last{k}-all": [round(float(z), 6) for z in D.E.N.boot((r[f"last{k}"] - r["all"]).to_numpy(), r.race_date.to_numpy())] for k in (3, 5, 8)}
        print(tp, rep[tp])
    (OUT / "window.json").write_text(json.dumps(rep, indent=1))


def power() -> None:
    """仮に f の効き目だけが s 倍に落ちた世界で、第 7 回の規則の期待回収率と、上積み(対数損失)がどれだけ落ちるか。結果の列は使わない。"""
    o = pd.read_parquet(D.OUT / "dev_r1/base_prev.parquet")
    o = o[o.year >= 2011].reset_index(drop=True)
    full, rows = load("prev"), []
    plan = r7.masks(o)["plan"]
    for y in range(2011, TO + 1):
        tr = full[full.year < y]
        th, th0, z = _fit(tr, "M1"), _fit(tr, "M00"), o[o.year == y]
        pick, x, rid = plan[(o.year == y).to_numpy()], _x(z, "M1"), z.race_id
        used, m00 = r6._softmax(x @ th, rid), r6._softmax(_x(z, "M00") @ th0, rid)
        for s in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0):
            # 真の確率 = 市場だけの型と M1 の間を対数で s : 1−s に混ぜたもの。予測と買い方は M1 のまま
            true = r6._softmax(s * np.log(used) + (1 - s) * np.log(m00), rid)
            rows.append((s, y, (true * np.log(used / m00)).sum() / rid.nunique(), (true * z.M1_r_win * z.Ow)[pick].sum(), pick.sum()))
    g = pd.DataFrame(rows, columns=["s", "y", "gain", "ret", "n"]).groupby("s").agg(gain=("gain", "mean"), ret=("ret", "sum"), n=("n", "sum"))
    g["expected_roi"] = g.ret / g.n
    g["gain_drop_from_full"] = g.gain.loc[1.0] - g.gain
    print(g.round(4).to_string())
    (OUT / "power.json").write_text(g.reset_index().to_json(orient="records"))


if __name__ == "__main__":
    {"edge": edge, "optimism": optimism, "window": window, "power": power}[sys.argv[1]]()
