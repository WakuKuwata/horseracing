"""winplace-dev-v1 の開発(docs/roi-loop-20261211/winplace-dev-prereg.json)。2019 年以降の行は読み込む時点で捨てる。

  training/.venv/bin/python scripts/roi_loop/winplace/dev.py base TP        # 基準の型 M00・M1 の学外の予測(2002〜2018)
  training/.venv/bin/python scripts/roi_loop/winplace/dev.py fit TP SEED    # 型 A・B の学外の予測(2010〜2018)
  training/.venv/bin/python scripts/roi_loop/winplace/dev.py leak TP        # 年 Y 以降の結果を壊しても年 Y の予測が同じ
  training/.venv/bin/python scripts/roi_loop/winplace/dev.py measure        # 期待払戻の予測の良さ(回収率は見ない)
  training/.venv/bin/python scripts/roi_loop/winplace/dev.py policy         # 買い方の入れ子の選択と成績

TP = prev / t10 / tyb。単位: R = 100 円券の払戻 ÷ 100・O = 判断時点の価格・U = R ÷ O。期待払戻 EV = O × E[U]。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entries as E  # noqa: E402
import frames as W  # noqa: E402
import r6  # noqa: E402

ROOT = E.ROOT
OUT = ROOT / "artifacts/roi_loop/winplace"
DEV = OUT / "dev"
DOC = ROOT / "docs/roi-loop-20261211"
LAST, DEV_FROM, OUTER_FROM = 2018, 2010, 2013
SEEDS = (1, 2, 3, 4, 5)
KINDS = ("win", "place")
PARAMS = dict(E.N.PARAMS, num_threads=3)
KEYS = W.KEYS


def panel() -> pd.DataFrame:
    h = pd.read_parquet(OUT / "panel.parquet", filters=[("year", "<=", LAST)])
    if h.year.max() > LAST:
        raise SystemExit("SCORING_YEARS_READ")
    return h


def frame(tp: str, h: pd.DataFrame | None = None) -> pd.DataFrame:
    """対象の馬 + f(5 本の平均)+ 結果(有効な券だけ U・それ以外は NaN)。f の無い年(1999・2000)は落ちる。"""
    h = panel() if h is None else h
    d = W.universe(h, tp)
    d = d[d.year >= E.FIRST]
    fs = [pd.read_parquet(OUT / ("f_w" if tp == "tyb" else "f_nw") / f"f_{s}.parquet")[KEYS + ["f"]].rename(columns={"f": f"f{s}"}) for s in SEEDS]
    for f in fs:
        d = d.merge(f, on=KEYS, how="left", validate="one_to_one")
    cols = [f"f{s}" for s in SEEDS]
    ok = d[cols].notna().all(axis=1).groupby(d.race_id).transform("all")
    d["f"] = d[cols].mean(axis=1)
    n_drop = int(d[~ok].race_id.nunique())
    d = d[ok].drop(columns=cols)
    r = h[KEYS + ["horse_id", "started", "res_win", "res_place", "hjc_win_n", "hjc_place_n"]]
    d = d.merge(r, on=KEYS, how="left", validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
    for k, o in (("win", "Ow"), ("place", "Op")):
        st = W.status(d, pd.Series(k, index=d.index))
        if (st == "unknown").any():
            raise SystemExit("RESULT_UNKNOWN")
        d[f"st_{k}"] = st
        d[f"U_{k}"] = np.where(st == "valid", d[f"res_{k}"] / 100.0 / d[o], np.nan)
        d[f"rk_{k}"] = d.groupby("race_id")[o].rank(method="min")
    d.attrs["races_without_f"] = n_drop
    return d


# ---------- 基準の型 ----------
def logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    th = np.zeros(x.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-x @ th))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (y - p))
        th += step
        if np.abs(step).max() < 1e-10:
            return th
    raise SystemExit("LOGISTIC_NOT_CONVERGED")


def _x_place(d: pd.DataFrame, f: bool) -> np.ndarray:
    c = [np.ones(len(d)), np.log(d.qw), np.log(d.qp), np.log(d.n), (d.n >= 8).astype(float)]
    return np.c_[tuple(np.asarray(v, float) for v in (c + [d.f] if f else c))]


def _x_rhat(d: pd.DataFrame, k: str, p: np.ndarray) -> np.ndarray:
    o = d.Ow if k == "win" else d.Op
    return np.c_[np.log(o), d[f"rk_{k}"], d.n, d.lead, d.f, p]


def base_year(d: pd.DataFrame, y: int) -> pd.DataFrame:
    """年 y の行に、y より前の年だけで作った M00・M1 の的中の確率 p と補正 r を付ける。"""
    tr, te = d[d.year < y], d[d.year == y].copy()
    starts = np.flatnonzero(np.r_[True, tr.race_id.to_numpy()[1:] != tr.race_id.to_numpy()[:-1]])
    hit = (tr.U_win > 0).astype(float)
    yw = (hit / hit.groupby(tr.race_id).transform("sum")).to_numpy()
    if not np.isfinite(yw).all():
        raise SystemExit("RACE_WITHOUT_WINNER")
    prob = {}
    for m in ("M00", "M1"):
        xs = [np.log(x.qw).to_numpy()[:, None] if m == "M00" else np.c_[np.log(x.qw), x.f] for x in (tr, te)]
        th = r6._clogit(xs[0], yw, starts)
        prob[m, "win"] = [r6._softmax(x @ th, z.race_id) for x, z in zip(xs, (tr, te))]
        v = tr.U_place.notna().to_numpy()
        xs = [_x_place(x, m == "M1") for x in (tr, te)]
        th = logistic(xs[0][v], (tr.U_place.to_numpy()[v] > 0).astype(float))
        prob[m, "place"] = [1 / (1 + np.exp(-x @ th)) for x in xs]
    for k in KINDS:
        h = (tr[f"U_{k}"] > 0).to_numpy()
        u = tr[f"U_{k}"].to_numpy()[h]
        te[f"M00_p_{k}"], te[f"M00_r_{k}"] = prob["M00", k][1], u.mean()
        p_tr, p_te = prob["M1", k]
        g = lgb.train(r6.RHAT, lgb.Dataset(_x_rhat(tr, k, p_tr)[h], u), r6.RHAT_ROUNDS)
        te[f"M1_p_{k}"], te[f"M1_r_{k}"] = p_te, np.clip(g.predict(_x_rhat(te, k, p_te)), 0.2, 5)
    return te


def base(tp: str) -> None:
    d = frame(tp)
    DEV.mkdir(parents=True, exist_ok=True)
    o = pd.concat([base_year(d, y) for y in range(E.FIRST + 1, LAST + 1)], ignore_index=True)
    o.to_parquet(DEV / f"base_{tp}.parquet", index=False)
    print(json.dumps({"tp": tp, "rows": len(o), "races": int(o.race_id.nunique()), "races_without_f": d.attrs["races_without_f"]}))


# ---------- 型 A・B ----------
MARKET = ["log_Ow", "log_Op", "qw", "qp", "log_qp_qw", "rk_win", "rk_place", "n", "lead", "f", "M1_p_win", "M1_p_place"]


def design(tp: str, o: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    x, feats = E.matrix(tp == "tyb")
    d = o.merge(x, on=["race_id", "horse_id"], how="left", validate="one_to_one", indicator=True)
    if not d._merge.eq("both").all():
        raise SystemExit("FEATURES_MISSING")
    d["log_Ow"], d["log_Op"], d["log_qp_qw"] = np.log(d.Ow), np.log(d.Op), np.log(d.qp / d.qw)
    return d.drop(columns="_merge"), feats + MARKET


def _train(params: dict, d: pd.DataFrame, cols: list[str], y: np.ndarray, init: np.ndarray, tr: np.ndarray, va: np.ndarray) -> lgb.Booster:
    a = lgb.Dataset(d.loc[tr, cols], y[tr], init_score=init[tr], free_raw_data=True)
    b = lgb.Dataset(d.loc[va, cols], y[va], init_score=init[va], reference=a)
    return lgb.train(params, a, 3000, valid_sets=[b], callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_year(d: pd.DataFrame, cols: list[str], y: int, seed: int) -> tuple[pd.DataFrame, dict]:
    p = dict(PARAMS, seed=seed)
    yr = d.year.to_numpy()
    te = yr == y
    out, info = d.loc[te, KEYS].copy(), {}
    for k in KINDS:
        u = d[f"U_{k}"].to_numpy()
        v = np.isfinite(u)
        tr, va = v & (yr < y - 1), v & (yr == y - 1)
        pm, rm = d[f"M1_p_{k}"].to_numpy(), d[f"M1_r_{k}"].to_numpy()
        lo, le = np.log(pm / (1 - pm)), np.log(pm * rm)
        a1 = _train(p | dict(objective="binary", metric="binary_logloss"), d, cols, (u > 0).astype(float), lo, tr, va)
        h = u > 0
        a2 = _train(p | dict(objective="regression", metric="l2", min_data_in_leaf=200), d, cols, u, rm, tr & h, va & h)
        b = _train(p | dict(objective="poisson", metric="poisson"), d, cols, u, le, tr, va)
        x = d.loc[te, cols]
        out[f"A_lo_{k}"] = lo[te] + a1.predict(x, raw_score=True, num_iteration=a1.best_iteration)
        out[f"A_r_{k}"] = rm[te] + a2.predict(x, raw_score=True, num_iteration=a2.best_iteration)
        out[f"B_le_{k}"] = le[te] + b.predict(x, raw_score=True, num_iteration=b.best_iteration)
        info[k] = [a1.best_iteration, a2.best_iteration, b.best_iteration]
    return out, info


def fit(tp: str, seed: int) -> None:
    d, cols = design(tp, pd.read_parquet(DEV / f"base_{tp}.parquet"))
    rows, infos = [], {}
    for y in range(DEV_FROM, LAST + 1):
        o, infos[y] = fit_year(d, cols, y, seed)
        rows.append(o)
        print(tp, seed, y, infos[y], flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(DEV / f"ab_{tp}_{seed}.parquet", index=False)
    (DEV / f"ab_{tp}_{seed}.json").write_text(json.dumps({"rounds": infos, "cols": cols}))


def leak(tp: str, y: int = 2012) -> None:
    """年 y 以降の結果の列を並べ替えても、年 y の M1・A・B の予測が変わらない。"""
    h = panel()
    x = h.copy()
    late = np.flatnonzero((x.year >= y).to_numpy())
    rng = np.random.default_rng(7)
    races = x.race_id.to_numpy()[late]
    perm = late[np.lexsort((rng.random(len(late)), races))]  # レースの中で入れ替える(late はレース順)
    for c in ("res_win", "res_place", "fin_win", "fin_place", "finish_order"):
        v = x[c].to_numpy().copy()
        v[late] = v[perm]
        x[c] = v
    pred = []
    for z in (h, x):
        d = frame(tp, z)
        d = d[d.year <= y]
        o = pd.concat([base_year(d, q) for q in range(E.FIRST + 1, y + 1)], ignore_index=True)
        full, cols = design(tp, o)
        ab, _ = fit_year(full, cols, y, 1)
        b = o[o.year == y].reset_index(drop=True)
        pred.append((b[[f"{m}_{q}_{k}" for m in ("M00", "M1") for q in "pr" for k in KINDS]].to_numpy(),
                     ab.drop(columns=KEYS).to_numpy(), b.U_win.fillna(-1).to_numpy()))
    same = all(np.array_equal(a, b) for a, b in zip(pred[0][:2], pred[1][:2]))
    print(json.dumps({"tp": tp, "year": y, "predictions_same": same, "results_changed": bool((pred[0][2] != pred[1][2]).any())}))
    if not same:
        raise SystemExit("LEAK")


def oos(tp: str) -> pd.DataFrame:
    """2010〜2018 年の行に M00・M1・A・B の E[U] と期待払戻 EV を付ける(A・B は 5 本の生の値の平均)。"""
    o = pd.read_parquet(DEV / f"base_{tp}.parquet")
    o = o[o.year >= DEV_FROM].reset_index(drop=True)
    ab = [pd.read_parquet(DEV / f"ab_{tp}_{s}.parquet") for s in SEEDS]
    for a in ab:
        if not a[KEYS].equals(o[KEYS]):
            raise SystemExit("AB_ROWS_DIFFER")
    for k in KINDS:
        o[f"M00_{k}"] = o[f"M00_p_{k}"] * o[f"M00_r_{k}"]
        o[f"M1_{k}"] = o[f"M1_p_{k}"] * o[f"M1_r_{k}"]
        lo, r, le = (np.mean([a[f"{c}_{k}"] for a in ab], axis=0) for c in ("A_lo", "A_r", "B_le"))
        o[f"A_{k}"] = 1 / (1 + np.exp(-lo)) * np.clip(r, 0.2, 5)
        o[f"B_{k}"] = np.exp(le)
    return o


# ---------- 予測の良さ ----------
def deviance_diff(u: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Poisson 逸脱度の差(a − b)。負なら a が良い。"""
    return 2 * ((a - b) - np.where(u > 0, u, 0) * np.log(a / b))


def measure() -> None:
    rep = {}
    for tp in W.TPS:
        o = oos(tp)
        rep[tp] = {"races": int(o.race_id.nunique())}
        for k, price in (("win", "Ow"), ("place", "Op")):
            v = o[o[f"U_{k}"].notna()]
            u = v[f"U_{k}"].to_numpy()
            first = v.groupby("race_id", sort=True)[["race_date", "year"]].first()
            for m, ref in (("M1", "M00"), ("A", "M1"), ("B", "M1"), ("B", "A")):
                g = deviance_diff(u, v[f"{m}_{k}"].to_numpy(), v[f"{ref}_{k}"].to_numpy())
                r = {}
                for name, w in (("U", 1.0), ("R", v[price].to_numpy())):
                    x = pd.Series(g * w).groupby(v.race_id.to_numpy()).sum().reindex(first.index)
                    r[name] = [round(z, 5) for z in E.N.boot(x.reset_index(drop=True).to_numpy(), first.race_date.to_numpy())]
                    if name == "U":
                        by = x.groupby(first.year).mean()
                        r["U_by_year"], r["years_negative"] = {int(q): round(float(z), 5) for q, z in by.items()}, int((by < 0).sum())
                rep[tp][f"{k}:{m}-{ref}"] = r
            rep[tp][f"{k}:mean_U"] = {m: round(float(v[f"{m}_{k}"].mean()), 4) for m in ("M00", "M1", "A", "B")} | {"actual": round(float(u.mean()), 4)}
    (DEV / "measure.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for tp in rep:
        for key, r in rep[tp].items():
            print(tp, key, {a: b for a, b in r.items() if a != "U_by_year"} if isinstance(r, dict) else r)


# ---------- 買い方 ----------
THR, WCAP, PCAP, UNIT = (1.0, 1.05, 1.1, 1.2), (None, 20, 10), (None, 5), ("top1", "all")
POLICIES = [("win", t, c, None, u) for t in THR for c in WCAP for u in UNIT] \
    + [("place", t, None, c, u) for t in THR for c in PCAP for u in UNIT] \
    + [("both", t, c, e, u) for t in THR for c in WCAP for e in PCAP for u in UNIT]
STAKES = ("flat", "banded")
MODELS = ("M1", "A", "B")


def stake(ev: np.ndarray, how: str) -> np.ndarray:
    return np.full(len(ev), 100.0) if how == "flat" else np.select([ev >= 1.4, ev >= 1.2, ev >= 1.1, ev >= 1.05], [500.0, 400.0, 300.0, 200.0], 100.0)


def pick(ev: np.ndarray, price: np.ndarray, rid: np.ndarray, thr: float, cap: float | None, unit: str, strict: bool = False) -> np.ndarray:
    """買う馬。top1 はレースで期待払戻が最大の 1 頭(同値は馬番の小さいほう)。rid は並べた番号・行は race・馬番の順。"""
    m = ev > thr if strict else ev >= thr
    if cap is not None:
        m = m & (price <= cap)
    if unit == "top1":
        i = np.flatnonzero(m)
        i = i[np.lexsort((i, -ev[i], rid[i]))]
        keep = np.r_[True, rid[i][1:] != rid[i][:-1]] if len(i) else np.zeros(0, bool)
        m = np.zeros(len(ev), bool)
        m[i[keep]] = True
    return m


class Book:
    """1 つの時点の買い目を、日ごとの 賭け金・払戻・的中・有効な点数・買ったレース にまとめる。"""

    def __init__(self, o: pd.DataFrame):
        self.o = o
        self.rid = pd.factorize(o.race_id)[0]
        self.days, self.dc = np.unique(o.race_date.to_numpy(), return_inverse=True)
        self.day_year = pd.DatetimeIndex(self.days).year.to_numpy()
        first = np.r_[True, self.rid[1:] != self.rid[:-1]]
        self.race_day = self.dc[first]
        self.eligible = np.bincount(self.race_day, minlength=len(self.days)).astype(float)

    def tickets(self, masks: dict[str, np.ndarray], stakes: dict[str, np.ndarray]) -> dict:
        out = {c: np.zeros(len(self.days)) for c in ("cost", "paid", "hits", "n", "refund")}
        raced, tops = np.zeros(len(self.race_day), bool), []
        for k, m in masks.items():
            st, r = self.o[f"st_{k}"].to_numpy()[m], self.o[f"res_{k}"].to_numpy()[m]
            s, dc = stakes[k][m], self.dc[m]
            v = st == "valid"
            pay = np.where(v, np.nan_to_num(r) * s / 100, 0.0)
            for c, w in (("cost", np.where(v, s, 0.0)), ("paid", pay), ("hits", (pay > 0) * 1.0), ("n", v * 1.0), ("refund", np.where(st == "refund", s, 0.0))):
                out[c] += np.bincount(dc, weights=w, minlength=len(self.days))
            raced[self.rid[m][v]] = True
            tops.append(pd.DataFrame({"day": dc, "paid": pay}))
        out["races"] = np.bincount(self.race_day[raced], minlength=len(self.days)).astype(float)
        t = pd.concat(tops)
        out["tickets"] = t[t.paid > 0]
        return out

    def policy(self, model: str, p: tuple, how: str) -> dict:
        kind, thr, wc, pc, unit = p
        masks, st = {}, {}
        for k, price, cap in (("win", "Ow", wc), ("place", "Op", pc)):
            if kind in (k, "both"):
                ev = (self.o[f"{model}_{k}"] * self.o[price]).to_numpy()
                masks[k] = pick(ev, self.o[price].to_numpy(), self.rid, thr, cap, unit)
                st[k] = stake(ev, how)
        return self.tickets(masks, st)

    def current(self, tp: str) -> dict:
        """今の買い方を M1 の予測で: 前日・10 時 = timed-v1(期待値 > 0.9・20 倍以下・1 頭)/ 直前 = limited(p × オッズ > 1.0 の全馬)。"""
        o = self.o
        if tp == "tyb":
            m = pick((o.M1_p_win * o.Ow).to_numpy(), o.Ow.to_numpy(), self.rid, 1.0, None, "all", strict=True)
        else:
            m = pick((o.M1_win * o.Ow).to_numpy(), o.Ow.to_numpy(), self.rid, 0.9, 20, "top1", strict=True)
        return self.tickets({"win": m}, {"win": np.full(len(o), 100.0)})


def lower(cost: np.ndarray, paid: np.ndarray, z: float = 1.6448536269514722) -> tuple[float, float]:
    keep = cost > 0
    c, p = cost[keep], paid[keep]
    if len(c) < 2:
        return np.nan, -np.inf
    roi = p.sum() / c.sum()
    e = p - roi * c
    return float(roi), float(roi - z * np.sqrt(len(c) / (len(c) - 1) * (e ** 2).sum()) / c.sum())


def choose(books: list, b: Book, sel: np.ndarray) -> int | None:
    """登録した選び方: 購入レース ≥ 対象の 10%・有効な的中 ≥ 100・購入した日 ≥ 100 の中で下限が最大。"""
    best = None
    for i, (_key, t) in enumerate(books):
        if t["races"][sel].sum() < 0.10 * b.eligible[sel].sum() or t["hits"][sel].sum() < 100 or (t["cost"][sel] > 0).sum() < 100:
            continue
        _, lb = lower(t["cost"][sel], t["paid"][sel])
        rank = (round(lb, 9), _key[2] == "flat", t["races"][sel].sum(), -i)
        if best is None or rank > best[0]:
            best = (rank, i)
    return None if best is None else best[1]


def _sum(parts: list[tuple[dict, np.ndarray]], b: Book) -> dict:
    out = {c: np.zeros(len(b.days)) for c in ("cost", "paid", "hits", "n", "refund", "races")}
    tk = []
    for t, sel in parts:
        for c in out:
            out[c][sel] = t[c][sel]
        tk.append(t["tickets"][np.isin(t["tickets"].day, np.flatnonzero(sel))])
    out["tickets"] = pd.concat(tk) if tk else pd.DataFrame({"day": [], "paid": []})
    return out


def summary(t: dict, b: Book, sel: np.ndarray) -> dict:
    c, p = t["cost"][sel], t["paid"][sel]
    roi, lb = lower(c, p)
    tk = t["tickets"][np.isin(t["tickets"].day, np.flatnonzero(sel))].paid.to_numpy()
    top = np.sort(tk)[::-1][:10].sum()
    cost = c.sum()
    by = {}
    for y in np.unique(b.day_year[sel]):
        s = sel & (b.day_year == y)
        by[int(y)] = None if t["cost"][s].sum() == 0 else round(float(t["paid"][s].sum() / t["cost"][s].sum()), 4)
    return {"roi": round(roi, 4), "lower95": round(lb, 4), "tickets": int(t["n"][sel].sum()), "hits": int(t["hits"][sel].sum()),
            "races": int(t["races"][sel].sum()), "race_share": round(float(t["races"][sel].sum() / b.eligible[sel].sum()), 4),
            "hit_rate": round(float(t["hits"][sel].sum() / max(t["n"][sel].sum(), 1)), 4), "cost": float(cost),
            "roi_top10_zero": round(float((p.sum() - top) / cost), 4) if cost else None,
            "roi_with_refund": round(float((p.sum() + t["refund"][sel].sum()) / (cost + t["refund"][sel].sum())), 4) if cost else None,
            "by_year": by}


def diff(a: dict, c: dict, sel: np.ndarray, reps: int = 5000) -> dict:
    """同じ開催日の再標本化で、回収率の差 a − c。"""
    x = np.c_[a["cost"][sel], a["paid"][sel], c["cost"][sel], c["paid"][sel]]
    w = np.random.default_rng(17).multinomial(len(x), np.full(len(x), 1 / len(x)), reps)
    s = w @ x
    d = s[:, 1] / s[:, 0] - s[:, 3] / s[:, 2]
    t = x.sum(0)
    return {"diff": round(float(t[1] / t[0] - t[3] / t[2]), 4), "lower95": round(float(np.quantile(d, 0.05)), 4)}


def policy() -> None:
    rep = {}
    for tp in W.TPS:
        o = oos(tp)
        b = Book(o)
        books = [((m, p, how), b.policy(m, p, how)) for m in MODELS for p in POLICIES for how in STAKES]
        cur = b.current(tp)
        parts, chosen = [], {}
        for y in range(OUTER_FROM, LAST + 1):
            i = choose(books, b, b.day_year < y)
            chosen[y] = None if i is None else [books[i][0][0], *books[i][0][1], books[i][0][2]]
            if i is not None:
                parts.append((books[i][1], b.day_year == y))
        outer, allsel = b.day_year >= OUTER_FROM, np.ones(len(b.days), bool)
        nest = _sum(parts, b)
        i = choose(books, b, allsel)
        rep[tp] = {"chosen": chosen, "nested_2013_2018": summary(nest, b, outer) if parts else None,
                   "current_2013_2018": summary(cur, b, outer),
                   "diff_vs_current": diff(nest, cur, outer) if parts else None,
                   "final_choice_2010_2018": None if i is None else {"policy": [books[i][0][0], *books[i][0][1], books[i][0][2]], **summary(books[i][1], b, allsel)},
                   "eligible_policies_all": int(sum(t["races"].sum() >= 0.1 * b.eligible.sum() and t["hits"].sum() >= 100 for _, t in books))}
        tab = [{"model": k[0], "kind": k[1][0], "thr": k[1][1], "wcap": k[1][2], "pcap": k[1][3], "unit": k[1][4], "stake": k[2],
                **{a: c for a, c in summary(t, b, allsel).items() if a != "by_year"}} for k, t in books]
        pd.DataFrame(tab).to_csv(DEV / f"policies_{tp}.csv", index=False)
    (DEV / "policy.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"base": lambda: base(a[1]), "fit": lambda: fit(a[1], int(a[2])), "leak": lambda: leak(a[1]), "measure": measure, "policy": policy}[a[0]]()
