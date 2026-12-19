"""組合せの券種の開発(docs/roi-loop-20261211/exotic-design-20261218.md・事前登録 exotic-dev-prereg.json)。

  training/.venv/bin/python scripts/roi_loop/exotic/dev.py combos   # 候補の組(時点 × 券種)→ artifacts/roi_loop/exotic/combos_<tp>_<kind>.parquet
  training/.venv/bin/python scripts/roi_loop/exotic/dev.py checks   # 確率の合計・リーク検査(回収率は出さない)
  training/.venv/bin/python scripts/roi_loop/exotic/dev.py judge    # 1 回だけ: 入れ子・最終の 1 案・条件 → exotic-dev-results.json

2019 年以降の行は読み込む時点で捨てる。払戻は実際の確定払戻(HJC)で数える。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/roi_loop/exotic"
DOC = ROOT / "docs/roi-loop-20261211"
PREREG = DOC / "exotic-dev-prereg.json"
RESULT = DOC / "exotic-dev-results.json"
BASES = {"prev": "dev_r1/base_prev", "t10": "dev_r1_t10/base_t10", "tyb": "r8/base"}
KINDS = {"exacta": (2, True, 0.25, 8, 100.0), "trio": (3, False, 0.25, 8, 200.0), "trifecta": (3, True, 0.275, 7, 1000.0)}
FIRST, DEV, NESTED, LAST = 2003, range(2010, 2019), range(2013, 2019), 2018
ZONE, THRS, PER_RACE, TARGET, MIN_BETS = 0.8, (1.0, 1.1, 1.25, 1.5), (1, 3, 10), 100_000, 300
Z_SELECT, Z_95 = 3.1970, 1.6448536269514722
SCORE_YEARS = 7.85  # 2019-01〜2026-11-08


def need(ok: bool, code: str) -> None:
    if not ok:
        raise SystemExit(code)


# ---------- 組の確率 ----------
def harville(p: np.ndarray, combo: tuple[int, ...], ordered: bool) -> float:
    """p はレース内で合計 1。ordered=False(三連複)は 3 頭の並べ方 6 通りの和。"""
    orders = [combo] if ordered else itertools.permutations(combo)
    total = 0.0
    for o in orders:
        v, left = 1.0, 1.0
        for i in o:
            v *= p[i] / left
            left -= p[i]
        total += v
    return total


def race_combos(pw: np.ndarray, qw: np.ndarray, kind: str) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray]:
    size, ordered, _, top, _ = KINDS[kind]
    pick = np.argsort(-pw, kind="stable")[: min(top, len(pw))]
    gen = itertools.permutations(pick, size) if ordered else itertools.combinations(sorted(pick), size)
    combos = list(gen)
    pm = np.array([harville(pw, c, ordered) for c in combos])
    qm = np.array([harville(qw, c, ordered) for c in combos])
    return combos, pm, qm


def combos(tp: str) -> None:
    b = pd.read_parquet(ROOT / f"artifacts/roi_loop/winplace/{BASES[tp]}.parquet",
                        columns=["race_id", "horse_number", "race_date", "year", "qw", "M1_p_win", "started"])
    b = b[b.year.between(FIRST, LAST) & b.M1_p_win.notna()]
    need(b.groupby("race_id").M1_p_win.transform("size").eq(b.groupby("race_id").horse_number.transform("size")).all(), "P_MISSING")
    pay = pd.read_parquet(OUT / "payouts.parquet")
    sales = pd.read_parquet(OUT / "sales.parquet")
    for kind in KINDS:
        size, ordered, takeout, _, _ = KINDS[kind]
        won = pay[pay.kind == kind].groupby("race_id").apply(lambda g: dict(zip(g.combo, g.yen)), include_groups=False).to_dict()
        sold = set(sales[(sales.kind == kind) & (sales.n_paid > 0)].race_id)
        listed = set(sales[sales.kind == kind].race_id)
        rows = []
        for rid, g in b.sort_values(["race_id", "horse_number"]).groupby("race_id", sort=True):
            need(rid in listed, f"RESULT_UNKNOWN:{rid}")
            if rid not in sold:
                continue  # その券種の発売なし(三連単の 2008 年まで)
            nums, started = g.horse_number.to_numpy(), g.started.to_numpy(bool)
            pw = g.M1_p_win.to_numpy(float)
            pw, qw = pw / pw.sum(), g.qw.to_numpy(float) / g.qw.sum()
            cs, pm, qm = race_combos(pw, qw, kind)
            w = won[rid]
            for c, a, q in zip(cs, pm, qm, strict=True):
                key = "-".join(f"{nums[i]:02d}" for i in c)
                refund = not started[list(c)].all()
                rows.append((rid, g.race_date.iat[0], int(g.year.iat[0]), key, a, q, (1 - takeout) / q,
                             0.0 if refund else w.get(key, 0.0), refund))
        t = pd.DataFrame(rows, columns=["race_id", "race_date", "year", "combo", "pm", "qm", "price", "yen", "refund"])
        t["hit"] = t.yen > 0
        t.to_parquet(OUT / f"combos_{tp}_{kind}.parquet", index=False)
        print(tp, kind, len(t), t.race_id.nunique(), flush=True)


# ---------- 再校正(年 Y は Y−1 年までだけ) ----------
def logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    th = np.zeros(x.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-x @ th))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(x.shape[1]), x.T @ (y - p))
        th += step
        if np.abs(step).max() < 1e-10:
            return th
    raise SystemExit("LOGISTIC_NOT_CONVERGED")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def recalibrate(t: pd.DataFrame, years=DEV) -> tuple[np.ndarray, dict]:
    """X(再校正した期待払戻)。years の外と、元の期待払戻 < ZONE は NaN。"""
    x = np.full(len(t), np.nan)
    raw = (t.pm * t.price).to_numpy()
    zone, valid = raw >= ZONE, ~t.refund.to_numpy()
    yr, coef = t.year.to_numpy(), {}
    lp, lq, lpr = _logit(t.pm.to_numpy()), _logit(t.qm.to_numpy()), np.log(t.price.to_numpy())
    hit, yen = t.hit.to_numpy(), t.yen.to_numpy()
    for y in years:
        tr = (yr < y) & zone & valid
        th = logistic(np.c_[np.ones(tr.sum()), lp[tr], lq[tr]], hit[tr].astype(float))
        h = tr & hit
        xa = np.c_[np.ones(h.sum()), lpr[h]]
        resid_y = np.log(yen[h] / 100.0 / t.price.to_numpy()[h])
        beta = np.linalg.lstsq(xa, resid_y, rcond=None)[0]
        smear = float(np.exp(resid_y - xa @ beta).mean())
        m = (yr == y) & zone
        ph = 1 / (1 + np.exp(-(th[0] + th[1] * lp[m] + th[2] * lq[m])))
        x[m] = ph * t.price.to_numpy()[m] * np.exp(beta[0] + beta[1] * lpr[m]) * smear
        coef[str(y)] = [*map(float, th), *map(float, beta), smear, int(tr.sum()), int(h.sum())]
    return x, coef


# ---------- 買い方 ----------
def plans(kind: str) -> list[dict]:
    cap = KINDS[kind][4]
    return [{"thr": a, "cap": c, "per_race": k, "stake": s}
            for a in THRS for c in (None, cap) for k in PER_RACE for s in ("flat100", "target100000")]


def stakes(price: np.ndarray, how: str) -> np.ndarray:
    if how == "flat100":
        return np.full(len(price), 100.0)
    return np.floor(TARGET / price / 100.0) * 100.0


def bets(t: pd.DataFrame, x: np.ndarray, plan: dict, order: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """1 行ごとの金額(0 = 買わない)。order はレース内で X の高い順に並べた添字、starts はその並びでのレースの先頭。"""
    price = t.price.to_numpy()
    ok = np.nan_to_num(x, nan=-1.0) >= plan["thr"]
    if plan["cap"] is not None:
        ok &= price <= plan["cap"]
    s = stakes(price, plan["stake"])
    ok &= s >= 100
    o = ok[order]
    c = np.cumsum(o)
    first = np.repeat(c[starts] - o[starts], np.diff(np.r_[starts, len(o)]))
    keep = o & ((c - first) <= plan["per_race"])
    out = np.zeros(len(t))
    out[order[keep]] = s[order][keep]
    return out


def ranking(t: pd.DataFrame, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rid = pd.factorize(t.race_id)[0]
    order = np.lexsort((np.arange(len(t)), -np.nan_to_num(x, nan=-1e9), rid))
    r = rid[order]
    starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    return order, starts


# ---------- 集計 ----------
def by_day(t: pd.DataFrame, stake: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    valid = ~t.refund.to_numpy()
    cost = np.where(valid, stake, 0.0)
    paid = cost * t.yen.to_numpy() / 100.0
    d = pd.DataFrame({"day": t.race_date.to_numpy(), "year": t.year.to_numpy(), "race_id": t.race_id.to_numpy(),
                      "cost": cost, "paid": paid, "expect": cost * np.nan_to_num(x), "n": (cost > 0).astype(int),
                      "hit": ((cost > 0) & t.hit.to_numpy()).astype(int)})
    return d[d.cost > 0]


def lower(days: pd.DataFrame, z: float) -> tuple[float, float, float]:
    g = days.groupby("day")[["cost", "paid"]].sum()
    c, p = g.cost.to_numpy(), g.paid.to_numpy()
    if len(c) < 2 or c.sum() <= 0:
        return math.nan, -math.inf, math.inf
    roi = p.sum() / c.sum()
    se = math.sqrt(len(c) / (len(c) - 1) * ((p - roi * c) ** 2).sum()) / c.sum()
    return float(roi), float(roi - z * se), float(se)


def summary(d: pd.DataFrame) -> dict:
    roi, lb, se = lower(d, Z_95)
    top = d.groupby("race_id").paid.sum().nlargest(10)
    return {
        "bets": int(d.n.sum()), "races": int(d.race_id.nunique()), "hits": int(d.hit.sum()),
        "cost": float(d.cost.sum()), "paid": float(d.paid.sum()), "roi": roi, "lower95": lb, "se": se,
        "roi_top10_zeroed": float((d.paid.sum() - top.sum()) / d.cost.sum()),
        "realized_over_expected": float(d.paid.sum() / d.expect.sum()),
        "by_year": {int(y): float(g.paid.sum() / g.cost.sum()) for y, g in d.groupby("year")},
        "days": int(d.day.nunique()),
    }


def books() -> list[dict]:
    """432 案それぞれの、開発 2010〜2018 の日ごとの成績。"""
    out = []
    for tp in BASES:
        for kind in KINDS:
            t = pd.read_parquet(OUT / f"combos_{tp}_{kind}.parquet")
            t = t[t.year <= LAST].reset_index(drop=True)
            x, coef = recalibrate(t)
            m = t.year.isin(list(DEV)).to_numpy()
            t, x = t[m].reset_index(drop=True), x[m]
            order, starts = ranking(t, x)
            for plan in plans(kind):
                s = bets(t, x, plan, order, starts)
                out.append({"tp": tp, "kind": kind, **plan, "days": by_day(t, s, x)})
            print(tp, kind, "done", flush=True)
    return out


def choose(bk: list[dict], years) -> int | None:
    best, idx = -math.inf, None
    for i, b in enumerate(bk):
        d = b["days"][b["days"].year.isin(list(years))]
        if d.n.sum() < MIN_BETS:
            continue
        _, lb, _ = lower(d, Z_SELECT)
        if lb > best:
            best, idx = lb, i
    return idx


def judge() -> None:
    need(not RESULT.exists(), "ALREADY_JUDGED")
    prereg_sha = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    bk = books()
    nested, picks = [], {}
    for y in NESTED:
        i = choose(bk, range(DEV.start, y))
        need(i is not None, f"NO_PLAN:{y}")
        picks[y] = {k: v for k, v in bk[i].items() if k != "days"}
        nested.append(bk[i]["days"][bk[i]["days"].year == y])
    nest = summary(pd.concat(nested))
    f = choose(bk, DEV)
    final = bk[f]
    fs = summary(final["days"])
    per_year_days = fs["days"] / len(DEV)
    se_score = fs["se"] * math.sqrt(fs["days"] / (per_year_days * SCORE_YEARS))
    need_roi = 1 + Z_SELECT * se_score
    cond = {
        "1_nested_lower95_gt_1": nest["lower95"] > 1,
        "2_nested_years_gt_1_at_least_4": sum(v > 1 for v in nest["by_year"].values()) >= 4,
        "3_nested_top10_zeroed_gt_1": nest["roi_top10_zeroed"] > 1,
        "4_nested_realized_over_expected_in_range": 0.85 <= nest["realized_over_expected"] <= 1.15,
        "5_final_dev_roi_ge_needed": fs["roi"] >= need_roi,
    }
    # 記述用: 時点 × 券種ごとに、2010〜2018 で一番よい案(選び方は同じ)
    cells = {}
    for tp in BASES:
        for kind in KINDS:
            sub = [i for i, b in enumerate(bk) if b["tp"] == tp and b["kind"] == kind]
            j = choose([bk[i] for i in sub], DEV)
            if j is not None:
                b = bk[sub[j]]
                cells[f"{tp}:{kind}"] = {"plan": {k: v for k, v in b.items() if k != "days"}, **summary(b["days"])}
    res = {
        "prereg_sha": prereg_sha, "nested_picks": picks, "nested": nest,
        "final_plan": {k: v for k, v in final.items() if k != "days"}, "final_dev": fs,
        "scoring_needed_roi": need_roi, "conditions": cond, "go_to_scoring": all(cond.values()),
        "best_by_cell_descriptive": cells,
    }
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("nested", "final_plan", "scoring_needed_roi", "conditions", "go_to_scoring")},
                     ensure_ascii=False, indent=1, default=float))


# ---------- 回収率を見ない確認 ----------
def checks() -> None:
    out = {}
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(10))
    full = {k: sum(harville(p, c, KINDS[k][1]) for c in (itertools.permutations(range(10), KINDS[k][0]) if KINDS[k][1]
                                                          else itertools.combinations(range(10), KINDS[k][0]))) for k in KINDS}
    out["harville_sums_to_one"] = {k: float(v) for k, v in full.items()}
    leak = {}
    for tp in BASES:
        for kind in KINDS:
            t = pd.read_parquet(OUT / f"combos_{tp}_{kind}.parquet")
            t = t[t.year <= LAST].reset_index(drop=True)
            x0, _ = recalibrate(t, years=[2012])
            bad = t.copy()
            late = (bad.year >= 2012).to_numpy()
            perm = rng.permutation(np.flatnonzero(late))
            bad.loc[late, ["hit", "yen"]] = bad.loc[perm, ["hit", "yen"]].to_numpy()
            x1, _ = recalibrate(bad, years=[2012])
            m = (t.year == 2012).to_numpy()
            order, starts = ranking(t, x0)
            same_bets = all(np.array_equal(bets(t, x0, pl, order, starts)[m], bets(bad, x1, pl, *ranking(bad, x1))[m]) for pl in plans(kind))
            leak[f"{tp}:{kind}"] = bool(np.array_equal(np.nan_to_num(x0[m], nan=-1), np.nan_to_num(x1[m], nan=-1)) and same_bets)
    out["leak_2012_unchanged"] = leak
    (DOC / "exotic-dev-checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    need(all(leak.values()) and all(abs(v - 1) < 1e-9 for v in full.values()), "CHECKS_FAILED")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "combos":
        for tp in (sys.argv[2:] or BASES):
            combos(tp)
    else:
        {"checks": checks, "judge": judge}[cmd]()
