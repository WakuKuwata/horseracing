"""第 8 回の案の開発(docs/roi-loop-20261211/r8-design-20261216.md)。直前の 1 案を 2010〜2018 年で 1 回だけ確かめる。

  training/.venv/bin/python scripts/roi_loop/winplace/r8dev.py base    # 直前の M1 の年外の予測(2003〜2018)
  training/.venv/bin/python scripts/roi_loop/winplace/r8dev.py leak    # 年 Y 以降の結果を壊しても、年 Y の予測・再校正・買い目・金額が同じ
  training/.venv/bin/python scripts/roi_loop/winplace/r8dev.py null    # 合成の結果で、進む条件が誤って通る割合
  training/.venv/bin/python scripts/roi_loop/winplace/r8dev.py judge   # 1 回だけ(台帳の登録が要る)

2019 年以降の行は読み込む時点で捨てる(dev.panel)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402
import dev_r1 as R  # noqa: E402
import frames as W  # noqa: E402
import r7  # noqa: E402

TP = "tyb"
KEYS = W.KEYS
OUT = D.OUT / "r8"
BASE, CHECKS, STARTED = OUT / "base.parquet", OUT / "checks.json", OUT / "judge-started.json"
PREREG, RESULT = r7.DOC / "r8-dev-prereg.json", r7.DOC / "r8-dev.json"
CODE = [f"scripts/roi_loop/winplace/{n}.py" for n in ("r8dev", "r7", "dev_r1", "dev", "entries", "frames", "panel")] + ["scripts/roi_loop/timed/r6.py"]
DATA = ["artifacts/roi_loop/winplace/panel.parquet", "artifacts/roi_loop/winplace/r8/base.parquet", "artifacts/roi_loop/winplace/r8/checks.json"]
YEARS = range(2010, 2019)
PRICE = {"win": "Ow", "place": "Op"}
ZONE, THR, TARGET = 0.9, 1.0, 10_000
ALPHA, SPAN = 0.05 / 72, 7.85  # 採点の誤り率の配分と、採点期間の年数(2019-01〜2026-11-08)
PRED = [f"M1_{q}_{k}" for q in "pr" for k in D.KINDS]


def make(h: pd.DataFrame, last: int) -> pd.DataFrame:
    d = D.frame(TP, h)
    u = W.universe(h, TP)  # f の無いレースが落ちてよいのは、確率の学習だけに使う 2002 年まで(2001 年の 1 レース)
    r7.need(set(u[u.year >= R.FIRST_M1].race_id) == set(d[d.year >= R.FIRST_M1].race_id) and d.attrs["races_without_f"] <= 1, "F_MISSING")
    for k in D.KINDS:
        r7.need(not ((d[f"st_{k}"] == "valid") & d[f"res_{k}"].isna()).any(), "RESULT_UNKNOWN")
    o = R.base_all(d, last)
    r7.need(np.isfinite(o[PRED].to_numpy()).all(), "PRED_NOT_FINITE")
    return o


# ---------- 再校正・買い目 ----------
def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def recalibrate(o: pd.DataFrame, years: range = YEARS) -> tuple[pd.DataFrame, dict]:
    """年 Y の見込み E[U](払戻 ÷ 価格)を、2003〜Y−1 年の年外の予測と結果だけで直す。対象は元の期待払戻 ≥ 0.9 の有効な券。
    的中 = 対数オッズの切片と傾き・払戻 = 当たった券を実際の金額(yen)で買ったときの Σ払戻 ÷ Σ見込みの払戻。対象の外は NaN(買わない)。"""
    z, coef = o[o.year.isin(list(years))].reset_index(drop=True), {}
    for k in D.KINDS:
        z[f"X_{k}"] = np.nan
        zone = {n: (x[f"M1_p_{k}"] * x[f"M1_r_{k}"] * x[PRICE[k]] >= ZONE).to_numpy() for n, x in (("o", o), ("z", z))}
        for y in years:
            t = o[(o.year < y).to_numpy() & zone["o"] & (o[f"st_{k}"] == "valid").to_numpy()]
            u, r, hit = (t[c].to_numpy(float) for c in (f"U_{k}", f"M1_r_{k}", f"U_{k}"))
            hit = hit > 0
            th = D.logistic(np.c_[np.ones(len(t)), logit(t[f"M1_p_{k}"].to_numpy())], hit.astype(float))
            s = yen(t[PRICE[k]].to_numpy()) * t[PRICE[k]].to_numpy()  # 見込みの払戻 = 金額 × オッズ × 補正
            c = (s * u)[hit].sum() / (s * r)[hit].sum()
            m = (z.year == y).to_numpy() & zone["z"]
            p = 1 / (1 + np.exp(-(th[0] + th[1] * logit(z[f"M1_p_{k}"].to_numpy()[m]))))
            z.loc[m, f"X_{k}"] = p * z[f"M1_r_{k}"].to_numpy()[m] * c
            coef[f"{k}:{y}"] = [float(th[0]), float(th[1]), float(c), int(len(t))]
    return z, coef


def yen(price: np.ndarray) -> np.ndarray:
    """1 万円 ÷ オッズを 100 円単位に切り捨て(オッズは 0.1 単位の整数で計算する)。"""
    return np.floor_divide(TARGET // 10, np.rint(np.asarray(price, float) * 10)) * 100.0


def plans(z: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """買い方ごとの、券種別の金額(0 = 買わない)。結果の列は使わない。"""
    s = {k: yen(z[PRICE[k]].to_numpy()) for k in D.KINDS}
    plan = {k: np.where((z[f"X_{k}"] * z[PRICE[k]] >= THR).to_numpy(), s[k], 0.0) for k in D.KINDS}
    cur = np.where((z.M1_p_win * z.Ow > 1.0).to_numpy(), s["win"], 0.0)
    return {"plan": plan, "win_only": {"win": plan["win"]}, "place_only": {"place": plan["place"]}, "current": {"win": cur}}


# ---------- 集計 ----------
def book(b: D.Book, st: dict[str, np.ndarray]) -> dict:
    t = b.tickets({k: s > 0 for k, s in st.items()}, st)
    pay = np.zeros(len(b.race_day))
    for k, s in st.items():
        v = (s > 0) & (b.o[f"st_{k}"] == "valid").to_numpy()
        pay += np.bincount(b.rid[v], weights=b.o[f"res_{k}"].to_numpy(float)[v] * s[v] / 100, minlength=len(pay))
    return t | {"race_paid": pay}


def se_roi(cost: np.ndarray, paid: np.ndarray) -> float:
    roi, lb = D.lower(cost, paid, 1.0)
    return roi - lb


def check_settlement(z: pd.DataFrame, b: D.Book, panel: pd.DataFrame, st: dict[str, np.ndarray], t: dict) -> None:
    """登録した精算 frames.settle と、集計に使った値を券(レース・馬番・券種)ごとに照合し、その券ごとの値が日・レースの集計と合うことも確かめる。"""
    key, val = [*KEYS, "kind"], ["status", "stake", "cost", "paid", "refund_yen"]
    mine = []
    for k, v in st.items():
        m = v > 0
        q, r = z.loc[m, f"st_{k}"].to_numpy(), z.loc[m, f"res_{k}"].to_numpy(float)
        mine.append(z.loc[m, KEYS].assign(kind=k, status=q, stake=v[m], cost=np.where(q == "valid", v[m], 0.0), paid=np.where(q == "valid", r * v[m] / 100, 0.0),
                                          refund_yen=np.where(q == "refund", v[m], 0.0), day=b.dc[m], race=b.rid[m]))
    a = pd.concat(mine, ignore_index=True)
    s = W.settle(panel, a[[*key, "stake"]])
    x, y = (q.sort_values(key)[key + val].reset_index(drop=True) for q in (a, s))
    r7.need(not a.duplicated(key).any() and x[[*key, "status"]].equals(y[[*key, "status"]]) and np.allclose(x[val[1:]].to_numpy(float), y[val[1:]].to_numpy(float), rtol=0, atol=1e-6), "SETTLE_MISMATCH:ticket")
    ok = a.status.eq("valid")
    for c, v in {"cost": a.cost, "paid": a.paid, "n": ok * 1.0, "hits": (a.paid > 0) * 1.0, "refund": a.refund_yen}.items():
        r7.need(np.abs(np.bincount(a.day, weights=v.to_numpy(float), minlength=len(b.days)) - t[c]).max() < 1e-6, f"SETTLE_MISMATCH:{c}")
    r7.need(np.abs(np.bincount(a.race, weights=a.paid, minlength=len(b.race_day)) - t["race_paid"]).max() < 1e-6, "SETTLE_MISMATCH:races")


def stats(z: pd.DataFrame, b: D.Book, st: dict[str, np.ndarray], t: dict) -> dict | None:
    cost, paid = t["cost"], t["paid"]
    if cost.sum() == 0:
        return None
    roi, lb = D.lower(cost, paid)
    week = pd.factorize(pd.DatetimeIndex(b.days).to_period("W"))[0]
    _, lw = D.lower(np.bincount(week, weights=cost), np.bincount(week, weights=paid))
    by = {int(y): float(paid[b.day_year == y].sum() / cost[b.day_year == y].sum()) if cost[b.day_year == y].sum() else None for y in YEARS}
    top = np.sort(t["race_paid"])[::-1][:10].sum()
    return {"roi": roi, "lower95": lb, "lower95_week": lw, "se": se_roi(cost, paid), "cost": float(cost.sum()), "tickets": int(t["n"].sum()), "hits": int(t["hits"].sum()),
            "races": int(t["races"].sum()), "race_share": float(t["races"].sum() / b.eligible.sum()), "by_year": by,
            "tickets_by_year": {int(y): int(t["n"][b.day_year == y].sum()) for y in YEARS}, "roi_top10_races_zero": float((paid.sum() - top) / cost.sum()), "refund": float(t["refund"].sum())}


def sensitivity(z: pd.DataFrame, b: D.Book, st: dict[str, np.ndarray], t: dict) -> dict:
    """報告だけの感度(選び直しには使わない): 取得時刻の帯・券種・オッズの帯ごとの回収率と、購入額の多い日を外した値。"""
    rows = []
    for k, v in st.items():
        m = (v > 0) & (z[f"st_{k}"] == "valid").to_numpy()
        rows.append(pd.DataFrame({"kind": k, "cost": v[m], "paid": z[f"res_{k}"].to_numpy(float)[m] * v[m] / 100, "lead": pd.cut(z.lead[m], [0, 18, 24, 45]).astype(str),
                                  "odds": pd.cut(z[PRICE[k]][m], [0, 2, 5, 10, 20, 100]).astype(str)}))
    a = pd.concat(rows)

    def part(c: str) -> dict:
        g = a.groupby(c)[["cost", "paid"]].sum()
        return {str(i): {"share": float(x.cost / a.cost.sum()), "roi": float(x.paid / x.cost)} for i, x in g.iterrows()}

    big = t["cost"] >= np.quantile(t["cost"][t["cost"] > 0], 0.95)
    return {"lead": part("lead"), "odds": part("odds"), "kind": part("kind"), "without_top5pct_days": float(t["paid"][~big].sum() / t["cost"][~big].sum())}


def expected(z: pd.DataFrame, st: dict[str, np.ndarray]) -> float:
    """見込みの払戻の合計(有効な券だけ)。"""
    return float(sum(((s * z[f"X_{k}"] * z[PRICE[k]]).to_numpy()[(s > 0) & (z[f"st_{k}"] == "valid").to_numpy()]).sum() for k, s in st.items()))


def need_roi(b: D.Book, t: dict) -> tuple[float, float]:
    """採点で下限 > 100% に要る回収率と、採点の誤差。誤差は「9 年の値を最近 3 年の購入額で換算」と「最近 3 年の値を年数で換算」の大きいほう。"""
    last, c, p = b.day_year >= 2016, t["cost"], t["paid"]
    if not c[last].sum():
        return np.inf, np.inf
    s = max(se_roi(c, p) * np.sqrt(c.sum() / (c[last].sum() / 3 * SPAN)), se_roi(c[last], p[last]) * np.sqrt(3 / SPAN))
    return 1 + NormalDist().inv_cdf(1 - ALPHA) * s, float(s)


def gate(a: dict | None, cur: dict | None, ratio: float | None, required: float) -> dict:
    if a is None:
        return {"pass": False, "why": "NO_BETS"}
    c = {"1_lower_gt_100": a["lower95"] > 1 and a["lower95_week"] > 1, "2_six_of_nine_years": sum(v is not None and v > 1 for v in a["by_year"].values()) >= 6,
         "3_above_current": None if cur is None else a["roi"] > cur["roi"], "4_top10_races_zero": a["roi_top10_races_zero"] > 1, "5_actual_over_expected": 0.95 <= ratio <= 1.10,
         "6_reaches_required": a["roi"] >= required}
    return c | {"pass": all(v for k, v in c.items() if k != "3_above_current")}  # 3 は報告だけ(合否に使わない)


def evaluate(o: pd.DataFrame, panel: pd.DataFrame | None = None) -> dict:
    r7.need(o[KEYS].equals(o[KEYS].sort_values(KEYS).reset_index(drop=True)), "ROWS_NOT_SORTED")
    z, coef = recalibrate(o)
    b, ps = D.Book(z), plans(z)
    ts = {k: book(b, st) for k, st in ps.items()}
    if panel is not None:
        for k, st in ps.items():
            if any((v > 0).any() for v in st.values()):
                check_settlement(z, b, panel, st, ts[k])
    s = {k: stats(z, b, ps[k], ts[k]) for k in ps}
    exp = expected(z, ps["plan"])
    ratio = float(ts["plan"]["paid"].sum() / exp) if exp else None
    required, se = need_roi(b, ts["plan"])
    out = {"gate": gate(s["plan"], s["current"], ratio, required), "actual_over_expected": ratio, "required_roi": required, "scoring_se": se, "stats": s, "recalibration": coef}
    if s["plan"] and s["current"]:
        out["diff_vs_current"] = D.diff(ts["plan"], ts["current"], np.ones(len(b.days), bool))
    if panel is not None and s["plan"]:
        out["sensitivity"] = sensitivity(z, b, ps["plan"], ts["plan"])
    return out


# ---------- 合成の結果 ----------
def places(w: np.ndarray, three: np.ndarray) -> np.ndarray:
    """Plackett–Luce の強さ w(レース × 馬・空きは 0)から、複勝圏(three なら 3 着・でなければ 2 着)に入る確率。"""
    n, p = w.shape[1], w.copy()
    for j in range(n):
        a = w[:, j] / np.maximum(1 - w[:, j], 1e-12)
        one = w * a[:, None]
        one[:, j] = 0
        p += one
        for k in range(n):
            if k != j:
                b = a * w[:, k] / np.maximum(1 - w[:, j] - w[:, k], 1e-12)
                two = w * b[:, None]
                two[:, [j, k]] = 0
                p += two * three[:, None]
    return np.minimum(p, 1.0)


def null(reps: int = 200) -> dict:
    """合成の世界で開発の手順(再校正 → 買い目 → 進む条件)を丸ごと繰り返す。単勝と複勝の当たりは 1 つの着順から決める。
    flat_90 / flat_100 = どの券を買っても真の回収率が 90% / 100%。flat_100_shock = 平均は 100% だが、開催日ごと(標準偏差 20%)と年ごと(3%)に共通のずれがある。
    edge = M1 の単勝の確率と払戻の補正が正しく、複勝の当たりは単勝の確率から決まる世界。M1 の学習そのものは繰り返さない。"""
    o = pd.read_parquet(BASE)
    fin = D.panel()[KEYS + ["fin_win"]]
    o = o.merge(fin, on=KEYS, how="left", validate="one_to_one")
    ok = (o.started.astype(bool) & (o.fin_win > 0)).to_numpy()
    rid = pd.factorize(o.race_id)[0]
    col = o.groupby("race_id").cumcount().to_numpy()
    dc = pd.factorize(o.race_date)[0]
    shape = (rid.max() + 1, col.max() + 1)
    starters = np.bincount(rid[ok], minlength=shape[0])
    three = starters >= 8
    out = {}
    for name, strength in (("flat_90", np.where(ok, 1 / o.fin_win, 0)), ("flat_100", np.where(ok, 1 / o.fin_win, 0)), ("flat_100_shock", np.where(ok, 1 / o.fin_win, 0)), ("edge", np.where(ok, o.M1_p_win, 0))):
        w = np.zeros(shape)
        w[rid, col] = strength
        w /= w.sum(1, keepdims=True)
        pp = places(w, three)[rid, col]
        if name == "edge":
            pay = {"win": (100 * o.Ow * o.M1_r_win).to_numpy(), "place": (100 * o.Op * o.M1_r_place).to_numpy()}
        else:
            c = 90.0 if name == "flat_90" else 100.0
            pay = {"win": c / np.maximum(w[rid, col], 1e-9), "place": c / np.maximum(pp, 1e-9)}
        rng, got = np.random.default_rng(11), []
        with np.errstate(divide="ignore"):
            lw = np.log(w)
        sale = (o.st_place != "no_sale").to_numpy()
        for _ in range(reps):
            day = np.clip(rng.normal(1, 0.2, dc.max() + 1), 0.2, None)[dc] * rng.normal(1, 0.03, 16)[o.year.to_numpy() - 2003] if name == "flat_100_shock" else 1.0
            order = np.argsort(-(lw + rng.gumbel(size=shape)), axis=1, kind="stable")
            rank = np.empty(shape, int)
            np.put_along_axis(rank, order, np.arange(shape[1])[None].repeat(shape[0], 0), 1)
            rk = rank[rid, col]
            x = o.copy()
            x["st_win"] = np.where(ok, "valid", "refund")
            x["st_place"] = np.where(~sale, "no_sale", x.st_win)
            for k, hit in (("win", rk == 0), ("place", rk < np.where(three, 3, 2)[rid])):
                x[f"res_{k}"] = np.where(hit & ok, pay[k] * day, 0.0)
                x[f"U_{k}"] = np.where(x[f"st_{k}"] == "valid", x[f"res_{k}"] / 100 / x[PRICE[k]], np.nan)
            r = evaluate(x)
            q, c = (r["stats"][k] or {"roi": np.nan, "tickets": 0, "se": np.nan} for k in ("plan", "current"))
            got.append((r["gate"], {"roi": q["roi"], "tickets": q["tickets"], "se": q["se"], "current_roi": c["roi"], "required": r["required_roi"], "ratio": np.nan if r["actual_over_expected"] is None else r["actual_over_expected"]}))
        conds = sorted({k for g in got for k in g[0]} - {"pass", "why"})
        out[name] = {"reps": reps, "pass": float(np.mean([g[0]["pass"] for g in got])), "each": {k: float(np.mean([g[0].get(k, False) for g in got])) for k in conds},
                     "median": {k: float(np.nanmedian([g[1][k] for g in got])) for k in got[0][1]}}
        print(name, out[name], flush=True)
    return out


# ---------- 実行 ----------
def same_decisions(a: pd.DataFrame, b: pd.DataFrame, y: int) -> bool:
    """年 y までの予測・再校正・金額が同じか。"""
    ys = range(2010, y + 1)
    got = []
    for o in (a, b):
        z, _ = recalibrate(o[o.year <= y].reset_index(drop=True), ys)
        ps = plans(z)
        got.append((z[KEYS], np.nan_to_num(z[PRED + ["X_win", "X_place"]].to_numpy(), nan=-1), np.c_[ps["plan"]["win"], ps["plan"]["place"], ps["current"]["win"]]))
    return got[0][0].equals(got[1][0]) and all(np.array_equal(p, q) for p, q in zip(got[0][1:], got[1][1:]))


def leak() -> dict:
    h, o, rep = D.panel(), pd.read_parquet(BASE), {}
    for y in (2010, 2014, 2018):
        x, late = h.copy(), np.flatnonzero((h.year >= y).to_numpy())
        rid = h.race_id.to_numpy()[late]
        order, perm = late[np.argsort(rid, kind="stable")], late[np.lexsort((np.random.default_rng(y).random(len(late)), rid))]
        for c in ("res_win", "res_place", "fin_win", "fin_place", "finish_order"):
            v = x[c].to_numpy().copy()
            v[order] = v[perm]
            x[c] = v
        b = make(x, y)
        a = o[o.year <= y].reset_index(drop=True)
        rep[y] = {"same": bool(same_decisions(a, b, y)), "results_changed": bool((a.U_win.fillna(-1) != b.U_win.fillna(-1)).any())}
        print(y, rep[y], flush=True)
    r7.need(all(v["same"] and v["results_changed"] for v in rep.values()), "LEAK")
    return rep


def base() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    o = make(D.panel(), D.LAST)
    o.to_parquet(BASE, index=False)
    print(json.dumps({"rows": len(o), "races": int(o.race_id.nunique()), "years": [int(o.year.min()), int(o.year.max())]}))


def checks() -> None:
    r = {"base_sha256": r7.sha(BASE), "leak": leak(), "null": null()}
    CHECKS.write_text(json.dumps(r))


def judge() -> None:
    r7.need(not RESULT.exists() and not STARTED.exists(), "ALREADY_JUDGED")
    p = json.loads(PREREG.read_text())
    r7.need(any(x.get("kind") == "r8_dev_prereg" and x.get("prereg_sha256") == r7.sha(PREREG) for x in r7.ledger()), "NOT_REGISTERED")
    r7.need(set(p["code_sha256"]) == set(CODE) and set(p["data_sha256"]) == set(DATA), "MANIFEST")
    for f, s in (p["code_sha256"] | p["data_sha256"]).items():
        r7.need(r7.sha(r7.ROOT / f) == s, f"CHANGED:{f}")
    r7.need(json.loads(CHECKS.read_text())["base_sha256"] == r7.sha(BASE), "CHECKS_FOR_ANOTHER_BASE")
    try:
        with open(STARTED, "x") as f:  # 排他。途中で落ちたら、台帳に理由を書いてからでないとやり直せない
            json.dump({"prereg_sha256": r7.sha(PREREG)}, f)
    except FileExistsError:
        raise SystemExit("ALREADY_JUDGED") from None
    D.round = lambda x, n=0: x
    out = {"prereg_sha256": r7.sha(PREREG)} | evaluate(pd.read_parquet(BASE), D.panel())
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    W.TPS = (TP,)
    {"base": base, "checks": checks, "judge": judge, "null": lambda: null(int(sys.argv[2])), "leak": leak}[sys.argv[1]]()
