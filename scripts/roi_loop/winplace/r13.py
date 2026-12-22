"""第 13 回: 直前の複勝の期待値を、実際の払戻から直接学ぶ方式(型 B)に替える(2026-12-22)。決まりは docs/roi-loop-20261211/r13-prereg.json。

  training/.venv/bin/python scripts/roi_loop/winplace/r13.py dev                 # 2010〜2018 年・保存済みの型 B(1 回だけ)
  training/.venv/bin/python scripts/roi_loop/winplace/r13.py f SEED              # 2019〜2026 年の f(馬体重あり・取消の馬も)
  training/.venv/bin/python scripts/roi_loop/winplace/r13.py base                # 型 B の出発点 M1(2002〜2026 年)
  training/.venv/bin/python scripts/roi_loop/winplace/r13.py fit SEED Y...       # 型 B(複勝だけ)。2018 は保存済みの値の作り直しの確認
  training/.venv/bin/python scripts/roi_loop/winplace/r13.py score               # 2019〜2026-11-08(1 回だけ)

- 対象: 判断が発走 30 分前以内のレースの、判断時の出馬表の馬(取消は返還)。複勝の発売が無いレースは数えない。
- 新: 期待値 = 型 B の期待払戻(払戻 ÷ 判断時の複勝オッズ を年外で学んだ値)× 判断時の複勝オッズ ≥ 1.00 を全部・均等。
- 今: 単勝の市場 × exp(f) から Harville で出した複勝圏の確率 × 判断時の複勝オッズ(画面と同じ式)。
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D
import entries as E
import frames as W
import liveroi_place as P
import r6

KEYS, DOC, BASE = W.KEYS, D.DOC, D.OUT  # BASE は書き換え前の置き場所
OUT = BASE / "r13"
ALL = OUT / "all"
LINE, NOW_LINE, LEAD = 1.00, 1.20, 30
DEV, SCORE = range(2010, 2019), range(2019, 2027)
END = pd.Timestamp("2026-11-08")
ALPHA, BOOT, SEED = 0.05 / 182, 20000, 20261222


def full_panel() -> pd.DataFrame:
    h = pd.read_parquet(BASE / "panel.parquet")
    return h[h.race_date <= END]


# ---------- 期待値 ----------
def frame(base: pd.DataFrame, b_le: np.ndarray, years: range) -> pd.DataFrame:
    """base = 判断時の対象の全馬(レース・馬番の順)。結果の列は使わない。"""
    o = base.assign(b=np.exp(b_le))
    o = o[o.year.isin(list(years)) & (o.lead <= LEAD)].reset_index(drop=True)
    o["ev_new"] = o.b * o.Op
    o["ev_now"] = P.place_prob(pd.Series(r6._softmax((np.log(o.qw) + o.f).to_numpy(), o.race_id)), o.race_id) * o.Op
    return o[KEYS + ["race_date", "year", "Op", "ev_new", "ev_now"]]


def books(o: pd.DataFrame) -> dict[str, np.ndarray]:
    def top(col: str, n: int) -> np.ndarray:
        m = np.zeros(len(o), bool)
        m[np.argsort(-o[col].to_numpy(), kind="stable")[:n]] = True
        return m

    new, now = (o.ev_new >= LINE).to_numpy(), (o.ev_now >= NOW_LINE).to_numpy()
    return {"new": new, "now": now, "old_method_100": (o.ev_now >= LINE).to_numpy(),
            "old_method_same_count": top("ev_now", int(new.sum())), "new_method_count_of_now": top("ev_new", int(now.sum()))}


def settle(o: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    s = W.settle(panel, o[KEYS].assign(kind="place", stake=100.0))
    if not s[KEYS].equals(o[KEYS]):
        raise SystemExit("SETTLE_ORDER")
    return o.assign(cost=s.cost, paid=s.paid, valid=s.status.eq("valid"), sold=s.status.ne("no_sale"), day=s.race_date.dt.normalize())


def stats(o: pd.DataFrame, m: np.ndarray, alpha: float) -> dict:
    b = o[m & o.valid.to_numpy()]
    if len(b) < 2:
        return {"bets": len(b)}
    g = b.groupby("day")[["cost", "paid"]].sum().to_numpy()
    est = g[:, 1].sum() / g[:, 0].sum()
    rng, bt = np.random.default_rng(SEED), []
    for i in range(0, BOOT, 2000):
        x = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), 2000).astype(float) @ g
        bt.append(x[:, 1] / x[:, 0])
    bt = np.concatenate(bt)
    se = bt.std(ddof=1)
    y = b.groupby("year")[["cost", "paid"]].sum()
    y = y.paid / y.cost
    races = o.race_id[o.sold].nunique()
    return {"roi": float(est), "se": float(se), "lower": float(est - np.quantile((bt - est) / se, 1 - alpha) * se), "bets": len(b), "hits": int((b.paid > 0).sum()),
            "hit_rate": float((b.paid > 0).mean()), "races": int(b.race_id.nunique()), "race_share": float(b.race_id.nunique() / races),
            "bets_per_race_day": float(len(b) / o.day.nunique()), "odds_median": float(b.Op.median()),
            "roi_without_top10": float(b.paid.drop(b.paid.nlargest(10).index).sum() / b.cost.sum()), "by_year": {int(k): round(float(v), 4) for k, v in y.items()}}


def once(name: str) -> Path:
    if (DOC / name).exists():
        raise SystemExit("ALREADY_DONE:" + name)
    return DOC / name


def dump(p: Path, rep: dict) -> None:
    rep["at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for k, v in rep.items():
        print(k, json.dumps({i: j for i, j in v.items() if i != "by_year"} if isinstance(v, dict) else v))


def dev() -> None:
    target = once("r13-dev.json")
    base = pd.read_parquet(D.DEV / "base_tyb.parquet")
    base = base[base.year >= D.DEV_FROM].reset_index(drop=True)
    ab = [pd.read_parquet(D.DEV / f"ab_tyb_{s}.parquet") for s in D.SEEDS]
    if any(not a[KEYS].equals(base[KEYS]) for a in ab):
        raise SystemExit("AB_ROWS_DIFFER")
    o = settle(frame(base, np.mean([a.B_le_place for a in ab], axis=0), DEV), D.panel())
    rep = {k: stats(o, m, 0.05) for k, m in books(o).items()}
    n = rep["new"]
    p = full_panel()[KEYS + W.COMMON[2:] + W.DECISION["tyb"]]  # 採点の年は、判断時の列から開催日の数だけを読む
    u = W.universe(p[p.year.isin(list(SCORE))], "tyb")
    ratio = u[u.lead <= LEAD].race_date.nunique() / o.day.nunique()
    se = n["se"] / np.sqrt(ratio)
    rep["power"] = {"score_days_over_dev_days": float(ratio), "score_se": float(se), "needed_roi": float(0.90 + norm.ppf(1 - ALPHA) * se),
                    "power_if_true_is_dev_lower95": float(norm.cdf((n["lower"] - 0.90) / se - norm.ppf(1 - ALPHA)))}
    rep["conditions"] = {"1_lower95_ge_090": n["lower"] >= 0.90, "2_above_old_method_same_count": n["roi"] > rep["old_method_same_count"]["roi"],
                         "3_above_old_method_100": n["roi"] > rep["old_method_100"]["roi"], "4_years_ge_090_7_of_9": sum(v >= 0.90 for v in n["by_year"].values()) >= 7,
                         "5_power_ge_050": rep["power"]["power_if_true_is_dev_lower95"] >= 0.50}
    rep["conditions"] = {k: bool(v) for k, v in rep["conditions"].items()}
    rep["go"] = all(rep["conditions"].values())
    dump(target, rep)


# ---------- 2019〜2026 年の予測 ----------
def configure(where: Path, first: int, last: int) -> None:
    D.panel, D.LAST, D.OUT, D.DEV = full_panel, last, where, OUT
    E.OUT, E.FIRST, E.LAST = where, first, last


def fit_f(seed: int) -> None:
    where = OUT / "f19"
    where.mkdir(parents=True, exist_ok=True)
    if not (where / "entries.parquet").exists():
        shutil.copy(BASE / "r7/entries.parquet", where / "entries.parquet")
    configure(where, 2019, 2026)
    E.fit(seed, True)  # 出走馬の f が保存済みの値とビット一致しなければ止まる


def base() -> None:
    (ALL / "f_w").mkdir(parents=True, exist_ok=True)
    for s in D.SEEDS:
        a, b = pd.read_parquet(BASE / f"f_w/f_{s}.parquet"), pd.read_parquet(OUT / f"f19/f_w/f_{s}.parquet")
        pd.concat([a, b], ignore_index=True).to_parquet(ALL / f"f_w/f_{s}.parquet", index=False)
    configure(ALL, 2001, 2026)
    D.base("tyb")
    old, new = pd.read_parquet(BASE / "dev/base_tyb.parquet"), pd.read_parquet(OUT / "base_tyb.parquet")
    new = new[new.year <= 2018].reset_index(drop=True)
    c = ["f", "M1_p_place", "M1_r_place", "M1_p_win"]
    if not (new[KEYS].equals(old[KEYS]) and np.array_equal(new[c].to_numpy(), old[c].to_numpy())):
        raise SystemExit("DEV_YEARS_DIFFER")
    print("2018 年までの行は開発とビット一致")


def fit(seed: int, years: list[int]) -> None:
    configure(OUT / "f19", 2001, 2026)
    d = pd.read_parquet(OUT / "base_tyb.parquet")
    dev_e = pd.read_parquet(BASE / "entries.parquet")
    both = pd.concat([dev_e, pd.read_parquet(BASE / "r7/entries.parquet")], ignore_index=True).drop_duplicates(E.KEYS)
    (OUT / f"tmp{seed}").mkdir(exist_ok=True)
    both.to_parquet(OUT / f"tmp{seed}/entries.parquet", index=False)
    E.OUT = OUT / f"tmp{seed}"
    d, cols = D.design("tyb", d)
    if cols != json.loads((BASE / "dev/ab_tyb_1.json").read_text())["cols"]:
        raise SystemExit("COLS_DIFFER")
    u = d.U_place.to_numpy()
    v, yr = np.isfinite(u), d.year.to_numpy()
    le = np.log((d.M1_p_place * d.M1_r_place).to_numpy())
    for y in years:
        b = D._train(dict(D.PARAMS, seed=seed, objective="poisson", metric="poisson"), d, cols, u, le, v & (yr < y - 1), v & (yr == y - 1))
        te = yr == y
        r = d.loc[te, KEYS].assign(B_le_place=le[te] + b.predict(d.loc[te, cols], raw_score=True, num_iteration=b.best_iteration)).reset_index(drop=True)
        if y == 2018:
            a = pd.read_parquet(BASE / f"dev/ab_tyb_{seed}.parquet")
            a = a[a.race_id.isin(set(r.race_id))].reset_index(drop=True)
            gap = float(np.abs(a.B_le_place - r.B_le_place).max()) if a[KEYS].equals(r[KEYS]) else np.inf
            print(json.dumps({"seed": seed, "rebuild_2018_max_gap": gap}), flush=True)
            if gap > 1e-9:
                raise SystemExit("B_2018_NOT_REPRODUCED")
        r.to_parquet(OUT / f"b_{seed}_{y}.parquet", index=False)
        print("B", seed, y, b.best_iteration, flush=True)


def score() -> None:
    target = once("r13.json")
    if not json.loads((DOC / "r13-dev.json").read_text())["go"]:
        raise SystemExit("DEV_NOT_GO")
    b = pd.read_parquet(OUT / "base_tyb.parquet")
    b = b[b.year.isin(list(SCORE))].reset_index(drop=True)
    ab = [pd.concat([pd.read_parquet(OUT / f"b_{s}_{y}.parquet") for y in SCORE], ignore_index=True) for s in D.SEEDS]
    if any(not a[KEYS].equals(b[KEYS]) for a in ab):
        raise SystemExit("B_ROWS_DIFFER")
    o = settle(frame(b, np.mean([a.B_le_place for a in ab], axis=0), SCORE), full_panel())
    rep = {k: stats(o, m, ALPHA) for k, m in books(o).items()}
    n = rep["new"]
    rep["conditions"] = {"lower_ge_090": bool(n["lower"] >= 0.90), "bets_ge_300": bool(n["bets"] >= 300), "hits_ge_30": bool(n["hits"] >= 30),
                         "above_old_method_same_count": bool(n["roi"] > rep["old_method_same_count"]["roi"])}
    rep["verdict"] = "REFERENCE" if all(rep["conditions"].values()) else "NONE"
    dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"dev": dev, "f": lambda: fit_f(int(a[1])), "base": base, "fit": lambda: fit(int(a[1]), [int(y) for y in a[2:]]), "score": score}[a[0]]()
