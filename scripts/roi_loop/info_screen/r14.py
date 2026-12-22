"""第 14 回: 過去走のレースの流れ(SRB・srb.py の 18 列)を補正に足すと、単勝の回収率が上がるか(2026-12-22)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r14.py fit SEED FROM TO   # 補正 f(馬体重あり)を毎年学び直し
  training/.venv/bin/python scripts/roi_loop/info_screen/r14.py dev                # 2010〜2018 年(1 回だけ・2019 年以降の結果は読まない)
  training/.venv/bin/python scripts/roi_loop/info_screen/r14.py score              # 2019〜2026-11-08(1 回だけ)

決まりは docs/roi-loop-20261211/r14-prereg.json。補正の作り方は今と同じで、違いは足す列だけ。
- 当たりやすさ = 確定の市場に補正を足した勝つ確率(係数はその年より前だけ)の、勝ち馬の −log p のレース平均。今の補正との差。
- 回収率 = 判断が発走 30 分前以内・全馬・期待値 1.00 以上を全部・均等(今の画面の形)。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild as B
import srb

E, N, W, r6, KEYS, WK, WP, DOC = B.E, B.N, B.W, B.r6, B.KEYS, B.WK, B.WP, B.DOC
OUT = B.ROOT / "artifacts/roi_loop/info_screen/r14"
OLD = WP / "r13/all/f_w"  # 今の補正(取消の馬も・2001〜2026)
DEV, SCORE = range(2010, 2019), range(2019, 2027)
SEEDS = B.D.SEEDS
ALPHA, BOOT, SEED = 0.05 / 210, 4000, 20261222


def fit(seed: int, a: int, b: int) -> None:
    E.OUT = WP / "r7"
    N.PARAMS.update(seed=seed, num_threads=3)
    h, e, feats = E.tables(True)
    x = pd.read_parquet(srb.OUT / "features.parquet")
    n = len(h)
    if not np.array_equal(x.race_id.to_numpy()[:n], h.race_id.to_numpy()) or not np.array_equal(x.horse_id.to_numpy()[:n], h.horse_id.to_numpy()):
        raise SystemExit("ROWS_DIFFER")
    h = pd.concat([h.reset_index(drop=True), x[srb.COLS].iloc[:n].reset_index(drop=True)], axis=1)
    e = e.merge(x, on=KEYS, how="left", validate="one_to_one")
    feats = feats + srb.COLS
    OUT.mkdir(parents=True, exist_ok=True)
    d = h.race_date
    for y in range(a, b + 1):
        s, v0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        bst = N.fit_win(h, feats, (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy())
        rows = [p[[*KEYS, "horse_number"]].assign(f=bst.predict(p[feats].astype(float), raw_score=True, num_iteration=bst.best_iteration))
                for p in (h[(d >= s) & (d <= t1)], e[e.race_date.dt.year == y]) if len(p)]
        gain = pd.Series(bst.feature_importance("gain", iteration=bst.best_iteration), feats)
        pd.concat(rows, ignore_index=True).to_parquet(OUT / f"f_{seed}_{y}.parquet", index=False)
        print(json.dumps({"seed": seed, "year": y, "trees": bst.best_iteration, "srb_gain_share": round(float(gain[srb.COLS].sum() / gain.sum()), 4)}), flush=True)


def both_f(last: int) -> pd.DataFrame:
    """今の f と新しい f(5 本の平均)。両方の表の行は同じでなければならない。"""
    def mean(parts: list[pd.DataFrame]) -> pd.DataFrame:
        parts = [p[p.race_id.str[:4].astype(int) <= last].set_index(KEYS).f.sort_index() for p in parts]
        if any(not p.index.equals(parts[0].index) for p in parts):
            raise SystemExit("SEED_ROWS_DIFFER")
        return sum(parts) / len(parts)

    old = mean([pd.read_parquet(OLD / f"f_{s}.parquet") for s in SEEDS])
    new = mean([pd.concat([pd.read_parquet(OUT / f"f_{s}_{y}.parquet") for y in range(2001, last + 1)], ignore_index=True) for s in SEEDS])
    if not old.index.equals(new.index):
        raise SystemExit("OLD_NEW_ROWS_DIFFER")
    return pd.DataFrame({"f_old": old, "f_new": new}).reset_index()


def panel(last: int) -> pd.DataFrame:
    h = pd.read_parquet(WP / "panel.parquet", filters=[("year", "<=", last)])
    return h[h.race_date <= B.END]


# ---------- 当たりやすさ ----------
def rows(h: pd.DataFrame, f: pd.DataFrame, price: str) -> pd.DataFrame:
    """出走馬・全頭に価格と f があるレース。q = その価格の市場の確率。"""
    d = h[h.started.astype(bool) & ~h.jump][[*WK, "horse_id", "race_date", "year", price, "res_win"]].merge(f, on=KEYS, how="left", validate="one_to_one")
    ok = d[price].gt(0) & d.f_old.notna() & d.f_new.notna()
    g = d.groupby("race_id")
    ok = ok.groupby(d.race_id).transform("all") & g.horse_id.transform("size").ge(5) & (d.res_win > 0).groupby(d.race_id).transform("any")
    d = d[ok].sort_values(WK).reset_index(drop=True)
    inv = 1 / d[price]
    d["lq"] = np.log(inv / inv.groupby(d.race_id).transform("sum"))
    w = (d.res_win > 0) * 1.0
    d["y"] = w / w.groupby(d.race_id).transform("sum")
    return d


def nll(d: pd.DataFrame, col: str, years: range) -> pd.Series:
    out = []
    for y in years:
        a, b = d[d.year < y], d[d.year == y]
        st = np.flatnonzero(np.r_[True, a.race_id.to_numpy()[1:] != a.race_id.to_numpy()[:-1]])
        th = r6._clogit(np.c_[a.lq, a[col]], a.y.to_numpy(), st)
        p = r6._softmax(np.c_[b.lq, b[col]] @ th, b.race_id)
        out.append(pd.Series(-(b.y.to_numpy() * np.log(p)), index=b.race_id.to_numpy()).groupby(level=0).sum())
    return pd.concat(out)


def accuracy(d: pd.DataFrame, years: range) -> dict:
    old, new = nll(d, "f_old", years), nll(d, "f_new", years)
    dif = new - old
    day = d.drop_duplicates("race_id").set_index("race_id").race_date.reindex(dif.index).dt.normalize()
    g = dif.groupby(day).agg(["sum", "size"]).to_numpy(float)
    rng = np.random.default_rng(SEED)
    x = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), BOOT).astype(float) @ g
    by = dif.groupby(day.dt.year).mean()
    return {"races": len(dif), "old": float(old.mean()), "diff": float(dif.mean()), "ci95": [float(v) for v in np.quantile(x[:, 0] / x[:, 1], [0.025, 0.975])],
            "years_negative": int((by < 0).sum()), "years": len(by), "by_year": {int(k): round(float(v), 5) for k, v in by.items()}}


# ---------- 回収率 ----------
def roi(h: pd.DataFrame, f: pd.DataFrame, years: range, alpha: float) -> dict:
    u = W.universe(h, "tyb")
    u = u[u.year.isin(list(years)) & (u.lead <= 30)].merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f, on=KEYS, how="left", validate="one_to_one")
    ok = u[["f_old", "f_new"]].notna().all(axis=1).groupby(u.race_id).transform("all")
    dropped = int(u[~ok].race_id.nunique())
    u = u[ok].sort_values(WK).reset_index(drop=True)
    bets = {k: B.tyb_bets(u, f"f_{k}") for k in ("new", "old")}
    r = B.summary(B.settle(bets["new"], h), B.settle(bets["old"], h), alpha)
    r["races_without_f"] = dropped
    r["same_bets"] = len(bets["new"].merge(bets["old"], on=WK))
    return r


def once(name: str) -> Path:
    if (DOC / name).exists():
        raise SystemExit("ALREADY_DONE:" + name)
    return DOC / name


def dump(p: Path, rep: dict) -> None:
    rep["at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


def dev() -> None:
    target = once("r14-dev.json")
    h, f = panel(2018), both_f(2018)
    acc, r = accuracy(rows(h, f, "fin_win"), DEV), roi(h, f, DEV, 0.05)
    rep = {"accuracy_final": acc, "accuracy_decision_market": accuracy(rows(h, f, "tyb_win"), DEV), "roi": r}
    rep["conditions"] = {"1_diff_negative": acc["diff"] < 0, "2_ci_upper_negative": acc["ci95"][1] < 0, "3_years_7_of_9": acc["years_negative"] >= 7,
                         "4_roi_not_below_now": r["new"]["roi"] >= r["old"]["roi"]}
    rep["go"] = all(rep["conditions"].values())
    dump(target, rep)


def score() -> None:
    target = once("r14.json")
    if not (json.loads((DOC / "r14-dev.json").read_text())["go"] or (DOC / "r14-addendum-1.json").exists()):  # 追補 1 = 利用者の判断で 1 回だけ採点
        raise SystemExit("DEV_NOT_GO")
    h, f = panel(2026), both_f(2026)
    acc, r = accuracy(rows(h, f, "fin_win"), SCORE), roi(h, f, SCORE, ALPHA)
    n = r["new"]
    rep = {"accuracy_final": acc, "roi": r,
           "conditions": {"diff_ci_upper_negative": acc["ci95"][1] < 0, "lower_ge_090": n["lower"] >= 0.90, "bets_ge_300": n["bets"] >= 300,
                          "hits_ge_30": n["hits"] >= 30, "roi_not_below_now": n["roi"] >= r["old"]["roi"]}}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"fit": lambda: fit(*map(int, a[1:4])), "dev": dev, "score": score}[a[0]]()
