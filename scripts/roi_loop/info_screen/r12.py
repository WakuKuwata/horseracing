"""第 12 回: 補正の「学び方」を替える 2 案(2026-12-22)。決まりは docs/roi-loop-20261211/r12-prereg.json。

  training/.venv/bin/python scripts/roi_loop/info_screen/r12.py check         # 行の対応だけ(着順は見ない)
  training/.venv/bin/python scripts/roi_loop/info_screen/r12.py stage Y...    # 案 B: 年 Y の補正の後ろの段(Y より前の年だけで学ぶ)
  training/.venv/bin/python scripts/roi_loop/info_screen/r12.py screen        # 2012 年後半〜2018 年の精度(1 回だけ)
  training/.venv/bin/python scripts/roi_loop/info_screen/r12.py dev           # 進んだ案の開発の回収率(1 回だけ)
  training/.venv/bin/python scripts/roi_loop/info_screen/r12.py score         # 2019〜2026-11-08(1 回だけ)

- 今の形: p ∝ q × exp(f)。f は確定の市場に対して学んだ年外の補正(馬体重あり・seed 1〜5 の平均)。
- 案 A: s = 安定予測(S+K の土台 + 着順で学ぶ補正の段)の勝率の対数を足す。安定予測は半期ごとに、それより前だけで学んだ保存済みの値。
- 案 B: g = 今の補正を出発点に、着順だけで学ぶ木 100 本(安定予測の段と同じ形・入力は f と同じ列)を足す。
- どちらも p ∝ q^a × exp(b f + c x)。a・b・c は確定の市場で、その半期より前のレースだけで当てはめる。対照は x を抜いて同じ行で当てはめたもの。
- 払戻は確定オッズで決まるので、選別は確定の市場に足した改善で行う(判断時の市場に対する改善は参考)。
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r11 as Q

E, D, N, r6, ROOT, KEYS, WK, DOC = Q.E, Q.D, Q.N, Q.r6, Q.ROOT, Q.KEYS, Q.WK, Q.DOC
OUT = ROOT / "artifacts/roi_loop/info_screen/r12"
SB = ROOT / "artifacts/stable-base2007"
STABLE = {"s": ["second-stage/confirm-2012-2018-v1/predictions"],  # 段あり(案 A)
          "s0": ["stage1/window-a-v1/predictions/jrdb_sk", "stage1/window-b-recipe-v1/predictions/control",
                 "stage1/confirm-recipe-2011-2012-v1/predictions/control"]}  # 段なし(参考だけ)
STABLE_SCORE = OUT / "stable-2019-2026"  # 案 A が採点に進んだときだけ作る(2011 年からの全半期の土台の予測で、同じ段を続けて学んだ値)
STAGE_PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200, "lambda_l2": 10.0, "feature_fraction": 0.7,
                "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 20261220, "verbose": -1, "num_threads": 3, "deterministic": True}
ROUNDS = 100
F_FIRST, G_FIRST, S_FIRST = 2001, 2005, "2012-1"  # f・g の最初の年と、s の最初の半期
EVAL_FROM, EVAL_TO = "2012-2", "2018-2"
ARMS = {"A": "s", "B": "g"}
ALPHA, BOOT, SEED = 0.05 / 156, 4000, 20261222


def half(day: pd.Series) -> pd.Series:
    return day.dt.year.astype(str) + "-" + ((day.dt.month > 6) + 1).astype(str)


def read_f(h: pd.DataFrame) -> pd.Series:
    out = h[KEYS]
    for s in D.SEEDS:
        f = pd.read_parquet(Q.F.OUT / f"f_{s}.parquet")[KEYS + ["f"]].drop_duplicates(KEYS).rename(columns={"f": f"f{s}"})
        out = out.merge(f, on=KEYS, how="left", validate="one_to_one")
    return pd.Series(out[[f"f{s}" for s in D.SEEDS]].mean(axis=1, skipna=False).to_numpy(), index=h.index)


def rows(last: int) -> tuple[pd.DataFrame, list[str]]:
    """出走馬の表(確定の市場 log_q・着順 y_win・f)と f の入力の列。last 年より後は捨てる。"""
    h, _, feats = E.tables(True)
    h = h[h.race_date.dt.year.between(F_FIRST, last)].reset_index(drop=True)
    h["f"] = read_f(h)
    h = h[h.f.notna().groupby(h.race_id).transform("all")].reset_index(drop=True)
    if {"log_q", "q", "odds"} & set(feats):
        raise SystemExit("MARKET_IN_FEATURES")
    h["half"] = half(h.race_date)
    return h, feats


def stable(h: pd.DataFrame, dirs: list[str]) -> np.ndarray:
    """レースの全馬に値があるときだけ、勝率の対数。ひとりでも欠ければそのレースは空。"""
    files = [p for d in dirs for p in sorted(glob.glob(str(SB / d / "*.parquet")))]
    t = pd.concat([pd.read_parquet(p, columns=KEYS + ["win_probability"]) for p in files], ignore_index=True)
    p = h[KEYS].merge(t, on=KEYS, how="left", validate="one_to_one").win_probability
    p = p.where(p.notna().groupby(h.race_id.to_numpy()).transform("all"))
    return np.log(p / p.groupby(h.race_id.to_numpy()).transform("sum")).to_numpy()


def stage(years: list[int]) -> None:
    """年 Y の g: log q(確定)+ f を出発点に、F_FIRST〜Y−1 年の年外の f と着順だけで学ぶ。"""
    h, feats = rows(max(years))
    x = h[feats].astype("float32")
    OUT.mkdir(parents=True, exist_ok=True)
    for y in years:
        tr = (h.race_date.dt.year < y).to_numpy()
        starts = N.race_bounds(h.race_id[tr].to_numpy())
        target = h.y_win[tr].to_numpy(float)
        ds = lgb.Dataset(x[tr], target, init_score=(h.log_q + h.f)[tr].to_numpy())
        bst = lgb.train({**STAGE_PARAMS, "objective": N.make_clogit(starts, target)}, ds, ROUNDS)
        bst.save_model(str(OUT / f"stage_{y}.txt"))
        te = (h.race_date.dt.year == y).to_numpy()
        g = pd.Series(bst.predict(x[te], raw_score=True))
        rid = h.race_id[te].to_numpy()
        h.loc[te, KEYS].assign(g=(g - g.groupby(rid).transform("mean")).to_numpy()).to_parquet(OUT / f"g_{y}.parquet", index=False)
        print("stage", y, int(tr.sum()), flush=True)


def with_arms(h: pd.DataFrame) -> pd.DataFrame:
    g = pd.concat([pd.read_parquet(OUT / f"g_{y}.parquet") for y in range(G_FIRST, int(h.race_date.dt.year.max()) + 1)], ignore_index=True)
    h = h.merge(g, on=KEYS, how="left", validate="one_to_one")
    h["s"], h["s0"] = stable(h, STABLE["s"]), stable(h, STABLE["s0"])
    return h


# ---------- 当てはめ ----------
def coef(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """確定の市場での条件付きロジット。d はレースごとに行がまとまっていること。同着は 1 を分ける。"""
    y = d.y_win.to_numpy(float)
    y = y / d.y_win.groupby(d.race_id.to_numpy()).transform("sum").to_numpy(float)
    return r6._clogit(d[cols].to_numpy(float), y, N.race_bounds(d.race_id.to_numpy()))


def walk(h: pd.DataFrame, x: str, halves: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """半期ごとの係数。その半期より前で x のそろったレースだけを使う。対照は同じ行。"""
    d, out = h[h[x].notna()], {}
    for t in halves:
        tr = d[d.half < t]
        out[t] = {"arm": coef(tr, ["log_q", "f", x]), "control": coef(tr, ["log_q", "f"])}
    return out


def race_nll(u: np.ndarray, d: pd.DataFrame) -> pd.Series:
    rid = d.race_id.to_numpy()
    p = r6._softmax(u, d.race_id)
    w = d.y_win.to_numpy(float) / d.y_win.groupby(rid).transform("sum").to_numpy(float)
    return pd.Series(-w * np.log(p), index=rid).groupby(level=0, sort=False).sum()


def compare(a: pd.Series, b: pd.Series, day: pd.Series) -> dict:
    dif = a - b
    d = day.reindex(dif.index).dt.normalize()
    g = dif.groupby(d).agg(["sum", "size"]).to_numpy(float)
    w = np.random.default_rng(SEED).multinomial(len(g), np.full(len(g), 1 / len(g)), BOOT)
    bs = (w @ g[:, 0]) / (w @ g[:, 1])
    by = dif.groupby(d.dt.year).mean()
    return {"diff": float(dif.mean()), "ci95": [float(v) for v in np.quantile(bs, [0.025, 0.975])],
            "years_negative": int((by < 0).sum()), "years": len(by), "by_year": {int(k): round(float(v), 5) for k, v in by.items()}}


def evaluate(h: pd.DataFrame, tyb: pd.DataFrame | None, xs: dict[str, str]) -> dict:
    """h: 確定の市場。tyb: 同じ馬の判断時の市場 log_qt(ある馬だけ)。"""
    halves = sorted(t for t in h.half.unique() if EVAL_FROM <= t <= EVAL_TO)
    ev = h[h.half.isin(halves) & h[list(xs.values())].notna().all(axis=1)].reset_index(drop=True)
    day = ev.drop_duplicates("race_id").set_index("race_id").race_date
    rep = {"races": len(day), "halves": halves, "arms": {}}
    views = {"final": (ev, "log_q")}
    if tyb is not None:
        t = ev.merge(tyb, on=KEYS, how="left", validate="one_to_one")
        t = t[t.log_qt.notna().groupby(t.race_id).transform("all")].reset_index(drop=True)
        views["decision"] = (t, "log_qt")
        rep["decision_races"] = int(t.race_id.nunique())
    for name, x in xs.items():
        th = walk(h, x, halves)
        r = {"coef": {t: {k: [round(float(c), 4) for c in v] for k, v in th[t].items()} for t in halves}}
        for view, (d, lq) in views.items():
            ua, uc = np.empty(len(d)), np.empty(len(d))
            for t in halves:
                m = (d.half == t).to_numpy()
                ua[m] = d.loc[m, [lq, "f", x]].to_numpy(float) @ th[t]["arm"]
                uc[m] = d.loc[m, [lq, "f"]].to_numpy(float) @ th[t]["control"]
            la, lc, now = race_nll(ua, d), race_nll(uc, d), race_nll((d[lq] + d.f).to_numpy(), d)
            r[view] = {"now_nll": float(now.mean()), "vs_control": compare(la, lc, day), "vs_now": compare(la, now, day)}
        c, n = r["final"]["vs_control"], r["final"]["vs_now"]
        r["advance"] = bool(c["diff"] < 0 and c["ci95"][1] < 0 and c["years_negative"] >= 6 and n["diff"] < 0)
        rep["arms"][name] = r
    return rep


def decision_rows(last: int) -> pd.DataFrame:
    """判断が発走 30 分前以内のレース・判断時の出馬表の馬・今の f(第 11 回の対象と同じ作り)。"""
    p = Q.full_panel()
    p = p[p.year <= last]
    u = Q.W.universe(p, "tyb")
    u = u[(u.year >= 2003) & (u.lead <= 30)].merge(p[WK + ["horse_id"]], on=WK, how="left", validate="one_to_one")
    u["f"] = read_f(u)
    u = u[u.f.notna().groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
    u["log_qt"], u["half"] = np.log(u.qw), half(pd.to_datetime(u.race_date))
    return u


def check() -> None:
    h, feats = rows(2018)
    u = decision_rows(2018)
    s, s0 = stable(h, STABLE["s"]), stable(h, STABLE["s0"])
    e = h.half.between(EVAL_FROM, EVAL_TO)
    n = lambda m: int(h.race_id[m].nunique())
    print(json.dumps({"rows": len(h), "features": len(feats), "races_eval": n(e), "with_s": n(e & np.isfinite(s)), "with_s0": n(e & np.isfinite(s0)),
                      "decision_races_eval": int(u.race_id[u.half.between(EVAL_FROM, EVAL_TO)].nunique()),
                      "f_years": [int(h.race_date.dt.year.min()), int(h.race_date.dt.year.max())]}))


def once(name: str) -> Path:
    p = DOC / name
    if p.exists():
        raise SystemExit("ALREADY_DONE:" + name)
    return p


def dump(p: Path, rep: dict) -> None:
    rep["at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


def screen() -> None:
    target = once("r12-screen.json")
    h = with_arms(rows(2018)[0])
    rep = evaluate(h, decision_rows(2018)[KEYS + ["log_qt"]], ARMS | {"A_without_stage(参考)": "s0"})
    ok = [a for a in ARMS if rep["arms"][a]["advance"]]
    rep["advanced"] = min(ok, key=lambda a: rep["arms"][a]["final"]["vs_now"]["diff"]) if ok else None
    dump(target, rep)
    for a, r in rep["arms"].items():
        for v in ("final", "decision"):
            print(a, v, json.dumps({k: {i: j for i, j in r[v][k].items()} for k in ("vs_control", "vs_now")}))
    print("advanced:", rep["advanced"])


# ---------- 回収率 ----------
def book(u: pd.DataFrame, h: pd.DataFrame, x: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """新(半期ごとの係数)と今(1・1)の買い目。どちらも期待値 1.00 以上を全部。x の欠けるレースは今の形のまま。"""
    u = u.merge(h[KEYS + [x]], on=KEYS, how="left", validate="one_to_one")
    has = u[x].notna().groupby(u.race_id).transform("all").to_numpy()
    now = (u.log_qt + u.f).to_numpy()
    new = now.copy()
    for t, c in walk(h, x, sorted(u.half.unique())).items():
        m = has & (u.half == t).to_numpy()
        new[m] = u.loc[m, ["log_qt", "f", x]].to_numpy(float) @ c["arm"]
    pick = lambda v: u.loc[r6._softmax(v, u.race_id) * u.Ow.to_numpy() >= 1.0, WK + ["year"]]
    return pick(new), pick(now)


def dev() -> None:
    target = once("r12-dev.json")
    arm = json.loads((DOC / "r12-screen.json").read_text())["advanced"]
    if arm is None:
        raise SystemExit("NOTHING_ADVANCED")
    h, u = with_arms(rows(2018)[0]), decision_rows(2018)
    panel = Q.full_panel()
    panel = panel[panel.year <= 2018]
    new, now = book(u[u.half.between(EVAL_FROM, EVAL_TO)].reset_index(drop=True), h, ARMS[arm])
    r = Q.summary(Q.settle(new, panel), Q.settle(now, panel), 0.05)
    r |= {"arm": arm, "go": bool(r["new"]["roi"] >= r["old"]["roi"])}
    dump(target, r)
    print(json.dumps(r, ensure_ascii=False))


def score() -> None:
    target = once("r12.json")
    d = json.loads((DOC / "r12-dev.json").read_text())
    if not d["go"]:
        raise SystemExit("DEV_NOT_GO")
    if d["arm"] == "A":
        if not STABLE_SCORE.is_dir():
            raise SystemExit("STABLE_2019_2026_NOT_BUILT")
        STABLE["s"].append(str(STABLE_SCORE))
    h, u = with_arms(rows(2026)[0]), decision_rows(2026)
    u = u[(u.year >= 2019) & (pd.to_datetime(u.race_date) <= Q.END)].reset_index(drop=True)
    panel = Q.full_panel()
    new, now = book(u, h, ARMS[d["arm"]])
    r = Q.summary(Q.settle(new, panel), Q.settle(now, panel), ALPHA)
    n = r["new"]
    r["conditions"] = {"lower_ge_090": bool(n["lower"] >= 0.90), "bets_ge_300": bool(n["bets"] >= 300),
                       "hits_ge_30": bool(n["hits"] >= 30), "roi_ge_now": bool(r["diff"]["roi"] >= 0)}
    r |= {"arm": d["arm"], "verdict": "REPLACE" if all(r["conditions"].values()) else "NONE"}
    dump(target, r)
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"check": check, "stage": lambda: stage([int(y) for y in a[1:]]), "screen": screen, "dev": dev, "score": score}[a[0]]()
