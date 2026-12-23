"""第 17 回: 入力は第 16 回のまとめのまま、補正の「学習の決め方」だけを変えて物差しで比べる(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r17.py fit ARM [SEED …]     # 2003〜2018 年を毎年学び直す(済んだ年は飛ばす)
  training/.venv/bin/python scripts/roi_loop/info_screen/r17.py same SEED YEAR        # 今の決め方で作り直し、第 16 回の値とビット一致するか
  live/.venv/bin/python scripts/roi_loop/info_screen/r17.py simulate WORLD N0 N1      # 正解のわかる模擬(結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r17.py singles | combo           # 2010〜2018 年の判定(それぞれ 1 回だけ)

決まりは docs/roi-loop-20261211/r17-prereg.json。2019 年以降は読まない。
今の決め方: 予測する年の 2 年前までで学び、1 年前で止める所(木の数)を決める。1 年前のデータは木の学習に入らない。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r16
import yardstick as Y

R, KEYS = Y.R, Y.KEYS
OUT = Y.INFO / "r17"
YEARS = range(Y.FIRST, Y.LAST + 1)
SMALL, LARGE = {"num_leaves": 7}, {"num_leaves": 31, "min_data_in_leaf": 500}
# 案: (木の形の変更, 直近の年も学ぶか)
RECIPE = {"now": ({}, False), "latest": ({}, True), "small": (SMALL, False), "large": (LARGE, False),
          "latest_small": (SMALL, True), "latest_large": (LARGE, True)}
NAMES = {"latest": "直近の年も学ぶ・木の数は過去 3 年分の中央値", "small": "木を小さく(葉 7)", "large": "木を大きく(葉 31・最小 500 頭)"}
SINGLES = tuple(NAMES)
THREADS = 8


def rounds(shape: str) -> dict[int, int]:
    """直近の年も学ぶ案の木の数: 予測する年までの 3 年分 × 5 本で、止める所を決めた木の数の中央値(どれも予測する年より前のデータだけで決まる)。"""
    logs = (Y.OUT / "logs").glob("fit_*.log") if shape == "now" else (OUT / shape).glob("log_*.jsonl")
    t = pd.DataFrame([json.loads(x) for p in logs for x in p.read_text().splitlines() if x.startswith("{")])
    t = t[t.year <= Y.LAST].drop_duplicates(["seed", "year"])
    out = {}
    for y in YEARS:
        g = t[t.year.between(y - 2, y)]
        if len(g[g.year == y]) != 5:
            raise SystemExit(f"ROUNDS_MISSING:{shape}:{y}")
        out[y] = int(g.trees.median())
    return out


def tables():
    """第 16 回と同じ表(今の列 + 流れ 18 列 + 調教分析 16 列)。h = 出走馬・e = 取消や除外の馬(学習には使わず、予測だけする)。"""
    import r11
    E, srb = R.E, R.srb
    E.OUT = R.WP / "r7"
    h, e, feats = E.tables(True)
    x = pd.read_parquet(srb.OUT / "features.parquet")
    n = len(h)
    if not np.array_equal(x.race_id.to_numpy()[:n], h.race_id.to_numpy()) or not np.array_equal(x.horse_id.to_numpy()[:n], h.horse_id.to_numpy()):
        raise SystemExit("ROWS_DIFFER")
    m = (h.race_date < pd.Timestamp(f"{Y.LAST + 1}-01-01")).to_numpy()
    xh, yx = r11.S.extra("YX", h)
    h = pd.concat([h.reset_index(drop=True), x[srb.COLS].iloc[:n].reset_index(drop=True), xh[yx].reset_index(drop=True)], axis=1)[m]
    xe, _ = r11.S.extra("YX", e)
    e = pd.concat([e.reset_index(drop=True), xe[yx].reset_index(drop=True)], axis=1).merge(x, on=KEYS, how="left", validate="one_to_one")
    return h.reset_index(drop=True), e[e.race_date.dt.year <= Y.LAST].reset_index(drop=True), feats + srb.COLS + yx


def fit_all(h, feats, tr, n_trees: int):
    """止める所を探さず、決めた本数だけ学ぶ。目的関数と初期値は fit_win と同じ。"""
    N = R.N
    t = h[tr].reset_index(drop=True)
    ds = N.lgb.Dataset(t[feats], label=t.y_win, init_score=t.log_q)
    return N.lgb.train(dict(N.PARAMS, objective=N.make_clogit(N.race_bounds(t.race_id.to_numpy()), t.y_win.to_numpy())), ds, num_boost_round=n_trees)


def one(h, e, feats, arm: str, seed: int, y: int, plan: dict | None) -> tuple[pd.DataFrame, int]:
    N = R.N
    shape, latest = RECIPE[arm]
    N.PARAMS = {**BASE, **shape, "seed": seed, "num_threads": THREADS}
    d = h.race_date
    s, v0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
    if latest:
        n = plan[y]
        bst = fit_all(h, feats, (d < s).to_numpy(), n)
    else:
        bst = N.fit_win(h, feats, (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy())
        n = bst.best_iteration
    rows = [p[KEYS].assign(f=bst.predict(p[feats].astype(float), raw_score=True, num_iteration=n)) for p in (h[(d >= s) & (d <= t1)], e[e.race_date.dt.year == y]) if len(p)]
    return pd.concat(rows, ignore_index=True), n


BASE = dict(R.N.PARAMS)


def fit(arm: str, seeds: list[int]) -> None:
    o = OUT / arm
    o.mkdir(parents=True, exist_ok=True)
    plan = rounds({"latest": "now", "latest_small": "small", "latest_large": "large"}[arm]) if RECIPE[arm][1] else None
    h, e, feats = tables()
    for seed in seeds:
        # 直近の年も学ぶ案は、組み合わせの判定に木の数が要らない。止める案は 2001・2002 年の本数も残す(3 年分の中央値に使う)
        for y in (YEARS if plan else range(Y.FIRST - 2, Y.LAST + 1)):
            f = o / f"f_{seed}_{y}.parquet"
            if f.exists():
                continue
            x, n = one(h, e, feats, arm, seed, y, plan)
            with (o / f"log_{seed}.jsonl").open("a") as w:
                w.write(json.dumps({"seed": seed, "year": y, "trees": n}) + "\n")
            x.to_parquet(f, index=False)
            print(arm, seed, y, n, flush=True)


def same(seed: int, y: int) -> None:
    h, e, feats = tables()
    x, n = one(h, e, feats, "now", seed, y, None)
    q = pd.read_parquet(r16.OUT / f"f_{seed}_{y}.parquet")
    z = x.merge(q, on=KEYS)
    print({"trees": n, "rows": len(x), "matched": len(z), "max_diff": float((z.f_x - z.f_y).abs().max())})


# ---------- 判定 ----------
def with_arms(f: pd.DataFrame, arms: tuple[str, ...]) -> pd.DataFrame:
    f = f.set_index(KEYS)
    y = f.index.get_level_values(0).str[:4].astype(int)
    for a in arms:
        parts = [pd.concat([pd.read_parquet(OUT / a / f"f_{s}_{k}.parquet") for k in YEARS]).set_index(KEYS).f for s in Y.SEEDS]
        f[a] = sum(p.reindex(f.index) for p in parts) / len(parts)
        if f.loc[y >= Y.FIRST, a].isna().any():
            raise SystemExit("ROWS_DIFFER:" + a)
        f[a] = f[a].fillna(f.tree)  # 2003 年より前は判定に使わない
    return f.reset_index()


def load(arms: tuple[str, ...]) -> Y.Yardstick:
    """審判には、今のまとめ(tree)と比べる案に加えて、第 16 回の審判が使った情報を全部入れる。"""
    f = Y.with_text(r16.trees(Y.with_text(Y.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    return Y.Yardstick(with_arms(f, arms), ("base", *Y.ARMS, "bundle", *arms), base="tree")


def judge(arms: tuple[str, ...], shown: tuple[str, ...], z: float) -> dict:
    y = load(arms)
    full = y.judge(y.y)
    d = y.d.assign(f_old=y.d.tree)
    rep = {"bets": y.n, "now": Y.level(y, "tree", full[0]), "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True)), "arms": {}}
    for a in shown:
        r = Y.compare(y, a, "tree", z, full)
        acc = R.accuracy(d.assign(f_new=y.d[a]), Y.DEV)
        rep["arms"][a] = {"name": NAMES.get(a, a), **r, "pass": all(r["conditions"].values()), "level": Y.level(y, a, full[0]),
                          "accuracy_diff": acc["diff"], "accuracy_ci95": acc["ci95"], "accuracy_years_negative": acc["years_negative"]}
    rep["pass"] = [a for a in shown if rep["arms"][a]["pass"]]
    return rep, y, full


def singles() -> None:
    target = R.once("r17-singles.json")
    R.dump(target, judge(SINGLES, SINGLES, 2.394)[0])  # 3 つ同時に見るので 98.3% の幅


def combo() -> None:
    """直近の年と木の形が両方合格したときだけ。形は合格した中で物差しの差が大きいほう。"""
    s = json.loads((Y.ROOT / "docs/roi-loop-20261211/r17-singles.json").read_text())
    shapes = [a for a in ("small", "large") if a in s["pass"]]
    if "latest" not in s["pass"] or not shapes:
        raise SystemExit("NO_COMBO")
    best = max(shapes, key=lambda a: s["arms"][a]["yard"])
    new = "latest_" + best
    target = R.once("r17-combo.json")
    rep, y, full = judge((*SINGLES, new), (new,), 1.96)
    one_ = max(s["pass"], key=lambda a: s["arms"][a]["yard"])
    v = y.value(*full, new, one_)
    rep["vs_best_single"] = {"single": one_, **v}
    rep["choose"] = new if rep["arms"][new]["pass"] and v["diff"] > 0 else one_
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fit":
        fit(a[1], [int(s) for s in a[2:]] or list(Y.SEEDS))
    elif a[0] == "same":
        same(int(a[1]), int(a[2]))
    elif a[0] == "simulate":
        ready = load(SINGLES)
        Y.OUT, Y.load = OUT, lambda: ready
        Y.simulate(a[1], int(a[2]), int(a[3]))
    elif a[0] == "singles":
        singles()
    elif a[0] == "combo":
        combo()
