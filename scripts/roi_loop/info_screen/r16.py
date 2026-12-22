"""第 16 回: 物差しで合格した 3 つ(調教分析の指数 YX・過去走の流れ・過去走の文章)を 1 つの補正にまとめる(2026-12-22)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r16.py fit SEED FROM TO   # 今の列 + YX 16 列 + 流れ 18 列で毎年学び直し
  live/.venv/bin/python scripts/roi_loop/info_screen/r16.py text                    # まとめた補正の上で文章の点数を作る(〜2018 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/r16.py dev                     # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r16-prereg.json。作り方は第 14 回と同じで、足す列だけが違う。
YX の列は第 11 回の作り(2019 年以降は、前日 23:00 以降に作られたファイルの日とファイルの無い日を空にする)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yardstick as Y

R, KEYS = Y.R, Y.KEYS
OUT = Y.OUT / "bundle"


def fit(seed: int, a: int, b: int) -> None:
    E, N, srb = R.E, R.N, R.srb
    import r11
    E.OUT = R.WP / "r7"
    N.PARAMS.update(seed=seed, num_threads=3)
    h, e, feats = E.tables(True)
    x = pd.read_parquet(srb.OUT / "features.parquet")
    n = len(h)
    if not np.array_equal(x.race_id.to_numpy()[:n], h.race_id.to_numpy()) or not np.array_equal(x.horse_id.to_numpy()[:n], h.horse_id.to_numpy()):
        raise SystemExit("ROWS_DIFFER")
    xh, yx = r11.S.extra("YX", h)
    xe, _ = r11.S.extra("YX", e)
    h = pd.concat([h.reset_index(drop=True), x[srb.COLS].iloc[:n].reset_index(drop=True), xh[yx].reset_index(drop=True)], axis=1)
    e = pd.concat([e.reset_index(drop=True), xe[yx].reset_index(drop=True)], axis=1).merge(x, on=KEYS, how="left", validate="one_to_one")
    new = srb.COLS + yx
    feats = feats + new
    OUT.mkdir(parents=True, exist_ok=True)
    d = h.race_date
    for y in range(a, b + 1):
        s, v0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        bst = N.fit_win(h, feats, (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy())
        rows = [p[[*KEYS, "horse_number"]].assign(f=bst.predict(p[feats].astype(float), raw_score=True, num_iteration=bst.best_iteration))
                for p in (h[(d >= s) & (d <= t1)], e[e.race_date.dt.year == y]) if len(p)]
        gain = pd.Series(bst.feature_importance("gain", iteration=bst.best_iteration), feats)
        pd.concat(rows, ignore_index=True).to_parquet(OUT / f"f_{seed}_{y}.parquet", index=False)
        print(json.dumps({"seed": seed, "year": y, "trees": bst.best_iteration, "new_cols": len(new), "gain_flow": round(float(gain[srb.COLS].sum() / gain.sum()), 4),
                          "gain_yx": round(float(gain[yx].sum() / gain.sum()), 4)}), flush=True)


def trees(f: pd.DataFrame) -> pd.DataFrame:
    """f に列 tree(まとめて学び直した補正・5 本の平均)を足す。"""
    f = f.set_index(KEYS)
    parts = [pd.concat([pd.read_parquet(OUT / f"f_{s}_{y}.parquet") for y in range(2001, Y.LAST + 1)]).set_index(KEYS).f for s in Y.SEEDS]
    f["tree"] = sum(p.reindex(f.index) for p in parts) / len(parts)
    if f.tree.isna().any() or any(len(p) != len(f) for p in parts):
        raise SystemExit("ROWS_DIFFER:tree")
    return f.reset_index()


def dev() -> None:
    target = R.once("r16-dev.json")
    f = Y.with_text(trees(Y.with_text(Y.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    y = Y.Yardstick(f, (*Y.ARMS, "bundle"))
    full = y.judge(y.y)
    main = Y.compare(y, "bundle", "flow", 1.96, full)
    rep = {"bets": y.n, "bundle_vs_flow": main, "bundle_vs_now": Y.compare(y, "bundle", "base", 1.96, full),
           "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True)),
           "level": {c: Y.level(y, c, full[0]) for c in ("base", "flow", "bundle")},
           "accuracy_vs_flow": R.accuracy(y.d.assign(f_old=y.d.flow, f_new=y.d.bundle), Y.DEV)}
    rep["go"] = all(main["conditions"].values())
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fit":
        fit(*map(int, a[1:4]))
    elif a[0] == "text":
        Y.text_scores(trees(Y.corrections())[[*KEYS, "tree"]].rename(columns={"tree": "f_old"}), "text_bundle")
    else:
        dev()
