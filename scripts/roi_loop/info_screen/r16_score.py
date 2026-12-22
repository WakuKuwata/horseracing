"""第 16 回の採点: 2019-01-01〜2026-11-08 で 1 回だけ(2026-12-22)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r16_score.py text base | bundle   # 文章の点数(〜2026 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/r16_score.py check                # 結果を使わない確認(行の対応・買い目の数・YX の列の入り方)
  live/.venv/bin/python scripts/roi_loop/info_screen/r16_score.py score                # 1 回だけ

決まりは docs/roi-loop-20261211/r16-prereg.json と r16-addendum-1.json。開発との違いは審判の入力だけ:
調教 C・馬場 K・回数 E を 1 つずつ足した補正は 2018 年までしか無いので、3 つをまとめて足した補正 A(第 10 回・2026 年まである)を使う。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import r16
import yardstick as Y

R, KEYS = Y.R, Y.KEYS
Y.LAST, Y.DEV = 2026, R.SCORE
ALPHA = 0.05 / 272
ARMS = ("A", "YX", "flow", "text", "bundle")
SOURCE = {"A": Y.INFO / "rebuild/tyb/f_nw", "YX": Y.INFO / "r11/tyb/f_nw"}


def corrections() -> pd.DataFrame:
    f = R.both_f(Y.LAST).rename(columns={"f_old": "base", "f_new": "flow"}).set_index(KEYS)
    for k, p in SOURCE.items():
        parts = [pd.read_parquet(p / f"f_{s}.parquet").set_index(KEYS).f for s in Y.SEEDS]
        f[k] = sum(x.reindex(f.index) for x in parts) / len(parts)
        if f[k].isna().any():
            raise SystemExit("ROWS_DIFFER:" + k)
    return f.reset_index()


def text(name: str) -> None:
    f, col = (corrections(), "base") if name == "base" else (r16.trees(corrections()), "tree")
    Y.text_scores(f[[*KEYS, col]].rename(columns={col: "f_old"}), "text_" + name)


def ready() -> tuple[pd.DataFrame, Y.Yardstick]:
    f = Y.with_text(r16.trees(Y.with_text(corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    return f, Y.Yardstick(f, ARMS)


def check() -> None:
    f, y = ready()
    old = pd.read_parquet(Y.OUT / "text_bundle/score_2018.parquet").set_index(KEYS).s
    new = pd.read_parquet(Y.OUT / "text_bundle/score_2026.parquet").set_index(KEYS).s.reindex(old.index)
    print({"rows": len(f), "bets_now": y.n, "ev_100": {c: int(m.sum()) for c, m in y.line.items()}, "score_years": sorted(set(y.year[y.dev].tolist())),
           "last_day": str(y.d.race_date.max().date()), "text_2018_same": float(np.abs(old - new).max())})


def score() -> None:
    target = R.once("r16.json")
    f, y = ready()
    full = y.judge(y.y)
    main = Y.compare(y, "bundle", "flow", 1.96, full)
    h = R.panel(Y.LAST)
    r = R.roi(h, f[[*KEYS, "flow", "bundle"]].rename(columns={"flow": "f_old", "bundle": "f_new"}), Y.DEV, ALPHA)
    n = r["new"]
    rep = {"bets_same_count": y.n, "bundle_vs_flow": main, "bundle_vs_now": Y.compare(y, "bundle", "base", 1.96, full),
           "roi_ev_100_bundle_vs_flow": r,
           "conditions": {"1_yard_lower_positive": main["conditions"]["1_yard_lower_positive"], "2_lower_ge_090": n["lower"] >= 0.90,
                          "3_bets_300_hits_30": n["bets"] >= 300 and n["hits"] >= 30, "4_paid_not_contradicting": main["conditions"]["2_paid_not_contradicting"]}}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    # ここから下は記述だけ
    rep["described"] = {"vs_now": {a: Y.compare(y, a, "base", 1.96, full) for a in ("YX", "flow", "text")},
                        "level": {c: Y.level(y, c, full[0]) for c in ("base", "flow", "bundle")},
                        "accuracy_vs_flow": R.accuracy(y.d.assign(f_old=y.d.flow, f_new=y.d.bundle), Y.DEV),
                        "judge_weights_2026": dict(zip(y.x_cols, np.round(full[1][2026], 3).tolist(), strict=True))}
    p, m = full[0], y.year[y.dev]
    rep["described"]["by_year_same_count_yard_paid"] = {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (m == k)].mean()), 3), round(float(y.pay[y.pick[c] & (m == k)].mean()), 3)]
                                                                 for c in ("base", "flow", "bundle")} for k in Y.DEV}
    R.dump(target, rep)


if __name__ == "__main__":
    {"text": lambda: text(sys.argv[2]), "check": check, "score": score}[sys.argv[1]]()
