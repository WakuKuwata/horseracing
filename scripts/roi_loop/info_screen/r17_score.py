"""第 17 回の採点: 2019-01-01〜2026-11-08 で 1 回だけ(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r17_score.py same SEED YEAR   # 今の決め方で作り直し、第 16 回の値と一致するか
  training/.venv/bin/python scripts/roi_loop/info_screen/r17_score.py fit SEED …       # 直近の年も学ぶ形で 2019〜2026 年を学び直す
  live/.venv/bin/python scripts/roi_loop/info_screen/r17_score.py text                  # その上の文章の点数(〜2026 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/r17_score.py check                 # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r17_score.py score                 # 1 回だけ

決まりは docs/roi-loop-20261211/r17-prereg.json と r17-addendum-2.json。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import r16_score as S
import r17

Y, R, KEYS = r17.Y, r17.R, r17.KEYS
r17.YEARS = range(Y.FIRST, Y.LAST + 1)  # r16_score が LAST = 2026・DEV = 採点の年にしている
ALPHA = 0.05 / 306
ARMS = ("base", "A", "YX", "flow", "text", "tree", "latest", "final")


def text() -> None:
    f = r17.with_arms(r17.r16.trees(S.corrections()), ("latest",))
    keep, Y.OUT = Y.OUT, r17.OUT
    Y.text_scores(f[[*KEYS, "latest"]].rename(columns={"latest": "f_old"}), "text_latest")
    Y.OUT = keep


def ready() -> tuple[pd.DataFrame, Y.Yardstick]:
    f = Y.with_text(r17.r16.trees(Y.with_text(S.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    f = r17.with_arms(f, ("latest",))
    keep, Y.OUT = Y.OUT, r17.OUT
    f = Y.with_text(f, "latest", "text_latest", "final")
    Y.OUT = keep
    return f, Y.Yardstick(f, ARMS, base="bundle")


def check() -> None:
    f, y = ready()
    old = pd.read_parquet(r17.OUT / "text_latest/score_2018.parquet").set_index(KEYS).s
    new = pd.read_parquet(r17.OUT / "text_latest/score_2026.parquet").set_index(KEYS).s.reindex(old.index)
    print({"rows": len(f), "bets_bundle": y.n, "ev_100": {c: int(m.sum()) for c, m in y.line.items()}, "years": sorted(set(y.year[y.dev].tolist())),
           "last_day": str(y.d.race_date.max().date()), "text_2018_same": float(np.abs(old - new).max()), "rounds": r17.rounds("now")})


def score() -> None:
    target = R.once("r17.json")
    f, y = ready()
    full = y.judge(y.y)
    main = Y.compare(y, "final", "bundle", 1.96, full)
    r = R.roi(R.panel(Y.LAST), f[[*KEYS, "bundle", "final"]].rename(columns={"bundle": "f_old", "final": "f_new"}), Y.DEV, ALPHA)
    n = r["new"]
    rep = {"bets_same_count": y.n, "final_vs_bundle": main, "roi_ev_100_final_vs_bundle": r,
           "conditions": {"1_yard_lower_positive": main["conditions"]["1_yard_lower_positive"], "2_lower_ge_090": n["lower"] >= 0.90,
                          "3_bets_300_hits_30": n["bets"] >= 300 and n["hits"] >= 30, "4_paid_not_contradicting": main["conditions"]["2_paid_not_contradicting"]}}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    # ここから下は記述だけ
    p, m = full[0], y.year[y.dev]
    rep["described"] = {"level": {c: Y.level(y, c, p) for c in ("base", "flow", "bundle", "final")}, "vs_now": Y.compare(y, "final", "base", 1.96, full),
                        "trees_only": Y.compare(y, "latest", "tree", 1.96, full),
                        "accuracy_vs_bundle": R.accuracy(y.d.assign(f_old=y.d.bundle, f_new=y.d.final), Y.DEV),
                        "judge_weights_2026": dict(zip(y.x_cols, np.round(full[1][2026], 3).tolist(), strict=True)),
                        "by_year_same_count_yard_paid": {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (m == k)].mean()), 3), round(float(y.pay[y.pick[c] & (m == k)].mean()), 3)]
                                                                  for c in ("base", "flow", "bundle", "final")} for k in Y.DEV}}
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "same":
        r17.same(int(a[1]), int(a[2]))
    elif a[0] == "fit":
        r17.fit("latest", [int(s) for s in a[1:]])  # 2003〜2018 年は済んだファイルがあるので飛ばす
    else:
        {"text": text, "check": check, "score": score}[a[0]]()
