"""第 18 回の点検(説明だけ・合否には使わない・2010〜2018 年)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r18_why.py text    # 合格した案の上で文章の点数を作る
  live/.venv/bin/python scripts/roi_loop/info_screen/r18_why.py why     # 文章まで足した最終の形・年ごと・期待値の帯ごと
"""
from __future__ import annotations

import sys

import r18

r17 = r18.r17  # 出力先は r18 に替わっている
Y, R, KEYS = r18.Y, r18.R, r18.KEYS


def text() -> None:
    f = r17.with_arms(r17.r16.trees(Y.corrections()), ("both",))
    keep, Y.OUT = Y.OUT, r18.OUT
    Y.text_scores(f[[*KEYS, "both"]].rename(columns={"both": "f_old"}), "text_both")
    Y.OUT = keep


def why() -> None:
    target = R.once("r18-why.json")
    f = Y.with_text(r17.r16.trees(Y.with_text(Y.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    f = r17.with_arms(f, r18.ARMS)
    keep, Y.OUT = Y.OUT, r18.OUT
    f = Y.with_text(f, "both", "text_both", "final")
    Y.OUT = keep
    y = Y.Yardstick(f, ("base", *Y.ARMS, "tree", *r18.ARMS, "final"), base="bundle")
    full = y.judge(y.y)
    p, yr = full[0], y.year[y.dev]
    rep = {"final_vs_bundle": Y.compare(y, "final", "bundle", 1.96, full), "level": {c: Y.level(y, c, p) for c in ("bundle", "final")},
           "accuracy": {k: v for k, v in R.accuracy(y.d.assign(f_old=y.d.bundle, f_new=y.d.final), Y.DEV).items() if k in ("diff", "ci95", "years_negative")},
           "by_year": {int(k): {c: {"bets": int((y.pick[c] & (yr == k)).sum()), "yard": round(float((p * y.odds)[y.pick[c] & (yr == k)].mean()), 4),
                                    "paid": round(float(y.pay[y.pick[c] & (yr == k)].mean()), 4)} for c in ("bundle", "final")} for k in Y.DEV},
           "picks": {n: {"bets": int(m.sum()), "yard": float((p * y.odds)[m].mean()), "paid": float(y.pay[m].mean())} for n, m in
                     {"common": y.pick["bundle"] & y.pick["final"], "only_now": y.pick["bundle"] & ~y.pick["final"], "only_final": y.pick["final"] & ~y.pick["bundle"]}.items()}}
    R.dump(target, rep)


if __name__ == "__main__":
    {"text": text, "why": why}[sys.argv[1]]()
