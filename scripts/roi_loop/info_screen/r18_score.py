"""第 18 回の採点: 2019-01-01〜2026-11-08 で 1 回だけ(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r18_score.py same SEED YEAR   # 列を足さずに作り直し、第 16 回の値と一致するか
  training/.venv/bin/python scripts/roi_loop/info_screen/r18_score.py fit SEED …       # 両方を足した形で 2019〜2026 年を学ぶ
  live/.venv/bin/python scripts/roi_loop/info_screen/r18_score.py text                  # その上の文章の点数(〜2026 年)
  live/.venv/bin/python scripts/roi_loop/info_screen/r18_score.py check                 # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r18_score.py score                 # 1 回だけ

決まりは docs/roi-loop-20261211/r18-prereg.json・r18-addendum-1.json・r18-addendum-2.json。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import r16_score as S
import r18
from scipy.stats import chi2

r17, C, Y, R, KEYS = r18.r17, r18.cond, r18.Y, r18.R, r18.KEYS
r17.YEARS = range(Y.FIRST, Y.LAST + 1)  # r16_score が LAST = 2026・DEV = 採点の年にしている
ALPHA = 0.05 / 342
LEAK_LINE = 1e-6
ARMS = ("base", "A", "YX", "flow", "text", "tree", "both", "final")


def text() -> None:
    f = r17.with_arms(r17.r16.trees(S.corrections()), ("both",))
    keep, Y.OUT = Y.OUT, r18.OUT
    Y.text_scores(f[[*KEYS, "both"]].rename(columns={"both": "f_old"}), "text_both")
    Y.OUT = keep


def ready() -> tuple[pd.DataFrame, Y.Yardstick]:
    f = Y.with_text(r17.r16.trees(Y.with_text(S.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
    f = r17.with_arms(f, ("both",))
    keep, Y.OUT = Y.OUT, r18.OUT
    f = Y.with_text(f, "both", "text_both", "final")
    Y.OUT = keep
    return f, Y.Yardstick(f, ARMS, base="bundle")


def leaks(d: pd.DataFrame) -> list[dict]:
    """leak_scan.py と同じ検査を、足した列と採点の年にだけ行う。d = 審判の行(出走馬・lq = 確定オッズの見込みの対数)。"""
    d = d[d.year.isin(list(Y.DEV))]
    q = np.exp(d.lq)
    q = q / q.groupby(d.race_id).transform("sum")
    x = d[KEYS].merge(pd.read_parquet(r18.OUT / "features.parquet"), on=KEYS, how="left", validate="one_to_one")
    b0 = pd.DataFrame({"y": d.year.to_numpy(), "r": (d.y - q).to_numpy(), "s": (q * (1 - q)).to_numpy()})
    out = []
    for c in r18.ADD["both"]:
        v = x[c].astype(float)
        b = v if v.nunique() <= 20 else pd.qcut(v, 12, duplicates="drop", labels=False)
        g = b0.assign(b=b.fillna(-1)).groupby(["y", "b"])[["r", "s"]].sum()
        g = g[g.s > 5]
        z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
        out += [{"col": c, "year": int(k), "ratio": float(w["sum"] / w["size"]), "p": float(chi2.sf(w["sum"], w["size"]))} for k, w in z.iterrows()]
    return sorted(out, key=lambda r: r["p"])


def check() -> None:
    f, y = ready()
    old = pd.read_parquet(r18.OUT / "text_both/score_2018.parquet").set_index(KEYS).s
    new = pd.read_parquet(r18.OUT / "text_both/score_2026.parquet").set_index(KEYS).s.reindex(old.index)
    print({"rows": len(f), "bets_bundle": y.n, "ev_100": {c: int(m.sum()) for c, m in y.line.items()}, "years": sorted(set(y.year[y.dev].tolist())),
           "last_day": str(y.d.race_date.max().date()), "text_2018_same": float(np.abs(old - new).max())})
    rng = np.random.default_rng(18)  # 混入の検査が動くこと: 見込みどおりに引き直した勝ち馬なら、線を超える列は無い
    q = np.exp(y.d.lq.to_numpy())
    z = np.log(q) + rng.gumbel(size=len(q))
    won = (z == pd.Series(z).groupby(y.d.race_id.to_numpy()).transform("max").to_numpy()).astype(float)
    print("引き直した勝ち馬での検査の上位", leaks(y.d.assign(y=won))[:2])


def score() -> None:
    target = R.once("r18.json")
    f, y = ready()
    full = y.judge(y.y)
    main = Y.compare(y, "final", "bundle", 1.96, full)
    r = R.roi(R.panel(Y.LAST), f[[*KEYS, "bundle", "final"]].rename(columns={"bundle": "f_old", "final": "f_new"}), Y.DEV, ALPHA)
    n, leak = r["new"], leaks(y.d)
    rep = {"bets_same_count": y.n, "final_vs_bundle": main, "roi_ev_100_final_vs_bundle": r, "leak_top": leak[:8],
           "conditions": {"1_yard_lower_positive": main["conditions"]["1_yard_lower_positive"], "2_lower_ge_090": n["lower"] >= 0.90,
                          "3_bets_300_hits_30": n["bets"] >= 300 and n["hits"] >= 30, "4_paid_not_contradicting": main["conditions"]["2_paid_not_contradicting"],
                          "5_no_hindsight_column": leak[0]["p"] >= LEAK_LINE}}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    # ここから下は記述だけ
    p, m = full[0], y.year[y.dev]
    rep["described"] = {"level": {c: Y.level(y, c, p) for c in ("base", "flow", "bundle", "final")}, "vs_now": Y.compare(y, "final", "base", 1.96, full),
                        "trees_only": Y.compare(y, "both", "tree", 1.96, full),
                        "accuracy_vs_bundle": R.accuracy(y.d.assign(f_old=y.d.bundle, f_new=y.d.final), Y.DEV),
                        "judge_weights_2026": dict(zip(y.x_cols, np.round(full[1][2026], 3).tolist(), strict=True)),
                        "by_year_same_count_yard_paid": {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (m == k)].mean()), 3), round(float(y.pay[y.pick[c] & (m == k)].mean()), 3)]
                                                                  for c in ("base", "flow", "bundle", "final")} for k in Y.DEV}}
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "same":
        r18.same(int(a[1]), int(a[2]))
    elif a[0] == "fit":
        r18.fit("both", [int(s) for s in a[1:]])  # 2003〜2018 年は済んだファイルがあるので飛ばす
    else:
        {"text": text, "check": check, "score": score}[a[0]]()
