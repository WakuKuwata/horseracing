"""第 19 回の採点: 2019-01-01〜2026-11-08 で 1 回だけ(2026-12-23)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r19_score.py learn                # 2019〜2026 年の点数(年ごとに、それより前の年だけ)
  live/.venv/bin/python scripts/roi_loop/info_screen/r19_score.py check                # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r19_score.py simulate WORLD N0 N1  # 正解のわかる模擬
  live/.venv/bin/python scripts/roi_loop/info_screen/r19_score.py score                # 1 回だけ

決まりは docs/roi-loop-20261211/r19-prereg.json と r19-addendum-1.json。点数の作り方は開発と同じ(r19.py)。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import r18_score as S  # LAST = 2026・DEV = 採点の年にする
import r19
from scipy.stats import chi2

r17, r18, Y, R, KEYS = S.r17, S.r18, S.Y, S.R, S.KEYS
ALPHA, LEAK_LINE = 0.05 / 380, 1e-6
JUDGE = ("base", "A", "YX", "flow", "text", "tree", "both", "bundle", *r19.ARMS)


def final() -> pd.DataFrame:
    return S.ready()[0]


r19.final = final


def ready() -> tuple[pd.DataFrame, Y.Yardstick, dict]:
    f, info = r19.arms(final())
    return f, Y.Yardstick(f, JUDGE, base="final"), info


def leaks(won: np.ndarray | None = None) -> list[dict]:
    """r19.scan と同じ検査を、採点の年にだけ行う。"""
    d, at, _ = r19.material()
    m = d.year.isin(list(Y.DEV)).to_numpy()
    d, p, n = d[m].reset_index(drop=True), r19.Pairs(at[m]), r19.M
    q = np.exp(d.lq)
    y = d.y if won is None else pd.Series(won)
    b0 = pd.DataFrame({"y": d.year, "r": (y - q).to_numpy(), "s": (q * (1 - q)).to_numpy()})
    has = np.flatnonzero(np.diff(p.ptr))
    newest, every = np.full((p.n, n), np.nan), np.full((p.n, n), np.nan)
    newest[has] = p.x[p.ptr[has]]
    with np.errstate(invalid="ignore"):
        every[has] = np.add.reduceat(p.filled, p.ptr[has]) / np.add.reduceat(p.known, p.ptr[has])
    out = []
    for name, v in (("前走", newest), ("平均", every)):
        for i, c in enumerate(r19.D.ITEMS):
            b = pd.qcut(pd.Series(v[:, i]), 12, duplicates="drop", labels=False)
            g = b0.assign(b=b.fillna(-1)).groupby(["y", "b"])[["r", "s"]].sum()
            g = g[g.s > 5]
            z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
            out += [{"col": f"{c}({name})", "year": int(k), "ratio": round(float(w["sum"] / w["size"]), 2), "p": float(chi2.sf(w["sum"], w["size"]))} for k, w in z.iterrows()]
    return sorted(out, key=lambda r: r["p"])


def check() -> None:
    f, y, info = ready()
    print({"rows": len(f), "bets_final": y.n, "ev_100": {c: int(m.sum()) for c, m in y.line.items()}, "years": sorted(set(y.year[y.dev].tolist())), "last_day": str(y.d.race_date.max().date())})
    print({k: v for k, v in info.items() if k <= 2019})  # 2018 年までは開発の記録と同じはず
    d, _, _ = r19.material()
    d = d[d.year.isin(list(Y.DEV))]
    z = d.lq.to_numpy() + np.random.default_rng(19).gumbel(size=len(d))
    won = (z == pd.Series(z).groupby(d.race_id.to_numpy()).transform("max").to_numpy()).astype(float)
    print("引き直した勝ち馬での検査の上位", leaks(won)[:2])


def score() -> None:
    target = R.once("r19.json")
    f, y, info = ready()
    full = y.judge(y.y)
    main = Y.compare(y, "deep", "final", 1.96, full)
    r = R.roi(R.panel(Y.LAST), f[[*KEYS, "final", "deep"]].rename(columns={"final": "f_old", "deep": "f_new"}), Y.DEV, ALPHA)
    n, leak = r["new"], leaks()
    rep = {"bets_same_count": y.n, "deep_vs_final": main, "roi_ev_100_deep_vs_final": r, "leak_top": leak[:8],
           "conditions": {"1_yard_lower_positive": main["conditions"]["1_yard_lower_positive"], "2_lower_ge_090": n["lower"] >= 0.90,
                          "3_bets_300_hits_30": n["bets"] >= 300 and n["hits"] >= 30, "4_paid_not_contradicting": main["conditions"]["2_paid_not_contradicting"],
                          "5_no_hindsight_item": leak[0]["p"] >= LEAK_LINE}}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    # ここから下は記述だけ
    p, m = full[0], y.year[y.dev]
    acc = lambda a, b, years=Y.DEV: R.accuracy(y.d.assign(f_old=y.d[b], f_new=y.d[a]), years)  # noqa: E731
    late = [k for k in Y.DEV if k >= 2024]
    ev = {c: {int(k): [int((y.line[c] & (m == k)).sum()), round(float(y.pay[y.line[c] & (m == k)].mean()), 3)] for k in Y.DEV} for c in ("base", "bundle", "final", "deep")}
    rep["described"] = {"weights": info, "level": {c: Y.level(y, c, p) for c in ("base", "bundle", "final", "pool", "deep")},
                        "vs_bundle": Y.compare(y, "deep", "bundle", 1.96, full), "vs_now": Y.compare(y, "deep", "base", 1.96, full), "pool_vs_final": Y.compare(y, "pool", "final", 1.96, full),
                        "accuracy": acc("deep", "final"), "accuracy_pool": acc("pool", "final"), "accuracy_2024_2026": acc("deep", "final", late),
                        "judge_weights_2026": dict(zip(y.x_cols, np.round(full[1][2026], 3).tolist(), strict=True)), "ev_100_by_year_bets_paid": ev,
                        "by_year_same_count_yard_paid": {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (m == k)].mean()), 3), round(float(y.pay[y.pick[c] & (m == k)].mean()), 3)]
                                                                  for c in ("bundle", "final", "deep")} for k in Y.DEV}}
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "learn":
        r19.learn(range(r19.START, Y.LAST + 1))  # 済んだ年は飛ばす(計算を始める場所だけ引き継ぐ)
    elif a[0] == "simulate":
        kept = ready()[1]
        Y.OUT, Y.load = r19.OUT / "score", lambda: kept
        Y.simulate(a[1], int(a[2]), int(a[3]))
    else:
        {"check": check, "score": score}[a[0]]()
