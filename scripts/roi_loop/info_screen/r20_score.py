"""第 20 回の採点: 前日と 10 時の単勝を、2019-01-01〜2026-11-08 で 1 回だけ(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r20_score.py same SEED YEAR       # 列を足さずに作り直し、今の補正と一致するか
  training/.venv/bin/python scripts/roi_loop/info_screen/r20_score.py fit SEED …           # 2019〜2026 年を学ぶ(済んだ年は飛ばす)
  live/.venv/bin/python scripts/roi_loop/info_screen/r20_score.py text | learn              # 文章の点数・過去走の点数
  live/.venv/bin/python scripts/roi_loop/info_screen/r20_score.py check                    # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r20_score.py simulate TP WORLD N0 N1  # 正解のわかる模擬
  live/.venv/bin/python scripts/roi_loop/info_screen/r20_score.py score                    # 1 回だけ

決まりは docs/roi-loop-20261211/r20-prereg.json と r20-addendum-2.json。作り方は開発と同じ(r20.py)。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import r18_score as S  # LAST = 2026・DEV = 採点の年にする(r20 より先に読む)
import r20
from scipy.stats import chi2

Y, R, KEYS, WK, B = r20.Y, r20.R, r20.KEYS, r20.WK, r20.R.B
r20.NOW = R.WP / "r7/all/f_nw"  # 2001〜2026 年(2018 年までは開発で使った値と同じ)
if S.Y is not Y or Y.LAST != 2026:
    raise SystemExit("ORDER")
if sys.argv[1:2] not in (["fit"], ["same"]):
    import r19_score  # noqa: F401  馬体重ありの組み立て(r19.final)を採点の年まで延ばす
ALPHA, Z, LEAK_LINE = 0.05 / 420 / 2, 2.241, 1e-6
B.BOOT = 100000  # α が小さいので、裾に届く回数にする


def new_columns() -> pd.DataFrame:
    """2019 年以降でまだ検査していない列(過去走の流れ 18・調教分析 16)。"""
    import r11
    srb = R.srb
    x = pd.read_parquet(srb.OUT / "features.parquet")
    x = x[x.race_id.str[:4].astype(int) >= Y.DEV[0]].reset_index(drop=True)
    h = pd.read_parquet(R.WP / "panel.parquet", columns=[*KEYS, "horse_number", "race_date"], filters=[("year", ">=", Y.DEV[0])])
    x = x.merge(h, on=KEYS, how="inner", validate="one_to_one")
    xa, yx = r11.S.extra("YX", x)
    return pd.concat([x[[*KEYS, *srb.COLS]].reset_index(drop=True), xa[yx].reset_index(drop=True)], axis=1)


def leaks(d: pd.DataFrame, x: pd.DataFrame) -> list[dict]:
    """leak_scan.py と同じ検査を、採点の年にだけ行う。"""
    d = d[d.year.isin(list(Y.DEV))]
    q, cols = np.exp(d.lq), [c for c in x.columns if c not in KEYS]
    v0 = d[KEYS].merge(x, on=KEYS, how="left", validate="one_to_one")
    b0 = pd.DataFrame({"y": d.year.to_numpy(), "r": (d.y - q).to_numpy(), "s": (q * (1 - q)).to_numpy()})
    out = []
    for c in cols:
        v = v0[c].astype(float)
        b = v if v.nunique() <= 20 else pd.qcut(v, 12, duplicates="drop", labels=False)
        g = b0.assign(b=b.fillna(-1)).groupby(["y", "b"])[["r", "s"]].sum()
        g = g[g.s > 5]
        z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
        out += [{"col": c, "year": int(k), "ratio": round(float(w["sum"] / w["size"]), 2), "p": float(chi2.sf(w["sum"], w["size"]))} for k, w in z.iterrows()]
    return sorted(out, key=lambda r: r["p"])


def buys(y: r20.Timed, c: str) -> pd.DataFrame:
    return y.d.loc[y.dev, [*WK, "year"]][y.line[c]]


def check() -> None:
    f, info = r20.ready()
    x = new_columns()
    old = json.loads((Y.ROOT / "docs/roi-loop-20261211/r20-dev.json").read_text())["weights"]
    a, b = (pd.read_parquet(r20.OUT / f"text/score_{k}.parquet").set_index(KEYS).s for k in (2018, 2026))
    print({"rows": len(f), "nan": int(f[["now", "both", "final", "deep"]].isna().sum().sum()), "weights_to_2018_same": all({**info[int(k)]} == v for k, v in old.items()),
           "text_2018_same": float(np.abs(a - b.reindex(a.index)).max()), "weights_2026": info[Y.LAST]}, flush=True)
    for tp in r20.TPS:
        y = r20.Timed(f, tp)
        keys = list(y.d.loc[y.dev, WK].itertuples(index=False, name=None))
        inside = {(r, int(n)) for r, n in keys}
        mine = {(r, int(n)) for (r, n), on in zip(keys, y.line["deep"], strict=True) if on}
        print({"tp": tp, "races": y.races, "without_f": y.dropped, "bets_now": y.n, "bets_new": len(mine), "same_by_hand": mine == r20.by_hand(f, tp, "deep") & inside,
               "last_day": str(y.d.race_date.max().date()), "years": sorted(set(y.year[y.dev].tolist()))}, flush=True)
    z = y.d.lq.to_numpy() + np.random.default_rng(20).gumbel(size=len(y.d))
    won = (z == pd.Series(z).groupby(y.d.race_id.to_numpy()).transform("max").to_numpy()).astype(float)
    print("列", len(x.columns) - 2, "引き直した勝ち馬での検査の上位", leaks(y.d.assign(y=won), x)[:2])


def reference_buys(f: pd.DataFrame) -> dict:
    """前日の参考の買い(211 の決め方)を、今と新しい補正で並べる(合否に使わない)。"""
    B.R.configure()
    B._configure(R.WP / "r7/all")
    B.D.panel = lambda: R.panel(Y.LAST)
    x = B.R.frame().merge(f[[*KEYS, "now", "deep"]], on=KEYS, how="left", validate="one_to_one")
    x = x[x[["now", "deep"]].notna().all(axis=1).groupby(x.race_id).transform("all")].reset_index(drop=True)
    h, bets = R.panel(Y.LAST), {}
    for c in ("now", "deep"):
        b = B.prev_bets(B.R.base_all(x.drop(columns=["now", "deep"]).assign(f=x[c]), Y.LAST))
        bets[c] = B.settle(b[b.year.isin(list(Y.DEV))], h)
    return B.summary(bets["deep"], bets["now"], 0.05)


def one(f: pd.DataFrame, tp: str, leak: float) -> dict:
    y = r20.Timed(f, tp)
    full, h = y.judge(y.y), R.panel(Y.LAST)
    main = Y.compare(y, "deep", "now", Z, full)
    r = B.summary(B.settle(buys(y, "deep"), h), B.settle(buys(y, "now"), h), ALPHA)
    n = r["new"]
    rep = {"name": r20.TPS[tp], "races": y.races, "races_without_f": y.dropped, "bets_same_count": y.n, "deep_vs_now": main, "roi_ev_100": r,
           "conditions": {"1_yard_lower_positive": main["conditions"]["1_yard_lower_positive"], "2_lower_ge_090": n["lower"] >= 0.90,
                          "3_bets_300_hits_30": n["bets"] >= 300 and n["hits"] >= 30, "4_paid_not_contradicting": main["conditions"]["2_paid_not_contradicting"],
                          "5_no_hindsight_column": leak >= LEAK_LINE}}
    rep["verdict"] = "REPLACE" if all(rep["conditions"].values()) else "NONE"
    # ここから下は記述だけ
    p, m = full[0], y.year[y.dev]
    d = y.d.assign(f_old=y.d.now, f_new=y.d.deep)
    rep["described"] = {"level": {c: Y.level(y, c, p) for c in ("now", "both", "final", "deep")}, "accuracy": R.accuracy(d, Y.DEV),
                        "accuracy_2024_2026": R.accuracy(d, [k for k in Y.DEV if k >= 2024]),
                        "judge_weights_2026": dict(zip(y.x_cols, np.round(full[1][2026], 3).tolist(), strict=True)),
                        "by_year_ev100_bets_yard_paid": {int(k): {c: [int((y.line[c] & (m == k)).sum()), round(float((p * y.odds)[y.line[c] & (m == k)].mean()), 4), round(float(y.pay[y.line[c] & (m == k)].mean()), 4)]
                                                                  for c in ("now", "deep")} for k in Y.DEV}}
    return rep


def score() -> None:
    target = R.once("r20.json")
    f, info = r20.ready()
    leak = leaks(r20.Timed(f, "prev").d, new_columns())
    rep = {"alpha": ALPHA, "leak_top": leak[:8], "arms": {tp: one(f, tp, leak[0]["p"]) for tp in r20.TPS}, "weights": info}
    rep["verdict"] = {tp: v["verdict"] for tp, v in rep["arms"].items()}
    R.dump(target, rep)


def reference() -> None:
    target = R.once("r20-reference-211.json")
    if not (R.DOC / "r20.json").exists():
        raise SystemExit("SCORE_FIRST")
    R.dump(target, reference_buys(r20.ready()[0]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "same":
        r20.same(int(a[1]), int(a[2]))
    elif a[0] == "fit":
        r20.fit([int(s) for s in a[1:]])
    elif a[0] == "simulate":
        kept = r20.Timed(r20.ready()[0], a[1])
        Y.OUT, Y.load = r20.OUT / f"score/{a[1]}", lambda: kept
        Y.simulate(a[2], int(a[3]), int(a[4]))
    else:
        {"text": r20.text, "learn": r20.learn, "check": check, "score": score, "reference": reference}[a[0]]()
