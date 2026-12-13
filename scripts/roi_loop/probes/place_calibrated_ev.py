"""複勝のプール間の歪みを、校正した 3 着以内確率と的中時の配当倍率で測り直す(2026-12-11・探索)。

Harville の 3 着以内確率は人気薄で過大(確定で期待値≥1 は平均 250 倍の馬ばかり)なので、
D1(2010〜2018)で 3 着以内確率を実測に合わせ(単勝・複勝下限・頭数のロジスティック)、
的中時の配当 ÷ 下限の算術平均を下限帯ごとに D1 で推定し、期待値 = 確率 × 下限 × 倍率。
D2(2019〜2023-11-08)で帯を確認し、V(既読)は記述だけ。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core as C  # noqa: E402
from place_wide_study import fit_logistic, logit  # noqa: E402

b = pd.read_parquet(C.PANEL / "bias_horse.parquet")
h, _, _ = C.load_panel(timed=True)
x = b.merge(h[["race_id", "horse_id", "race_date", "odds", "odds_t10", "odds_tyb", "place_final_low", "place_t10",
               "place_tyb", "place_payout"]], on=["race_id", "horse_id"])
x["field"] = x.groupby("race_id").horse_id.transform("size")
EDGES = [0, 0.9, 1.0, 1.05, 1.1, 1.2, np.inf]
LOW_EDGES = [1.5, 2, 3, 5, 10, 20]
for t, (wc, pc) in {"final": ("odds", "place_final_low"), "t10": ("odds_t10", "place_t10"), "tyb": ("odds_tyb", "place_tyb")}.items():
    d = x[x[f"w3_{t}"].notna()].copy()
    y = (d.place_payout > 0).to_numpy(float)
    D1 = (d.race_date < "2019-01-01").to_numpy() if t != "tyb" else (d.race_date < "2023-07-01").to_numpy()
    per = np.where(d.race_date <= C.D_END, np.where(D1, "D1", "D2"), np.where(d.race_date >= C.V_START, "V", ""))
    X = np.column_stack([logit(d[f"w3_{t}"].to_numpy()), np.log(d[pc].to_numpy()), np.log(d[wc].to_numpy()), np.log(d.field.to_numpy())])
    _, p = fit_logistic(X, y, D1)
    low = d[pc].to_numpy()
    lb = np.digitize(low, LOW_EDGES)
    ratio = d.place_payout.to_numpy() / 100 / low
    g = pd.Series(ratio[D1 & (y > 0)]).groupby(lb[D1 & (y > 0)]).mean()
    ev = p * low * g.reindex(lb).to_numpy()
    band = pd.cut(ev, EDGES, right=False)
    pay = d.place_payout.fillna(0).to_numpy() / 100
    r = pd.DataFrame({"per": per, "band": band, "pay": pay, "y": y, "p": p}).query("per != ''")
    out = r.groupby(["per", "band"], observed=True).agg(n=("pay", "size"), hits=("y", "sum"), roi=("pay", "mean"), p=("p", "mean"))
    print(f"== {t}  的中時倍率(下限帯・D1): {[round(v, 3) for v in g]}")
    print(out.round(3).to_string())
    # 校正の確認(D2・V の確率帯ごとの実測)
    cb = pd.cut(p, [0, 0.05, 0.1, 0.2, 0.4, 0.6, 1])
    print(pd.DataFrame({"per": per, "cb": cb, "y": y, "p": p}).query("per in ['D2','V']").groupby(["per", "cb"], observed=True)[["p", "y"]].mean().round(3).unstack(0).to_string())
