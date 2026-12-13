"""市場の誤りの補正 f を毎年学び直す(2026-12-11・探索・ラウンド 9 の材料)。

  training/.venv/bin/python scripts/roi_loop/new_info_wf.py
    → artifacts/roi_loop/panel/new_info_f_wf.parquet(race_id, horse_id, f_wf)・docs/roi-loop-20261211/new-info-wf.json

V 年 k(11/09〜翌 11/08)ごとに、学習 = 2010-01-01〜年 k の開始の 1 年前、早期停止 = 年 k の直前 1 年、予測 = 年 k。
年 1 の折りは new_info_f.py の 1 回学習と同じ。年 2・3 は V の前の年を学習・早期停止に使う(その時点で分かっていたデータだけ)。
F0(市場だけの再校正)も同じ折りで学習し、年ごとに 市場・F0・1 回学習の f・毎年の f の対数損失を比べる。
V より前(〜2023-11-08)の行は年 1 の折りの f(ラウンド 8 と同じ・D は楽観)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

OUT = C.ROOT / "docs" / "roi-loop-20261211" / "new-info-wf.json"
NM = ["F1", "F1b", "F2", "F3", "F4"]


def main() -> None:
    h, g = N.load()
    once = pd.read_parquet(C.PANEL / "new_info_f.parquet").rename(columns={"f_nm": "f_once"})
    h = h.merge(once, on=["race_id", "horse_id"], how="left")
    d = h.race_date
    feats = [c for p in NM for c in g[p]]
    h["f_wf"] = np.nan
    h["f0_wf"] = np.nan
    report = {"folds": []}
    starts = [C.V_START + pd.DateOffset(years=k) for k in range(3)]
    for k, s in enumerate(starts):
        e = s + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        v0 = s - pd.DateOffset(years=1)
        tr = (d < v0).to_numpy()
        va = ((d >= v0) & (d < s)).to_numpy()
        pr = ((d >= s) & (d <= min(e, C.V_END))).to_numpy()
        if k == 0:
            pr = pr | (d < s).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        h.loc[pr, "f_wf"] = bst.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
        b0 = N.fit_win(h, g["F0"], tr, va)
        h.loc[pr, "f0_wf"] = b0.predict(h.loc[pr, g["F0"]], raw_score=True, num_iteration=b0.best_iteration)
        imp = pd.Series(bst.feature_importance("gain"), index=feats).sort_values(ascending=False)
        fold = {"year": k + 1, "train_end": str((v0 - pd.Timedelta(days=1)).date()), "valid": [str(v0.date()), str((s - pd.Timedelta(days=1)).date())],
                "predict": [str(s.date()), str(min(e, C.V_END).date())], "rounds": int(bst.best_iteration), "rounds_f0": int(b0.best_iteration),
                "top_gain": {kk: round(float(vv), 1) for kk, vv in imp.head(8).items()}}
        report["folds"].append(fold)
        print(fold, flush=True)

    ev = ((d >= C.V_START) & (d <= C.V_END)).to_numpy() & h.f_once.notna().to_numpy()
    e = h[ev].reset_index(drop=True)
    st = N.race_bounds(e.race_id.to_numpy())
    y = e.y_win.to_numpy()
    lq = e.log_q.to_numpy()
    L = {"market": N.race_loss_win(lq, st, y), "F0_wf": N.race_loss_win(lq + e.f0_wf.to_numpy(), st, y),
         "f_once": N.race_loss_win(lq + e.f_once.to_numpy(), st, y), "f_wf": N.race_loss_win(lq + e.f_wf.to_numpy(), st, y)}
    days = e.race_date.to_numpy()[st]
    vyear = np.searchsorted(np.array(starts, dtype="datetime64[ns]"), days, side="right")
    comp = {}
    for a, b in [("f_once", "market"), ("f_wf", "market"), ("F0_wf", "market"), ("f_wf", "F0_wf"), ("f_wf", "f_once")]:
        m, lo, hi = N.boot(L[a] - L[b], days)
        by = pd.Series(L[a] - L[b]).groupby(vyear).mean()
        comp[f"{a} − {b}"] = {"diff": m, "lo": lo, "hi": hi, "by_v_year": {str(kk): round(float(vv), 5) for kk, vv in by.items()}}
        print(f"{a} − {b}: {m:+.5f} [{lo:+.5f},{hi:+.5f}] V 年別 {comp[f'{a} − {b}']['by_v_year']}", flush=True)
    report["comparisons"] = comp
    report["races"] = int(len(st))
    h[["race_id", "horse_id", "f_wf"]].to_parquet(C.PANEL / "new_info_f_wf.parquet", index=False)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
