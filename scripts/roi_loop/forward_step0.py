"""前向き記録 forward-v1 の手順 0(2026-12-11・既読 V の探索・凍結の前に 1 回だけ)。

  training/.venv/bin/python scripts/roi_loop/forward_step0.py
    → artifacts/roi_loop/panel/new_info_f_nw.parquet(f_nw = 馬体重なし・毎年学び直し・seed 1〜5 の raw f 平均)
    → docs/roi-loop-20261211/forward-step0.json

凍結の条件(設計書 2 節・事前に記載): 確定市場の再校正 F0 との対数損失差が −0.008 より良い、かつ
直前・期待値 > 1.0 の回収率が 100% を超える(回収率はラウンド 10 として evaluate_timed で採点)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

SEEDS = [1, 2, 3, 4, 5]
DIR = C.PANEL / "seeds"


def main() -> None:
    fs = [pd.read_parquet(DIR / f"f_wfnw_{s}.parquet").rename(columns={"f": f"f{s}"}) for s in SEEDS]
    m = fs[0]
    for x in fs[1:]:
        m = m.merge(x, on=["race_id", "horse_id"])
    m["f_nw"] = m[[f"f{s}" for s in SEEDS]].mean(axis=1)
    m[["race_id", "horse_id", "f_nw"]].to_parquet(C.PANEL / "new_info_f_nw.parquet", index=False)
    f0 = pd.read_parquet(DIR / "f_f0_1.parquet").rename(columns={"f": "f0"})
    wf = pd.read_parquet(C.PANEL / "new_info_f_wf.parquet")
    h, _g = N.load()
    h = h.drop(columns=[c for c in ("f_nm", "f_wf", "f_nw") if c in h])  # load_panel が結合済みの列は外して付け直す
    h = h.merge(m, on=["race_id", "horse_id"], how="left").merge(f0, on=["race_id", "horse_id"], how="left") \
         .merge(wf, on=["race_id", "horse_id"], how="left")
    ev = ((h.race_date >= C.V_START) & (h.race_date <= C.V_END)).to_numpy() & h.f_nw.notna().to_numpy() & h.f0.notna().to_numpy()
    e = h[ev].reset_index(drop=True)
    st = N.race_bounds(e.race_id.to_numpy())
    y, lq = e.y_win.to_numpy(), e.log_q.to_numpy()
    L = {"market": N.race_loss_win(lq, st, y), "F0": N.race_loss_win(lq + e.f0.to_numpy(), st, y),
         "f_nw_avg": N.race_loss_win(lq + e.f_nw.to_numpy(), st, y), "f_wf_seed1": N.race_loss_win(lq + e.f_wf.to_numpy(), st, y)}
    for s in SEEDS:
        L[f"f_nw_seed{s}"] = N.race_loss_win(lq + e[f"f{s}"].to_numpy(), st, y)
    days = e.race_date.to_numpy()[st]
    starts = np.array([C.V_START + pd.DateOffset(years=k) for k in range(3)], dtype="datetime64[ns]")
    vy = np.searchsorted(starts, days, side="right")
    out = {"races": int(len(st)), "comparisons": {}}
    pairs = [("f_nw_avg", "F0"), ("f_nw_avg", "market"), ("F0", "market"), ("f_nw_avg", "f_wf_seed1")] + [(f"f_nw_seed{s}", "F0") for s in SEEDS]
    for a, b in pairs:
        mm, lo, hi = N.boot(L[a] - L[b], days)
        by = pd.Series(L[a] - L[b]).groupby(vy).mean()
        out["comparisons"][f"{a} − {b}"] = {"diff": mm, "lo": lo, "hi": hi, "by_v_year": {str(k): round(float(v), 5) for k, v in by.items()}}
        print(f"{a} − {b}: {mm:+.5f} [{lo:+.5f},{hi:+.5f}] 年別 {out['comparisons'][f'{a} − {b}']['by_v_year']}", flush=True)
    out["gate_prediction"] = bool(out["comparisons"]["f_nw_avg − F0"]["diff"] < -0.008)
    (C.ROOT / "docs/roi-loop-20261211/forward-step0.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
