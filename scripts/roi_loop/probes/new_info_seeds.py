"""補正 f の学習の乱数(seed)で、ラウンド 8・9 の回収率がどれだけ動くか(2026-12-11・診断・台帳に入れない)。

  training/.venv/bin/python scripts/roi_loop/probes/new_info_seeds.py fit once|wf SEED   # f を学習して保存
  training/.venv/bin/python scripts/roi_loop/probes/new_info_seeds.py score                # 保存済みの f ごとに採点

採点は R8/R9_N01(期待値>1.0)・N05(レース内 1 位かつ>1.0)を 10 時・直前・確定で、ラウンド 8 と同じ共通レース・V。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

DIR = C.PANEL / "seeds"
NM = ["F1", "F1b", "F2", "F3", "F4"]


def fit(mode: str, seed: int) -> None:
    N.PARAMS.update(seed=seed, num_threads=4)
    h, g = N.load()
    d = h.race_date
    feats = [c for p in NM for c in g[p]]
    if mode == "wfnw":  # 手順 0: 当日馬体重を外す(forward-v1 の入力)
        feats = [c for c in feats if c not in ("weight", "weight_diff")]
    if mode == "f0":  # 市場だけの再校正(主 A の基準)
        feats = list(g["F0"])
    h["f"] = np.nan
    starts = [C.V_START + pd.DateOffset(years=k) for k in range(3)] if mode in ("wf", "wfnw", "f0") else [C.V_START]
    for k, s in enumerate(starts):
        v0 = s - pd.DateOffset(years=1)
        tr, va = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy()
        pr = (d >= s).to_numpy() if k == len(starts) - 1 else ((d >= s) & (d < starts[k + 1])).to_numpy()
        if k == 0:
            pr = pr | (d < s).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        h.loc[pr, "f"] = bst.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
    DIR.mkdir(exist_ok=True)
    h[["race_id", "horse_id", "f"]].to_parquet(DIR / f"f_{mode}_{seed}.parquet", index=False)


def score() -> None:
    h0, ex, _ = C.load_panel(timed=True)
    elig = C.eligible_races(h0, ["t10", "tyb", "final"])
    h0 = h0[h0.race_id.isin(elig) & (h0.race_date >= C.V_START) & (h0.race_date <= C.V_END)]
    files = {"once_1": C.PANEL / "new_info_f.parquet", "wf_1": C.PANEL / "new_info_f_wf.parquet"}
    files.update({p.stem[2:]: p for p in sorted(DIR.glob("f_*.parquet")) if not p.stem.startswith(("f_wfnw", "f_f0"))})
    rows = []
    for name, path in files.items():
        f = pd.read_parquet(path)
        f = f.rename(columns={f.columns[-1]: "f_x"})
        h = h0.drop(columns=[c for c in ("f_nm", "f_wf") if c in h0]).merge(f, on=["race_id", "horse_id"], how="left")
        h = h.rename(columns={"f_x": "f_wf"})
        for t in ("t10", "tyb", "final"):
            x = C.derive_timed(h.copy(), t)
            x["win_payout"] = h0.set_index(["race_id", "horse_id"]).win_payout.reindex(pd.MultiIndex.from_frame(h[["race_id", "horse_id"]])).to_numpy()
            yr = np.searchsorted(np.array([C.V_START + pd.DateOffset(years=k) for k in range(3)], dtype="datetime64[ns]"),
                                 x.race_date.to_numpy(), side="right")
            for pat, m in (("N01", x.evw_s > 1.0), ("N05", (x.evw_rank == 1) & (x.evw_s > 1.0))):
                pay = x.win_payout.fillna(0).to_numpy()[m.to_numpy()] / 100
                by = pd.Series(pay).groupby(yr[m.to_numpy()]).mean()
                rows.append({"f": name, "timing": t, "pattern": pat, "n": int(m.sum()), "roi": round(float(pay.mean()), 4),
                             "y1": round(float(by.get(1, np.nan)), 3), "y2": round(float(by.get(2, np.nan)), 3), "y3": round(float(by.get(3, np.nan)), 3)})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    s = r.assign(kind=r.f.str.split("_").str[0]).groupby(["kind", "timing", "pattern"]).roi.agg(["mean", "std", "min", "max", "size"])
    print(s.round(3).to_string())
    (C.ROOT / "docs/roi-loop-20261211/new-info-seeds.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], int(sys.argv[3]))
    else:
        score()
