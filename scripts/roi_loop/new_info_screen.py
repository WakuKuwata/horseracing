"""新しい情報の選別(探索・採否には使わない・2026-12-12)。

  training/.venv/bin/python scripts/roi_loop/new_info_screen.py fit ARM SEED   # ARM = W | M | WM・SEED = 1..5
  training/.venv/bin/python scripts/roi_loop/new_info_screen.py score          # 予測の損失差を 1 回だけ集計

forward-v1 の主(past_cycle の f_nw・馬体重なし)を基準に、直前 TYB 時点で手元にある情報を足した補正を毎年学び直しで作り、
直前 TYB 市場をオフセットにしたレース単位の対数損失(勝ち馬の −log p)の差で選別する。回収率では選ばない(記述として併記するだけ)。
  W  = 馬体重・増減・自身の過去 5 走平均との差・増減率(当日の馬体重は TYB に入る値と研究パネルで 99.9995% 一致)
  M  = TYB の印(オッズ印・パドック印・総合印。1999 年から 35〜45% の馬に付く。馬体・気配は 2021-10 からなので使わない)
  WM = W + M
母集団は第 2 回(past_cycle.panel)と同じレース。進む条件(事前固定): 基準との差 < 0・開催日ブロック 95% 区間の上端 < 0・14 年中 10 年以上で負。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_info_study as N  # noqa: E402
import past_cycle as Q  # noqa: E402

OUT = Q.OUT / "screen"
DOC = Q.DOC / "new-info-screen.json"
ARMS = {"W": ["weight", "weight_diff", "w_dev5", "w_rate"],
        "M": ["tyb_odds_mark", "tyb_paddock_mark", "tyb_sogo_mark"]}
ARMS["WM"] = ARMS["W"] + ARMS["M"]
MARKS = ["tyb_odds_mark", "tyb_paddock_mark", "tyb_sogo_mark"]


def add_info(h: pd.DataFrame) -> pd.DataFrame:
    h = h.drop(columns=[c for c in h.columns if c.startswith("tyb_")])
    m = pd.read_parquet(Q.OUT / "tyb_marks.parquet", columns=["race_id", "horse_number"] + MARKS)
    h["horse_number"] = h.horse_number.astype(int)
    h = h.merge(m, on=["race_id", "horse_number"], how="left")
    h["weight"] = h.weight.where(h.weight.between(300, 700))
    o = h.sort_values(["horse_id", "race_date", "race_id"])
    prior = o.groupby("horse_id").weight.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    h["w_dev5"] = h.weight - prior.reindex(h.index)
    h["w_rate"] = h.weight_diff / (h.weight - h.weight_diff)
    return h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def fit(arm: str, seed: int) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, g = N.load()
    h = add_info(h)
    d = h.race_date
    feats = [c for p in Q.NM for c in g[p] if c not in ("weight", "weight_diff")] + ARMS[arm]
    h["f"] = np.nan
    folds = []
    for y in Q.YEARS:
        s, v0, e = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), min(pd.Timestamp(f"{y}-12-31"), Q.END)
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= e)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        h.loc[pr, "f"] = bst.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
        folds.append({"year": y, "rounds": int(bst.best_iteration)})
        print(arm, seed, folds[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    h.loc[h.f.notna(), ["race_id", "horse_id", "f"]].to_parquet(OUT / f"f_{arm}_{seed}.parquet", index=False)
    (OUT / f"f_{arm}_{seed}.json").write_text(json.dumps({"feats": feats, "folds": folds}, default=str))


def _nll(x: pd.DataFrame, f: pd.Series) -> pd.Series:
    inv = 1.0 / x.odds_buy
    z = np.log(inv / inv.groupby(x.race_id).transform("sum")) + f
    lse = z.groupby(x.race_id).transform(lambda s: np.log(np.exp(s - s.max()).sum()) + s.max())
    w = x.win_payout.fillna(0) > 0
    lp = (z - lse)[w]
    return -lp.groupby(x.race_id[w]).mean()


def score() -> None:
    assert not DOC.exists(), "ALREADY_SCORED(1 回だけ)"
    x = Q.panel()
    out = {"races": int(x.race_id.nunique()), "arms": {}}
    rd = x.groupby("race_id").race_date.first()
    base = _nll(x, x.f)
    out["market_minus_base"] = float((_nll(x, pd.Series(0.0, index=x.index)) - base).mean())
    rng = np.random.default_rng(20261212)
    for arm in ARMS:
        fs = [pd.read_parquet(OUT / f"f_{arm}_{s}.parquet").rename(columns={"f": f"g{s}"}) for s in Q.SEEDS]
        y = x[["race_id", "horse_id"]]
        for f in fs:
            y = y.merge(f, on=["race_id", "horse_id"], how="left")
        g = y[[f"g{s}" for s in Q.SEEDS]].mean(axis=1)
        assert g.notna().all(), arm
        dif = (_nll(x, g) - base).reindex(rd.index)
        day = rd.dt.normalize()
        dd = dif.groupby(day).sum().to_numpy()
        nd = dif.groupby(day).size().to_numpy()
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(dd), len(dd))
            boot.append(dd[i].sum() / nd[i].sum())
        by = dif.groupby(rd.dt.year).mean()
        e = Q.ev_table(x.assign(f=g.to_numpy()))
        m = e.ev > 1.0
        roi = float((e.win_payout.fillna(0)[m] / 100).sum() / m.sum())
        r = {"diff": float(dif.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
             "years_negative": int((by < 0).sum()), "by_year": {int(k): round(float(v), 5) for k, v in by.items()},
             "descriptive_roi_ev1": roi, "descriptive_bets_ev1": int(m.sum())}
        r["advance"] = bool(r["diff"] < 0 and r["ci95"][1] < 0 and r["years_negative"] >= 10)
        out["arms"][arm] = r
        print(arm, json.dumps({k: v for k, v in r.items() if k != "by_year"}, ensure_ascii=False), flush=True)
    e = Q.ev_table(x)
    m = e.ev > 1.0
    out["base_descriptive_roi_ev1"] = float((e.win_payout.fillna(0)[m] / 100).sum() / m.sum())
    out["scored_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    DOC.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("races", "market_minus_base", "base_descriptive_roi_ev1")}))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], int(sys.argv[3]))
    else:
        score()
