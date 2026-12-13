"""v5(mev-ens15-jrdb-v5・15 seed・年次 booster 2019〜2026)を時点別オッズで予測し直す(研究用)。

- 市場構造 13 列は本番と同じ `market_ev.market_structure` で作り直し、popularity は t のオッズの順位(同値は最小順位)。
- t のオッズが出走馬の誰かで欠けるレースは予測しない(本番の race_ok と同じ)。
- パリティ: 差し替えなし(確定オッズ)の再予測が、保存済みの 15 seed 予測の平均(armC_*_ens15jrdb5)と一致すること。

出力 artifacts/roi_loop/panel/v5_timed.parquet(race_id, horse_id, p_v5_final, p_v5_t10)
  training/.venv/bin/python scripts/roi_loop/v5_timed.py
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.market_ev import _design_matrix, market_structure

ROOT = Path(__file__).resolve().parents[2]
ENS = ROOT / "artifacts/market_ev/mev-ens15-jrdb-v5"
RES = ROOT / "artifacts/roi_explore/results"
OUT = ROOT / "artifacts/roi_loop/panel"


def saved_ens15() -> pd.DataFrame:
    frames = []
    for s in range(1, 16):
        tag = f"armC_binary{'' if s == 1 else f'_seed{s}'}_drop-sameday+weightlive_from2007_ens15jrdb5"
        d = pd.read_parquet(RES / tag / "predictions.parquet", columns=["race_id", "horse_id", "odds", "pred"])
        d["p"] = (d.pred / 100.0 + 1.0) / d.odds
        frames.append(d.set_index(["race_id", "horse_id"]).p.rename(s))
    m = pd.concat(frames, axis=1)
    return m.mean(axis=1).rename("p_saved").reset_index(), m


def predict(spec, rows: pd.DataFrame, members: dict) -> pd.Series:
    out = pd.Series(np.nan, index=rows.index)
    ok = rows.race_ok.astype(bool)
    for year, part in rows[ok].groupby("year"):
        if int(year) not in members:
            continue
        X = _design_matrix(spec, part)
        out.loc[part.index] = np.mean(np.vstack([b.predict(X) for b in members[int(year)]]), axis=0)
    return out


def with_odds(rows: pd.DataFrame, odds: pd.Series) -> pd.DataFrame:
    r = rows.copy()
    r["odds"] = odds.astype(float)
    r = market_structure(r)
    r["popularity"] = r.groupby("race_id").odds.rank(method="min")
    return r


def main() -> None:
    spec = json.loads((ENS / "ensemble.spec.json").read_text())
    members = {}
    for y in spec["booster_years"]:
        man = json.loads((ENS / f"ensemble_{y}.json").read_text())
        members[y] = [lgb.Booster(model_file=str(ENS / m["path"])) for m in man["members"]]
    rows = pd.read_parquet(ENS / "rows_v5.parquet")
    rd = pd.to_datetime(rows.race_date)
    rows = rows[(rd >= pd.Timestamp("2019-01-01")) & (rd <= pd.Timestamp("2026-11-08"))].copy()
    rows = rows.reset_index(drop=True)

    p_final = predict(spec, rows, members)
    saved, per_seed = saved_ens15()
    chk = rows[["race_id", "horse_id"]].assign(p_re=p_final).merge(saved, on=["race_id", "horse_id"], how="inner")
    chk = chk[chk.p_re.notna()]
    parity = {"rows_compared": len(chk), "max_abs_diff": float((chk.p_re - chk.p_saved).abs().max()),
              "median_abs_diff": float((chk.p_re - chk.p_saved).abs().median()),
              "seed_spread_median": float(per_seed.std(axis=1).median())}
    print(json.dumps({"parity": parity}))

    t10 = pd.read_parquet(OUT / "timed_odds.parquet", columns=["race_id", "horse_id", "odds_t10", "odds_tyb"])
    r = rows.merge(t10, on=["race_id", "horse_id"], how="left")
    r.index = rows.index
    p_t10 = predict(spec, with_odds(rows, r.odds_t10), members)
    p_tyb = predict(spec, with_odds(rows, r.odds_tyb), members)
    # 前日: JRDB 基準オッズを市場オッズの代わりに入れる(JRDB の予想値であり市場価格ではない)
    kyi = pd.read_parquet(ROOT / "artifacts/jrdb-loop-probe197/features/kyi_raw.parquet", columns=["race_id", "horse_id", "kijun_odds"])
    rk = rows.merge(kyi, on=["race_id", "horse_id"], how="left")
    rk.index = rows.index
    p_prev = predict(spec, with_odds(rows, rk.kijun_odds.where(rk.kijun_odds > 0)), members)

    res = rows[["race_id", "horse_id"]].assign(p_v5_final=p_final, p_v5_t10=p_t10, p_v5_tyb=p_tyb, p_v5_prev=p_prev)
    res.to_parquet(OUT / "v5_timed.parquet", index=False)
    # 確定の 15 seed 平均は 2010 年から(保存済み予測の平均=上のパリティで再予測と一致を確認済み)
    saved.rename(columns={"p_saved": "p_v5_ens15"}).to_parquet(OUT / "v5_ens15_final.parquet", index=False)
    audit = {"parity": parity, "rows": len(res), "p_final_coverage": float(res.p_v5_final.notna().mean()),
             "p_t10_coverage": float(res.p_v5_t10.notna().mean()), "p_prev_coverage": float(res.p_v5_prev.notna().mean()),
             "p_tyb_coverage_2023_on": float(res.p_v5_tyb[pd.to_datetime(rows.race_date) >= "2023-01-01"].notna().mean())}
    (OUT / "v5_timed.json").write_text(json.dumps(audit, indent=1))
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
