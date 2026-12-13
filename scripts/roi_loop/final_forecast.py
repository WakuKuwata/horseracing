"""発走約 17 分前(JRDB TYB)に分かることだけで、確定オッズを予想する(2026-12-11・研究用)。

  training/.venv/bin/python scripts/roi_loop/final_forecast.py   # → artifacts/roi_loop/panel/final_forecast.parquet

JRA は確定オッズで払うので、判断時点の期待値は「勝つ確率 × 勝った場合の確定払戻倍率」。
- 勝つ確率 p_comb_tyb = 17 分前の市場 q_tyb^a × 前日モデル p_pre^b をレース内で正規化(a, b は D=2023-01〜11-08 で決める)
- 確定オッズの予想は 2 段:
  1. 全馬モデル: log(確定/17 分前) を LightGBM で予想(fo_all_tyb)
  2. 勝ち馬補正: 勝った馬だけで log(確定/17 分前) を [1, 全馬予想, log O_tyb, log(q_tyb/p_pre)] に線形回帰(fo_tyb)
     =「勝った場合の倍率」を当てる。全馬平均では人気薄ほど上がり、勝ち馬は下がる(締切前の情報が勝ち馬に寄る)
- 学習はすべて「その月より前」だけ(月ごとの拡大窓)。最初の 2 か月は全馬予想を出さず、勝ち馬補正は
  過去月の勝ち馬 300 頭以上(その月より前の全馬予想つき)がそろう月から出す。出ない月は選定で買わない。
- 対数で予想した倍率は平均が下にずれるので、勝ち馬補正の学習誤差で平均を合わせる(Duan の smearing)。
- 参照用に確定時点の列も書く: p_comb_final = q_final^a' × p_pre^b'(D で決める)、fo_final = 確定オッズそのもの。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
from final_market_study import Races  # noqa: E402

START = pd.Timestamp("2023-01-01")
MIN_TRAIN_MONTHS = 2
MIN_WINNERS = 300  # 勝ち馬補正に使う過去の勝ち馬の下限(足りない月は予想を出さない=買わない)
FEATURES = ["lo_t", "lr_m", "d10", "dk", "rank_t", "field", "lead", "pr", "q_t", "overround", "race_number"]
PARAMS = {"objective": "l2", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.9,
          "bagging_fraction": 1.0, "lambda_l2": 1.0, "verbose": -1, "num_threads": 8, "deterministic": True, "seed": 7}
ROUNDS = 400


def features(h: pd.DataFrame, R: Races) -> pd.DataFrame:
    o = h.odds_tyb.to_numpy()
    q = R.norm(1 / o)
    p = R.norm(h.p_pre.to_numpy())
    g = h.groupby("race_id", sort=False)
    x = pd.DataFrame(index=h.index)
    x["lo_t"] = np.log(o)
    x["lr_m"] = np.log(q / p)
    x["d10"] = np.log(o / h.odds_t10.where(h.odds_t10 > 0))
    x["dk"] = np.log(h.odds_t10.where(h.odds_t10 > 0) / h.k_kijun_odds.where(h.k_kijun_odds > 0))
    x["rank_t"] = g.odds_tyb.rank(method="min")
    x["field"] = g.odds_tyb.transform("size")
    x["lead"] = h.x_tyb_min
    x["pr"] = np.log(h.place_tyb.where(h.place_tyb > 0) / o)
    x["q_t"] = q
    x["overround"] = (1 / h.odds_tyb).groupby(h.race_id).transform("sum")
    x["race_number"] = h.race_number.astype(float)
    return x


def main() -> None:
    h0, _, _ = C.load_panel(timed=True)
    elig = C.eligible_races(h0, ["tyb", "final"])
    h = h0[h0.race_id.isin(elig) & (h0.race_date >= START) & (h0.race_date <= C.V_END) & h0.p_pre.notna()]
    full = h.p_pre.notna().groupby(h.race_id).transform("size") == h.groupby("race_id").horse_id.transform("size")
    h = h[full]
    wins = (h.win_payout > 0).groupby(h.race_id).sum()
    h = h[h.race_id.isin(wins[wins >= 1].index)]
    R = Races(h)
    h = R.h
    X = features(h, R)
    target = np.log(h.odds.to_numpy() / h.odds_tyb.to_numpy())
    won = (h.win_payout > 0).to_numpy()
    month = h.race_date.dt.to_period("M")
    months = sorted(month.unique())

    pred_all = np.full(len(h), np.nan)
    pred_win = np.full(len(h), np.nan)
    coefs = {}
    lo_t, lr_m = X.lo_t.to_numpy(), X.lr_m.to_numpy()
    for i, m in enumerate(months):
        if i < MIN_TRAIN_MONTHS:
            continue
        tr = (month < m).to_numpy()
        te = (month == m).to_numpy()
        booster = lgb.train(PARAMS, lgb.Dataset(X[tr], target[tr]), num_boost_round=ROUNDS)
        pred_all[te] = booster.predict(X[te])
        # 勝ち馬補正: 過去月の勝ち馬で、その月より前だけで作った全馬予想(pred_all)を使う(学習内の当てはまりは使わない)
        w = tr & won & np.isfinite(pred_all)
        if w.sum() < MIN_WINNERS:
            continue
        Z = np.column_stack([np.ones(w.sum()), pred_all[w], lo_t[w], lr_m[w]])
        beta, *_ = np.linalg.lstsq(Z, target[w], rcond=None)
        smear = float(np.mean(np.exp(target[w] - Z @ beta)))  # 対数→倍率の平均ずれ(Duan)
        Zt = np.column_stack([np.ones(te.sum()), pred_all[te], lo_t[te], lr_m[te]])
        pred_win[te] = Zt @ beta + np.log(smear)
        coefs[str(m)] = {"beta": [float(b) for b in beta], "smear": smear, "winners": int(w.sum())}

    # 勝つ確率(係数は D で決める・2 母数)
    # 係数は 1 着が 1 頭のレースで決め(対数損失の定義のため)、同着レースにもそのまま当てる
    single = h.race_id.isin(wins[wins == 1].index)
    R1 = Races(h[single])
    lq_t = lambda R_: np.log(R_.norm(1 / R_.h.odds_tyb.to_numpy()))  # noqa: E731
    lq_f = lambda R_: np.log(R_.norm(1 / R_.h.odds.to_numpy()))  # noqa: E731
    lp = lambda R_: np.log(R_.norm(R_.h.p_pre.to_numpy()))  # noqa: E731
    w_t, _ = R1.fit([lq_t(R1), lp(R1)])
    w_f, _ = R1.fit([lq_f(R1), lp(R1)])
    w_q, _ = R1.fit([lq_t(R1)])
    comb_t = R.apply([lq_t(R), lp(R)], w_t)
    comb_f = R.apply([lq_f(R), lp(R)], w_f)
    q_adj = R.apply([lq_t(R)], w_q)
    out = h[["race_id", "horse_id"]].copy()
    out["p_comb_tyb"] = comb_t
    out["fo_all_tyb"] = h.odds_tyb.to_numpy() * np.exp(pred_all)
    out["fo_tyb"] = h.odds_tyb.to_numpy() * np.exp(pred_win)
    # 市場だけの対照(前日モデルを使わない): 17 分前の市場を D で補正したもの(q_adj)
    out["p_mkt_tyb"] = q_adj
    out["p_comb_final"] = comb_f
    out["fo_final"] = h.odds.to_numpy()
    out.to_parquet(C.PANEL / "final_forecast.parquet", index=False)
    V = (h.race_date >= C.V_START).to_numpy()
    audit = {
        "rows": len(out), "races": int(h.race_id.nunique()),
        "forecast_coverage": float(np.isfinite(pred_all).mean()),
        "comb_exponents_tyb": [float(x) for x in w_t], "comb_exponents_final": [float(x) for x in w_f],
        "winner_coefs_last": coefs[str(months[-1])],
        "first_winner_corrected_month": min(coefs),
        "market_exponent_tyb": [float(x) for x in w_q],
        "r2_all_V": float(1 - np.nanvar(target[V] - pred_all[V]) / np.var(target[V])),
        "winner_mean_log_error_V": {
            "tyb_as_is": float(np.mean(-target[V & won])),
            "all_horse_model": float(np.mean(pred_all[V & won] - target[V & won])),
            "winner_corrected": float(np.mean(pred_win[V & won] - target[V & won])),
        },
        "winner_payout_sum_ratio_V": {  # 予想払戻の合計 / 実際の確定オッズの合計(勝ち馬)
            "tyb_as_is": float(h.odds_tyb.to_numpy()[V & won].sum() / h.odds.to_numpy()[V & won].sum()),
            "winner_corrected": float(out.fo_tyb.to_numpy()[V & won].sum() / h.odds.to_numpy()[V & won].sum()),
        },
    }
    (C.PANEL / "final_forecast.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps(audit, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
