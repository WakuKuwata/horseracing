"""前日情報だけの勝率モデル p_pre(研究用)。入力は KYI の指数・基準オッズ・出走表の静的項目のみ(確定オッズ・v5 は使わない)。

時間分割: 2010〜2016 で学習 → 2017〜2023-11-08(D の後半)を予測 / 2010〜2023-11-08 で学習 → V を予測。
D 前半(2010〜2016)は予測しない(round の D 評価は後半だけに効く)。
出力 artifacts/roi_loop/panel/p_pre.parquet(race_id, horse_id, p_pre)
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

FEATS = [
    "lq_kijun", "k_kijun_popularity", "k_kijun_place_odds", "k_idm", "k_jockey_index", "k_info_index", "k_sogo_index",
    "k_ninki_index", "k_chokyo_index", "k_kyusha_index", "k_gekiso_index", "k_manken_index", "k_jockey_exp_win",
    "k_josho", "k_rotation", "k_chokyo_arrow", "k_kyusha_hyoka", "k_distance_aptitude", "k_predicted_style",
    "k_pred_ten_index", "k_pred_pace_index", "k_pred_agari_index", "k_pred_ichi_index", "k_pred_goal_rank",
    "k_pred_goal_diff", "k_start_index", "k_deokure_rate", "k_tokutei_honmei", "k_sogo_honmei", "k_sogo_taikou",
    "k_gekiso_rank", "idm_rel", "sogo_rel", "field_size", "distance", "age", "frame", "horse_number",
]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=1, num_threads=4, deterministic=True)
ROUNDS = 300


def main() -> None:
    h0, _ex, _races = C.load_panel()
    h = C.derive(h0)
    h = h[h.is_flat].copy()
    h["lq_kijun"] = np.log(h.q_kijun)
    g = h.groupby("race_id")
    h["idm_rel"] = h.k_idm - g.k_idm.transform("max")
    h["sogo_rel"] = h.k_sogo_index - g.k_sogo_index.transform("max")
    h["won"] = (h.finish_order == 1).astype(int)
    folds = [
        (h.race_date < "2017-01-01", (h.race_date >= "2017-01-01") & (h.race_date <= C.D_END)),
        (h.race_date <= C.D_END, (h.race_date >= C.V_START) & (h.race_date <= C.V_END)),
    ]
    out = []
    audit = []
    for tr, te in folds:
        bst = lgb.train(PARAMS, lgb.Dataset(h.loc[tr, FEATS], h.loc[tr, "won"]), ROUNDS)
        raw = pd.Series(bst.predict(h.loc[te, FEATS]), index=h.index[te])
        p = raw / raw.groupby(h.loc[te, "race_id"]).transform("sum")
        part = h.loc[te, ["race_id", "horse_id", "won", "q_kijun"]].assign(p_pre=p)
        nll_model = -np.log(part.p_pre[part.won == 1]).mean()
        nll_kijun = -np.log(part.q_kijun[part.won == 1]).mean()
        audit.append({"train_to": str(h.loc[tr, "race_date"].max().date()), "test_rows": int(te.sum()),
                      "winner_nll_p_pre": float(nll_model), "winner_nll_kijun": float(nll_kijun)})
        out.append(part[["race_id", "horse_id", "p_pre"]])
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(C.PANEL / "p_pre.parquet", index=False)
    (C.PANEL / "p_pre.json").write_text(json.dumps({"features": FEATS, "params": PARAMS, "rounds": ROUNDS,
                                                    "folds": audit}, ensure_ascii=False, indent=1))
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
