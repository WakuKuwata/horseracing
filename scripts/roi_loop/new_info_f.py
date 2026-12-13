"""新しい情報の補正 f を、市場の列を使わずに学習して保存する(2026-12-11・ラウンド 8 の材料)。

  training/.venv/bin/python scripts/roi_loop/new_info_f.py
    → artifacts/roi_loop/panel/new_info_f.parquet(race_id, horse_id, f_nm)・new_info_f.json

確定市場をオフセット(log q)にした条件付きロジットで、補正 f は KYI・基準オッズ・当日馬体重・SED 過去走・血統だけから作る
(log q・人気順など市場の列は f に入れない)。こうすると判断時点の期待値は
p_t = softmax(log q_t + f)、期待値 = p_t × その時点のオッズ で出せる(f は発走前に分かる)。
対照に「前日モデル p_pre の logit 1 本」と「F0 市場の再校正」も同じ枠で学習(V の損失だけ比べる)。
学習 2010-01-01〜2022-11-08 / 早期停止 〜2023-11-08 / V は既読。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402


def main() -> None:
    h, g = N.load()
    h["logit_ppre"] = np.log(h.p_pre.clip(1e-5, 0.99) / (1 - h.p_pre.clip(1e-5, 0.99)))
    g["P"] = ["logit_ppre"]
    d = h.race_date
    tr, va = (d <= N.TRAIN_END).to_numpy(), ((d > N.TRAIN_END) & (d <= N.VALID_END)).to_numpy()
    ev = ((d >= C.V_START) & (d <= C.V_END) & h.p_pre.notna()).to_numpy()
    ev = ev & h.race_id.isin(h[ev].groupby("race_id").p_pre.size().index).to_numpy()
    full = h.groupby("race_id").p_pre.transform(lambda s: s.notna().all()).to_numpy()
    rep = N.run(h, g, {"F0": ["F0"], "P": ["F0", "P"], "NM": ["F1", "F1b", "F2", "F3", "F4"]},
                tr, va, ev & full, "win", "単勝・切り分け")
    feats = [c for p in ["F1", "F1b", "F2", "F3", "F4"] for c in g[p]]
    bst = N.fit_win(h, feats, tr, va)
    h["f_nm"] = bst.predict(h[feats], raw_score=True, num_iteration=bst.best_iteration)
    h[["race_id", "horse_id", "f_nm"]].to_parquet(C.PANEL / "new_info_f.parquet", index=False)
    rep["_note"] = "NM は市場の列なし(f は発走前の情報だけ)。D の f は学習内。"
    (C.PANEL / "new_info_f.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
