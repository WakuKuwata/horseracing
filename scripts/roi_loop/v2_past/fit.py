"""第 4 回(過去データだけの判定): 本番の土台 v2(jrdb-stable-pl-600-pace-workout-v2)を、
データの起点 2007 年から前年までで毎年学び直し、2010〜2015 年を予測する。

v2 の学習は scripts/jrdb_archive200/refine_stable_search.py の _fit をそのまま呼ぶ(ファイルは編集しない)。
本番の作りは「起点 2016 年・年 Y は Y−2 年まで学習・Y−1 年で温度・Y を予測」。ここでは起点だけ 2007 年に置く。

    live/.venv/bin/python scripts/roi_loop/v2_past/fit.py parity     # 2018 年の既存予測とビット一致の確認
    live/.venv/bin/python scripts/roi_loop/v2_past/fit.py old        # 2010〜2015 年(起点 2007)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.jrdb_archive200 import refine_stable_search as R  # noqa: E402

DS = ROOT / "artifacts/jrdb-morning-dataset"
REG = DS / "stable-refinement300-20261130-v1/registration.json"
MODERN = DS / "stable-refinement300-20261130-v1/features.parquet"
OLDER = DS / "stable-goal-flat-long-window-20261205-v2/older-training.parquet"
PARITY = DS / "purchase-volume-replay-20261205-v1/flat-2018.parquet"
OUT = ROOT / "artifacts/roi_loop/v2_past"
TRIAL = {"id": "v2", "config": {"features": "pace_and_workout", "objective": "reference_residual", "profile": "deep"}}
YEARS = range(2010, 2016)
START_OLD = 2007


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _state(rows: pd.DataFrame, start: int) -> None:
    reg = json.loads(REG.read_text())
    v2 = reg["variants"]["pace_and_workout"]
    R.START = start
    R._STATE.update(reg={**reg, "universe": v2}, rows=rows.reset_index(drop=True),
                    years=rows.race_date.str[:4].astype(int).reset_index(drop=True), cache={})


def _labels(rows: pd.DataFrame) -> pd.DataFrame:
    # 着順が空(中止・失格など)は不的中として扱う(元のラベル生成と同じ)
    f = rows.finish_order.astype("Float64")
    hit = lambda m: m.fillna(False).astype(bool)  # noqa: E731
    return rows.assign(win=hit(f.eq(1)), top2=hit(f.le(2)), top3=hit(f.le(3)), training_eligible=True,
                       place=hit(f.le(3)), place_training_eligible=True)


def parity() -> dict:
    rows = pd.read_parquet(MODERN)
    rows = rows[rows.race_date < "2019"].sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    _state(rows, 2016)
    res = R._fit(TRIAL, 2018, OUT / "parity-2018")
    mine = pd.read_parquet(OUT / "parity-2018/predictions.parquet")
    ref = pd.read_parquet(PARITY)
    m = mine.merge(ref, on=["race_id", "horse_number"], suffixes=("", "_ref"))
    out = {"rows_mine": len(mine), "rows_ref": len(ref), "matched": len(m),
           "max_abs_diff_win": float(np.abs(m.p_win - m.win_probability).max()),
           "training_last_day": res["training_last_day"], "temperatures": res["temperatures"]}
    print(json.dumps(out))
    return out


def old() -> None:
    rows = _labels(pd.read_parquet(OLDER)).sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    _state(rows, START_OLD)
    log = []
    for y in YEARS:
        res = R._fit(TRIAL, y, OUT / f"fit-{y}")
        rec = {k: res[k] for k in ("training_rows", "training_first_day", "training_last_day", "temperatures",
                                    "trees_fitted", "prediction_values_sha256")}
        rec["year"] = y
        rec["predictions_sha256"] = sha(OUT / f"fit-{y}/predictions.parquet")
        rec["model_sha256"] = sha(OUT / f"fit-{y}/model.txt")
        print(json.dumps(rec), flush=True)
        log.append(rec)
    (OUT / "fits.json").write_text(json.dumps({"older_sha256": sha(OLDER), "start": START_OLD, "fits": log}, indent=1))


if __name__ == "__main__":
    {"parity": parity, "old": old}[sys.argv[1]]()
