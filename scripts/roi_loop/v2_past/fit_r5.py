"""第 5 回(過去データだけの判定): 2016・2017 年の v2 予測を、起点 2007 年で作る。

第 4 回の fit.py(2010〜2015 年)はそのまま使い、編集しない。ここでは旧期間の表(2007〜2015)と
現行の表(2016〜2017)をつなぐ。2016 年は両方の作り方で 73 列すべて一致する証跡がある
(stable-goal-flat-long-window-20261205-v2/projection-audit.json)。

    live/.venv/bin/python scripts/roi_loop/v2_past/fit_r5.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.roi_loop.v2_past import fit as F  # noqa: E402

YEARS = (2016, 2017)
AUDIT = F.OLDER.with_name("projection-audit.json")


def rows() -> pd.DataFrame:
    audit = json.loads(AUDIT.read_text())
    w = audit["witness"]
    if not (w["year"] == "2016" and w["columns_with_changes"] == {}):
        raise SystemExit("PROJECTION_AUDIT")
    old = pd.read_parquet(F.OLDER)
    new = pd.read_parquet(F.MODERN)
    new = new[new.race_date < "2018"]
    reg = json.loads(F.REG.read_text())
    universe = reg["variants"]["pace_and_workout"]
    need = set(universe)
    common = [c for c in old.columns if c in new.columns]
    dropped = sorted(set(old.columns) - set(common))
    print(json.dumps({"dropped_old_only_columns": dropped}), flush=True)
    missing = sorted(need - set(common))
    if missing:
        raise SystemExit(f"MISSING_COLUMNS {missing}")
    both = pd.concat([old[common], new[common].astype(old[common].dtypes.to_dict())], ignore_index=True)
    if both.duplicated(["race_id", "horse_number"]).any():
        raise SystemExit("DUP_KEYS")
    return F._labels(both).sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)


def main() -> None:
    data = rows()
    F._state(data, F.START_OLD)
    # つないだ表で 2015 年を作り直し、第 4 回の予測(旧期間の表だけ)とビット一致することを確かめる
    # (2016 年以降の行が、学習・符号化を通じて過去の年に入り込んでいないことの確認)
    F.R._fit(F.TRIAL, 2015, F.OUT / "r5-parity-2015")
    a = pd.read_parquet(F.OUT / "fit-2015/predictions.parquet")
    b = pd.read_parquet(F.OUT / "r5-parity-2015/predictions.parquet")
    m = a.merge(b, on=["race_id", "horse_number"], suffixes=("", "_r5"))
    diff = float((m.p_win - m.p_win_r5).abs().max())
    print(json.dumps({"parity_2015_rows": [len(a), len(b), len(m)], "max_abs_diff": diff}), flush=True)
    if not (len(a) == len(b) == len(m) and diff == 0.0):
        raise SystemExit("PARITY_2015")
    log = []
    for y in YEARS:
        res = F.R._fit(F.TRIAL, y, F.OUT / f"fit-{y}")
        rec = {k: res[k] for k in ("training_rows", "training_first_day", "training_last_day", "temperatures",
                                    "trees_fitted", "prediction_values_sha256")}
        rec["year"] = y
        rec["predictions_sha256"] = F.sha(F.OUT / f"fit-{y}/predictions.parquet")
        rec["model_sha256"] = F.sha(F.OUT / f"fit-{y}/model.txt")
        print(json.dumps(rec), flush=True)
        log.append(rec)
    (F.OUT / "fits-r5.json").write_text(json.dumps(
        {"older_sha256": F.sha(F.OLDER), "modern_sha256": F.sha(F.MODERN), "start": F.START_OLD, "fits": log},
        indent=1))


if __name__ == "__main__":
    main()
