"""Prespecified descriptive horse subsets; no renormalization, fits or decisions."""
# ruff: noqa: E402 -- fix numerical threads before imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import metrics as M

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/birth-maturity-20261106"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    inputs = [Path(__file__), OUT / "protocol.json", OUT / "long-ensemble.parquet"]
    cohorts = {}
    for cohort in ("long", "judged389", "nearpost21"):
        ensemble = OUT / ("long-ensemble.parquet" if cohort == "long" else f"{cohort}-ensemble.parquet")
        source = OUT / ("prepared-input.parquet" if cohort == "long" else f"replay-{cohort}.parquet")
        inputs += [ensemble, source]
        frame = pd.read_parquet(ensemble)
        meta = pd.read_parquet(source, columns=["race_id", "horse_id", "age", "birth_exact_age_months"])
        extra = [c for c in ("age", "birth_exact_age_months") if c not in frame]
        frame = frame.merge(meta[["race_id", "horse_id"] + extra], on=["race_id", "horse_id"], how="left", sort=False, validate="one_to_one")
        M.validate(frame)
        age = pd.to_numeric(frame.age, errors="raise")
        known = frame.birth_exact_age_months.notna()
        masks = {"young_le3": age.le(3), "older_gt3": age.gt(3), "dob_known": known, "dob_unknown": ~known}
        groups = {}
        for group, mask in masks.items():
            data = frame.loc[mask]
            y = data.y_win.to_numpy(float)
            arms = {}
            for arm in M.ARMS:
                p = data[f"{arm}_p"].to_numpy(float)
                clipped = np.clip(p, 1e-15, 1 - 1e-15)
                arms[arm] = {"binary_logloss": float(-(y*np.log(clipped) + (1-y)*np.log1p(-clipped)).mean()) if len(data) else None,
                    "brier": float(np.mean((p-y)**2)) if len(data) else None,
                    "ece": float(M.ece_equal_mass(p, y, bins=10)["ece"]) if len(data) else None}
            groups[group] = {"rows": len(data), "wins": int(y.sum()), "arms": arms}
        assert groups["young_le3"]["rows"] + groups["older_gt3"]["rows"] == len(frame)
        assert groups["dob_known"]["rows"] + groups["dob_unknown"]["rows"] == len(frame)
        cohorts[cohort] = {"groups": groups}
    result = {"cohorts": cohorts, "status": "PASS", "new_fits": 0, "new_bootstrap_runs": 0,
        "whole_field_probabilities_unchanged": True, "gate_changes": 0,
        "source_and_input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in set(inputs)}}
    with (OUT / "subgroup-diagnostics.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("PASS prespecified subgroup binary diagnostics; fits/bootstrap/gate changes0")


if __name__ == "__main__":
    main()
