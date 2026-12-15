"""220: the bare baseline arms must reproduce the stored 218 / 197 predictions exactly.

    live/.venv/bin/python -m scripts.jrdb_untested220.verify
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.jrdb_loop_probe197 import fit as W197
from scripts.place_accuracy218 import fit as P218

from . import fit as F

CHECKS = (
    ("place", "C3", "top2", 2019, 1),
    ("place", "C3", "top3", 2019, 1),
    ("win", "SK", "win", 2021, 1),
)


def stored(target, head, year, seed):
    if target == "place":
        return pd.read_parquet(P218.out_path("C3", head, year, seed))
    return pd.read_parquet(W197.out_dir("S+K", year, seed) / "predictions.parquet")


def main():
    out = []
    for target, arm, head, year, seed in CHECKS:
        mine = pd.read_parquet(F.out_path(target, arm, head, year, seed))
        theirs = stored(target, head, year, seed)
        same_rows = mine[["race_id", "horse_id"]].equals(theirs[["race_id", "horse_id"]])
        same_p = same_rows and np.array_equal(mine.p_raw.to_numpy(float), theirs.p_raw.to_numpy(float))
        out.append({"target": target, "head": head, "year": year, "seed": seed, "rows": len(mine),
                    "same_rows": bool(same_rows), "same_p_raw": bool(same_p)})
    print(json.dumps(out, ensure_ascii=False))
    F.require(all(r["same_p_raw"] for r in out), "BASELINE_PARITY_FAILED")
    (F.ART / "evaluation").mkdir(parents=True, exist_ok=True)
    (F.ART / "evaluation/parity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
