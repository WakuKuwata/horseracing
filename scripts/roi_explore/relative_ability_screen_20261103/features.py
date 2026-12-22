"""Six within-started-field transforms of existing ROI77 pre-race ability axes."""
from __future__ import annotations

import numpy as np
import pandas as pd

AXES = ["career_win_rate", "career_top3_rate", "avg_last3_finish",
        "jockey_win_rate_365", "trainer_win_rate_365"]
EXTRA = [f"{c}_vs_field" for c in AXES] + ["career_win_rate_field_rank"]


def relative_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Use a complete, already-started field; missing self/zero other values stay NaN.

    No current-race label, odds, or date is read. Average-tie percentile rank includes
    all nonmissing started values, with higher original values receiving higher ranks.
    """
    d = frame[["race_id", "horse_id", "horse_number", "field_size"] + AXES].copy()
    if d.empty or d[["race_id", "horse_id", "horse_number"]].isna().any().any():
        raise ValueError("empty or missing starter keys")
    if d.duplicated(["race_id", "horse_id"]).any() or d.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("duplicate starter")
    size = d.groupby("race_id", sort=False).race_id.transform("size")
    if (size < 2).any() or not np.array_equal(size.to_numpy(), d.field_size.to_numpy()):
        raise ValueError("relative ability requires complete started fields")
    if np.isinf(d[AXES].to_numpy(dtype=float)).any():
        raise ValueError("infinite ability value")
    out = d[["race_id", "horse_id"]].copy()
    for col in AXES:
        group = d.groupby("race_id", sort=False)[col]
        count = group.transform("count") - d[col].notna().astype(int)
        other_sum = group.transform("sum") - d[col].fillna(0.)
        out[f"{col}_vs_field"] = d[col] - other_sum.div(count.where(count.gt(0)))
    out["career_win_rate_field_rank"] = d.groupby("race_id", sort=False).career_win_rate.rank(method="average", pct=True)
    out[EXTRA] = out[EXTRA].astype("float64")
    return out
