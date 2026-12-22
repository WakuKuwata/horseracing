"""Joint dirt podium correction applied to the incumbent retention CDF."""

import numpy as np

from scripts.jrdb_morning184.common import require
from scripts.turf_podium import model as turf

RECIPE = "w50_t30"
WEIGHT = [0.5, 0.3, 0.5]
FEATURES = turf.FEATURES
INPUTS = turf.INPUTS


def _blend(base, head):
    """Limit the top-two shift for the entire race if ordered CDFs would cross."""
    delta = head - base
    new = base + delta * WEIGHT
    gap = np.diff(new, axis=1)
    bad = gap < 0
    if bad.any():
        fixed = base + delta * 0.5
        old_gap = np.diff(fixed, axis=1)[bad]
        step = np.min(old_gap / (old_gap - gap[bad])) * (1.0 - 1e-9)
        new[:, 1] = fixed[:, 1] + step * (new[:, 1] - fixed[:, 1])
    return new


def correct(rows, base, fit):
    """Score only complete dirt fields of eight or more. Keep parent order."""
    result = np.asarray(base, dtype=float).copy()
    require(
        result.shape == (len(rows), 3)
        and rows.race_id.notna().all()
        and rows.track_code.notna().all()
        and fit["recipe"] == RECIPE
        and fit["weight"] == WEIGHT,
        "DIRT_PODIUM_INPUT",
    )
    by = rows.groupby("race_id", sort=False)
    require(by.track_code.nunique().eq(1).all(), "DIRT_PODIUM_MIXED_SURFACE")
    size = by.track_code.transform("size")
    dirt = rows.track_code.eq(2)
    require(
        rows.field_size[dirt].eq(size[dirt]).fillna(False).all(),
        "DIRT_PODIUM_ROSTER",
    )
    idx = np.flatnonzero(dirt & size.ge(8))
    if not len(idx):
        return result
    q = rows.iloc[idx]
    parent = result[idx]
    spec = fit["model"]["spec"]
    require(spec["features"] == FEATURES, "DIRT_PODIUM_FEATURES")
    win = q.race_id.to_frame().assign(p=parent[:, 0]).groupby("race_id").p
    x = np.column_stack(
        [
            parent,
            np.log(parent[:, 0]),
            parent[:, 0] - win.transform("max").to_numpy(),
            win.rank(method="min", ascending=False).le(3).to_numpy(float),
            q[INPUTS].to_numpy(dtype=float, na_value=np.nan),
        ]
    )
    x = np.nan_to_num((x - spec["center"]) / spec["scale"]).clip(-3, 3)
    tilt = np.column_stack([np.ones(len(q)), x]) @ fit["model"]["beta"]
    for pos in q.groupby("race_id", sort=False).indices.values():
        p = parent[pos]
        result[idx[pos]] = _blend(p, turf._joint(p, tilt[pos]))
    new = result[idx]
    require(
        np.isfinite(new).all()
        and new.min() > 0
        and new.max() < 1
        and (np.diff(new, axis=1) >= 0).all(),
        "DIRT_PODIUM_OUTPUT",
    )
    return result
