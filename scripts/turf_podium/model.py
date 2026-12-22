"""Joint turf podium correction on top of the three-year production CDF."""

import numpy as np

from scripts.jrdb_morning184.common import require

RECIPE = "form_shared_12_b25"
WEIGHT = 0.25
INPUTS = [
    "idm_vs_field",
    "relative_idm_gap",
    "age",
    "field_size",
    "distance",
    "frame",
    "carried_weight",
    "idm",
    "previous_finish_order",
    "previous_days_ago",
    "form_early_pos_frac_mean3",
    "form_finish_gain_frac_mean3",
    "form_time_gap_km_mean3",
    "form_last3f_frac_mean3",
    "form_last_same_surface",
    "cyb_finish_index",
    "form_last_distance_gap",
    "last5_clock_trend",
    "last5_finish_trend",
    "workout_relative_index",
    "course_surface_count",
    "course_surface_top3",
    "sire_surface_distance_top3_advantage",
    "damsire_surface_distance_win_advantage",
]
FEATURES = ["base_win", "base_top2", "base_place", "logwin", "gap", "top3rank", *INPUTS]


def _marginal(weights):
    # For each runner and rank, sum all distinct assignments to the other two
    # slots. Subtract pairs using the same rival twice.
    a, b, c = weights.T
    ab, ac, bc = a * b, a * c, b * c
    x, y, z = a.sum() - a, b.sum() - b, c.sum() - c
    mass = np.column_stack(
        [
            a * (y * z - (bc.sum() - bc)),
            b * (x * z - (ac.sum() - ac)),
            c * (x * y - (ab.sum() - ab)),
        ]
    )
    return mass / mass[:, 0].sum()


def _joint(base, tilt):
    # Recover the incumbent's marginal probabilities before applying the
    # learned offsets. Converge per race, independently of other cards.
    target = np.diff(base, axis=1, prepend=0.0)
    require(
        target.min() > 0
        and base.max() < 1
        and np.max(np.abs(target.sum(0) - 1)) < 1e-9,
        "TURF_PODIUM_BASE",
    )
    w = target.copy()
    for _ in range(500):
        for j in range(3):
            w[:, j] *= target[:, j] / _marginal(w)[:, j]
        if np.max(np.abs(_marginal(w) - target)) < 1e-11:
            return _marginal(w * np.exp(tilt)).cumsum(axis=1)
    raise ValueError("TURF_PODIUM_CONVERGENCE")


def correct(rows, base, fit):
    """Preserve row order and leave non-turf and small fields unchanged."""
    result = np.asarray(base, dtype=float).copy()
    require(
        result.shape == (len(rows), 3)
        and rows.race_id.notna().all()
        and rows.track_code.notna().all()
        and fit["recipe"] == RECIPE
        and fit["weight"] == WEIGHT,
        "TURF_PODIUM_INPUT",
    )
    by = rows.groupby("race_id", sort=False)
    require(by.track_code.nunique().eq(1).all(), "TURF_PODIUM_MIXED_SURFACE")
    size = by.track_code.transform("size")
    turf = rows.track_code.eq(1)
    require(
        rows.field_size[turf].eq(size[turf]).fillna(False).all(), "TURF_PODIUM_ROSTER"
    )
    idx = np.flatnonzero(turf & size.ge(8))
    if not len(idx):
        return result
    q = rows.iloc[idx]
    parent = result[idx]
    spec = fit["model"]["spec"]
    require(spec["features"] == FEATURES, "TURF_PODIUM_FEATURES")
    win = q.race_id.to_frame().assign(p=parent[:, 0]).groupby("race_id").p
    matrix = np.column_stack(
        [
            parent,
            np.log(parent[:, 0]),
            parent[:, 0] - win.transform("max").to_numpy(),
            win.rank(method="min", ascending=False).le(3).to_numpy(float),
            q[INPUTS].to_numpy(dtype=float, na_value=np.nan),
        ]
    )
    x = np.nan_to_num((matrix - spec["center"]) / spec["scale"]).clip(-3, 3)
    tilt = np.column_stack([np.ones(len(q)), x]) @ fit["model"]["beta"]
    for pos in q.groupby("race_id", sort=False).indices.values():
        p = parent[pos]
        adjusted = _joint(p, tilt[pos])
        result[idx[pos]] = p + WEIGHT * (adjusted - p)
    new = result[idx]
    require(
        np.isfinite(new).all()
        and new.min() > 0
        and new.max() < 1
        and (np.diff(new, axis=1) > 0).all(),
        "TURF_PODIUM_OUTPUT",
    )
    return result
