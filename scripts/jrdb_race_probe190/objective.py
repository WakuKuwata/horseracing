"""Pure race-conditional probabilities and diagonal-Hessian objective for190."""

from __future__ import annotations

import hashlib
import numpy as np

PROFILE = {
    "version": "jrdb-race-conditional190-v1",
    "objective": "winner_negative_log_likelihood",
    "group": "contiguous complete race field with exactly one winner",
    "gradient": "softmax(score)-won",
    "hessian": "diagonal max(p*(1-p),1e-6)",
    "hessian_floor": 1e-6,
    "initial_score": "zero,no market offset",
    "prediction": "native raw_score then one within-race softmax",
    "post_blend_normalization": False,
    "calibration_fit": False,
    "threads": 1,
}


def require(value, code):
    if not value:
        raise ValueError(code)


def layout(sizes, rows):
    raw = np.asarray(sizes)
    require(
        raw.ndim == 1
        and len(raw) > 0
        and raw.dtype.kind in "iu"
        and raw.dtype.kind != "b"
        and (raw >= 2).all()
        and (raw <= rows).all(),
        "RACE_GROUP_SIZES_INVALID",
    )
    counts = raw.astype(np.int64)
    require(int(counts.sum()) == rows, "RACE_GROUP_ROWS_DIFFER")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return counts, starts


def sizes_from_ids(race_ids):
    ids = np.asarray(race_ids)
    require(ids.ndim == 1 and len(ids) > 0, "RACE_IDS_REQUIRED")
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    require(len(np.unique(ids[starts])) == len(starts), "RACE_GROUPS_NOT_CONTIGUOUS")
    sizes = np.diff(np.r_[starts, len(ids)]).astype(np.int64)
    layout(sizes, len(ids))
    return sizes


def _probabilities(scores, counts, starts):
    scores = np.asarray(scores, dtype=np.float64)
    require(
        scores.ndim == 1 and len(scores) == int(counts.sum()) and np.isfinite(scores).all(),
        "RACE_SCORES_INVALID",
    )
    maximum = np.maximum.reduceat(scores, starts)
    values = np.exp(scores - np.repeat(maximum, counts))
    return values / np.repeat(np.add.reduceat(values, starts), counts)


def probabilities(scores, sizes):
    counts, starts = layout(sizes, len(scores))
    return _probabilities(scores, counts, starts)


def validate_labels(labels, sizes):
    labels = np.asarray(labels, dtype=np.float64)
    counts, starts = layout(sizes, len(labels))
    require(
        labels.ndim == 1
        and np.isfinite(labels).all()
        and np.isin(labels, (0.0, 1.0)).all()
        and (np.add.reduceat(labels, starts) == 1).all(),
        "COMPLETE_UNIQUE_WINNER_REQUIRED",
    )
    return labels, counts, starts


def conditional_objective(sizes, expected_labels):
    expected, counts, starts = validate_labels(expected_labels, sizes)
    expected = expected.copy()

    def calculate(scores, dataset):
        labels = np.asarray(dataset.get_label(), dtype=np.float64)
        require(np.array_equal(labels, expected), "OBJECTIVE_LABEL_ORDER_CHANGED")
        require(dataset.get_weight() is None, "OBJECTIVE_UNEXPECTED_WEIGHTS")
        p = _probabilities(scores, counts, starts)
        return p - labels, np.maximum(p * (1 - p), PROFILE["hessian_floor"])

    return calculate


def group_profile(frame, *, labels=True):
    require(
        not frame.duplicated(["race_id", "horse_id"]).any()
        and not frame.duplicated(["race_id", "horse_number"]).any(),
        "GROUP_KEYS_DUPLICATED",
    )
    sizes = sizes_from_ids(frame.race_id.to_numpy())
    if labels:
        validate_labels(frame.won.to_numpy(float), sizes)
    require(
        frame.groupby("race_id", sort=False).race_date.nunique().eq(1).all(), "GROUP_DATE_CONFLICT"
    )
    if "field_size" in frame:
        require(
            frame.groupby("race_id", sort=False)
            .horse_id.transform("size")
            .eq(frame.field_size)
            .all(),
            "GROUP_FIELD_INCOMPLETE",
        )
    return {
        "races": len(sizes),
        "rows": len(frame),
        "sizes_sha256_int64_le": hashlib.sha256(sizes.astype("<i8").tobytes()).hexdigest(),
        "complete_unique_winner_checked": bool(labels),
    }
