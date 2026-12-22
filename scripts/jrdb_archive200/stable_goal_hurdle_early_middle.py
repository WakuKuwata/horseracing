"""Fit the shipped hurdle v5 and v6 recipes on earlier out-of-fold predictions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import stable_obstacle_shift_release as v6
from . import stable_v12_v4_joint_scores as scoring

v5 = v6.v5
common, hierarchy, risk, transfer = v5.common, v5.hierarchy, v5.risk, v5.transfer
KEYS = list(v5.KEYS)


@dataclass(frozen=True)
class Projection:
    """Historical form and bridge conditions shared by all probability arms."""

    keys: pd.MultiIndex
    form: np.ndarray
    bridged: dict[str, bool]

    def support(self, rows):
        slots = self.keys.get_indexer(pd.MultiIndex.from_frame(rows[KEYS]))
        common.require((slots >= 0).all(), "HURDLE_EARLY_MIDDLE_MISSING_RUNNER")
        return rows[v5.CARD].reset_index(drop=True), self.form[slots]


def project(rows, history):
    """Project revised JRDB observations, using only D−7 or earlier for each race."""
    common.require(
        not rows.empty and not rows[KEYS].duplicated().any(),
        "HURDLE_EARLY_MIDDLE_ROSTER",
    )
    final_day = date.fromisoformat(rows.race_date.max()) - timedelta(days=risk.LAG)
    prior = history.loc[history.race_date.le(final_day.isoformat())]
    # Derive within-race history before filtering it to target horses.
    ledger = risk._ledger(prior[risk.study.HISTORY_COLUMNS], pd.Index(rows.horse_id))
    form = risk._form(ledger, rows)

    jumps = prior.loc[
        prior.track_code.eq(3), [*KEYS, "track_code", "venue_code", "distance"]
    ]
    bridged = {}
    for stamp, card in rows.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        earliest = (day - timedelta(days=v6.GATE_DAYS)).isoformat()
        latest = (day - timedelta(days=risk.LAG)).isoformat()
        current = card.assign(venue_code=card.venue)
        previous = jumps.loc[jumps.race_date.between(earliest, latest)]
        bridged.update(v6._bridged(current, previous, day))
    common.require(
        bridged.keys() == set(rows.race_id.astype(str))
        and form.shape == (len(rows), 32)
        and np.isfinite(form).all(),
        "HURDLE_EARLY_MIDDLE_PROJECTION_INCOMPLETE",
    )
    return Projection(pd.MultiIndex.from_frame(rows[KEYS]), form, bridged)


def _panel(rows, probabilities):
    panel = risk.ref._panel(rows, probabilities)
    pd.testing.assert_frame_equal(
        panel.rows[KEYS], rows[KEYS].reset_index(drop=True), check_dtype=False
    )
    return panel


def _guard(panel, parent_fallback):
    eligible = ~panel.rows.race_id.isin(set(parent_fallback or ())).to_numpy(bool)
    hierarchy._check_order(panel, eligible)
    common.require(eligible.any(), "HURDLE_EARLY_MIDDLE_EMPTY_FIT")
    return eligible


def fit_v5(rows, p4, projection, *, parent_fallback=None):
    """Fit support shrinkage on complete fields with eligible prior v4 forecasts."""
    panel = _panel(rows, p4)
    _, history = projection.support(rows)
    design = hierarchy._design(panel, history)
    eligible = _guard(panel, parent_fallback)
    weights = eligible / panel.sizes[panel.races]
    support = transfer._context_meta(design, weights, panel.races)
    beta = transfer._fit_rank(panel, design, eligible, v5.RECIPE, support)
    return beta, support


def apply_v5(rows, p4, projection, coefficients, *, parent_fallback=None):
    return v5._apply(
        rows,
        p4,
        coefficients,
        projected=projection.support(rows),
        parent_fallback=parent_fallback,
    )


def fit_v6(rows, p4, p5, *, parent_fallback=None):
    """Fit the shipped paid-place loss on chronological v5 versus v4 changes."""
    panel = _panel(rows, p5)
    eligible = _guard(panel, parent_fallback)
    bounds = np.r_[panel.starts, len(panel.p)]
    blocks = (
        v6._design(panel.p[start:stop], p4[start:stop])
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
    )
    design = np.concatenate(list(blocks), axis=0)
    # In the shipped study the bridge condition gates application only. Fit
    # on every eligible parent field, using HJC to define the paid-place loss.
    training = _panel(rows.loc[eligible], panel.p[eligible])
    return scoring._fit(
        training, design[eligible], v6.RECIPE["objective"], v6.RECIPE["penalty"]
    )


def apply_v6(rows, p4, p5, projection, coefficients, *, parent_fallback=None):
    return v6._apply(
        rows,
        p5,
        p4,
        coefficients,
        bridged=projection.bridged,
        parent_fallback=parent_fallback,
    )
