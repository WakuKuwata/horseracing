"""Build turf pace-pressure inputs from signed formal race history."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import ability_ablation as ability
from . import step23_market_turf_holdout as shared

KEYS = shared.KEYS
RACE = KEYS[:2]
LAG, LOOKBACK, STARTS = 7, 540, 5
EXPECTED, FORWARD, PROGRESS, CLOSING = EXTRA = (
    "turf_expected_forward_rivals",
    "turf_forward_propensity_x_rival_share",
    "turf_rear_progress_x_pace_pressure",
    "turf_closing_3f_x_pace_pressure",
)
FORM_COLUMNS = (*KEYS, "corner_1", "corner_2", "corner_3", "abnormal_code", "finish_order", "last_3f")


def _lagged_starts(query, history, measures):
    facts = shared.flat._order(history)
    shared.c.require(
        not facts.duplicated(["horse_id", "race_date"]).any(),
        "TURF_PRESSURE_MULTIPLE_STARTS_PER_HORSE_DAY",
    )
    facts = facts.assign(seen=pd.to_datetime(facts.race_date))
    values = ["seen", *measures]
    grouped = facts.groupby("horse_id", sort=False)[values]
    lags = pd.concat([grouped.shift(i).add_suffix(f"_{i}") for i in range(STARTS)], axis=1)
    ledger = lags.assign(horse_id=facts.horse_id, effective_on=facts.seen + pd.Timedelta(days=LAG))
    day = pd.to_datetime(query.race_date)
    records = ability._asof(query, ledger, ["horse_id"], day)
    seen = records[[f"seen_{i}" for i in range(STARTS)]].to_numpy(dtype="datetime64[ns]")
    today = day.to_numpy(dtype="datetime64[ns]")[:, None]
    valid = (seen >= today - np.timedelta64(LOOKBACK, "D")) & (seen <= today - np.timedelta64(LAG, "D"))
    values = {k: records[[f"{k}_{i}" for i in range(STARTS)]].to_numpy(float, na_value=np.nan)
              for k in measures}
    return {k: np.where(valid, column, np.nan) for k, column in values.items()}


def _event_facts(form):
    group = [form.race_date, form.race_id]
    field = form.horse_number.groupby(group).transform("size")
    divisor = field.sub(1).where(field.ge(2))
    corners = form[["corner_1", "corner_2", "corner_3"]].astype(float)
    first = corners.where(corners.ge(1) & corners.le(field, axis=0)).bfill(axis=1).iloc[:, 0]
    early = first.sub(1).div(divisor)
    finished = form.abnormal_code.eq(0) & form.finish_order.between(1, field)
    from_rear = finished & early.ge(.5)
    closing = form.last_3f.where(finished & form.last_3f.between(27, 52))
    by_race = closing.groupby(group)
    count = by_race.transform("count")
    rank = by_race.rank(ascending=True, method="average").sub(1).div(count.sub(1).where(count.ge(4)))
    return form[KEYS].assign(
        early=early,
        gain=first.sub(form.finish_order).div(divisor).where(from_rear),
        closing=rank.rsub(.5).where(from_rear),
    )


def _propensity(rows, facts):
    early = _lagged_starts(rows, facts, ["early"])["early"]
    valid = np.isfinite(early).sum(axis=1)
    front = (early <= .25).sum(axis=1)
    return pd.Series(np.where(valid > 0, (front + 1) / (valid + 4), np.nan), index=rows.index)


def _peer_context(rows, propensity):
    group = [rows.race_date, rows.race_id]
    full = propensity.groupby(group).transform("size").sub(1)
    supported = propensity.notna().groupby(group).transform("sum").sub(propensity.notna().astype(int))
    summed = propensity.fillna(0).groupby(group).transform("sum").sub(propensity.fillna(0))
    valid = supported.ge(3) & supported.mul(2).ge(full)
    share = summed.div(supported.where(valid))
    return share, share.mul(full)


def _conditional_form(rows, past):
    recent = _lagged_starts(rows, past, ["high_weight", "gain", "closing"])
    estimates = []
    for kind in ("gain", "closing"):
        value = recent[kind]
        weights = np.where(np.isfinite(value) & np.isfinite(recent["high_weight"]), recent["high_weight"], 0)
        total = weights.sum(axis=1)
        averaged = np.where(weights > 0, weights*value, 0).sum(axis=1) / (1 + total)
        estimates.append(np.where(total > 0, averaged, np.nan))
    return estimates


def project(turf, form):
    """Project the registered features without any target-race result or price."""
    facts = _event_facts(form)
    history_front = _propensity(facts, facts)
    history_share, _ = _peer_context(facts, history_front)
    facts["high_weight"] = history_share.sub(.25).div(.25).clip(0, 1)
    today_front = _propensity(turf, facts)
    today_share, expected = _peer_context(turf, today_front)
    late_progress, closing = _conditional_form(turf, facts)
    return turf[KEYS].assign(**{
        EXPECTED: expected,
        FORWARD: today_front * today_share,
        PROGRESS: late_progress * today_share,
        CLOSING: closing * today_share,
    })


def add_features(training, pins):
    manifest_dir = shared.base.start.BACKFILL.RELEASE.parent
    manifest = shared.flat.production._doc(manifest_dir / "manifest.json", "release_sha", pins)
    form = shared.flat._checked_file(manifest_dir / "form.parquet", manifest["files"]["form.parquet"], pins)
    script = Path(__file__).resolve()
    pins[str(script)] = shared.c.file_sha(script)
    turf = training.loc[training.track_code.eq(1), KEYS]
    begin = (pd.Timestamp(turf.race_date.min()) - pd.Timedelta(days=2*LOOKBACK)).date().isoformat()
    end = (pd.Timestamp(turf.race_date.max()) - pd.Timedelta(days=LAG)).date().isoformat()
    history = pd.read_parquet(form, columns=list(FORM_COLUMNS),
                              filters=[("track_code", "=", 1), ("race_date", ">=", begin), ("race_date", "<=", end)])
    result = project(turf, history)
    joined = shared.flat._order(training.merge(result, how="left", on=KEYS, validate="one_to_one"))
    receipt = {
        "history_file_sha256": manifest["files"]["form.parquet"],
        "history_rows": len(history), "first_history": history.race_date.min(), "last_history": history.race_date.max(),
        "feature_coverage": {c: int(result[c].notna().sum()) for c in EXTRA},
        "turf_rows": len(turf), "current_market_inputs": [],
    }
    return joined, receipt
