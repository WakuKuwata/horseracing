"""As-of sire clock response to distance changes and the first three starts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_maternal_clock_features import KEYS

SURFACES = ("芝", "ダ")
MIN_SIRE_PAIRS = 5
SIRE_SHRINKAGE = 20.0
RIDGE = 10.0
FOLLOWUP_DAYS = 365
RACE_CONTEXT = ["track_type", "distance", "class_rank", "career_starts"]
ANCHOR_CONTEXT = {
    "race_id": "anchor_race_id",
    "race_date": "anchor_date",
    "track_type": "anchor_surface",
    "distance": "anchor_distance",
    "class_rank": "anchor_class_rank",
}
DESIGN = ["anchor_clock", "log_gap", "log_distance_change", "class_change", "age_in_years"]


def _candidates(history):
    ordered = history[[*KEYS, *RACE_CONTEXT]].sort_values(["horse_id", "race_date"], kind="stable")
    assert not ordered.duplicated(["horse_id", "race_date"]).any()
    horse = ordered.groupby("horse_id", sort=False)
    assert horse.cumcount().eq(ordered.career_starts).all()
    assert ordered.track_type.isin(SURFACES).all()
    ordered = ordered.loc[ordered.horse_id.str[:4].ge("2005")].copy()
    previous = ordered.groupby("horse_id", sort=False)[list(ANCHOR_CONTEXT)].shift().rename(columns=ANCHOR_CONTEXT)
    delta = ordered.distance.sub(previous.anchor_distance)
    major = previous.anchor_surface.eq(ordered.track_type) & delta.abs().ge(400)
    dist = ordered.loc[major].join(previous.loc[major])
    dist["stratum"] = np.where(delta.loc[major].gt(0), 1, -1)
    dist = dist.drop_duplicates(["horse_id", "stratum"], keep="first")
    dist = dist.loc[dist.career_starts.between(1, 2)].copy()

    debut = ordered.loc[ordered.career_starts.eq(0), KEYS + RACE_CONTEXT]
    growth = ordered.loc[ordered.career_starts.between(1, 2)].merge(
        debut[["horse_id", *ANCHOR_CONTEXT]].rename(columns=ANCHOR_CONTEXT),
        on="horse_id",
        validate="many_to_one",
    )
    growth = growth.loc[growth.track_type.eq(growth.anchor_surface)].copy()
    growth["stratum"] = growth.career_starts.astype(int)
    assert not growth.duplicated(["horse_id", "stratum"]).any()
    return dist, growth, debut


def _attach_context(events, keys, clock):
    race = events.merge(keys, on=["race_date", "horse_id"], how="left", validate="many_to_one")
    previous = clock.rename(columns={"race_id": "anchor_race_id", "race_date": "anchor_date",
                                    "clock_target": "anchor_clock"})
    race = race.merge(previous, on=["anchor_race_id", "horse_id", "anchor_date"],
                      how="left", validate="many_to_one")
    day = pd.to_datetime(race.race_date)
    gap = (day - pd.to_datetime(race.anchor_date)).dt.days
    birthday = pd.to_datetime(race.birth_date)
    assert gap.gt(0).all() and race.distance.gt(0).all() and race.anchor_distance.gt(0).all()
    assert day.loc[birthday.notna()].gt(birthday.dropna()).all()
    race["gap_days"] = gap
    race["log_gap"] = np.log1p(gap)
    race["log_distance_change"] = np.log(race.distance / race.anchor_distance)
    race["class_change"] = race.class_rank - race.anchor_class_rank
    race["age_in_years"] = (day - birthday).dt.days / 365.25
    return race


def _fit_expected(samples, target):
    """Fit an outcome model on one historical surface and transition only."""
    assert len(samples) > 0 and not set(samples.horse_id).intersection(target.horse_id)
    inputs = samples[DESIGN].to_numpy(float)
    observed = np.isfinite(inputs)
    means = np.divide(np.where(observed, inputs, 0.0).sum(axis=0), observed.sum(axis=0),
                      out=np.zeros(inputs.shape[1]), where=observed.any(axis=0))
    filled = np.where(observed, inputs, means)
    scales = np.maximum(filled.std(axis=0), 1e-8)
    design = (filled - means) / scales
    y = samples.clock_target.to_numpy(float) - samples.anchor_clock.to_numpy(float)
    center = y.mean()
    beta = np.linalg.solve(design.T @ design + RIDGE * np.eye(design.shape[1]), design.T @ (y - center))
    target_inputs = target[DESIGN].to_numpy(float)
    scaled = (np.where(np.isfinite(target_inputs), target_inputs, means) - means) / scales
    return samples.assign(residual=y - center - design @ beta), center + scaled @ beta


def _estimate_season(eligible, teachers, debut, year, *, growth):
    cutoff = f"{year}-01-01"
    deadline = (pd.Timestamp(cutoff) - pd.Timedelta(days=FOLLOWUP_DAYS)).date().isoformat()
    prior = teachers.loc[teachers.race_date.lt(cutoff)]
    if growth:
        prior = prior.loc[prior.anchor_date.lt(deadline) & prior.gap_days.le(FOLLOWUP_DAYS)]
        opportunities = debut.loc[debut.race_date.lt(deadline) & debut.sire.notna()]
        prior = prior.merge(
            opportunities[["horse_id", "sire"]], on="horse_id", suffixes=("", "_debut"),
            how="inner", validate="many_to_one",
        )
        prior = prior.loc[prior.sire.eq(prior.sire_debut)]
    sections = []
    for (surface, step), block in eligible.groupby(["track_type", "stratum"], sort=False):
        block = block.copy()
        candidates = prior.loc[prior.track_type.eq(surface) & prior.stratum.eq(step)]
        candidates = candidates.loc[~candidates.horse_id.isin(block.horse_id)]
        if candidates.empty:
            generic = np.full(len(block), np.nan)
            support = pd.DataFrame(columns=["sum", "size"])
        else:
            history, generic = _fit_expected(candidates, block)
            assert not history.horse_id.duplicated().any()
            support = history.groupby("sire").residual.agg(["sum", "size"])
        block["ctrl_generic_clock_delta"] = generic
        block["ctrl_sire_known"] = block.sire.notna().astype(float)
        n = block.sire.map(support["size"]).fillna(0).to_numpy(float)
        score = block.sire.map(support["sum"]).to_numpy(float) / (n + SIRE_SHRINKAGE)
        block["ctrl_sire_pair_count"] = np.log1p(n)
        block["ctrl_sire_pair_supported"] = (n >= MIN_SIRE_PAIRS).astype(float)
        block["blood_sire_clock_delta"] = np.where(n >= MIN_SIRE_PAIRS, score, np.nan)
        if growth:
            births = opportunities.loc[opportunities.track_type.eq(surface)]
            births = births.loc[~births.horse_id.isin(block.horse_id)]
            total = block.sire.map(births.groupby("sire").horse_id.nunique()).fillna(0).to_numpy(float)
            assert (n <= total).all()
            block["ctrl_sire_debut_count"] = np.log1p(total)
            block["ctrl_sire_clock_pair_share"] = np.divide(
                n, total, out=np.full(len(n), np.nan), where=total > 0,
            )
        sections.append(block)
    return pd.concat(sections, ignore_index=True) if sections else eligible


def _build(targets, events, debut, keys, clock, *, growth):
    events = _attach_context(events, keys, clock)
    if growth:
        events = events.loc[events.anchor_clock.notna()].copy()
        debut = debut.merge(keys[["race_date", "horse_id", "sire"]],
                            on=["race_date", "horse_id"], how="left", validate="one_to_one")
    teachers = events.loc[events.anchor_clock.notna()].merge(clock, on=KEYS, validate="one_to_one")
    eligible = targets.merge(events, on=KEYS, how="inner", validate="one_to_one")
    estimate = [
        _estimate_season(rows, teachers, debut, int(year), growth=growth)
        for year, rows in eligible.groupby(eligible.race_date.str[:4], sort=True)
    ]
    controls = ["ctrl_eligible", "ctrl_stage_or_direction", "ctrl_anchor_clock",
                "ctrl_log_gap", "ctrl_log_distance_change", "ctrl_age_in_years",
                "ctrl_generic_clock_delta", "ctrl_sire_known", "ctrl_sire_pair_count",
                "ctrl_sire_pair_supported"]
    if growth:
        controls += ["ctrl_sire_debut_count", "ctrl_sire_clock_pair_share"]
    columns = [*KEYS, "eligible", *controls, "blood_sire_clock_delta"]
    if estimate:
        signal = pd.concat(estimate, ignore_index=True)
        signal = signal.assign(
            eligible=True, ctrl_eligible=1.0, ctrl_stage_or_direction=signal.stratum.astype(float),
            ctrl_anchor_clock=signal.anchor_clock, ctrl_log_gap=signal.log_gap,
            ctrl_log_distance_change=signal.log_distance_change, ctrl_age_in_years=signal.age_in_years,
        )[columns]
    else:
        signal = eligible.reindex(columns=columns)
    result = targets.merge(signal, on=KEYS, how="left", validate="one_to_one", sort=False)
    result["eligible"] = result.eligible.eq(True)
    assert result[KEYS].equals(targets[KEYS].reset_index(drop=True))
    assert not result.loc[~result.eligible, columns[4:]].notna().any().any()
    return result


def build_distance_growth(targets, history, keys, clock):
    """Return aligned control and sire signals for the two retrospective tests."""
    targets = targets[KEYS].reset_index(drop=True)
    keys = keys[["race_date", "horse_id", "sire", "birth_date"]]
    assert not keys.duplicated(["race_date", "horse_id"]).any() and not clock.duplicated(KEYS).any()
    assert clock.reference_last_day.lt(clock.race_date).all() and np.isfinite(clock.clock_target).all()
    clock = clock[KEYS + ["clock_target"]]
    dist, growth, debut = _candidates(history)
    return {
        "distance": _build(targets, dist, debut, keys, clock, growth=False),
        "growth": _build(targets, growth, debut, keys, clock, growth=True),
    }
