"""Materialize prior-year sire pace and workout response for the annual204 study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts import jrdb_maternal_clock204 as maternal
from scripts.jrdb_maternal_clock_features import KEYS

ROOT = Path(__file__).resolve().parents[1]
KYI_RAW = ROOT / "artifacts/jrdb-loop-probe197/features/kyi_raw.parquet"
SED_BUNDLE = ROOT / "artifacts/source-adoption187/past-base-20261117-v4/base-bundle.json"
KYI_TEN = "jrdb197_k_ten_rank_frac"
PEER_FRONT = "jrdb190_r_peer_front_share"
WORKOUT = "jrdb179_workout_index"
FINISH = "jrdb179_finish_index"
COURSE = "jrdb179_course_type"
SURFACE = "track_type"
CONTEXT = [SURFACE, "trainer_id", COURSE, "rest_band"]
FAMILY = ["sire", SURFACE]
MIN_SIBLINGS = 5
SHRINKAGE = 20
WORK_COLUMNS = KEYS + [SURFACE, "career_starts", "trainer_id", "days_since_last", WORKOUT, FINISH, COURSE]


def pace_source_refs():
    bundle = maternal.C.sealed(maternal.C.read(SED_BUNDLE), "receipt_sha")
    assert bundle["status"] == "SEALED_FORMAL_PAST_BASE" and bundle["reference_181_all_cells_equal"] is True
    return {
        "sed_bundle": maternal.E.as_ref(SED_BUNDLE),
        "sed_proof": {"path": bundle["proof_path"], "sha256": bundle["proof_file_sha"]},
        "sed_facts": {"path": bundle["facts_path"], "sha256": bundle["facts_file_sha"]},
        "kyi_raw": maternal.E.as_ref(KYI_RAW),
    }


def actual_pace(history):
    source = pace_source_refs()
    maternal.E.verified(source["sed_proof"])
    identity = KEYS + ["horse_number"]
    facts = pd.read_parquet(
        maternal.E.verified(source["sed_facts"]),
        columns=identity + ["estimated_first3f_rank_frac", "early_position_frac", "last3f_rank_frac"],
    )
    facts = history[identity].merge(facts, on=identity, how="inner", validate="one_to_one")
    assert facts[KEYS].equals(history[KEYS].reset_index(drop=True))
    first = facts.estimated_first3f_rank_frac
    corner = facts.early_position_frac
    early = pd.concat([first, corner], axis=1).mean(axis=1)
    return history[KEYS].reset_index(drop=True).assign(
        front=early.le(1 / 3).astype(float).where(early.notna()),
        late=facts.last3f_rank_frac.le(1 / 3).astype(float).where(facts.last3f_rank_frac.notna()),
    )


def field_pressure(targets, raw):
    """Expected pressure from every other entrant in the same archived KYI field."""
    assert not raw.duplicated(["race_id", "horse_id"]).any()
    index = raw.pred_ten_index.where(raw.pred_ten_index.between(-50, 40))
    strengths = np.tanh((index + 14) / 12)
    known = strengths.notna()
    group = strengths.groupby(raw.race_id)
    total = group.transform("sum") - strengths.fillna(0)
    count = group.transform("count") - known.astype(int)
    rated = raw[["race_id", "horse_id"]].assign(pressure=total / count.where(count.gt(0)), peers=count)
    out = targets[KEYS].merge(rated, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    assert out[KEYS].equals(targets[KEYS].reset_index(drop=True))
    return out


def exclude_self(current, one_per_horse, stats):
    """Return prior-year family totals and distinct other-horse support."""
    sums = one_per_horse.groupby(FAMILY)[stats].sum()
    counts = one_per_horse.groupby(FAMILY).size().rename("count")
    family = current[FAMILY].join(sums.join(counts), on=FAMILY, validate="many_to_one")
    own = current[FAMILY + ["horse_id"]].merge(
        one_per_horse, on=FAMILY + ["horse_id"], how="left", validate="many_to_one",
    )
    removed = family[stats].fillna(0).to_numpy() - own[stats].fillna(0).to_numpy()
    other = family["count"].fillna(0).to_numpy() - own[stats[0]].notna().to_numpy()
    assert (other >= 0).all()
    return removed, other


def pace_pattern(targets, keyed_history, pace, raw_kyi):
    peer = field_pressure(targets, raw_kyi)
    start = targets.career_starts.between(0, 2)
    data = keyed_history.merge(pace, on=KEYS, validate="one_to_one")
    source = data.loc[data.career_starts.between(0, 2) & data.sire.notna()]
    # Freeze general control facts before branching on sire availability.
    own_front = (1 - targets[KYI_TEN]).where(targets[KYI_TEN].between(0, 1))
    pressure = peer.pressure
    out = targets[KEYS].assign(
        eligible=start & pressure.notna(),
        ctrl_own_kyi_front=own_front,
        ctrl_kyi_pressure=pressure,
        ctrl_kyi_peers=np.log1p(peer.peers),
        ctrl_history_pressure=targets[PEER_FRONT],
        ctrl_own_x_pressure=own_front * pressure,
        ctrl_front_support=0.0,
        ctrl_late_support=0.0,
        blood_front=np.nan,
        blood_late=np.nan,
    )
    for year, current in targets.groupby("year", sort=True):
        past = source.loc[source.race_date.lt(f"{year}-01-01")]
        assert past.empty or past.race_date.max() < current.race_date.min()
        for signal in ("front", "late"):
            one = past.groupby(FAMILY + ["horse_id"], as_index=False)[signal].mean().dropna(subset=[signal])
            total, count = exclude_self(current, one, [signal])
            # Early-third expectation is fixed. Shrink sparse deviations toward zero.
            change = (total[:, 0] - count / 3) / (count + SHRINKAGE)
            out.loc[current.index, f"ctrl_{signal}_support"] = np.log1p(count)
            out.loc[current.index, f"blood_{signal}"] = np.where(count >= MIN_SIBLINGS, change, np.nan)
    out["ctrl_front_supported"] = out.blood_front.notna().astype(float)
    out["ctrl_late_supported"] = out.blood_late.notna().astype(float)
    out["blood_front_x_pressure"] = out.blood_front * pressure
    out["blood_late_x_pressure"] = out.blood_late * pressure
    return out


def workout_context(frame):
    out = frame.copy()
    for column in ("trainer_id", COURSE):
        out[column] = out[column].astype("string").fillna("missing")
    out["rest_band"] = pd.cut(
        out.days_since_last, [-np.inf, 21, 55, 120, np.inf], labels=["fresh", "regular", "break", "long"],
    ).astype("string").fillna("missing")
    for column in (WORKOUT, FINISH):
        out[column] = pd.to_numeric(out[column], errors="raise").where(out[column].between(1, 100))
    return out


def group_centers(past, targets):
    columns = [WORKOUT, FINISH, "clock_target"]
    group = past.groupby(CONTEXT)
    counts = group[columns].count()
    means = (group[columns].sum() + SHRINKAGE * past[columns].mean()) / (counts + SHRINKAGE)
    return [frame[CONTEXT].join(means, on=CONTEXT, validate="many_to_one")[columns]
            .fillna(past[columns].mean())
            for frame in (past, targets)]


def workout_pattern(targets, keyed_history, clock, work):
    """A regularized sire-specific workout slope beyond a prior-year shared slope."""
    history = keyed_history[WORK_COLUMNS + ["sire"]]
    if work is not None:
        columns = KEYS + [WORKOUT, FINISH, COURSE]
        history = history.drop(columns=columns[len(KEYS):]).merge(
            work[columns], on=KEYS, how="left", validate="one_to_one",
        )
    history = workout_context(history)
    forecast = targets[KEYS + ["year", "career_starts", SURFACE, "sire"]].merge(
        history[KEYS + ["trainer_id", COURSE, "rest_band", WORKOUT, FINISH]],
        on=KEYS, how="left", validate="one_to_one",
    )
    assert forecast[KEYS].equals(targets[KEYS].reset_index(drop=True))
    start = forecast.career_starts.between(0, 2)
    out = forecast[KEYS].assign(
        eligible=start & forecast[WORKOUT].notna(),
        ctrl_workout=forecast[WORKOUT] / 10,
        ctrl_finish=forecast[FINISH] / 10,
        ctrl_conditioned_workout=np.nan,
        ctrl_conditioned_finish=np.nan,
        ctrl_sire_support=0.0,
        blood_workout_response=np.nan,
    )
    clock_values = clock[KEYS + ["clock_target", "reference_last_day"]]
    assert clock_values.reference_last_day.lt(clock_values.race_date).all()
    history = history.loc[history.career_starts.between(0, 2) & history[WORKOUT].notna()]
    history = history.merge(clock_values, on=KEYS, how="inner", validate="one_to_one")
    assert np.isfinite(history.clock_target).all()
    for year, current in forecast.groupby("year", sort=True):
        past = history.loc[history.race_date.lt(f"{year}-01-01")]
        if past.empty:
            continue
        assert past.race_date.max() < current.race_date.min()
        reference, current_reference = group_centers(past, current)
        past_x = ((past[[WORKOUT, FINISH]] - reference[[WORKOUT, FINISH]]) / 10).clip(-4, 4)
        current_x = ((current[[WORKOUT, FINISH]] - current_reference[[WORKOUT, FINISH]]) / 10).clip(-4, 4)
        y = (past.clock_target - reference.clock_target).clip(-4, 4).to_numpy()
        x = past_x.fillna(0).to_numpy(float)
        beta = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
        residual = y - x @ beta
        contributions = past[FAMILY + ["horse_id"]].assign(cross=x[:, 0] * residual, square=x[:, 0] ** 2)
        one = contributions.dropna(subset=["sire"]).groupby(
            FAMILY + ["horse_id"], as_index=False,
        )[["cross", "square"]].mean()
        total, count = exclude_self(current, one, ["cross", "square"])
        extra_slope = total[:, 0] / (np.maximum(total[:, 1], 0) + SHRINKAGE)
        out.loc[current.index, "ctrl_conditioned_workout"] = current_x[WORKOUT]
        out.loc[current.index, "ctrl_conditioned_finish"] = current_x[FINISH]
        out.loc[current.index, "ctrl_sire_support"] = np.log1p(count)
        out.loc[current.index, "blood_workout_response"] = current_x[WORKOUT] * np.where(
            count >= MIN_SIBLINGS, extra_slope, np.nan,
        )
    out["ctrl_workout_supported"] = out.blood_workout_response.notna().astype(float)
    return out


def build_pace_workout(targets, history, keys, clock, work=None):
    """Return both pattern panels aligned to the target rows."""
    dated_horse = ["race_date", "horse_id"]
    identity = keys[dated_horse + ["sire"]]
    targets = targets.drop(columns="sire", errors="ignore").merge(
        identity, on=dated_horse, how="left", validate="many_to_one",
    )
    keyed_history = history.drop(columns="sire", errors="ignore").merge(
        identity, on=dated_horse, how="left", validate="many_to_one",
    )
    assert targets.year.astype(str).eq(targets.race_date.str[:4]).all()
    refs = pace_source_refs()
    raw = pd.read_parquet(
        maternal.E.verified(refs["kyi_raw"]), columns=["race_id", "horse_id", "pred_ten_index"],
    )
    pace = actual_pace(history)
    return {
        "pace": pace_pattern(targets, keyed_history, pace, raw),
        "workout": workout_pattern(targets, keyed_history, clock, work),
    }
