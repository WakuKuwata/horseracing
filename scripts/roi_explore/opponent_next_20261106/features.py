"""Strict-past first-next-start evidence from the opponents of each prior race."""
# ruff: noqa: E402 -- numerical thread limits precede native-library imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import unicodedata
import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["oppnext_level_mean", "oppnext_level_last", "oppnext_observation_count", "oppnext_coverage"]
LAST = "oppnext_last_observation_date"
SURFACES = {"芝": "turf", "turf": "turf", "ダ": "dirt", "ダート": "dirt", "dirt": "dirt"}
LAST_RUNS, WINDOW_DAYS, SHRINK, EFOLD_DAYS = 3, 60, 5., 365.
CONFIG = {"features": EXTRA, "last_observation_column": LAST,
    "surface_aliases": SURFACES,
    "first_next": "first next actual STARTED entry across all surfaces; never skip an invalid first next start",
    "target_history": "last3 STARTED canonical-flat R with Rday<T; history need not have a speed observation",
    "eligibility": "opponent exact horse_id differs from target; 0<Sday-Rday<=60; Sday<T; same canonical flat R/S surface; finite saved corrected zS",
    "race_level": "sum(zS)/(n+5) when n>0, otherwise NaN; target horse excluded",
    "level_mean": "exp(-(T-R)/365) weighted mean of available L among fixed last3 R;365-day e-folding",
    "level_last": "L of latest R itself; NaN if latest R has no evidence; never jump to an older valid R",
    "observation_count": "raw opponent-R links; repeated horses/next starts across R are not independent samples",
    "coverage": "sum(n)/sum(all STARTED entries in R minus1); zero if denominator>0 and n0, else NaN",
    "no_history": "mean/last NaN,count0,coverageNaN,last dateNaT",
    "history_limit": LAST_RUNS, "window_days": WINDOW_DAYS, "shrink": SHRINK, "efold_days": EFOLD_DAYS,
    "target_results_or_prices_used": False, "past_R_speed_used": False,
    "provenance": "maximum eligible S calendar day, excluding target horse; not a model feature"}


def surface(value):
    return SURFACES.get(unicodedata.normalize("NFKC", value).strip()) if isinstance(value, str) else None


def calendar(values):
    days = pd.to_datetime(values, errors="raise")
    if days.isna().any() or days.dt.tz is not None or not days.eq(days.dt.normalize()).all():
        raise ValueError("Nonmissing timezone-free calendar days required")
    return days


def identities(frame, columns=KEYS):
    if frame.columns.duplicated().any() or not set(columns).issubset(frame):
        raise ValueError("Missing or duplicate required columns")
    if frame[list(columns)].isna().any().any() or frame.duplicated(list(columns)).any():
        raise ValueError("Missing or duplicate identities")
    for col in columns:
        if any(not isinstance(v, str) or not v for v in frame[col]):
            raise ValueError("Identity values must be nonempty exact strings")


def build_links(races, entries, observations):
    """Keep every STARTED entry; determine S before applying any speed/surface filter."""
    identities(races, ["race_id"])
    identities(entries)
    identities(observations)
    if not {"race_date", "track_type"}.issubset(races) or "entry_status" not in entries:
        raise ValueError("Race dates/surfaces and actual entry status required")
    if not {"race_date", "spdfig_z"}.issubset(observations):
        raise ValueError("Corrected observation date/speed required")
    if not entries.race_id.isin(races.race_id).all() or not observations.race_id.isin(races.race_id).all():
        raise ValueError("Entry/observation without exact race metadata")
    race = races[["race_id", "race_date", "track_type"]].copy()
    race["race_date"] = calendar(race.race_date).to_numpy()
    race["race_surface"] = race.track_type.map(surface)
    started = entries.loc[entries.entry_status.eq("started"), KEYS].merge(race, on="race_id", how="left", sort=False, validate="many_to_one")
    if started.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Ambiguous actual started horse/calendar day")
    z = observations[[*KEYS, "race_date", "spdfig_z"]].copy()
    z["race_date"] = calendar(z.race_date).to_numpy()
    if not np.isfinite(z.spdfig_z.to_numpy(float)).all() or z.spdfig_z.abs().gt(5).any():
        raise ValueError("Saved corrected observation pool must retain finite clipped z")
    aligned = z.merge(race[["race_id", "race_date"]], on="race_id", validate="many_to_one", suffixes=("", "_metadata"))
    if not np.array_equal(aligned.race_date.to_numpy(dtype="datetime64[ns]"), aligned.race_date_metadata.to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Corrected observation and exact race calendar date mismatch")
    if not pd.MultiIndex.from_frame(z[KEYS]).isin(pd.MultiIndex.from_frame(started[KEYS])).all():
        raise ValueError("Corrected observation does not belong to an actual STARTED entry")
    # Sorting all actual starts first is essential: missing z or a hurdle next start blocks later starts.
    result = started.sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True)
    shifted = result.groupby("horse_id", sort=False)[["race_id", "race_date", "race_surface"]].shift(-1)
    for old, new in (("race_id", "next_race_id"), ("race_date", "next_race_date"), ("race_surface", "next_surface")):
        result[new] = shifted[old].to_numpy()
    next_z = z[[*KEYS, "spdfig_z"]].rename(columns={"race_id": "next_race_id", "spdfig_z": "next_spdfig_z"})
    result = result.merge(next_z, on=["next_race_id", "horse_id"], how="left", sort=False, validate="many_to_one")
    result["next_gap_days"] = (result.next_race_date-result.race_date).dt.days
    result["race_started_count"] = result.groupby("race_id", sort=False).horse_id.transform("size").astype(np.int64)
    has_next = result.next_race_id.notna()
    within = has_next & result.next_gap_days.gt(0) & result.next_gap_days.le(WINDOW_DAYS)
    same = result.race_surface.notna() & result.next_surface.eq(result.race_surface)
    finite = np.isfinite(result.next_spdfig_z.to_numpy(float))
    result["eligible_before_target_cutoff"] = within & same & finite
    # Disjoint first-failure reasons retain all links including missing evidence.
    result["eligibility_reason"] = np.select(
        [~has_next, ~within, ~same, ~finite],
        ["no_next_start", "outside_60_days", "different_or_nonflat_surface", "missing_next_speed"], default="eligible")
    result.attrs["link_audit"] = {"all_entries": len(entries), "started_entries": len(result),
        "cancelled_or_other_entries": len(entries)-len(result), "corrected_observations": len(z),
        "reasons": {str(k): int(v) for k, v in result.eligibility_reason.value_counts().items()}}
    return result


def history_features(links, targets):
    """Evaluate all four features in input order with strict R<S<T and self exclusion."""
    links = links.reset_index(drop=True)
    identities(links)
    identities(targets)
    days = calendar(targets.race_date).to_numpy(dtype="datetime64[D]")
    required = ["race_date", "race_surface", "next_race_date", "next_spdfig_z", "race_started_count", "eligible_before_target_cutoff"]
    if not set(required).issubset(links):
        raise ValueError("Incomplete immutable first-next link table")
    rdays = calendar(links.race_date).to_numpy(dtype="datetime64[D]")
    sdays = pd.to_datetime(links.next_race_date).to_numpy(dtype="datetime64[D]")
    if links.assign(_day=rdays).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous started horse/calendar day")
    eligible = links.eligible_before_target_cutoff.to_numpy(bool)
    if np.any(eligible & (~(sdays > rdays) | ((sdays-rdays).astype("timedelta64[D]").astype(float) > WINDOW_DAYS))):
        raise ValueError("Eligible first-next chronology/window invalid")
    if not np.isfinite(links.loc[eligible, "next_spdfig_z"].to_numpy(float)).all():
        raise ValueError("Eligible first-next speed must be finite")
    values = np.full((len(targets), 4), np.nan, dtype=np.float64)
    values[:, 2] = 0.
    last = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    target_map = {h: np.asarray(ix) for h, ix in targets.groupby("horse_id", sort=False).indices.items()}
    race_ids = links.race_id.to_numpy()
    queries = []
    flat = links.race_surface.notna().to_numpy()
    for horse, group in links.loc[flat].groupby("horse_id", sort=False):
        ix = target_map.get(horse)
        if ix is None:
            continue
        history = group.index.to_numpy()
        history = history[np.argsort(rdays[history], kind="stable")]
        position = np.searchsorted(rdays[history], days[ix], side="left")
        for lag in range(LAST_RUNS):
            mask = position > lag
            if mask.any():
                own = history[position[mask]-lag-1]
                queries.append(pd.DataFrame({"target": ix[mask], "own_link": own, "lag": lag,
                    "race_id": race_ids[own]}))
    if not queries:
        query = pd.DataFrame(columns=["target", "own_link", "lag", "race_id"])
    else:
        query = pd.concat(queries, ignore_index=True)
    m = len(query)
    qn, qden, qlevel = np.zeros(m), np.zeros(m), np.full(m, np.nan)
    qlast = np.full(m, np.datetime64("NaT", "D"), dtype="datetime64[D]")
    z = links.next_spdfig_z.to_numpy(float)
    eligible_groups = {r: np.asarray(ix) for r, ix in links.loc[eligible].groupby("race_id", sort=False).indices.items()}
    # pandas group indices above are relative to the eligible subset; map to original links.
    eligible_index = np.flatnonzero(eligible)
    excluded_own, hidden_not_yet, with_evidence = 0, 0, 0
    for race_id, positions in query.groupby("race_id", sort=False).indices.items():
        positions = np.asarray(positions)
        target_idx = query.target.to_numpy()[positions].astype(np.int64)
        own_idx = query.own_link.to_numpy()[positions].astype(np.int64)
        qden[positions] = links.race_started_count.to_numpy()[own_idx]-1
        erel = eligible_groups.get(race_id)
        if erel is None:
            continue
        evidence = eligible_index[erel]
        evidence = evidence[np.argsort(sdays[evidence], kind="stable")]
        next_days = sdays[evidence]
        end = np.searchsorted(next_days, days[target_idx], side="left")
        prefix = np.r_[0., np.cumsum(z[evidence])]
        own_included = eligible[own_idx] & (sdays[own_idx] < days[target_idx])
        n = end-own_included.astype(np.int64)
        total = prefix[end]-np.where(own_included, z[own_idx], 0.)
        qn[positions] = n
        has = n > 0
        qlevel[positions[has]] = total[has]/(n[has]+SHRINK)
        own_position = {int(v): i for i, v in enumerate(evidence)}
        own_pos = np.array([own_position.get(int(v), -1) for v in own_idx])
        latest = end-1
        latest -= own_included & (own_pos == latest)
        qlast[positions[has]] = next_days[latest[has]]
        excluded_own += int(own_included.sum())
        hidden_not_yet += int((len(evidence)-end).sum())
        with_evidence += int(has.sum())
    if m:
        ti = query.target.to_numpy(dtype=np.int64)
        own = query.own_link.to_numpy(dtype=np.int64)
        # The latest R is included even when its level is missing.
        latest = query.lag.to_numpy() == 0
        values[ti[latest], 1] = qlevel[latest]
        values[:, 2] = np.bincount(ti, weights=qn, minlength=len(targets))
        denominator = np.bincount(ti, weights=qden, minlength=len(targets))
        positive_den = denominator > 0
        values[positive_den, 3] = values[positive_den, 2]/denominator[positive_den]
        usable = np.isfinite(qlevel)
        # At most three R per target; max shifting keeps arbitrarily old histories stable.
        logw = -(days[ti]-rdays[own]).astype("timedelta64[D]").astype(float)/EFOLD_DAYS
        maxima = np.full(len(targets), -np.inf)
        np.maximum.at(maxima, ti[usable], logw[usable])
        weights = np.exp(logw[usable]-maxima[ti[usable]])
        total = np.bincount(ti[usable], weights=weights, minlength=len(targets))
        weighted = np.bincount(ti[usable], weights=weights*qlevel[usable], minlength=len(targets))
        observed = total > 0
        values[observed, 0] = weighted[observed]/total[observed]
        encoded = np.full(len(targets), np.iinfo(np.int64).min, dtype=np.int64)
        np.maximum.at(encoded, ti[usable], qlast[usable].astype(np.int64))
        last[observed] = encoded[observed].astype("datetime64[D]").astype("datetime64[ns]")
        if not (last[observed] < days[observed]).all():
            raise ValueError("Same-day/future opponent evidence entered features")
        histories = np.bincount(ti, minlength=len(targets))
    else:
        histories = np.zeros(len(targets), dtype=np.int64)
    result = targets[KEYS].reset_index(drop=True).copy()
    for j, name in enumerate(EXTRA):
        result[name] = values[:, j]
    result[LAST] = last
    result.attrs["feature_audit"] = {"target_rows": len(targets), "started_link_rows": len(links),
        "target_no_flat_history_rows": int((histories == 0).sum()), "selected_target_R_links": m,
        "selected_target_R_with_evidence": with_evidence,
        "target_with_evidence_rows": int((values[:, 2] > 0).sum()),
        "opponent_R_observation_links_used": int(qn.sum()),
        "self_links_excluded_after_cutoff": excluded_own,
        "eligible_links_hidden_by_same_or_future_target_day": hidden_not_yet,
        "strict_past_all_observed_dates": True,
        "eligible_links_before_target_cutoff": int(eligible.sum()),
        "eligibility_reasons": {str(k): int(v) for k, v in links.eligibility_reason.value_counts().items()}}
    return result
