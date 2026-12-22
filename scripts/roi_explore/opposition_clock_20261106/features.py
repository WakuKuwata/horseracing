"""Revalue a prior clock against its opponents' strictly pre-race speed ability."""
# ruff: noqa: E402 -- numerical thread limits precede library imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import unicodedata
import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["oc_spdfig_recent3", "oc_spdfig_last", "oc_adjusted_share3", "oc_donor_count_mean3"]
LAST = "oc_last_observation_date"
SURFACES = {"芝": "turf", "turf": "turf", "ダ": "dirt", "ダート": "dirt", "dirt": "dirt"}
MIN_PRIOR, MIN_PEERS, SHRINK_PEERS, RESIDUAL_CLIP = 3, 3, 3., 2.
PRIOR_COLUMNS = ["oc_prior_count", "oc_prior3_mean", "oc_prior_last_date"]
for _k in (1, 2, 3):
    PRIOR_COLUMNS += [f"oc_prior{_k}_race_id", f"oc_prior{_k}_date"]
CLOCK_COLUMNS = ["oc_residual", "oc_peer_count", "oc_peer_residual_median", "oc_peer_prior_last_date", "oc_correction", "oc_revalued_z", "oc_eligible"]
PRIOR_GRAPH_COLUMNS = KEYS + ["race_date", "oc_surface"] + PRIOR_COLUMNS
CLOCK_GRAPH_COLUMNS = KEYS + ["race_date", "oc_surface", "spdfig_z", "oc_prior3_mean"] + CLOCK_COLUMNS
CONFIG = {"features": EXTRA, "last_observation_column": LAST,
    "surface_aliases": SURFACES, "surface_rule": "NFKC/strip and exact aliases; unknown/nonflat cannot donate or receive correction",
    "source": "all original747430 finite V corrected speed observations; pool and original columns immutable",
    "prior_ability": "latest3 valid original V z of exact horse and canonical flat surface, Sday<Rday; require3; never recursively use revalued z",
    "peer_residual": "original V z_o,R minus original-V prior3 ability_o,R",
    "peers": "same exact race_id, finite peer ability and z, exclude focal horse even when focal eligible",
    "correction": "n/(n+3)*clip(median(peer residual),-2,2) if n>=3; otherwise exact0",
    "revalued_z": "original focal V z minus correction; no final clipping, range up to+-7; exact0 correction bit-copies original z",
    "peer_diagnostics": "count1/2 and median retained even below min3; max pre-R source date excludes focal",
    "target_selection": "same original V pool across ALL surfaces; latest up-to3 observations Rday<Tday; do not switch to actual-start or same-surface selection",
    "aggregation": "mean revalued z,latest revalued z,share selected observations with n>=3,mean peer n including n1/2",
    "no_history": "mean/lastNaN,share0,peermean0,LASTNaT",
    "last_date": "latest selected valid V observation R; diagnostic only,never X",
    "global_target_trained_parameter_fits": 0, "rowwise_regression_fits": 0, "target_results_or_prices_used": False,
    "prior_graph_columns": PRIOR_GRAPH_COLUMNS, "clock_graph_columns": CLOCK_GRAPH_COLUMNS,
    "interpretation": "opposition-anchored retrospective clock descriptor; growth, form shocks, selection and mixed-class z-scale shifts may enter residual; physical pace is not identified"}


def surface(value):
    return SURFACES.get(unicodedata.normalize("NFKC", value).strip()) if isinstance(value, str) else None


def calendar(values):
    dates = pd.to_datetime(values, errors="raise")
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Strict nonmissing timezone-free calendar days required")
    return dates


def identities(frame, required):
    if frame.columns.duplicated().any() or not set(required).issubset(frame):
        raise ValueError("Missing or duplicate required columns")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate observation identity")
    if any(not isinstance(v, str) or not v for c in KEYS for v in frame[c]):
        raise ValueError("Identities require exact nonempty strings")


def revalue(enriched):
    """Attach a nonrecursive prior-ability graph and focal-excluded race residuals."""
    identities(enriched, KEYS+["race_date", "spdfig_z", "oc_surface"])
    if set(PRIOR_COLUMNS+CLOCK_COLUMNS) & set(enriched):
        raise ValueError("Revaluation cannot overwrite existing graph columns")
    out = enriched.reset_index(drop=True).copy()
    days = calendar(out.race_date).to_numpy(dtype="datetime64[ns]")
    if out.assign(_day=days).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous same horse/calendar day in valid observations")
    z = out.spdfig_z.to_numpy(float)
    if not np.isfinite(z).all() or (abs(z) > 5).any():
        raise ValueError("Original V z must retain finite clipped+-5 values")
    nrows = len(out)
    count = np.zeros(nrows, dtype=np.int64)
    ability = np.full(nrows, np.nan)
    prior_last = np.full(nrows, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    slot_ids = [np.full(nrows, None, dtype=object) for _ in range(3)]
    slot_days = [np.full(nrows, np.datetime64("NaT", "ns"), dtype="datetime64[ns]") for _ in range(3)]
    race_ids = out.race_id.to_numpy(dtype=object)
    flat = out.oc_surface.notna().to_numpy()
    selected = out.loc[flat, ["horse_id", "oc_surface"]].copy()
    selected["_day"] = days[flat]
    selected["_ix"] = np.flatnonzero(flat)
    selected = selected.sort_values(["horse_id", "oc_surface", "_day"], kind="stable")
    for _, group in selected.groupby(["horse_id", "oc_surface"], sort=False):
        ix = group._ix.to_numpy()
        size = len(ix)
        count[ix] = np.arange(size)
        for k in range(1, min(3, size-1)+1):
            dst, src = ix[k:], ix[:-k]
            slot_ids[k-1][dst], slot_days[k-1][dst] = race_ids[src], days[src]
        if size > 1:
            prior_last[ix[1:]] = days[ix[:-1]]
        if size > 3:
            ability[ix[3:]] = np.column_stack([z[ix[:-3]], z[ix[1:-2]], z[ix[2:-1]]]).mean(axis=1)
    donor = flat & np.isfinite(ability)
    residual = np.full(nrows, np.nan)
    residual[donor] = z[donor]-ability[donor]
    peers = np.zeros(nrows, dtype=np.int64)
    median = np.full(nrows, np.nan)
    peer_last = np.full(nrows, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    correction = np.zeros(nrows)
    for _, ix in out.groupby("race_id", sort=False).indices.items():
        ix = np.asarray(ix)
        if not flat[ix].any():
            continue
        # Metadata join guarantees one surface per race; fail on malformed direct callers.
        if not flat[ix].all() or out.oc_surface.iloc[ix].nunique(dropna=False) != 1 or len(np.unique(days[ix])) != 1:
            raise ValueError("Race requires one exact day and canonical surface")
        candidates = ix[donor[ix]]
        if not len(candidates):
            continue
        sorted_candidates = candidates[np.argsort(residual[candidates], kind="stable")]
        sorted_residual = residual[sorted_candidates]
        rank = {int(value): pos for pos, value in enumerate(sorted_candidates)}
        # The largest and second-largest prior date suffice for focal leave-one-out.
        latest_order = candidates[np.argsort(prior_last[candidates], kind="stable")]
        for focal in ix:
            remove = rank.get(int(focal))
            n = len(candidates)-(remove is not None)
            peers[focal] = n
            if not n:
                continue
            middle0, middle1 = (n-1)//2, n//2
            if remove is not None:
                middle0 += int(middle0 >= remove)
                middle1 += int(middle1 >= remove)
            median[focal] = (sorted_residual[middle0]+sorted_residual[middle1])/2.
            max_src = latest_order[-2] if latest_order[-1] == focal else latest_order[-1]
            peer_last[focal] = prior_last[max_src]
            if n >= MIN_PEERS:
                correction[focal] = n/(n+SHRINK_PEERS)*np.clip(median[focal], -RESIDUAL_CLIP, RESIDUAL_CLIP)
    revalued = z.copy()
    nonzero = correction != 0.
    revalued[nonzero] = z[nonzero]-correction[nonzero]
    out["oc_prior_count"], out["oc_prior3_mean"], out["oc_prior_last_date"] = count, ability, prior_last
    for k in (1, 2, 3):
        out[f"oc_prior{k}_race_id"], out[f"oc_prior{k}_date"] = pd.Series(slot_ids[k-1], dtype="string"), slot_days[k-1]
    for c, values in zip(CLOCK_COLUMNS, (residual, peers, median, peer_last, correction, revalued, peers >= MIN_PEERS), strict=True):
        out[c] = values
    prior_known, peer_known = ~np.isnat(prior_last), ~np.isnat(peer_last)
    if not np.all(prior_last[prior_known] < days[prior_known]) or not np.all(peer_last[peer_known] < days[peer_known]):
        raise ValueError("Same-day/future source entered pre-race ability graph")
    if np.isinf(revalued).any() or (abs(revalued) > 7).any():
        raise ValueError("Invalid revalued speed range")
    out.attrs["observation_audit"] = {"history_rows": nrows, "flat_history_rows": int(flat.sum()),
        "eligible_prior_ability_rows": int(donor.sum()), "eligible_correction_rows": int((peers >= MIN_PEERS).sum()),
        "zero_correction_rows": int((correction == 0).sum()), "nonzero_correction_rows": int(nonzero.sum()),
        "peer_count_below_minimum_rows": int((peers < MIN_PEERS).sum()),
        "peer_count_one_or_two_rows": int(((peers > 0) & (peers < MIN_PEERS)).sum()),
        "positive_correction_rows": int((correction > 0).sum()), "negative_correction_rows": int((correction < 0).sum()),
        "max_abs_correction": float(np.max(abs(correction), initial=0.)),
        "global_target_trained_parameter_fits": 0, "rowwise_regression_fits": 0}
    return out


def enrich_observations(original, metadata):
    identities(original, KEYS+["race_date", "spdfig_z"])
    required = ["race_id", "race_date", "track_type", "distance"]
    if not set(required).issubset(metadata) or metadata.race_id.isna().any() or metadata.race_id.duplicated().any():
        raise ValueError("History metadata requires unique complete race IDs")
    added = ["track_type", "distance", "oc_surface"]+PRIOR_COLUMNS+CLOCK_COLUMNS
    if set(added) & set(original):
        raise ValueError("Enrichment cannot overwrite an original column")
    original_days, metadata_days = calendar(original.race_date), calendar(metadata.race_date)
    aligned = metadata.assign(race_date=metadata_days.to_numpy()).set_index("race_id")
    if not original.race_id.isin(aligned.index).all():
        raise ValueError("Observation lacks exact race metadata")
    aligned = aligned.loc[original.race_id]
    if not np.array_equal(original_days.to_numpy("datetime64[ns]"), pd.to_datetime(aligned.race_date).to_numpy("datetime64[ns]")):
        raise ValueError("Observation/history date mismatch")
    out = original.reset_index(drop=True).copy()
    for c in ("track_type", "distance"):
        out[c] = aligned[c].to_numpy()
    out["oc_surface"] = out.track_type.map(surface)
    out = revalue(out)
    pd.testing.assert_frame_equal(out[original.columns], original.reset_index(drop=True), check_exact=True)
    return out


def history_features(observations, targets):
    identities(observations, KEYS+["race_date", "oc_revalued_z", "oc_peer_count", "oc_eligible", "oc_correction"])
    identities(targets, KEYS+["race_date"])
    obs_days = calendar(observations.race_date).to_numpy(dtype="datetime64[ns]")
    target_days = calendar(targets.race_date).to_numpy(dtype="datetime64[ns]")
    if observations.assign(_day=obs_days).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous same horse/calendar day observation")
    if targets.assign(_day=target_days).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous same target horse/calendar day")
    z = observations.oc_revalued_z.to_numpy(float)
    peers = observations.oc_peer_count.to_numpy(float)
    eligible = observations.oc_eligible.to_numpy(bool)
    if not np.isfinite(z).all() or (abs(z) > 7).any() or not np.isfinite(peers).all() or (peers < 0).any() or not np.equal(peers, np.floor(peers)).all():
        raise ValueError("Invalid clock revaluation inputs")
    if not np.array_equal(eligible, peers >= MIN_PEERS):
        raise ValueError("Eligibility must mean at least3 focal-excluded donors")
    values = np.full((len(targets), 4), np.nan)
    values[:, 2:] = 0.
    last = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    target_groups = targets.groupby("horse_id", sort=False).indices
    counts = {"target_rows": len(targets), "history_rows": len(observations), "target_no_history_rows": len(targets),
        "target_with_history_rows": 0, "selected_observation_pairs": 0, "selected_adjustment_eligible_pairs": 0,
        "target_any_adjustment_eligible_rows": 0, "target_all_adjustment_eligible_rows": 0,
        "selected_nonzero_correction_pairs": 0, "selected_peer_count_sum": 0}
    corrections = observations.oc_correction.to_numpy(float)
    for horse, ix in observations.groupby("horse_id", sort=False).indices.items():
        positions = target_groups.get(horse)
        if positions is None:
            continue
        ix = np.asarray(ix)
        ix = ix[np.argsort(obs_days[ix], kind="stable")]
        positions = np.asarray(positions)
        pos = np.searchsorted(obs_days[ix], target_days[positions], side="left")
        used = pos > 0
        if not used.any():
            continue
        positions, ends = positions[used], pos[used]
        lengths = np.minimum(ends, 3)
        # At most3 selected observations; cache ndarray columns once outside the horse loop.
        chosen = np.maximum(ends[:, None]-np.arange(1, 4)[None, :], 0)
        valid = np.arange(3)[None, :] < lengths[:, None]
        chosen_ix = ix[chosen]
        denominator = lengths.astype(float)
        values[positions, 0] = np.where(valid, z[chosen_ix], 0.).sum(axis=1)/denominator
        values[positions, 1] = z[ix[ends-1]]
        eligible_counts = (eligible[chosen_ix] & valid).sum(axis=1)
        values[positions, 2] = eligible_counts/denominator
        values[positions, 3] = np.where(valid, peers[chosen_ix], 0.).sum(axis=1)/denominator
        last[positions] = obs_days[ix[ends-1]]
        counts["target_no_history_rows"] -= len(positions)
        counts["target_with_history_rows"] += len(positions)
        counts["selected_observation_pairs"] += int(lengths.sum())
        counts["selected_adjustment_eligible_pairs"] += int(eligible_counts.sum())
        counts["target_any_adjustment_eligible_rows"] += int((eligible_counts > 0).sum())
        counts["target_all_adjustment_eligible_rows"] += int((eligible_counts == lengths).sum())
        counts["selected_nonzero_correction_pairs"] += int(((corrections[chosen_ix] != 0) & valid).sum())
        counts["selected_peer_count_sum"] += int(np.where(valid, peers[chosen_ix], 0.).sum())
    known = ~np.isnat(last)
    if not np.all(last[known] < target_days[known]):
        raise ValueError("Same-day/future revalued observation entered target")
    result = targets[KEYS].reset_index(drop=True).copy()
    for j, c in enumerate(EXTRA):
        result[c] = values[:, j]
    result[LAST] = last
    result.attrs["feature_audit"] = counts
    return result
