"""Freeze horse self-exclusion in the two existing v24 connection aggregates."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_annual_dirt_v23_documented_exposure_fit as exposure


exact, v20 = exposure.exact, exposure.exact.v20
trial, c, flat = v20.trial, exposure.c, exposure.flat
KEYS = exact.KEYS
OUT = exposure.gate.OUT.with_name("stable-goal-annual-dirt-v24-connection-self-exclusion-20261205-v1")
BASELINE = "jrdb-stable-pl-flat-annual-exposure-specialist-v24"
BASELINE_SHA = "0d80f6fe38d0f996ce9efbebac95eb0e13bf24c0d73cdf01234515b8f1cb2960"


def _prefix(past, role):
    keys = [role, "horse_id"]
    subset = past[[*keys, "race_date", "residual"]].dropna(subset=keys).copy()
    subset["day"] = trial._ordinals(subset.race_date)
    subset = subset.sort_values("day", kind="stable")
    for key in keys:
        subset[key] = subset[key].astype("string")
    grouped = subset.groupby(keys, observed=True, sort=False)
    subset["number"] = grouped.cumcount() + 1
    subset["total"] = grouped.residual.cumsum()
    return subset[[*keys, "day", "number", "total"]]


def own_history(rows, past, role):
    keys = [role, "horse_id"]
    query = rows[[*keys, "race_date"]].reset_index(drop=True).dropna(subset=keys)
    query["position"] = query.index
    for key in keys:
        query[key] = query[key].astype("string")
    through = trial._ordinals(query.race_date) - trial.LAG
    prior = _prefix(past, role)
    bounds = []
    for offset in (0, trial.WIDTH):
        targets = query.assign(day=through - offset).sort_values("day", kind="stable")
        attached = pd.merge_asof(targets, prior, on="day", by=keys, direction="backward")
        bounds.append(attached.set_index("position")[["number", "total"]].fillna(0).reindex(range(len(rows)), fill_value=0))
    difference = bounds[0] - bounds[1]
    return difference.number.to_numpy(np.int64), difference.total.to_numpy(float)


def project(rows, past, *, diagnostic=False):
    """Replace only the existing rider/trainer estimates, preserving all keys and odds policy."""
    names = list(trial.FEATURES.values())
    lineage = flat._order(rows.drop(columns=names, errors="ignore"))
    lookup = trial.project(lineage, past, support=True)
    head = lookup.loc[lookup.track_code.eq(2)].reset_index(drop=True)
    result = {}
    for role, name in trial.FEATURES.items():
        prior = head[name].to_numpy(float)
        support = head[f"{name}_count"].to_numpy(np.int64)
        remove, outcome = own_history(head, past, role)
        c.require(np.all((0 <= remove) & (remove <= support)) and np.all(np.abs(outcome) <= remove+1e-12),
                  "DIRT_CONNECTION_SELF_EXCLUSION_CORRECT_PRIOR_SUBSET")
        adjusted = prior.copy()
        same = remove > 0
        peer = same & (remove < support)
        adjusted[same & ~peer] = 0.0
        adjusted[peer] = (prior[peer] * (support[peer] + trial.SHRINK) - outcome[peer]) / (support[peer] - remove[peer] + trial.SHRINK)
        np.testing.assert_array_equal(adjusted[~same], prior[~same])
        result[name] = adjusted
        if diagnostic:
            result[f"{name}_original"] = prior
            result[f"{name}_own_count"] = remove
            result[f"{name}_count_before"] = support
    return flat._order(lineage.merge(head[KEYS].assign(**result), on=KEYS, how="left", validate="one_to_one"))


def assert_structural():
    columns = [*KEYS, *trial.ROLES, "residual"]
    past = pd.DataFrame([
        ["2023-08-02", "became_too_old", "h0", 1, "r", "t", 0.75],
        ["2023-08-03", "still_in_range", "h0", 1, "r", "t", 0.75],
        ["2024-07-01", "included", "h0", 1, "r", "t", 0.5],
        ["2024-07-20", "different_horse", "h1", 2, "r", "t", -0.5],
        ["2024-08-01", "day_minus_7", "h0", 1, "newr", "t", 0.25],
        ["2024-08-02", "day_minus_6", "h0", 1, "r", "t", 1.0],
        ["2024-08-08", "today", "h0", 1, "r", "t", 1.0],
    ], columns=columns)
    now = pd.DataFrame([["2024-08-08", "today", "h0", 1, "r", "t", 2],
                        ["2024-08-08", "today", "h2", 2, "r", "newt", 2]],
                       columns=[*KEYS,*trial.ROLES,"track_code"])
    past = flat._order(past)
    cleaned = project(now, past, diagnostic=True)
    for role, count in zip(trial.ROLES, (2,3), strict=True):
        name = trial.FEATURES[role]
        np.testing.assert_array_equal(cleaned[f"{name}_own_count"], [count,0])
        np.testing.assert_allclose(cleaned[name].iloc[0], -0.5/41, rtol=0, atol=1e-12)
    future = past.race_date.ge("2024-08-02")
    mutated = past.assign(residual=past.residual.mask(future,-1.0))
    pd.testing.assert_frame_equal(cleaned, project(now, mutated, diagnostic=True), check_exact=True)
    wrong_price = now.assign(**exact.peer.parent.ODDS_PROBES)
    pd.testing.assert_frame_equal(cleaned[[*trial.FEATURES.values()]], project(wrong_price,past)[[*trial.FEATURES.values()]],check_exact=True)


def register(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    for module in (trial,v20,exact,exposure):
        path=Path(module.__file__).resolve(); pins[str(path)] = c.file_sha(path)
    novice = Path(__file__).with_name("stable_dirt_novice_base_study.py").resolve(); pins[str(novice)] = c.file_sha(novice)
    read = flat.production._doc
    fixed = read(exposure.gate.OUT/"report.json","report_sha",pins)
    fixed_plan = read(exposure.gate.OUT/"registration.json","registration_sha",pins)
    stock = read(exact.stock.OUT/"report.json","report_sha",pins)
    reserved = read(exact.reservoir.OUT/"report.json","report_sha",pins)
    c.require(fixed["report_sha"]==BASELINE_SHA and fixed["registration_sha"]==fixed_plan["registration_sha"]
              and stock["report_sha"]==exact.STOCK_SHA and reserved["report_sha"]==exact.RESERVOIR_SHA
              and reserved["matched_complete_fields"]["races"]==1517 and stock["full_bitwise_equality"], "DIRT_SELF_EXCLUSION_FROZEN_V24")
    source = read(flat.SOURCE/"registration.json","registration_sha",pins)
    feature_path = flat.SOURCE/"features.parquet"
    checked = flat._checked_file(feature_path,source["sources"][str(feature_path)],pins)
    cards = pd.read_parquet(checked,columns=[*KEYS,"track_code",*trial.ROLES],filters=[("race_date",">=","2024-01-01"),("race_date","<","2025-01-01"),("track_code","=",2)])
    stop = date.fromisoformat(cards.race_date.max())-timedelta(days=trial.LAG)
    start = date.fromisoformat(cards.race_date.min())-timedelta(days=trial.WIDTH+trial.LAG-1)
    older, sources = v20._fit_history({"results_through":stop.isoformat()},pins)
    past = flat._order(older.loc[older.race_date.between(start.isoformat(),stop.isoformat())])
    c.require(not past.empty,"DIRT_SELF_EXCLUSION_2024_SIGNED_PRIOR_WINDOW")
    assert_structural()
    projected = project(cards,past,diagnostic=True)
    support={}
    for role, name in trial.FEATURES.items():
        n = projected[f"{name}_own_count"]
        mask = n.gt(0)
        c.require(mask.any(),"DIRT_SELF_EXCLUSION_2024_MATERIAL_SUPPORT")
        drift = (projected[name]-projected[f"{name}_original"]).abs()
        support[role] = {"affected_source_runners":int(mask.sum()),"affected_source_races":int(projected.loc[mask,"race_id"].nunique()),
                         "numerically_changed_runners":int(drift.gt(0).sum()),"one_or_more_self_count_max":int(n.max()),
                         "median_absolute_delta_when_affected":float(drift.loc[mask].median()),"p90_absolute_delta_when_affected":float(drift.loc[mask].quantile(.9))}
    return store.write_json("registration.json",c.seal({
        "candidate":"Remove own prior horse contributions from both existing v24 rider/trainer residuals",
        "signed_v24_latest_baseline_report_sha":BASELINE_SHA,"production_comparator":BASELINE,
        "hypothesis":"A jockey or trainer effect computed partly from the same horse can duplicate its individual form signal. Use only that person's other horses to estimate their independent effect.",
        "fixed_formula":"(old residual sum − same-person same-horse residual sum)/(old count − same-person same-horse count + 40); retain prior exact output with no own evidence; neutral zero when all known contributions are the horse itself.",
        "replacement_columns":list(trial.FEATURES.values()),"fixed_history":{"lag_days":trial.LAG,"width_days":trial.WIDTH,"shrinkage":trial.SHRINK},
        "prior_art":"Earlier novice prior subtraction uses horse-removed D−30 exponentially weighted group effects on win/Top2/Top3 vs uniform and IDM-relative surprise, with pedigree/connection surface contexts, and different objectives. This is an exact two-column replacement on v24 using separate rider/trainer, defined KYI reference ranks, and original v20 equal-weight causal ledger.",
        "other_system_parts":"Exact same dated v24 directional and exposure experts, both original gates and mixture weights. Change only the shared dirt core reference and margin teachers' input values, before existing signed stock graph. No current JRA prediction odds and no native/saved morning observations.",
        "development_input_support_2024":{"runners":len(cards),"races":int(cards.race_id.nunique()),"by_role":support,
                                          "prior_formal_reference_source":sources},
        "science_gate":"All three proper loss point changes lower both before/after corrections on the registered matched continuous annual scope. Report paired-day uncertainty, halfyears and gate strata. Read no candidate results before recording this decision unit.",
        "holdout_end_exclusive":reserved["locked_interval_end_exclusive"],"matched_races":1517,"matched_runners":21522,
        "previously_used_for_other_frozen_hypotheses":True,"stock_graph_sha":stock["report_sha"],"scope_sha":reserved["report_sha"],
        "boundary_probes":"Only same horse AND same role exclude. Exact elapsed D−7 included, D−6 and same day ignored even when mutated. Inclusive 365-day window and unchanged when market odds mutated.",
        "prior_unscored_reads":["Pandas rejected different Arrow date units after synthetic success on homogeneous dates. The corrected projection uses the original v20 integer-day representation on both sides.",
                                "The runtime ledger is trimmed to its deployment day, after this metadata interval. Reconstruct diagnostic prior rows with the original v20 signed archival learning ledger and require known nonempty source support."],
        "started_candidate_fits":False,"source_pins":pins},"registration_sha"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    print(register(args.output))
