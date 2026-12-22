"""Fix the complete-field gate for a v23 documented-dirt-exposure specialist."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import ability_ablation as ability
from . import stable_goal_annual_dirt_v21_turn_specialist_latest as reference
from . import stable_goal_annual_dirt_v23_shared_lineage as v23


OUT = v23.OUT.with_name("stable-goal-annual-dirt-v23-documented-exposure-20261205-v1")
BASELINE, BASELINE_SHA = v23.BASELINE, v23.BASELINE_SHA
COUNT = "form_surface_starts"
MIX = 0.25
KEYS, c, flat = v23.archive.KEYS, v23.c, v23.flat


def novice_fields(rows):
    """Include a field only when half its entrants have exactly 1–2 documented starts."""
    known = rows[COUNT].isin((1, 2)) & rows.track_code.eq(2)
    fields, reported_size = rows.race_id, rows.field_size
    counts = known.groupby(fields, sort=False).transform("sum")
    roster = rows.groupby("race_id", sort=False).horse_id.transform("size")
    valid = (
        reported_size.eq(roster).fillna(False) & reported_size.ge(3).fillna(False) & rows.track_code.eq(2).fillna(False)
    ).groupby(fields, sort=False).transform("all")
    return (2 * counts >= roster) & valid


def applies(rows):
    """Directional v23 expert retains precedence for every race."""
    return novice_fields(rows) & ~reference.frozen._gate(rows)


def assert_structural():
    flag = reference.frozen.turn.FEATURES[0]
    rows = pd.DataFrame({
        "race_id": ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4,
        "horse_id": [f"h{i}" for i in range(16)], "track_code": 2,
        "field_size": [4] * 12 + [5] * 4,
        COUNT: [1, 2, None, None, 1, None, None, 0, 1, 2, None, None, 1, 1, 1, 1],
        flag: [None] * 8 + [1., 1., None, None] + [None] * 4,
    })
    assert novice_fields(rows).tolist() == [True] * 4 + [False] * 4 + [True] * 4 + [False] * 4
    established = applies(rows)
    assert established.tolist() == [True] * 4 + [False] * 12
    changed = rows.assign(finish_order=100, **v23.archive.peer.parent.ODDS_PROBES)
    pd.testing.assert_series_equal(established, applies(changed), check_exact=True)


def _dev_census(cards):
    numeric = pd.to_numeric(cards[COUNT])
    prior = numeric.dropna()
    c.require(prior.ge(1).all() and prior.mod(1).eq(0).all(), "DIRT_DOCUMENTED_FORM_COUNT_SEMANTICS")
    novice = novice_fields(cards)
    directional = reference.frozen._gate(cards)
    usable = applies(cards)
    return {
        "races": int(cards.race_id.nunique()), "runners": len(cards),
        "unknown_same_surface": int(numeric.isna().sum()),
        "unknown_also_no_observed_prior_surface": int((numeric.isna() & cards.form_last_same_surface.isna()).sum()),
        "numeric_min_observed": int(prior.min()), "numeric_zero_rows": int(numeric.eq(0).sum()),
        "observed_one_or_two_runners": int(numeric.isin((1, 2)).sum()),
        "training_rule_races": int(cards.loc[novice, "race_id"].nunique()),
        "direction_overlap_races": int(cards.loc[novice & directional, "race_id"].nunique()),
        "scoring_gate_races": int(cards.loc[usable, "race_id"].nunique()),
        "scoring_gate_runners": int(usable.sum()),
    }


def register(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    for module in (ability, reference, reference.frozen.turn):
        path = Path(module.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    for name in ("stable_dirt_novice_base_study.py", "stable_dirt_novice_gate_replay.py", "stable_goal_annual_dirt_transition_fit.py"):
        evidence = Path(__file__).with_name(name).resolve()
        pins[str(evidence)] = c.file_sha(evidence)
    read = flat.production._doc
    roster = read(v23.archive.reservoir.OUT / "report.json", "report_sha", pins)
    stock = read(v23.archive.stock.OUT / "report.json", "report_sha", pins)
    baseline = read(reference.OUT / "report.json", "report_sha", pins)
    plan = read(reference.OUT / "registration.json", "registration_sha", pins)
    replay = read(reference.OUT / "replay-protocol.json", "protocol_sha", pins)
    c.require(
        roster["report_sha"] == v23.archive.RESERVOIR_SHA and stock["report_sha"] == v23.archive.STOCK_SHA
        and baseline["report_sha"] == BASELINE_SHA and baseline["registration_sha"] == plan["registration_sha"]
        and baseline["original_replay_protocol_sha"] == replay["protocol_sha"]
        and roster["matched_complete_fields"]["races"] == 1517 and stock["full_bitwise_equality"],
        "DIRT_DOCUMENTED_EXACT_V23_ROSTER",
    )
    prior = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    path = flat.SOURCE / "features.parquet"
    cards = pd.read_parquet(flat._checked_file(path, prior["sources"][str(path)], pins),
        columns=[*KEYS, "track_code", "distance", "field_size", COUNT, "form_last_same_surface"],
        filters=[("race_date", ">=", "2016-01-01"), ("race_date", "<", "2025-01-01"), ("track_code", "=", 2)])
    c.require(not cards.duplicated(KEYS).any(), "DIRT_DOCUMENTED_UNIQUE_CARDS")
    dates = cards.race_date
    turn = reference.frozen.turn
    direction = plan["fixed_direction_map"]
    past = turn._formal_clock(direction, date.fromisoformat(dates.min()) - timedelta(days=turn.WINDOW+turn.LAG),
                              date.fromisoformat(dates.max()) - timedelta(days=turn.LAG), pins)
    articles = turn.project(flat._order(cards), past, direction)
    assert_structural()
    development = {"2016_2023_input_metadata": _dev_census(articles.loc[articles.race_date.lt("2024-01-01")]),
                   "2024_input_metadata": _dev_census(articles.loc[articles.race_date.ge("2024-01-01")])}
    return store.write_json("registration.json", c.seal({
        "candidate": "v23 plus a complete-field specialist for confirmed limited dirt exposure",
        "archived_baseline_release": BASELINE, "archived_baseline_report_sha": BASELINE_SHA,
        "training_rule": "Use only complete dirt fields containing at least half entrants with observed formal prior dirt starts equal to 1 or 2. Tune conditional temperatures on the same condition in the existing calibration split. Keep rows with unknown counts in the denominator and do not count them as experienced or inexperienced. Reject incomplete source fields.",
        "scoring_rule": "Apply the 25% specialist only to the same confirmed complete dirt-field gate and only when the active v23 directional gate is off. Entire original v23 output is used elsewhere and whenever its direction expert applies. The specialist adds no feature columns.",
        "source_semantics": "form_surface_starts is the published D−7 backward as-of cumcount()+1 of canonical matched formal SED starts for each horse and surface, so a missing match is unknown, not a verified zero. Existing observed histories can undercount unobserved starts; this is a gate on documented exposure.",
        "source_delay_days": int(ability.LAG), "share": MIX,
        "no_fit_or_scoring_before_registration": True, "new_predictor_columns": [],
        "unchanged_recipe": "Original signed v21 root predictors, 50:50 PL control and decisive-margin objectives, original tree parameters and initialization, chronology, official labels, and all v23 existing inputs/routers/stock graph. Keep full later correction chronology when comparing both arms.",
        "previous_studies": "The old novice model added result-based features and fit pooled or all-dirt races; its post-hoc gate was at least one-third and filled missing as zero. The transition refit adds related covariates across the full learner. There is no same pre-anchor training+calibration on the fixed confirmed majority subgroup with mutually exclusive v23 routing in either precedent.",
        "development_gate_choices_use_labels": False, "input_support": development,
        "candidate_specific_holdout": roster["locked_interval_end_exclusive"],
        "full_matched_races": 1517, "matched_runners": 21522,
        "cohort_previously_used_for_other_fixed_hypotheses": True,
        "signed_v23_roundoff_protocol_reference": baseline["roundoff_protocol_sha"],
        "signed_v23_specialist_fit_protocol": replay["protocol_sha"],
        "frozen_stock_graph": stock["report_sha"], "frozen_roster": roster["report_sha"],
        "primary_losses": ["winner_nll", "top2_brier", "official_paid_place_brier"],
        "report_full_and_prespecified_activated_cohort": True,
        "inactive_row_parity": "Outside the introduced gate require raw bitwise identity. The shared full-calendar archived corrections may differ only within 1e−12, the already certified v23 inactive batch roundoff envelope; do not use that tolerance as a metric threshold.",
        "structural_missing_clock_incomplete_quote_and_direction_priority_checked": True,
        "saved_morning_used": False, "same_day_jra_market_odds_used": False,
        "source_pins": pins,
    }, "registration_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(register(args.output))
