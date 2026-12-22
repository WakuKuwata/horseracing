"""Test whether factual JRDB obstacle riding cadence improves signed v4."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_risk_transfer as past
from . import stable_v12_v4_joint_scores as loss

reference, study, v1, old = past.reference, past.study, past.v1, past.old
common, ref, champion = past.common, past.ref, past.champion
KEYS, HEADS, METRICS, LAG = past.KEYS, past.HEADS, past.METRICS, past.LAG
PEOPLE = ("jockey_id", "trainer_id")
COURSE = ("venue_code", "distance")
TARGET = ("age", "jump_starts")
BOOK = [*KEYS, *PEOPLE, *COURSE, "track_code"]
FAMILIES = (
    "experience_control",
    "ride_timing",
    "schedule_deviation",
    "route_return",
    "inexperienced_partnership",
    "all_cadence",
)
PENALTIES = (0.05, 0.16, 0.45)
SHARES = (0.15, 0.35, 0.6)
CHECKS = ("2024", "2025", "2026", "recent_pooled", "morning")


def _group_book(history):
    rows = history.loc[history.track_code.eq(3) & history.jockey_id.notna()].copy()
    rows = rows.sort_values(["race_date", "race_id", "horse_number"], kind="stable")
    common.require(
        not rows.duplicated(KEYS).any(), "OBSTACLE_CADENCE_DUPLICATE_HISTORY"
    )
    days = study._stamps(rows.race_date)
    place = rows.venue_code.astype(str).str.zfill(2).to_numpy()
    trip = rows.distance.to_numpy(float)
    stable = rows.trainer_id.fillna("").to_numpy(str)
    return {
        key: (days[idx], place[idx], trip[idx], stable[idx])
        for key, idx in rows.groupby("jockey_id", sort=False).indices.items()
    }


def _days_feature(days):
    return float(np.log1p(min(days, 730)) / np.log1p(730))


def _exposure(cards, history):
    # Counts describe scheduled jockeys. The ledger never includes outcomes,
    # indexes, prices or any riders from the forecast date.
    evidence = np.zeros((len(cards), 20))
    stamps = study._stamps(cards.race_date)
    people = cards[[*PEOPLE, *COURSE]].itertuples(index=False, name=None)
    for i, (stamp, (rider, trainer, venue, distance)) in enumerate(
        zip(stamps, people, strict=True)
    ):
        item = history.get(rider)
        if item is None:
            continue
        dates, courses, trips, trainers = item
        cutoff = int(stamp - LAG)
        c28, c90, c365, end = np.searchsorted(
            dates, [cutoff - 27, cutoff - 89, cutoff - 364, cutoff + 1]
        )
        if not end:
            continue
        eligible = dates[:end]
        venue_hits = np.flatnonzero(courses[:end] == str(venue).zfill(2))
        trip_hits = np.flatnonzero(np.abs(trips[:end] - distance) <= 250.0)
        stable_hits = (
            np.flatnonzero(trainers[:end] == trainer)
            if pd.notna(trainer)
            else np.array([], int)
        )
        routes = (venue_hits, trip_hits, stable_hits)
        gap = int(stamp - eligible[-1])
        active_days = np.unique(eligible)
        count90, count365 = end - c90, end - c365
        recent_28 = end - c28
        typical = np.diff(active_days[-13:])
        median_gap = float(np.median(typical)) if typical.size else 0.0
        delta_gap = (
            np.clip(np.log((1 + gap - LAG) / (1 + median_gap)), -3.0, 3.0)
            if typical.size
            else 0.0
        )
        prior_active_days = np.unique(eligible[c365:c90]).size
        active_90 = np.unique(eligible[c90:]).size
        rate_deviation = np.log(
            (1.0 + active_90) / (1.0 + prior_active_days * (90 / 275))
        )
        rider_recent_reset = float(count90 <= 2 and end >= 6)
        evidence[i] = (
            np.log1p(end) / 5,
            float(end <= 3),
            np.log1p(len(venue_hits)) / 5,
            _days_feature(gap),
            np.log1p(recent_28) / 3,
            np.log1p(count90) / 4,
            np.log1p(count365) / 5,
            rider_recent_reset,
            delta_gap,
            rate_deviation,
            np.log1p(active_90) / 4,
            float(count90 > active_90 and active_90 > 0),
            *(
                _days_feature(stamp - eligible[hits[-1]]) if hits.size else 0.0
                for hits in routes
            ),
            *(float(hits.size == 0) for hits in routes),
            np.log1p(len(stable_hits)) / 5,
            1.0,
        )
    return evidence


def _design(panel, cards, raw):
    ctrl = raw[:, [0, 1, 2, 19]]
    recency = raw[:, [3, 4, 5, 6, 7]]
    deviation = raw[:, [8, 9, 10, 11]]
    route = raw[:, 12:19]
    novice = cards.jump_starts.fillna(0).to_numpy(float) <= 1
    young = cards.age.fillna(0).between(3, 4).to_numpy(bool)
    history_present = raw[:, 19] > 0
    interaction = np.column_stack(
        (
            raw[:, 7] * novice,
            raw[:, 3] * novice,
            raw[:, 9] * novice,
            raw[:, 12] * novice,
            raw[:, 15] * novice,
            raw[:, 6] * young,
            raw[:, 17] * raw[:, 7],
            ~history_present & novice,
        )
    )
    controls = (
        ctrl,
        np.column_stack((ctrl, recency)),
        np.column_stack((ctrl, deviation)),
        np.column_stack((ctrl, route)),
        np.column_stack((ctrl, recency, interaction)),
        np.column_stack((ctrl, recency, deviation, route, interaction)),
    )
    return {
        family: ref.adjustment._scale(values, panel)
        for family, values in zip(FAMILIES, controls, strict=True)
    }


def _cards(panel, raw):
    available = [*KEYS, *PEOPLE, *COURSE]
    cards = panel.rows[[*KEYS, *TARGET]].merge(
        raw[available], how="left", on=KEYS, validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        cards[KEYS], panel.rows[KEYS], check_dtype=False, check_exact=True
    )
    common.require(
        cards.distance.gt(0).all() and cards.venue_code.notna().all(),
        "OBSTACLE_CADENCE_MISSING_CARD",
    )
    return cards


def _inputs(pins):
    anchor, evaluation, periods, receipts = past._periods(pins)
    _, check, _, _, dataset, _, _ = reference._release(pins)
    common.require(evaluation == check, "OBSTACLE_CADENCE_BASE_CHANGED")
    archive_manifest = v1.inputs.LONG / "manifest.json"
    pinned_long = old.replay._hashed(
        archive_manifest, dataset["original_long_manifest"]["sha256"], pins
    )
    long = v1._read(pinned_long, "manifest_sha")
    for part in long["years"].values():
        entry = part["files"]["features"]
        old.replay._hashed(v1.inputs.LONG / entry["path"], entry["sha256"], pins)
    archived = reference.cards._historical_cards(dataset)
    history_file = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(history_file)] = common.file_sha(history_file)
    history = pd.read_parquet(history_file, columns=BOOK)
    history = history.loc[history.track_code.eq(3)]
    archive = _group_book(history)
    prepared = {}
    for name, (panel, guard, _) in periods.items():
        if name == "morning":
            continue
        card = _cards(panel, archived)
        raw = _exposure(card, archive)
        prepared[name] = panel, guard, _design(panel, card, raw), raw

    panel, guard, _ = periods["morning"]
    manifest = dataset["original_morning_manifest"]
    sealed = old.replay._hashed(Path(manifest["path"]), manifest["sha256"], pins)
    morning = study.adoption.publisher.rank._manifest(sealed, "jrdb-morning-dataset-v1")
    raw_source = study.adoption._morning_raw(morning, sorted(receipts))
    approved_cards, features = [], []
    for stamp, take in panel.rows.groupby("race_date", sort=False).indices.items():
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(morning["days"][stamp]["cutoff"])
        members = v1.inputs._recent_members(
            past.ROOT, day - timedelta(days=LAG), cutoff
        )
        common.require(
            [v1.inputs.morning.reference(m) for m in members] == receipts[stamp],
            "OBSTACLE_CADENCE_MORNING_HISTORY",
        )
        extension = [
            v1.inputs._history_frame(v1.inputs.sed_history(m))[BOOK] for m in members
        ]
        card = study.adoption.publisher.morning.build_features(
            day, raw_source[stamp], cutoff
        )
        part = ref._panel(panel.rows.iloc[take], panel.p[take])
        joined = _cards(part, card)
        local = (
            _group_book(pd.concat([history, *extension], ignore_index=True))
            if extension
            else archive
        )
        observed = _exposure(joined, local)
        shocked = joined.assign(win_odds=999.0, place_odds=1.01, finish_order=1.0)
        np.testing.assert_array_equal(_exposure(shocked, local), observed)
        approved_cards.append(joined)
        features.append(observed)
    morning_card = pd.concat(approved_cards, ignore_index=True)
    pd.testing.assert_frame_equal(
        morning_card[KEYS], panel.rows[KEYS], check_dtype=False, check_exact=True
    )
    raw = np.vstack(features)
    prepared["morning"] = panel, guard, _design(panel, morning_card, raw), raw
    return anchor, prepared, receipts


def _forecasts(period, rules, fitted):
    panel, guard, design, _ = period
    predictions = {}
    cache = {}
    for key, rule in rules.items():
        group, penalty = rule["family"], rule["penalty"]
        fit_key = group, penalty
        if fit_key not in cache:
            cache[fit_key] = panel._balanced(design[group] @ fitted[fit_key]) - panel.p
        values = np.where(
            guard[:, None], panel.p + rule["share"] * cache[fit_key], panel.p
        )
        panel.check(values)
        np.testing.assert_array_equal(values[~guard], panel.p[~guard])
        predictions[key] = values
    return predictions


def _same_fit_controls(chosen):
    return {
        key: {**rule, "family": "experience_control"} for key, rule in chosen.items()
    }


def _report(group, values, controls):
    panel, guard, _, raw = group
    all_races = np.ones(len(panel.sizes), bool)
    use = guard[panel.starts]
    returns = np.logical_or.reduceat(raw[:, 7] > 0, panel.starts) & use
    coverage = {
        "races": len(panel.sizes),
        "riders_with_known_history": int(np.count_nonzero(raw[:, 19])),
        "riders_at_most_three_prior_or_unknown": int(
            np.count_nonzero((raw[:, 1] > 0) | (raw[:, 19] == 0))
        ),
        "races_with_low_recent_high_career_exposure": int(returns.sum()),
    }
    reports = {}
    for key, prediction in values.items():
        alternate = ref._panel(panel.rows, controls[key])
        reports[key] = {
            "v4": loss._score(panel, prediction, all_races, detail=True),
            "same_penalty_and_share_experience": loss._score(
                alternate, prediction, all_races, detail=True
            ),
            "low_recent_exposure_subset_vs_v4": loss._score(
                panel, prediction, returns, detail=True
            ),
        }
    return {"coverage": coverage, "scores": reports}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file)): common.file_sha(Path(file))
        for file in (__file__, past.__file__, loss.__file__)
    }
    anchor, periods, receipts = _inputs(pins)
    rules = {
        common.digest(rule): rule
        for rule in (
            dict(family=f, penalty=p, share=w)
            for f, p, w in product(FAMILIES, PENALTIES, SHARES)
        )
    }
    registered = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "fit_years": past.FIT,
            "freeze_year": 2023,
            "eligible_sed_lag_days": LAG,
            "rules": rules,
            "holding_periods": CHECKS,
            "ridge_weights": "One weighted unit per v4-eligible race.",
            "comparison": "Keep the same penalty and share in the career exposure-only control.",
            "recent_reset_definition": "At most two prior obstacle rides in the last available 90 days and at least six career obstacle rides.",
            "morning_original_sed_receipts": receipts,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)

    train = [periods[str(yr)] for yr in past.FIT]
    panel = ref._panel(
        pd.concat([part[0].rows for part in train], ignore_index=True),
        np.concatenate([part[0].p for part in train]),
    )
    weights = np.concatenate([part[1] for part in train]) / panel.sizes[panel.races]
    matrices = {k: np.concatenate([part[2][k] for part in train]) for k in FAMILIES}
    fitted = {
        (g, penalty): ref.adjustment._fit(panel, matrices[g], weights, penalty)
        for g, penalty in product(FAMILIES, PENALTIES)
    }
    dev = periods["2023"][0]
    scores = {
        k: loss._score(dev, val, np.ones(len(dev.sizes), bool))
        for k, val in _forecasts(periods["2023"], rules, fitted).items()
    }
    chosen = {}
    for name in FAMILIES:
        key = min(
            (k for k, r in rules.items() if r["family"] == name),
            key=lambda k: (
                scores[k]["worst_relative"],
                sum(scores[k]["delta"].values()),
                k,
            ),
        )
        chosen[key] = rules[key]
    selected = common.seal(
        {
            "registration_sha": registered["registration_sha"],
            "frozen": chosen,
            "development_2023": scores,
            "coefficients": {
                f"{g}:{p}": values.tolist() for (g, p), values in fitted.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    outcomes = {}
    morning_hash = None
    for name in CHECKS:
        period = periods[name]
        predictions = _forecasts(period, chosen, fitted)
        comparisons = _forecasts(period, _same_fit_controls(chosen), fitted)
        outcomes[name] = _report(period, predictions, comparisons)
        if name == "morning":
            panel = period[0]
            data = panel.rows[
                KEYS + ["win", "top2", "top3", "place", "place_training_eligible"]
            ].copy()
            rows = {
                "v4": panel.p,
                **{k[:12]: x for k, x in predictions.items()},
                **{f"control_{k[:12]}": x for k, x in comparisons.items()},
            }
            data = data.assign(
                **{
                    f"{k}_{h}": x[:, i]
                    for k, x in rows.items()
                    for i, h in enumerate(HEADS)
                }
            )
            morning_hash = common.file_sha(
                store.write_parquet("morning-vectors.parquet", data)
            )
        print(name, outcomes[name]["coverage"], flush=True)
    passing = [
        key
        for key, rule in chosen.items()
        if rule["family"] != "experience_control"
        and all(
            max(block["scores"][key][ref]["delta"].values()) < 0
            for block, ref in product(
                outcomes.values(), ("v4", "same_penalty_and_share_experience")
            )
        )
    ]
    report = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "same_day_quote_and_result_mutation_invariant": True,
            "morning_v4_bit_exact": True,
            "production_changed": False,
            "registration_sha": registered["registration_sha"],
            "selection_sha": selected["selection_sha"],
            "count_screened": len(rules),
            "frozen": chosen,
            "morning_vectors_sha": morning_hash,
            "passing_all_groups_both_controls": passing,
            "results": outcomes,
            "limitations": [
                "Archival SED has a conservative D−7 cutoff. Exact historical receipt timestamps are absent.",
                "The five signed saved mornings contain six prior-used hurdle fields.",
                "Recorded hurdle rides describe exposure without measuring rider practice or health.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
