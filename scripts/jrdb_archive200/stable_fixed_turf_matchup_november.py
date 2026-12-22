"""Replay the frozen turf matchup model on previously unscored November cards."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_fixed_dirt_incident_november as replay
from . import stable_turf_clock_release as clock
from . import stable_turf_matchup_graph as match

p, c, audit, base = replay.p, replay.c, replay.audit, replay.base
publisher, historical, morning = replay.publisher, replay.historical, replay.morning
KEYS, HEADS, LABELS = replay.KEYS, replay.HEADS, replay.LABELS
RULE = "6966e969854b002f7ff25cc11d523d3465c6ca420fad1052757540e917b790ed"
PRIOR = p.ROOT / "stable-turf-matchup-graph-20261202-v1"
CONTROL_DAY = "2026-11-21"


def _daily_cards(day, sources):
    rows, comparison, different_size, excluded = historical._entries(day, sources)
    c.require(rows and comparison and not excluded, "TURF_UNSEEN_ORIGINAL_ENTRIES")
    cards = pd.DataFrame(rows).merge(
        pd.DataFrame(comparison), on=KEYS, validate="one_to_one"
    )
    keys = list(cards[["race_id", "horse_number"]].itertuples(index=False, name=None))
    workouts = morning.workout_fields(
        {kind: historical._single(sources, kind) for kind in ("CHA", "CYB")}, set(keys)
    )
    extra = pd.DataFrame([workouts[key] for key in keys])
    cards = pd.concat([cards, extra], axis=1)
    cards = cards.reindex(columns=list(morning.ROW_DTYPES)).astype(morning.ROW_DTYPES)
    sed, hjc = (historical._single(sources, kind) for kind in ("SED", "HJC"))
    c.require(hjc is not None, "TURF_UNSEEN_HJC")
    ready = sed is not None and morning.has_formal_details(sed)
    raw_results = morning.result_rows(sed) if ready else None
    labels = historical._labels(
        cards, raw_results, historical._payouts(day, hjc), different_size
    )
    pd.testing.assert_frame_equal(cards[KEYS], labels[KEYS], check_exact=True)
    use = (
        cards.track_code.isin((1, 2))
        & cards.field_size.ge(3)
        & labels.training_eligible
        & labels.place_training_eligible
    )
    c.require(
        use.equals(use.groupby(cards.race_id).transform("all")),
        "TURF_UNSEEN_ENTIRE_FIELD",
    )
    turf = cards.track_code.eq(1)
    coverage = {
        "status": "SCORED" if ready else "FORMAL_SED_UNAVAILABLE",
        "turf_races_scheduled": int(cards.loc[turf, "race_id"].nunique()),
        "turf_exclusions": labels.loc[turf & ~use]
        .drop_duplicates("race_id")
        .reason.value_counts()
        .to_dict(),
    }
    return (
        cards.loc[use].reset_index(drop=True),
        labels.loc[use & turf, KEYS + LABELS].reset_index(drop=True),
        coverage,
    )


def _parameters(pins):
    previous = audit._sealed(PRIOR / "report.json", "report_sha", pins)
    registered = audit._sealed(PRIOR / "registration.json", "registration_sha", pins)
    selection = audit._sealed(PRIOR / "selection.json", "selection_sha", pins)
    rule = selection["frozen"][RULE]
    c.require(
        previous["registration_sha"]
        == selection["registration_sha"]
        == registered["registration_sha"]
        and previous["selection_sha"] == selection["selection_sha"]
        and previous["same_day_odds_used"] is False
        and c.digest(rule) == RULE,
        "TURF_UNSEEN_FIXED_RECIPE",
    )
    key = rule["family"], rule["penalty"]
    coefficients = np.asarray(
        selection["coefficients"][f"{key[0]}:{key[1]}"], dtype=float
    )
    c.require(
        coefficients.shape == (3, 4) and np.isfinite(coefficients).all(),
        "TURF_UNSEEN_COEFFICIENTS",
    )
    return previous, rule, {key: coefficients}


def _anchor(day, cards, pooled, prepared, archive):
    rows, v9, _, _, fallback = replay._flat_anchor(day, cards, pooled)
    keep = rows.track_code.eq(1).to_numpy(bool)
    turf = rows.loc[keep].reset_index(drop=True)
    v9 = v9[keep]
    sizes = publisher.odds.sizes_from_ids(turf.race_id.to_numpy())
    coefficients, metadata = prepared
    before = (day - timedelta(days=clock.research.LAG)).isoformat()
    form = archive.loc[archive.race_date.le(before)]
    c.require(not form.empty, "TURF_UNSEEN_HISTORICAL_FORM")
    for field, group in turf.groupby("race_id", sort=False):
        required = group[list(clock.DRAWS)].to_numpy(float, na_value=np.nan)
        c.require(
            group.venue_code.astype("string").str.zfill(2).eq(field[4:6]).all()
            and group.joken_code.notna().all()
            and np.isfinite(required).all()
            and (required > 0).all()
            and (required[:, 0] <= 8).all()
            and (required[:, [0, 2, 3]] % 1 == 0).all()
            and len(set(required[:, 3])) == 1,
            "TURF_UNSEEN_CLOCK_FIELD_GUARD",
        )
    clocks = clock.research._clock_facts(form[[*KEYS, *clock.research.RAW]], metadata)
    design = clock._card_history(turf, form)
    geometry = clock._geometry(sizes)
    shifts = (
        clock.research._design(geometry, design, clocks)[0][clock.RECIPE["family"]]
        @ coefficients
    )
    # Use the same independent field projection as the published clock model.
    arrays = [
        clock._balanced(v9[left : left + size], shifts[left : left + size])
        for left, size in zip(geometry.starts, sizes, strict=True)
    ]
    c.require(
        not set(turf.race_id).intersection(fallback), "TURF_UNSEEN_ANCHOR_FALLBACK"
    )
    return turf, np.vstack(arrays)


def _verify_serving(
    pins, prepared, pooled, form, previous, rule, coefficients, history
):
    control = []
    signed, _, _, _ = match.morning.load("turf", pins)
    for surface in ("turf", "dirt"):
        _, card, _, _ = match.morning.load(surface, pins)
        control.append(card.loc[card.race_date.eq(CONTROL_DAY)])
    cards = (
        pd.concat(control)
        .sort_values(KEYS[:2] + ["horse_number"], kind="stable")
        .reset_index(drop=True)
    )
    rows, value = _anchor(
        datetime.fromisoformat(CONTROL_DAY).date(), cards, pooled, prepared, form
    )
    rhs = match.scores._subset(signed, signed.days == CONTROL_DAY)
    pd.testing.assert_frame_equal(rows[KEYS], rhs.rows[KEYS], check_dtype=False)
    np.testing.assert_allclose(value, rhs.p, atol=2e-12, rtol=0.0)
    vectors = audit._table(
        PRIOR / "morning-vectors.parquet", previous["morning_vectors_sha"], pins
    )
    expected = vectors.loc[
        vectors.race_date.eq(CONTROL_DAY) & vectors.candidate.eq(RULE)
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[KEYS], expected[KEYS], check_dtype=False)
    X, _ = match._window_features(rhs, rows[[*KEYS, "track_code", "distance"]], history)
    ((_, q),) = match._forecast(rhs, X, {RULE: rule}, coefficients)
    saved_candidate = expected[[f"candidate_{name}" for name in HEADS]].to_numpy(float)
    np.testing.assert_allclose(q, saved_candidate, atol=1e-12, rtol=0.0)
    return {
        "control_date": CONTROL_DAY,
        "saved_fields": len(rhs.sizes),
        "turf_v12_max_abs": float(np.max(np.abs(value - rhs.p))),
        "frozen_challenger_max_abs": float(np.max(np.abs(q - saved_candidate))),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file)): c.file_sha(Path(file))
        for file in (__file__, replay.__file__, match.__file__, clock.__file__)
    }
    previous, rule, coefficients = _parameters(pins)
    root, now = publisher.ROOT, datetime.now(UTC)
    decision = audit._sealed(
        match.morning.SOURCE / "adoption-decision.json", "decision_sha", pins
    )
    active = publisher.serving.release_for(
        root,
        datetime.fromisoformat(decision["scheduled_effective_date_verified"]).date(),
        now=now,
    )
    c.require(
        active == decision["flat"]
        and active["release_sha"] == previous["flat_release_sha"],
        "TURF_UNSEEN_ACTIVE_RELEASE",
    )
    known = set()
    for (surface, year), panel in p._prepared():
        if surface == "turf":
            known.update(panel.rows.race_id)
    expanded = match.morning.load("turf", pins)[0]
    known.update(expanded.rows.race_id)
    raw = replay._originals(pins)
    pooled = replay._pretrained(pins, now)
    release = audit._sealed(clock.release_path(root), "release_sha", pins)
    c.require(
        pooled[-1]["release_sha"] == active["release_sha"], "TURF_UNSEEN_PARENT_CHAIN"
    )
    beta, metadata, registered_history = clock.verify_release(root, release)
    c.require(registered_history == pooled[-3], "TURF_UNSEEN_HISTORY_CHAIN")
    path = publisher.serving.artifact_root(root) / "release/form.parquet"
    digest = c.file_sha(path)
    c.require(
        digest == registered_history["files"]["form.parquet"],
        "TURF_UNSEEN_ORIGINAL_ARCHIVE",
    )
    pins[str(path)] = digest
    form = pd.read_parquet(
        path,
        columns=list(
            dict.fromkeys([*KEYS, *clock.research.RAW, *match.FORM_COLUMNS, "top3"])
        ),
    )
    history = match._history(
        form.loc[form.race_date.ge("2023-01-01"), list(match.FORM_COLUMNS)]
    )
    prepared = beta, metadata
    parity = _verify_serving(
        pins, prepared, pooled, form, previous, rule, coefficients, history
    )
    registration = c.seal(
        {
            "fixed_rule": rule,
            "rule_sha": RULE,
            "previous_report_sha": previous["report_sha"],
            "previous_selection_sha": previous["selection_sha"],
            "fixed_coefficients": next(iter(coefficients.values())).tolist(),
            "coefficient_refit": False,
            "flat_release_sha": active["release_sha"],
            "same_day_odds_used": False,
            "test_dates": [d.isoformat() for d in replay.DATES],
            "known_turf_fields": len(known),
            "source_sha": pins,
            "baseline_anchor_check": parity,
            "jrdb_member_receipts": {
                day.isoformat(): {
                    kind: [morning.reference(m) for m in members]
                    for kind, members in files.items()
                }
                for day, files in raw.items()
            },
            "limits": "Retrospective JRDB original reconstructions only. Same-day market prices or target SED/HJC are not joined into input. Original pre-race receipt times are unproved.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    scored, notes, data_coverage = [], {}, []
    for day in replay.DATES:
        cards, labels, receipt = _daily_cards(day, raw[day])
        notes[day.isoformat()] = receipt
        if not len(labels):
            continue
        c.require(not (set(labels.race_id) & known), "TURF_UNSEEN_RACE_OVERLAP")
        rows, pre = _anchor(day, cards, pooled, prepared, form)
        pd.testing.assert_frame_equal(rows[KEYS], labels[KEYS], check_dtype=False)
        panel = base._panel(labels, pre)
        source = rows[[*KEYS, "track_code", "distance"]]
        features, counts = match._window_features(panel, source, history)
        perturbed, other_counts = match._window_features(
            panel,
            rows.assign(win_odds=1.001, place_odds=999.0)[source.columns],
            history,
        )
        for group in features:
            np.testing.assert_array_equal(features[group], perturbed[group])
        np.testing.assert_array_equal(counts, other_counts)
        ((_, q),) = match._forecast(panel, features, {RULE: rule}, coefficients)
        panel.check(q)
        changed = np.logical_or.reduceat(
            np.max(np.abs(q - panel.p), axis=1) > 1e-12, panel.starts
        )
        output = labels.assign(changed_field=changed[panel.races])
        for name, x in (("v12", panel.p), ("candidate", q)):
            for i, head in enumerate(HEADS):
                output[f"{name}_{head}"] = x[:, i]
        scored.append(output)
        data_coverage.append(counts)
        print(day, len(panel.sizes), int(changed.sum()), flush=True)
    table = pd.concat(scored, ignore_index=True)
    panel = base._panel(table, table[[f"v12_{h}" for h in HEADS]].to_numpy(float))
    counts = np.vstack(data_coverage)
    q = table[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
    changed = table.changed_field.to_numpy(bool)[panel.starts]
    result = {
        name: match.scores._score(panel, q, mask, detail=True)
        | match._coverage(panel, counts, mask)
        | {"races_with_candidate_change": int((mask & changed).sum())}
        for name, mask in {
            "whole": np.ones(len(panel.sizes), bool),
            "changed_only": changed,
            **{d: panel.days == d for d in np.unique(panel.days)},
        }.items()
        if mask.any()
    }
    export = store.write_parquet("probabilities.parquet", table)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "results": result,
                "coverage": notes,
                "fixed_rule": rule,
                "rule_sha": RULE,
                "registration_sha": registration["registration_sha"],
                "flat_release_sha": active["release_sha"],
                "source_sha": pins,
                "probabilities_sha": c.file_sha(export),
                "prior_evaluation_overlap": 0,
                "fixed_coefficients_refit": False,
                "same_day_odds_used": False,
                "forecast_quote_mutation_invariant": True,
                "original_morning_receipts_verified": False,
                "production_changed": False,
                "baseline_anchor_check": parity,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
