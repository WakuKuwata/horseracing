"""Test the selected dirt incident recipe on its first 2023 cohort."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, UTC
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_trip_incident_older_dirt as old
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as base

p, c, audit = old.p, old.c, old.audit
increment, prior, vintage = old.increment, old.parent, old.vintage
scores, ID = increment.scores, old.RULE_ID
EXPECTED_RULE = {
    "family": "isolated_or_repeated",
    "gate": "affected",
    "mode": "control_difference",
    "penalty": 0.06,
    "share": 0.35,
}
SOURCE = p.ROOT / "stable-trip-incident-increment-20261202-v1"
SEASON = "2023"
HISTORY_LAG = prior.LAG


def _field_keys(panel):
    return set(panel.rows[p.KEYS[:2]].itertuples(index=False, name=None))


def _incidents(pins):
    pub = old.publisher
    start, end = date(2020, 1, 1), date(2024, 12, 31)
    inventory, proof = pub.long_dataset._inventory(pub.ROOT, start, end)
    pins[str(pub.ROOT / proof["path"])] = proof["sha256"]
    runs, refs = [], {}
    for day, files in sorted(inventory.items()):
        (ref,) = files["SED"]
        member = pub.long_dataset._member(pub.ROOT, ref, day)
        if pub.morning.has_formal_details(member):
            runs.extend(prior._parse_sed(member))
            refs[day.isoformat()] = ref["sha256"]
    c.require(bool(refs) and bool(runs), "TRIP_UNSEEN_SED_HISTORY_EMPTY")
    return prior._ledger(prior._table(runs)), refs


def _fixed_fit(panel, ledger, rule):
    matrix, _ = increment._matrix(panel, prior._project(panel.rows, ledger, 2), None)
    family, penalty, mode = (rule[k] for k in ("family", "penalty", "mode"))
    known = matrix[increment._control(family)]
    coeff = scores._fit(panel, matrix[family], "runner_calibrated", penalty)
    coeff[: known.shape[1]] -= scores._fit(panel, known, "runner_calibrated", penalty)
    return {(family, penalty, mode): coeff}


def _outcome(panel, ledger, rule, coeff):
    matrix, flags = increment._matrix(
        panel, prior._project(panel.rows, ledger, 2), None
    )
    _, values, applicable = next(
        increment._predict(panel, matrix, flags, {ID: rule}, coeff)
    )
    moved = np.logical_or.reduceat(
        (np.abs(values - panel.p) > 1e-12).any(axis=1), panel.starts
    )
    assert not (moved & ~applicable).any()
    np.testing.assert_array_equal(
        values[~applicable[panel.races]], panel.p[~applicable[panel.races]]
    )
    return values, moved


def _check_placement(panel, candidate, estimate):
    win = panel.rows.win.to_numpy(bool)
    top2 = panel.rows.top2.to_numpy(bool)
    valid = panel.rows.place_training_eligible.to_numpy(bool)
    paid = panel.rows.place.fillna(False).to_numpy(bool) & valid
    depth = np.add.reduceat(paid, panel.starts)[panel.races]
    assert np.isin(depth[valid], [2, 3]).all()
    idx = np.flatnonzero(valid)

    def losses(probs):
        return np.array(
            [
                -np.log(np.maximum(probs[win, 0], 1e-15)).sum() / len(panel.sizes),
                np.mean((probs[:, 1] - top2) ** 2),
                np.mean((probs[idx, depth[idx] - 1] - paid[idx]) ** 2),
                np.mean((probs[:, 0] - win) ** 2),
            ]
        )

    difference = losses(candidate) - losses(panel.p)
    expected = [estimate["delta"][m] for m in p.METRICS] + [
        estimate["runner_win_brier_delta"]
    ]
    np.testing.assert_allclose(difference, expected, atol=1e-12, rtol=0)
    return {str(k): int(((depth == k) & valid)[panel.starts].sum()) for k in (2, 3)}


def _full_live_reference(pins, initial, fields, expected):
    root = base.ROOT
    serving, v11, v12 = base.serving, base.v11, base.v12
    now = datetime.now(UTC)
    p7 = serving.turf_identity_activation(root, now=now)
    p8 = serving.dirt_draw_activation(root, now=now)
    p9 = serving.dirt_pace_activation(root, now=now)
    draw_fit = v11.research.draw.load(root, p8, p7)
    pace_fit = v11.research.pace.load(root, p9, p8)
    parent = base._manifest(v11, pins)
    frozen = base._manifest(v12, pins)
    c.require(frozen["release_sha"] == expected, "TRIP_UNSEEN_V12_REFERENCE_CHANGED")
    slope, _, path, _ = v11.verify_release(root, parent)
    ledger = audit._table(path, parent["files"][path.name], pins)
    cards = initial.rows[p.KEYS].merge(fields, on=p.KEYS, validate="one_to_one")
    assert len(cards) == len(initial.rows) and cards.track_code.eq(2).all()
    issues = {}
    drew = v11.research.draw.apply(
        cards, initial.sizes, initial.p, draw_fit, on_fallback=issues.update
    )
    ancestors = v11.research.pace.apply(
        cards, initial.sizes, drew, pace_fit, on_fallback=issues.update
    )
    c.require(not issues, "TRIP_UNSEEN_V12_ANCESTOR_INCOMPLETE")
    deck = base._panel(initial.rows, ancestors)
    raw = v11.research._project(cards, ledger)
    terms = v11.research._design(deck, cards, raw)[0][v11.RECIPE["family"]]
    parent_values = ancestors + v11.RECIPE["share"] * (
        deck._balanced(terms @ slope) - ancestors
    )
    values, issues = v12.apply(cards, deck.sizes, ancestors, parent_values)
    c.require(not issues, "TRIP_UNSEEN_V12_INCOMPLETE")
    return base._panel(initial.rows, values)


def _no_odds(panel, ledger, rule, fit, values):
    disturbed = base._panel(
        panel.rows.assign(win_odds=1.01, place_odds=998.0, market_rank=1),
        panel.p,
    )
    result, _ = _outcome(disturbed, ledger, rule, fit)
    np.testing.assert_array_equal(result, values)


def _score(panel, values, adjusted):
    total = scores._score(panel, values, np.ones(len(panel.sizes), bool), detail=True)
    return {
        "whole": total,
        "changed": scores._score(panel, values, adjusted, detail=True),
        "changed_fields": int(adjusted.sum()),
        "official_paid_depth_field_counts": _check_placement(panel, values, total),
        "passes_all_three_whole": max(total["delta"].values()) < 0,
    }


def _screen_binding(pins):
    registered = audit._sealed(SOURCE / "registration.json", "registration_sha", pins)
    selected = audit._sealed(SOURCE / "dirt-selection.json", "selection_sha", pins)
    report = audit._sealed(SOURCE / "report.json", "report_sha", pins)
    old_check = audit._sealed(
        p.ROOT / "stable-trip-incident-older-dirt-20261202-v1/report.json",
        "report_sha",
        pins,
    )
    keys = report["results"]["dirt"]
    c.require(
        keys["selection_sha"] == selected["selection_sha"]
        and selected["registration_sha"]
        == registered["registration_sha"]
        == report["registration_sha"]
        and keys["fixed"][ID] == selected["fixed"][ID] == EXPECTED_RULE
        and c.digest(EXPECTED_RULE) == ID
        and old_check["candidate"] == ID
        and registered["same_day_odds_used"] is False
        and old_check["same_day_odds_used"] is False,
        "TRIP_UNSEEN_FIXED_BINDING",
    )
    # The original study's exact recipes did not persist coefficients.
    for src in (increment.__file__, prior.__file__):
        c.require(
            c.file_sha(Path(src)) == registered["source_sha"][str(Path(src))],
            "TRIP_UNSEEN_CODE_CHANGED",
        )
    return report, selected, old_check, registered


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    former, selection, old_check, prior_registration = _screen_binding(pins)
    ledger, formal = _incidents(pins)
    calls = vintage.dirt.parents
    rebuilt = audit._sealed(calls.vintage22.VINTAGE / "report.json", "report_sha", pins)
    train_name = "dirt/forecasts.parquet"
    rolling_train = p.Panel(
        audit._table(
            calls.vintage22.VINTAGE / train_name, rebuilt["outputs"][train_name], pins
        )
    )
    cached = audit._sealed(p.INPUT / "report.json", "report_sha", pins)
    prep = audit._sealed(p.INPUT / "registration.json", "registration_sha", pins)
    test_name = f"{SEASON}/forecasts.parquet"
    c.require(
        cached["registration_sha"] == prep["registration_sha"]
        and prep["market_prices_at_target_used"] is False,
        "TRIP_UNSEEN_V7_BINDING",
    )
    history = p.forecast.dirt.t.HISTORY
    c.require(
        c.file_sha(history) == cached["sources"][str(history)],
        "TRIP_UNSEEN_ARCHIVAL_CARDS",
    )
    pins[str(history)] = cached["sources"][str(history)]
    raw = audit._table(p.INPUT / test_name, cached["outputs"][test_name], pins)
    all_rows = pd.read_parquet(
        history,
        columns=[
            *p.KEYS,
            "track_code",
            "distance",
            *base.v11.research.pace.RAW_FEATURES,
        ],
        filters=[("race_date", ">=", "2022-01-01"), ("race_date", "<", "2024-01-01")],
    )
    keys = all_rows.loc[all_rows.track_code.eq(2), p.KEYS]
    panel = p.Panel(raw.merge(keys, on=p.KEYS, how="inner", validate="one_to_one"))
    c.require(
        cached["periods"][SEASON]["dirt_races"] == len(panel.sizes)
        and panel.days.min().startswith(SEASON)
        and panel.days.max().startswith(SEASON)
        and rolling_train.days.min().startswith("2022")
        and rolling_train.days.max() < panel.days.min(),
        "TRIP_UNSEEN_COMPLETE_VINTAGES",
    )
    routes, _, periods = base._baselines(pins)
    c.require(
        routes["release_sha"] == former["flat_release_sha"],
        "TRIP_UNSEEN_RETIRED_RELEASE",
    )
    saved, _, _, _ = morning.load("dirt", pins)
    dated = periods["dirt"]
    overlapping = {
        tag: len(_field_keys(panel) & _field_keys(dated[tag]))
        for tag in ("2024", "2025", "2026", "morning")
    }
    overlapping["morning_extended"] = len(_field_keys(panel) & _field_keys(saved))
    for year, evidence in old_check["results"].items():
        overlapping[f"prior_rolling_eval_{year}"] = int(
            (
                (panel.days >= evidence["test_first"])
                & (panel.days <= evidence["test_last"])
            ).sum()
        )
        overlapping[f"prior_rolling_fit_{evidence['fit_first'][:4]}"] = int(
            (
                (panel.days >= evidence["fit_first"])
                & (panel.days <= evidence["fit_last"])
            ).sum()
        )
    assert not any(overlapping.values())
    assert date.fromisoformat(panel.days.min()) - date.fromisoformat(
        rolling_train.days.max()
    ) >= timedelta(days=HISTORY_LAG)
    season2024 = dated["2024"]
    reference_fit = scores._subset(season2024, season2024.days < prior.SPLIT)
    reference_dev = scores._subset(season2024, season2024.days >= prior.SPLIT)
    source_formal = prior_registration["raw_formal_sed"]
    c.require(
        all(source_formal[day] == value for day, value in formal.items()),
        "TRIP_UNSEEN_HISTORY_SOURCE_DRIFT",
    )
    coeff_old = _fixed_fit(reference_fit, ledger, EXPECTED_RULE)
    dev_value, _ = _outcome(reference_dev, ledger, EXPECTED_RULE, coeff_old)
    dev_score = scores._score(
        reference_dev, dev_value, np.ones(len(reference_dev.sizes), bool)
    )
    validation = selection["development"][ID]
    np.testing.assert_allclose(
        [dev_score["delta"][m] for m in p.METRICS] + [dev_score["worst_relative"]],
        [validation["delta"][m] for m in p.METRICS] + [validation["worst_relative"]],
        atol=1e-12,
        rtol=0,
    )
    coeff = next(iter(coeff_old.values())).tolist()
    reg = c.seal(
        {
            "candidate": ID,
            "immutable_recipe": EXPECTED_RULE,
            "saved_previous_report_sha": former["report_sha"],
            "saved_previous_selection_sha": selection["selection_sha"],
            "reconstructed_2024_h1_coefficients": coeff,
            "reconstructed_2024_h1_coefficients_sha": c.digest(coeff),
            "previous_2024_h2_candidate_losses_reproduced_atol": 1e-12,
            "dirt_v12_release_sha": routes["release_sha"],
            "candidate_specific_2023_evaluation_key_overlap_counts": overlapping,
            "procedures": {
                "2022_rolling_refit_2023": "Both challenger and upper reference layers fit before the 2023 season, applying the one fixed recipe.",
                "2024_coefficients_2023": "Exact reconstructed challenger and upper v12 coefficients applied to 2023. Retrospective diagnostic with hindsight; do not treat as temporal validation.",
            },
            "same_day_odds_used": False,
            "source_sha": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)

    stable = _full_live_reference(pins, panel, all_rows, routes["release_sha"])
    trail, rolling = vintage._dirt_anchors(rolling_train, panel, all_rows, pins)
    coeff_new = _fixed_fit(trail, ledger, EXPECTED_RULE)
    results, vectors = {}, {}
    for mark, anchor, fit, train in (
        ("2022_rolling_refit_2023", rolling, coeff_new, trail),
        ("2024_coefficients_2023", stable, coeff_old, reference_fit),
    ):
        values, moved = _outcome(anchor, ledger, EXPECTED_RULE, fit)
        _no_odds(anchor, ledger, EXPECTED_RULE, fit, values)
        outcomes = _score(anchor, values, moved)
        outcomes.update(
            fit_first=str(train.days.min()),
            fit_last=str(train.days.max()),
            evaluation_first=str(anchor.days.min()),
            evaluation_last=str(anchor.days.max()),
        )
        rows = anchor.rows[[*p.KEYS, *p.forecast.LABELS, *p.HEADS]].copy()
        for i, name in enumerate(p.HEADS):
            rows[f"candidate_{name}"] = values[:, i]
        vector_path = store.write_parquet(f"{mark}-predictions.parquet", rows)
        vectors[mark] = c.file_sha(vector_path)
        results[mark] = outcomes
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "candidate": ID,
                "rule": EXPECTED_RULE,
                "dirt_v12_release_sha": routes["release_sha"],
                "same_day_odds_used": False,
                "same_day_synthetic_quote_mutation_invariant": True,
                "evaluation_overlap": overlapping,
                "formal_sed_by_day_sha": formal,
                "source_sha": pins,
                "prediction_sha": vectors,
                "results": results,
                "limits": [
                    "2023 race keys were unseen by this candidate's prior scoring, not untouched by unrelated historical model research.",
                    "Historical inputs are reconstructed from originals at the conservative D-7 lag. Exact historical morning arrival timestamps are unproven.",
                    "Fixed coefficients retrodated to 2023 are a sensitivity analysis. Forward reconstruction keeps the one recipe fixed and re-estimates coefficients on pre-2023 data.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
