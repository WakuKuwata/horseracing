"""Evaluate the frozen turf matchup recipe in five consecutive forward-year folds."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_matchup_graph as graph
from . import stable_turf_matchup_graph_vintages as vintage
from . import stable_turf_matchup_unseen_2023 as earlier

p, common, audit = graph.p, graph.c, graph.audit
KEYS, HEADS = p.KEYS, p.HEADS
RECIPE, RULE = earlier.RECIPE, earlier.RULE
YEARS = ("2022", "2023", "2024", "2025", "2026")
COHORTS = {
    **{year: (year,) for year in YEARS},
    "training_2022_2024": ("2022", "2023", "2024"),
    "training_2022_2024_without_selection_year": ("2022", "2023"),
    "training_2023_2025": ("2023", "2024", "2025"),
    "training_without_selection_year": ("2023", "2025"),
    "recent_2023_2026": YEARS[1:],
    "recent_without_selection_year": ("2023", "2025", "2026"),
}


def _sources(pins):
    anchor = audit._sealed(p.INPUT / "report.json", "report_sha", pins)
    registration = audit._sealed(
        p.INPUT / "registration.json", "registration_sha", pins
    )
    common.require(
        anchor["registration_sha"] == registration["registration_sha"]
        and registration["market_prices_at_target_used"] is False,
        "TURF_FORWARD_V7_REGISTRATION",
    )
    identity = audit._sealed(p.forecast.live.STUDY / "report.json", "report_sha", pins)
    file22 = "turf/forecasts.parquet"
    source22 = audit._sealed(vintage.old22.VINTAGE / "report.json", "report_sha", pins)
    cached = {
        "2022": p.Panel(
            audit._table(
                vintage.old22.VINTAGE / file22, source22["outputs"][file22], pins
            )
        ),
    }
    native = p.forecast.dirt.t.HISTORY
    old_panels, old_sources, native_sha = vintage.old._older_panels()
    vintage_folder, _ = vintage.old.older.SOURCES["turf"]
    old_anchor = audit._sealed(vintage_folder / "report.json", "report_sha", pins)
    old_path = p.roi._pinned(vintage_folder, old_anchor, "2021/predictions.parquet")
    pins[str(old_path)] = old_anchor["outputs"]["2021/predictions.parquet"]
    common.require(
        old_anchor["report_sha"] == old_sources["turf"]
        and native_sha == anchor["sources"][str(native)],
        "TURF_FORWARD_VINTAGE_SOURCE",
    )
    cached["2021"] = old_panels["turf", "2021"]
    common.require(
        common.file_sha(native) == anchor["sources"][str(native)],
        "TURF_FORWARD_NATIVE_CARD_HASH",
    )
    pins[str(native)] = anchor["sources"][str(native)]
    clock = vintage.turf.v10
    cards = pd.read_parquet(
        native,
        columns=list(dict.fromkeys([*KEYS, *clock.research.CARD])),
        filters=[("track_code", "==", 1), ("race_date", ">=", "2021-01-01")],
    )
    fit22 = vintage.old22.VINTAGE / "fits.json"
    common.require(
        common.file_sha(fit22) == source22["outputs"][fit22.name],
        "TURF_FORWARD_2022_V7_PROOF",
    )
    pins[str(fit22)] = source22["outputs"][fit22.name]
    trained22 = common.read(fit22)["turf"]["identity_card"]
    upstream = {}
    for year in YEARS:
        if year == "2022":
            panel = cached[year]
            training = trained22
        else:
            relative = f"{year}/forecasts.parquet"
            values = audit._table(p.INPUT / relative, anchor["outputs"][relative], pins)
            panel = p.Panel(values.merge(cards[KEYS], on=KEYS, validate="one_to_one"))
            common.require(
                len(panel.sizes) == anchor["periods"][year]["turf_races"],
                "TURF_FORWARD_TURF_FIELD_COUNT",
            )
            training = identity["training"][year]["identity_card"]
        if year in anchor["turf_exact_refits"]:
            proof = anchor["turf_exact_refits"][year]
            common.require(
                proof["new_turf_training_last_day"] == training["date_last"]
                and proof["first_evaluation_day"] == panel.days.min(),
                "TURF_FORWARD_UPSTREAM_REFIT",
            )
        common.require(
            date.fromisoformat(panel.days.min())
            - date.fromisoformat(training["date_last"])
            >= timedelta(days=graph.LAG),
            "TURF_FORWARD_V7_TRAINING_CUTOFF",
        )
        cached[year] = panel
        upstream[year] = {
            "trained_from": training["date_first"],
            "trained_through": training["date_last"],
            "prediction_from": panel.days.min(),
            "prediction_through": panel.days.max(),
        }
    clock_release = audit._sealed(
        clock.release_path(vintage.turf.ROOT), "release_sha", pins
    )
    _, meta, registry = clock.verify_release(vintage.turf.ROOT, clock_release)
    raw = vintage.turf.serving.artifact_root(vintage.turf.ROOT) / "release/form.parquet"
    common.require(
        common.file_sha(raw) == registry["files"][raw.name],
        "TURF_FORWARD_OFFICIAL_FORM_HASH",
    )
    pins[str(raw)] = registry["files"][raw.name]
    form = pd.read_parquet(
        raw,
        columns=list(dict.fromkeys([*graph.FORM_COLUMNS, *clock.research.RAW])),
        filters=[("track_code", "==", 1)],
    )
    clocks = clock.research._clock_facts(form[[*KEYS, *clock.research.RAW]], meta)
    history = graph._history(
        form.loc[form.race_date.ge("2019-01-01"), list(graph.FORM_COLUMNS)]
    )
    features = {}
    for year, panel in cached.items():
        card = panel.rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one")
        common.require(
            card.track_code.eq(1).all() and card.distance.gt(0).all(),
            "TURF_FORWARD_CARD_NOT_COMPLETE",
        )
        design = clock.research._design(panel, card, clocks)[0][clock.RECIPE["family"]]
        features[year] = (card, design)
    return cached, features, history, upstream, clock.RECIPE


def _event_frame(panel, values):
    revised = p.accuracy._events(panel.rows, values, panel.labels)
    meta = panel.rows.iloc[panel.starts][KEYS[:2]].reset_index(drop=True).copy()
    for metric in p.accuracy.METRICS:
        base_sum, base_n = panel.base[metric]
        alt_sum, alt_n = revised[metric]
        np.testing.assert_array_equal(base_n, alt_n)
        meta[f"{metric}_baseline_sum"] = base_sum
        meta[f"{metric}_candidate_sum"] = alt_sum
        meta[f"{metric}_denominator"] = base_n
    return meta


def _aggregate(events):
    baseline, candidate = {}, {}
    denominators = {}
    for metric in p.accuracy.METRICS:
        count = events[f"{metric}_denominator"].to_numpy(float)
        baseline[metric] = events[f"{metric}_baseline_sum"].to_numpy(float), count
        candidate[metric] = events[f"{metric}_candidate_sum"].to_numpy(float), count
        denominators[metric] = int(count.sum())
    previous = p.accuracy._summarize(baseline)
    changed = p.accuracy._summarize(candidate)
    delta = {metric: changed[metric] - previous[metric] for metric in p.METRICS}
    intervals = p.accuracy._day_bounds(candidate, baseline, events.race_date.to_numpy())
    return {
        "races": int(len(events)),
        "days": int(events.race_date.nunique()),
        "denominators": {metric: denominators[metric] for metric in p.METRICS},
        "baseline": {metric: previous[metric] for metric in p.METRICS},
        "candidate": {metric: changed[metric] for metric in p.METRICS},
        "delta": delta,
        "paired_day95": {metric: intervals[metric] for metric in p.METRICS},
        "all_three_improve": max(delta.values()) < 0,
    }


def _check_probabilities(frame, events):
    """Recalculate all event numerators from raw horse outcomes."""
    result = frame[KEYS[:2]].copy()
    expected_paid = frame.place_training_eligible.fillna(False).to_numpy(bool)
    paid = frame.place.fillna(False).to_numpy(bool)
    field_depth = pd.Series(paid).groupby(frame.race_id.to_numpy()).transform("sum")
    depth = field_depth.to_numpy(int)
    common.require(
        np.isin(depth[expected_paid], [2, 3]).all(), "TURF_FORWARD_PAID_PLACE_DEPTH"
    )
    winner = frame.win.to_numpy(bool)
    is_top2 = frame.top2.to_numpy(bool)
    place = np.arange(len(frame))[expected_paid]
    for label in ("baseline", "candidate"):
        prob = frame[[f"{label}_{name}" for name in HEADS]].to_numpy(float)
        qualifying = prob[place, depth[place] - 1]
        errors = np.zeros(len(frame))
        errors[place] = np.square(qualifying - paid[place])
        result[f"winner_nll_{label}_sum"] = np.where(
            winner, -np.log(np.clip(prob[:, 0], 1e-15, 1)), 0
        )
        result[f"top2_brier_{label}_sum"] = np.square(prob[:, 1] - is_top2)
        result[f"place_brier_{label}_sum"] = errors
    errors = result.groupby(KEYS[:2], sort=True).sum().reset_index()
    pd.testing.assert_frame_equal(errors[KEYS[:2]], events[KEYS[:2]], check_dtype=False)
    cols = list(errors.columns[len(KEYS[:2]) :])
    delta = np.abs(errors[cols].to_numpy() - events[cols].to_numpy())
    common.require(delta.max() <= 1e-12, "TURF_FORWARD_NUMERATOR_AUDIT")
    return float(delta.max())


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    prior, _, vintage_report, _ = earlier._rule_sources(pins)
    root = p.ROOT / "stable-turf-matchup-unseen-2023-20261202-v1"
    previous = audit._sealed(root / "report.json", "report_sha", pins)
    old = audit._table(
        root / f"{earlier.CONTROL}.parquet",
        previous["predictions"][earlier.CONTROL],
        pins,
    )
    panels, features, history, upstream, clock_recipe = _sources(pins)
    registration = common.seal(
        {
            "rule": RECIPE,
            "rule_sha": RULE,
            "flat_release_sha": prior["flat_release_sha"],
            "same_day_odds_used": False,
            "fresh_candidate_search": False,
            "evaluation_years": YEARS,
            "cohorts": COHORTS,
            "source_sha": pins,
            "upstream_training_cutoffs": upstream,
            "method": "For each test year, fit both the v12-shaped turf clock layer and the frozen matchup layer using only the immediately previous year. Their input v7-equivalent forecast is from a signed prior-time vintage.",
            "original_selection_overlap": "2024 H2 was used to select the preexisting recipe. The same 2024 races do not enter their new 2024 coefficients. Report a pooled sensitivity excluding all of 2024.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    events, forecasts, fits = [], [], {}
    for year in YEARS:
        previous_year = str(int(year) - 1)
        raw_train, raw_eval = panels[previous_year], panels[year]
        common.require(
            date.fromisoformat(raw_eval.days.min())
            - date.fromisoformat(raw_train.days.max())
            >= timedelta(days=graph.LAG),
            "TURF_FORWARD_FOLD_GAP",
        )
        train_card, train_clock = features[previous_year]
        eval_card, eval_clock = features[year]
        clock_coef = graph.residual._fit(
            raw_train, train_clock, clock_recipe["penalty"]
        )
        train = vintage.turf.replay._incumbent(raw_train, train_clock, clock_coef)
        panel = vintage.turf.replay._incumbent(raw_eval, eval_clock, clock_coef)
        train_x, _ = graph._window_features(train, train_card, history)
        paired = graph.residual._fit(
            train, train_x[RECIPE["family"]], RECIPE["penalty"]
        )
        x, _ = graph._window_features(panel, eval_card, history)
        prediction = earlier._predict(panel, x, paired)
        # The date-specific market-price variables cannot affect these features.
        corrupted = eval_card.assign(win_odds=1.01, place_odds=998.0, market_rank=1)
        other_x, _ = graph._window_features(panel, corrupted, history)
        np.testing.assert_array_equal(
            prediction, earlier._predict(panel, other_x, paired)
        )
        if year == "2023":
            pd.testing.assert_frame_equal(
                panel.rows[KEYS], old[KEYS], check_dtype=False
            )
            np.testing.assert_allclose(
                panel.p, old[HEADS].to_numpy(float), atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                prediction,
                old[[f"candidate_{h}" for h in HEADS]].to_numpy(float),
                atol=1e-12,
                rtol=0,
            )
        entries = _event_frame(panel, prediction)
        if year == "2022":
            expected = vintage_report["results"][year][RULE]["delta"]
            np.testing.assert_allclose(
                [_aggregate(entries)["delta"][metric] for metric in p.METRICS],
                [expected[metric] for metric in p.METRICS],
                atol=1e-12,
                rtol=0,
            )
        frame = panel.rows[[*KEYS, *p.forecast.LABELS]].copy()
        for label, matrix in (("baseline", panel.p), ("candidate", prediction)):
            for slot, head in enumerate(HEADS):
                frame[f"{label}_{head}"] = matrix[:, slot]
        events.append(entries)
        forecasts.append(frame)
        fits[year] = {
            "training_first": raw_train.days.min(),
            "training_last": raw_train.days.max(),
            "evaluation_first": raw_eval.days.min(),
            "evaluation_last": raw_eval.days.max(),
            "training_races": len(raw_train.sizes),
            "turf_clock_coefficients_sha": common.digest(clock_coef.tolist()),
            "matchup_coefficients_sha": common.digest(paired.tolist()),
            "fields_changed": int(
                np.logical_or.reduceat(
                    np.abs(prediction - panel.p).max(axis=1) > 1e-12, panel.starts
                ).sum()
            ),
        }
        print(year, _aggregate(entries)["delta"], flush=True)
    fields = pd.concat(events, ignore_index=True)
    forecasts = pd.concat(forecasts, ignore_index=True)
    common.require(not fields.duplicated(KEYS[:2]).any(), "TURF_FORWARD_OVERLAP")
    independent_difference = _check_probabilities(forecasts, fields)
    pooled = {
        scope: _aggregate(fields.loc[fields.race_date.str[:4].isin(years)])
        for scope, years in COHORTS.items()
    }
    products = {
        filename: common.file_sha(store.write_parquet(filename, values))
        for filename, values in (
            ("race-loss-sums.parquet", fields),
            ("predictions.parquet", forecasts),
        )
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "rule_sha": RULE,
                "flat_release_sha": prior["flat_release_sha"],
                "same_day_odds_used": False,
                "production_changed": False,
                "annual_training": fits,
                "results": pooled,
                "same_day_quote_mutation_invariant": True,
                "2023_matches_signed_previous_forecast_atol": 1e-12,
                "independent_race_loss_reconstruction_max_abs": independent_difference,
                "output_file_sha": products,
                "source_sha": pins,
                "limitations": [
                    "Same fixed recipe, different one-year training coefficients at each vintage. This tests the method, not one frozen coefficient vector.",
                    "The v12-equivalent baseline is a reconstructed historical analogue. Archived receipt times are unproved.",
                    "The recipe was selected in late 2024. The separate pooled sensitivity omits that whole year.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
