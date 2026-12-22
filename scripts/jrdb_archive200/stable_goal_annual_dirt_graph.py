"""Use signed annual dirt vintages to compare fixed roots through the v16 graph.

The archive supplies the dated global and pre-correction dirt mixture.  This
research runner holds the correction context and specialist predictions fixed.
It never reads morning forecasts or uses target prices as predictors.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_distance_release as distance
from . import stable_dirt_frozen_candidate_recheck as frozen
from . import stable_goal_flat_long_window_train as modern
from . import stable_v13_dirt_vintage_vectors as prior

from . import stable_goal_annual_dirt_graph_inputs as sources

p, c, audit, incident = prior.p, prior.c, prior.audit, prior.incident
pooling, dirt = prior.recent.VINTAGE.pooling, prior.recent.VINTAGE.dirt
product = pooling.base.v11
OUT = p.ROOT / "stable-goal-annual-dirt-graph-20261205-v1"
YEARS = ("2022", "2023", "2024", "2025")
CUTOFF = "2025-12-05"
CONTROL, CANDIDATE = frozen.SMALL, frozen.CURRENT
STAGES = ("v8", "v9", "v11", "v12", "v13")


@dataclass(frozen=True)
class Correction:
    draw: np.ndarray
    pace: np.ndarray
    opponent: np.ndarray
    incident: dict


def _panel(panel, values):
    panel.check(values)
    return dirt.parents._panel(panel, values)


def _opponent(panel, cards, opponent_history):
    context = product.research._project(cards, opponent_history)
    return product.research._design(panel, cards, context)[0][product.RECIPE["family"]]


def _pool(panel, design, coefficients):
    weight = pooling.base.v12.RECIPE["weight"]
    return _panel(panel, panel.p + weight * (panel._balanced(design @ coefficients) - panel.p))


def _fit(panel, cards, opponent_history, formal_history):
    card, draw_design, pace_design = dirt.parents._project(panel, cards)
    loss = pooling.residual
    draw = loss._fit(panel, draw_design, dirt.parents.draw_study.PENALTY)
    drew = dirt.parents._draw(card, panel, draw)
    pace = loss._fit(_panel(panel, drew), pace_design, 0.04)
    pace_panel = dirt._pace(panel, card, drew, pace)
    opponent_design = _opponent(pace_panel, card, opponent_history)
    opponent = loss._fit(pace_panel, opponent_design, product.RECIPE["penalty"])
    v12 = _pool(pace_panel, opponent_design, opponent)
    last = incident._fixed_fit(v12, formal_history, incident.EXPECTED_RULE)
    return Correction(draw, pace, opponent, last)


def apply(panel, cards, opponent_history, formal_history, coefficients):
    """Apply one fixed correction vintage to a complete paired dirt field panel."""
    card, _, _ = dirt.parents._project(panel, cards)
    draw = dirt.parents._draw(card, panel, coefficients.draw)
    pace = dirt._pace(panel, card, draw, coefficients.pace)
    terms = _opponent(pace, card, opponent_history)
    v11 = _panel(pace, pace.p + product.RECIPE["share"] * (
        pace._balanced(terms @ coefficients.opponent) - pace.p
    ))
    v12 = _pool(pace, terms, coefficients.opponent)
    v13, _ = incident._outcome(
        v12, formal_history, incident.EXPECTED_RULE, coefficients.incident
    )
    return dict(zip(STAGES, (draw, pace.p, v11.p, v12.p, v13), strict=True))


def replace_global(panel, cards, old, new):
    """Substitute the global root in the chronological v4–v7 dirt mixture."""
    panel.check(old)
    panel.check(new)
    field = panel.rows[p.KEYS].merge(cards, on=p.KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(panel.rows[p.KEYS], field[p.KEYS], check_dtype=False)
    metres = field.distance.to_numpy(dtype=int)
    np.testing.assert_array_equal(metres, metres[panel.starts][panel.races])
    weight = np.asarray(distance.WEIGHTS)[np.searchsorted(distance.LIMITS, metres, side="left")]
    # v5 and v6 both mix the global root with weight 1−w. Holding the dated
    # specialists fixed leaves only this term dependent on the replacement.
    specialists = (panel.p - (1 - weight[:, None]) * old) / weight[:, None]
    panel.check(specialists)
    improved = panel.p + (1 - weight[:, None]) * (new - old)
    panel.check(improved)
    return _panel(panel, improved)


def _check_parity(panel, projected, tape):
    columns = [*p.KEYS, *p.forecast.LABELS]
    common = panel.rows[columns].merge(tape, on=columns, validate="one_to_one")
    pd.testing.assert_frame_equal(panel.rows[columns], common[columns], check_dtype=False)
    results = {}
    for stage, prefix in (("v12", "baseline"), ("v13", "candidate")):
        expected = common[[f"{prefix}_{head}" for head in p.HEADS]].to_numpy(float)
        maximum = float(np.max(np.abs(projected[stage] - expected)))
        np.testing.assert_allclose(projected[stage], expected, atol=1e-12, rtol=0)
        results[stage] = {"max_absolute_difference": maximum, "bitwise_equal": maximum == 0}
    return results


def _append(table, name, matrix):
    table[[f"{name}_{head}" for head in p.HEADS]] = matrix


def _compare(panel, reference, candidate, period):
    anchor = _panel(panel, reference)
    return prior.recent._table(anchor, candidate, period, "previous_calendar_year")


def _scores(comparisons):
    return {
        name: {
            **{year: prior.recent._scored(group) for year, group in table.groupby("cohort", sort=True)},
            "pooled": prior.recent._scored(table),
        }
        for name, table in comparisons.items()
    }


def _scope(stock, replacements):
    return sources.match_whole_fields(stock, replacements, (*p.HEADS,))


@threadpool_limits.wrap(limits=1)
def run(output, *, check_only=False):
    pins = sources.code_pins(Path(__file__))
    anchors, cards, vintage_reports = sources.anchors(pins, YEARS, CUTOFF)
    original, sources_sha = sources.references(pins, CUTOFF)
    globals_ = sources.globals_(anchors, pins, YEARS)
    candidates, candidate_sources = sources.replacements(pins, YEARS, CUTOFF)
    pairs, coverage = {}, {}
    for year in YEARS:
        stock = anchors[year]
        paired = _scope(stock, candidates[year])
        original_global = sources.align(paired, globals_[year], p.HEADS)
        replacements = {
            name: sources.align(paired, candidates[year], [f"{name}_{head}" for head in p.HEADS])
            for name in (CONTROL, CANDIDATE)
        }
        new = {name: replace_global(paired, cards, original_global, alt) for name, alt in replacements.items()}
        pairs[year] = (paired, original_global, replacements, new)
        coverage[year] = {
            "races": len(paired.sizes), "runners": len(paired.rows),
            "stock_reference_races": len(stock.sizes),
            "first_race": paired.days.min(), "last_race": paired.days.max(),
        }
    if check_only:
        return {"coverage": coverage, "reference_reports": sources_sha}

    store = ArtifactStore(output.resolve())
    opponent_history, formal_history, correction_sources = sources.corrections(pins)
    chronology = {}
    for year in YEARS:
        earlier, stock = anchors[str(int(year) - 1)], anchors[year]
        gap = (date.fromisoformat(stock.days.min()) - date.fromisoformat(earlier.days.max())).days
        c.require(gap >= incident.HISTORY_LAG, "ANNUAL_DIRT_CORRECTION_TIME_BOUND")
        chronology[year] = {
            "learn_first": earlier.days.min(), "learn_last": earlier.days.max(),
            "learn_races": len(earlier.sizes), "first_scored_race": stock.days.min(),
            "days_of_gap": gap,
        }
    register = c.seal(
        {
            "stop_inclusive": CUTOFF, "years": list(YEARS),
            "routes": ["global", "v7_dirt_affine_specialists", *STAGES, "v16_dirt_passthrough"],
            "fixed_candidate": CANDIDATE, "fixed_control": CONTROL,
            "third_reference": "signed_annual_v16_stock_dirt_analogue",
            "correction_coefficients_shared": True, "correction_history_lag_days": incident.HISTORY_LAG,
            "coverage": coverage, "chronology": chronology, "vintage_reports": vintage_reports,
            "references": sources_sha, "candidate_sources": candidate_sources,
            "correction_sources": correction_sources, "pins": pins,
            "same_day_market_predictor": False, "saved_morning_used": False,
            "evaluation_dates_previously_seen_by_other_studies": True,
        }, "registration_sha"
    )
    store.write_json("registration.json", register)
    print("registered", register["registration_sha"], coverage, flush=True)
    rows, parity, comparisons, weights = [], {}, {}, {}
    for year in YEARS:
        stock, earlier = anchors[year], anchors[str(int(year) - 1)]
        coefficients = _fit(earlier, cards, opponent_history, formal_history)
        stock_corrected = apply(stock, cards, opponent_history, formal_history, coefficients)
        parity[year] = _check_parity(stock, stock_corrected, original)
        paired, global_, replacements, new = pairs[year]
        stock_tables = stock.rows[p.KEYS].copy()
        for key, matrix in stock_corrected.items():
            _append(stock_tables, key, matrix)
        stages = {
            name: apply(arm, cards, opponent_history, formal_history, coefficients)
            for name, arm in new.items()
        }
        # Prices are neither needed for the archived card nor consumed by any
        # signed correction. Inject them at the stage entry as a regression.
        if year == YEARS[0]:
            poisoned = cards.assign(**modern.parent.ODDS_PROBES)
            for name, arm in new.items():
                changed = apply(arm, poisoned, opponent_history, formal_history, coefficients)
                for stage in STAGES:
                    np.testing.assert_array_equal(changed[stage], stages[name][stage])
        native = sources.align(paired, stock_tables, [f"v13_{head}" for head in p.HEADS])
        for key, left, right in (
            ("raw_margin_vs_small", replacements[CONTROL], replacements[CANDIDATE]),
            ("corrected_margin_vs_small", stages[CONTROL]["v13"], stages[CANDIDATE]["v13"]),
            ("corrected_margin_vs_stock", native, stages[CANDIDATE]["v13"]),
            ("corrected_small_vs_stock", native, stages[CONTROL]["v13"]),
        ):
            comparisons.setdefault(key, []).append(_compare(paired, left, right, year))
        frame = paired.rows[[*p.KEYS, *p.forecast.LABELS]].copy()
        _append(frame, "raw_stock_global", global_)
        _append(frame, "v7_stock", paired.p)
        _append(frame, "corrected_stock", native)
        for name in (CONTROL, CANDIDATE):
            _append(frame, f"raw_{name}", replacements[name])
            _append(frame, f"v7_{name}", new[name].p)
            for stage, values in stages[name].items():
                _append(frame, f"{stage}_{name}", values)
        rows.append(frame)
        weights[year] = {
            "draw": coefficients.draw.tolist(), "pace": coefficients.pace.tolist(),
            "opponent": coefficients.opponent.tolist(),
            "incident": next(iter(coefficients.incident.values())).tolist(),
        }
        print(year, coverage[year], "stock_parity", parity[year], flush=True)
    outputs = (
        store.write_parquet("predictions.parquet", pd.concat(rows, ignore_index=True)),
        store.write_json("coefficients.json", weights),
    )
    report = c.seal(
        {
            "registration_sha": register["registration_sha"], "stock_parity": parity,
            "scores": _scores({k: pd.concat(v, ignore_index=True) for k, v in comparisons.items()}),
            "files": {file.name: c.file_sha(file) for file in outputs},
            "coverage": coverage, "chronology": chronology,
            "same_day_quote_mutation_bitwise": True, "saved_morning_used": False,
            "public_release_changed": False, "historical_native_emission": False,
            "basis": "Whole archived fields, signed advance-card projections, dated global and specialist mixtures, prior-calendar-year correction fits; archived feature publication clocks are unproved.",
            "correction_training": "Stock recipe reproduces the published historical analogue, including prior-year fitted upstream stages on the previous-year training panel; the entire fit precedes held races, and all held arms share coefficients.",
        }, "report_sha"
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    print(run(arguments.output, check_only=arguments.check_only), flush=True)
