"""Recover authorized 2026 legacy dirt correction coefficients from prior fields only."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_latest_reservoir as reservoir


c, p, graph, flat = reservoir.c, reservoir.p, reservoir.graph, reservoir.flat
KEYS, LABELS, HEADS = reservoir.KEYS, reservoir.LABELS, reservoir.HEADS
OUT = reservoir.OUT.with_name("stable-goal-annual-dirt-latest-stock-20261205-v1")
FILES = ("coefficients.json", "registration.json", "report.json")


class PriorFitPanel(reservoir.StockPanel):
    """Attach only fitter labels and observed rank mass on the prior calendar year."""

    def __init__(self, rows, values):
        super().__init__(rows, values)
        self.rows = rows[[*KEYS, *LABELS]]
        self.labels = p.scores._fast_layout(self.rows)
        sizes, win, top2, _, _, _ = self.labels
        np.testing.assert_array_equal(sizes, self.sizes)
        self.days = self.rows.race_date.to_numpy()[self.starts]
        observed = np.column_stack([win, top2, self.rows.top3.to_numpy(bool)])
        self.outcomes = np.diff(
            np.column_stack([np.zeros(len(self.p)), observed, np.ones(len(self.p))]),
            axis=1,
        )


def _panel(old, values):
    return type(old)(old.rows, values)


def _from_weights(weights):
    rule = graph.incident.EXPECTED_RULE
    key = tuple(rule[name] for name in ("family", "penalty", "mode"))
    return graph.Correction(
        *[np.asarray(weights[n], dtype=float) for n in ("draw", "pace", "opponent")],
        {key: np.asarray(weights["incident"], dtype=float)},
    )


def load_coefficients(year, *, bundle=OUT, pins=None):
    """Return only parity-certified annual 2025/2026 correction parameters."""
    proof = {} if pins is None else pins
    bundle = Path(bundle)
    read = flat.production._doc
    plan = read(bundle / "registration.json", "registration_sha", proof)
    result = read(bundle / "report.json", "report_sha", proof)
    c.require(
        year in {2025, 2026}
        and result["registration_sha"] == plan["registration_sha"]
        and result["all_numerical_stock_parity_accepted"]
        and result["new_candidate_scores_or_predictions"] is False
        and result["certified_reserved_fields"] == 1517,
        "DIRT_LATEST_STOCK_WEIGHT_BINDING",
    )
    file = flat._checked_file(
        bundle / "coefficients.json", result["files"]["coefficients.json"], proof
    )
    return _from_weights(c.read(file)[str(year)])


def _check(raw, reference, name, source):
    expected = reference[[f"{source}_{h}" for h in HEADS]].to_numpy(float)
    actual = raw[name]
    difference = np.abs(actual - expected)
    return {
        "runners": len(actual),
        "bitwise_equal": bool(np.array_equal(actual, expected)),
        "max_absolute_delta": float(difference.max()),
        "nonzero_values": int((difference > 0).sum()),
        "values_exceeding_1e_12": int((difference > 1e-12).sum()),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = reservoir.sources.code_pins(Path(__file__))
    pins[str(Path(reservoir.__file__).resolve())] = c.file_sha(reservoir.__file__)
    prior = read(reservoir.OUT / "report.json", "report_sha", pins)
    c.require(
        prior["locked_interval_end_exclusive"] == [reservoir.START, reservoir.STOP]
        and prior["matched_complete_fields"]["races"] == 1517
        and not prior["candidate_scores_calculated_or_read"],
        "DIRT_LATEST_STOCK_RESERVOIR_LOCK",
    )
    cohort = "immutable-matched-evaluation-keys.parquet"
    reserved = table(reservoir.OUT / cohort, prior["files"][cohort], pins)
    roots, cards, witness, reference = reservoir.archived_stock(pins)
    panels = {}
    for year, stock in roots.items():
        target = witness.loc[witness.race_date.str.startswith(year)].reset_index(
            drop=True
        )
        pd.testing.assert_frame_equal(
            stock[KEYS], target[KEYS], check_dtype=False, check_exact=True
        )
        panels[year] = stock, target
    former, outcomes = panels["2025"]
    upcoming, _ = panels["2026"]
    joined = former.merge(outcomes[[*KEYS, *LABELS]], on=KEYS, validate="one_to_one")
    closed = pd.concat((former[KEYS], upcoming[KEYS]), ignore_index=True)
    check = reserved.merge(closed, on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(reserved, check, check_dtype=False, check_exact=True)
    bound = (
        date.fromisoformat(upcoming.race_date.min())
        - date.fromisoformat(former.race_date.max())
    ).days
    c.require(
        former.race_id.nunique() == 1530
        and former.race_date.min() == "2025-01-05"
        and former.race_date.max() == "2025-12-28"
        and bound >= graph.incident.HISTORY_LAG,
        "DIRT_LATEST_STOCK_PRIOR_1530",
    )
    archives = reservoir._prior_inputs(pins)
    opponent, formal, sources = archives
    v25, old = reservoir._load_2025(pins)
    signed = c.seal(
        {
            "purpose": "Recover only four existing chronological low-dimensional dirt corrections for the v16 archived reference and confirm against signed 2026 stock vectors. No tree refits or new candidate experiments.",
            "locked_scope_sha": prior["report_sha"],
            "locked_scope_field_count": int(check.race_id.nunique()),
            "signed_reference_provenance": reference,
            "existing_2025_coefficients": old,
            "2026_training": {
                "races": int(former.race_id.nunique()),
                "rows": len(former),
                "first": former.race_date.min(),
                "last": former.race_date.max(),
                "first_target": upcoming.race_date.min(),
                "days_between": bound,
            },
            "source_formal_history_and_opponent": sources,
            "rule": "Original previous-calendar-year signed math; per-forecast D−7 form/incident history. The anchor and calibration vintage fits are prior-year only. Apply across entire 2026 to preserve batch balancing convergence.",
            "no_new_candidate_scope": True,
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", signed)
    training = PriorFitPanel(joined, joined[HEADS].to_numpy(float))
    with patch.object(graph.dirt.parents, "_panel", _panel):
        recovered = graph._fit(training, cards, opponent, formal)
        proof = {
            year: graph.apply(
                reservoir.StockPanel(raw, raw[HEADS].to_numpy(float)),
                cards,
                opponent,
                formal,
                weights,
            )
            for year, weights in (("2025", v25), ("2026", recovered))
            for raw in (panels[year][0],)
        }
    parity = {
        year: {
            s: _check(proof[year], support, s, family)
            for s, family in (("v12", "baseline"), ("v13", "candidate"))
        }
        for year, (_, support) in panels.items()
    }
    passed = not any(
        s["values_exceeding_1e_12"] for year in parity.values() for s in year.values()
    )
    exact = all(s["bitwise_equal"] for year in parity.values() for s in year.values())
    files = {}
    if passed:
        payload = {
            year: {
                "draw": coef.draw.tolist(),
                "pace": coef.pace.tolist(),
                "opponent": coef.opponent.tolist(),
                "incident": next(iter(coef.incident.values())).tolist(),
            }
            for year, coef in (("2025", v25), ("2026", recovered))
        }
        weights = store.write_json("coefficients.json", payload)
        files[weights.name] = c.file_sha(weights)
    report = c.seal(
        {
            "registration_sha": signed["registration_sha"],
            "certified_reserved_fields": int(check.race_id.nunique()) if passed else 0,
            "aligned_reserved_rows": len(check),
            "stock_parity": parity,
            "all_numerical_stock_parity_accepted": passed,
            "full_bitwise_equality": exact,
            "four_low_dimensional_correction_stages_refit": True,
            "lightgbm_tree_fits": 0,
            "new_candidate_scores_or_predictions": False,
            "target_market_data_used": False,
            "saved_morning_evidence_used": False,
            "serving_files_changed": False,
            "files": files,
        },
        "report_sha",
    )
    output_path = store.write_json("report.json", report)
    if passed:
        load_coefficients(2026, bundle=store.root)
    return output_path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output), flush=True)
