"""Test removal of connection IDs on top of the qualified dirt peer foundation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connections as connection
from . import stable_goal_annual_dirt_graph as graph
from . import stable_goal_dirt_new_peer_composition as peer
from . import stable_goal_dirt_new_peer_july as deployed_peer

c, flat, parent, fitting = peer.c, peer.flat, peer.parent, peer.fitting
KEYS, LABELS, HEADS = peer.KEYS, peer.LABELS, peer.HEADS
OUT = connection.OUT.with_name("stable-goal-annual-dirt-connection-peer-20261205-v1")
YEAR = 2022
END = "2022-12-31"
CONTROL, CANDIDATE = "peer_composition", "peer_without_connection_ids"


def _inputs(store):
    inputs = graph.sources
    pins = inputs.code_pins(Path(__file__))
    read, table = flat.production._doc, flat.production._table
    connection_plan = read(connection.OUT / "registration.json", "registration_sha", pins)
    connection_report = read(connection.OUT / "report.json", "report_sha", pins)
    production_reference = read(deployed_peer.OUT / "report.json", "report_sha", pins)
    c.require(
        connection_report["registration_sha"] == connection_plan["registration_sha"]
        and connection_report["saved_morning_used"] is False
        and all(
            max(connection_report["foundation_scores"][str(year)]["arms"][connection.NO_IDS]["delta"].values()) < 0
            for year in connection.FINDINGS
        )
        and production_reference["same_day_odds_mutation_bitwise"] is True,
        "DIRT_CONNECTION_PEER_PRIOR_EVIDENCE",
    )
    pack = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    filename = "training_full.parquet"
    training = table(fitting.OUT / filename, pack["files"][filename], pins)
    training = flat._order(training.loc[training.race_date.lt("2023-01-01")])
    with patch.object(peer, "HOLDOUT_YEARS", (YEAR,)):
        held, census = peer._holdout_rosters(training, pins)
    anchors, cards, upstream = inputs.anchors(pins, (str(YEAR),), END)
    stock, warm = anchors[str(YEAR)], anchors[str(YEAR - 1)]
    pd.testing.assert_frame_equal(
        held[[*KEYS, *LABELS]], stock.rows[[*KEYS, *LABELS]], check_exact=True, check_dtype=False
    )
    old_global = inputs.globals_(anchors, pins, (str(YEAR),))[str(YEAR)]
    stock_corrected, stock_references = inputs.references(pins, END)
    opponent, form, correction_sources = inputs.corrections(pins)
    config = parent.train.policy()
    base = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    contract = {**base, "numeric": [*base["numeric"], *peer.FEATURES]}
    c.require(set(connection.CONNECTIONS) <= set(contract["categorical"]), "DIRT_CONNECTION_PEER_REAL_INPUTS")
    original_teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    formal = read(original_teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(original_teacher, formal["files"][original_teacher.name], pins)
    phases = [parent.train.period(date(YEAR, month, 1), config) for month in (1, 7)]
    plan = c.seal(
        {
            "fixed_hypothesis": "Keep the approved age/sex peer interactions and remove the two highly specific connection identifiers to improve generalization.",
            "reference": CONTROL,
            "candidate": CANDIDATE,
            "removed_columns": list(connection.CONNECTIONS),
            "development_dates": connection_plan["target_dates"]["development"],
            "known_2021_connection_results_excluded_from_confirmation": True,
            "candidate_blind_interval": ["2022-01-01", "2023-01-01"],
            "other_use_of_2022": "Previously used for distinct candidates and historical graph qualification. No score for this combination was used to choose it.",
            "confirmation_days": sorted(set(held.race_date)),
            "confirmation_races": sorted(set(held.race_id)),
            "census": census,
            "halfyear_folds": phases,
            "correction_training_days": sorted(set(warm.rows.race_date)),
            "information_gap_days": (date.fromisoformat(held.race_date.min()) - date.fromisoformat(warm.rows.race_date.max())).days,
            "reference_foundation_peer_fit": production_reference["report_sha"],
            "base_graph": upstream,
            "stock_correction_references": stock_references,
            "correction_sources": correction_sources,
            "all_arms_same_correction_coefficients": True,
            "saved_morning_used": False,
            "same_day_market_features_used": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    c.require(plan["information_gap_days"] >= graph.incident.HISTORY_LAG, "DIRT_CONNECTION_PEER_CORRECTION_DATE")
    store.write_json("registration.json", plan)
    return plan, training, held, stock, warm, cards, old_global, stock_corrected, opponent, form, contract, config, pins


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan, training, held, stock, warm, cards, old_global, stock_corrected,
        opponent, form, contract, config, pins,
    ) = _inputs(store)
    if register_only:
        return plan["registration_sha"]
    no_ids = {
        **contract, "categorical": [
            col for col in contract["categorical"] if col not in connection.CONNECTIONS
        ],
    }
    training = peer._project_verified(training)
    held = peer._project_verified(held)
    forecasts, receipts = [], {}
    for bounds in plan["halfyear_folds"]:
        anchor = date.fromisoformat(bounds["anchor"])
        learn, tune = parent.train._split(training, "flat", bounds, config, training.race_date.max())
        models = {
            name: peer._fit_components(learn, tune, spec, anchor, pins)
            for name, spec in ((CONTROL, contract), (CANDIDATE, no_ids))
        }
        rows = fitting._rows_for_fold(held, bounds)
        forecast = peer._predict(rows, models)
        pd.testing.assert_frame_equal(
            forecast, peer._predict(rows.assign(**parent.ODDS_PROBES), models), check_exact=True
        )
        receipts[anchor.isoformat()] = {
            "trained_through": learn.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "races": rows.race_id.nunique(),
            "files": {
                name: parent._weights_files(
                    store, anchor.isoformat(), name,
                    {arm: ([model], spec) for arm, (model, spec) in pairs.items()},
                )
                for name, pairs in models.items()
            },
        }
        forecasts.append(forecast)
        print(anchor, "four tree refits complete", flush=True)
    forecast = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(
        forecast[[*KEYS, *LABELS]], stock.rows[[*KEYS, *LABELS]], check_exact=True, check_dtype=False
    )
    coefficients = graph._fit(warm, cards, opponent, form)
    parity = graph._check_parity(
        stock, graph.apply(stock, cards, opponent, form, coefficients), stock_corrected
    )
    global_ = graph.sources.align(stock, old_global, HEADS)
    results = forecast[[*KEYS, *LABELS]].copy()
    for arm in (CONTROL, CANDIDATE):
        raw = graph.sources.align(stock, forecast, [f"{arm}_{head}" for head in HEADS])
        rooted = graph.replace_global(stock, cards, global_, raw)
        ordinary = graph.apply(rooted, cards, opponent, form, coefficients)
        mutated = graph.apply(rooted, cards.assign(**parent.ODDS_PROBES), opponent, form, coefficients)
        for stage, values in ordinary.items():
            np.testing.assert_array_equal(values, mutated[stage])
            graph._append(results, f"{stage}_{arm}", values)
    def corrected(head, arm):
        return results[f"v13_{arm}_{head}"]

    corrected_frame = results[[*KEYS, *LABELS]].assign(**{
        f"{arm}_{head}": corrected(head, arm)
        for arm in (CONTROL, CANDIDATE) for head in HEADS
    })
    tapes = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (("raw.parquet", forecast), ("corrected.parquet", results))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "raw": fitting.measure(forecast, reference=CONTROL, arms=(CONTROL, CANDIDATE)),
                "corrected": fitting.measure(corrected_frame, reference=CONTROL, arms=(CONTROL, CANDIDATE)),
                "halfyear_refits": receipts,
                "signed_stock_correction_parity": parity,
                "tapes": tapes,
                "same_day_odds_mutation_bitwise": True,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.stage == "register"), flush=True)


if __name__ == "__main__":
    main()
