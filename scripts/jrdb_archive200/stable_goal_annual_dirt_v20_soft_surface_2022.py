"""Confirm fixed turf half-weight on the historical-connection dirt model in 2022."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connection_peer as v19_before
from . import stable_goal_annual_dirt_graph as graph
from . import stable_goal_annual_dirt_peer_noids_soft_surface_2023 as weighting
from . import stable_goal_dirt_new_connection_history as v20

c, flat, parent, peer, fitting = v20.c, v20.flat, v20.parent, v20.peer, v20.fitting
KEYS, LABELS, HEADS = v20.KEYS, v20.LABELS, v20.HEADS
protocol = weighting.protocol
YEAR = 2022
START, STOP = "2022-01-01", "2023-01-01"
CONTROL, CANDIDATE = v20.CHALLENGER, "shrunk_connection_history_turf_half_training"
ARMS = (CONTROL, CANDIDATE)
OUT = v19_before.OUT.with_name(
    "stable-goal-annual-dirt-v20-soft-surface-2022-20261205-v1"
)
V20_SHA = "354258a578ab5b1a6d3052113cd3fae52ea4306bd4616d3fb0ff5041d9f5a1fb"
V19_WEIGHTED_SHA = "0515b58030268f1b199dcb9ab413472b102f3c604d8a7bf07e49c2e92d4149d1"


def _history(old, pins):
    read = flat.production._doc
    formal = flat.refinement.RELEASE / "form.parquet"
    proof = read(formal.with_name("manifest.json"), "release_sha", pins)
    path = protocol._file(formal.parent, formal.name, proof["files"][formal.name], pins)
    fields = pd.read_parquet(
        path,
        columns=[*KEYS, *v20.ROLES, "track_code", "finish_order", "abnormal_code"],
        filters=[
            ("race_date", ">=", f"{v20.FIRST_HISTORY}-01-01"),
            ("race_date", "<", STOP),
            ("track_code", "=", 2),
        ],
    )
    manifest = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    with patch.object(v20, "LAST_HISTORY", YEAR):
        ledger, coverage = v20._archive(fields, manifest, pins)
    c.require(
        coverage
        == {
            year: value
            for year, value in old["history_source_census"].items()
            if int(year) <= YEAR
        },
        "DIRT_V20_SOFT_SURFACE_IDENTICAL_HISTORICAL_RESIDUAL_CENSUS",
    )
    return ledger, coverage


def _verify_v20_order(report, spec, pins):
    for anchor, receipt in report["fits"].items():
        roles = []
        for filename, checksum in receipt["files"][CONTROL].items():
            if Path(filename).name != "model-inputs.json":
                continue
            fitted = c.read(protocol._file(v20.OUT, filename, checksum, pins))
            c.require(
                all(
                    fitted[field] == spec[field] for field in ("numeric", "categorical")
                )
                and fitted["reference_offset"] == 0.65,
                "DIRT_V20_SOFT_SURFACE_MATCH_SIGNED_V20_ORDER",
            )
            roles.append(Path(filename).parent.name)
        c.require(
            set(roles) == set(parent.adopted.COMPONENTS),
            f"DIRT_V20_SOFT_SURFACE_BOTH_ROLES_{anchor}",
        )


def _graph(held, pins):
    read, table = flat.production._doc, flat.production._table
    report = read(graph.OUT / "report.json", "report_sha", pins)
    registration = read(graph.OUT / "registration.json", "registration_sha", pins)
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["same_day_quote_mutation_bitwise"]
        and not report["saved_morning_used"],
        "DIRT_V20_SOFT_SURFACE_ARCHIVED_GRAPH",
    )
    sources = graph.sources
    date_key = str(YEAR)
    anchors, cards, _ = sources.anchors(pins, (date_key,), v19_before.END)
    panel = anchors[date_key]
    pd.testing.assert_frame_equal(
        held[[*KEYS, *LABELS]],
        panel.rows[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    raw = sources.align(
        panel, sources.globals_(anchors, pins, (date_key,))[date_key], HEADS
    )
    opponent, form, source = sources.corrections(pins)
    c.require(
        source == registration["correction_sources"],
        "DIRT_V20_SOFT_SURFACE_GRAPH_SOURCE_MATCH",
    )
    coeff_filename = "coefficients.json"
    coeff = c.read(
        protocol._file(graph.OUT, coeff_filename, report["files"][coeff_filename], pins)
    )[date_key]
    incident = tuple(
        graph.incident.EXPECTED_RULE[k] for k in ("family", "penalty", "mode")
    )
    weights = graph.Correction(
        np.asarray(coeff["draw"]),
        np.asarray(coeff["pace"]),
        np.asarray(coeff["opponent"]),
        {incident: np.asarray(coeff["incident"])},
    )
    previous = read(v19_before.OUT / "report.json", "report_sha", pins)
    previous_reg = read(v19_before.OUT / "registration.json", "registration_sha", pins)
    c.require(
        previous["registration_sha"] == previous_reg["registration_sha"]
        and previous["same_day_odds_mutation_bitwise"]
        and len(panel.sizes)
        == report["coverage"][date_key]["races"]
        == len(previous_reg["confirmation_races"]),
        "DIRT_V20_SOFT_SURFACE_FULL_GRAPH_CENSUS",
    )
    before = {
        name: table(v19_before.OUT / name, previous["tapes"][name], pins)
        for name in ("raw.parquet", "corrected.parquet")
    }
    stock_ref, _ = sources.references(pins, v19_before.END)
    stock = graph.apply(panel, cards, opponent, form, weights)
    parity = graph._check_parity(panel, stock, stock_ref)
    c.require(
        all(item["bitwise_equal"] for item in parity.values()),
        "DIRT_V20_SOFT_SURFACE_EXACT_STOCK_PARITY",
    )
    old_arm = v19_before.CANDIDATE
    compare = sources.align(
        panel, before["raw.parquet"], [f"{old_arm}_{h}" for h in HEADS]
    )
    old_graph = graph.apply(
        graph.replace_global(panel, cards, raw, compare), cards, opponent, form, weights
    )
    for stage, values in old_graph.items():
        expected = sources.align(
            panel,
            before["corrected.parquet"],
            [f"{stage}_{old_arm}_{h}" for h in HEADS],
        )
        np.testing.assert_array_equal(values, expected)
    return (panel, cards, raw, opponent, form, weights), report, previous, parity


def _inputs(store):
    pins = graph.sources.code_pins(Path(__file__))
    for module in (
        v20,
        v19_before,
        weighting,
        graph,
        peer,
        fitting,
        parent.train,
        parent.margin,
        parent.adopted,
    ):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    read, table = flat.production._doc, flat.production._table
    old_plan = read(v20.OUT / "registration.json", "registration_sha", pins)
    previous_v20 = read(v20.OUT / "report.json", "report_sha", pins)
    weighted_plan = read(weighting.OUT / "registration.json", "registration_sha", pins)
    weighted = read(weighting.OUT / "report.json", "report_sha", pins)
    c.require(
        previous_v20["report_sha"] == V20_SHA
        and previous_v20["registration_sha"] == old_plan["registration_sha"]
        and previous_v20["quote_and_direct_id_mutation_bitwise"]
        and not previous_v20["saved_morning_evidence_used"]
        and weighted["report_sha"] == V19_WEIGHTED_SHA
        and weighted["all_three_raw_and_corrected_improved"]
        and weighted["registration_sha"] == weighted_plan["registration_sha"]
        and weighted_plan["fixed_race_training_weights"]
        == {str(k): v for k, v in weighting.SURFACE_WEIGHTS.items()}
        and all(not stamp.startswith("2022-") for stamp in previous_v20["fits"]),
        "DIRT_V20_SOFT_SURFACE_PREREQUISITE_AND_NEW_FULL_REFITS",
    )
    rows_plan = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    filename = "training_full.parquet"
    history_rows = table(fitting.OUT / filename, rows_plan["files"][filename], pins)
    training = flat._order(history_rows.loc[history_rows.race_date.lt(STOP)])
    with patch.object(peer, "HOLDOUT_YEARS", (YEAR,)):
        held, census = peer._holdout_rosters(training, pins)
    ledger, coverage = _history(old_plan, pins)
    sources, graph_report, v19_report, parity = _graph(held, pins)
    config = parent.train.policy()
    foundation = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])[
        "flat"
    ]
    spec = {
        **foundation,
        "numeric": [*foundation["numeric"], *peer.FEATURES, *v20.FEATURES.values()],
        "categorical": [x for x in foundation["categorical"] if x not in v20.ROLES],
    }
    c.require(
        set([*v20.ROLES, *parent.ODDS_PROBES]).isdisjoint(
            spec["numeric"] + spec["categorical"]
        ),
        "DIRT_V20_SOFT_SURFACE_PREDICTOR_EMBARGO",
    )
    _verify_v20_order(previous_v20, spec, pins)
    safeguard = v20._prove_chronology(held, ledger)
    windows = [parent.train.period(date(YEAR, month, 1), config) for month in (1, 7)]
    plan = c.seal(
        {
            "fixed_hypothesis": "Confirm the .5 turf / 1 dirt training loss in the next dirt foundation containing the two fixed D−7 connection residual columns.",
            "comparison": "Eight actual component refits, both 50:50 recipes each January and July; same inputs including D−7 connection residuals, no learned connection IDs. Only apply the already fixed race-surface objective weighting in the alternative.",
            "from_2023_fixed_v19_weighted_sha": V19_WEIGHTED_SHA,
            "v20_source_qualification_sha": V20_SHA,
            "v20_exact_connection_recipe": old_plan["recipe"],
            "fixed_race_weights": weighted_plan["fixed_race_training_weights"],
            "fixed_hessian_floor": weighting.FLOOR,
            "confirmation_calendar": [START, STOP],
            "reuse": "2022 participated in other model/correction decisions, including v19 no-ID. No v20 weighting holdout score or 2022 candidate selection; .5 was locked for the preceding fixed v19 2023 work.",
            "full_paired_2022_census": census,
            "signed_2022_graph": graph_report["report_sha"],
            "signed_2022_v19_witness": v19_report["report_sha"],
            "signed_2022_graph_training_chronology": graph_report["chronology"][
                str(YEAR)
            ],
            "same_day_jra_odds_in_predictions": False,
            "saved_morning_used": False,
            "D_minus_7_after_cutoff_mutation_guards": safeguard,
            "training_windows": windows,
            "history_census": coverage,
            "frozen_2022_fields": sorted(held.race_id.unique()),
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, training, held, ledger, sources, parity, config, spec, pins


def _fit(store, plan, train, held, ledger, config, spec, pins):
    training = v20.project(peer._project_verified(train), ledger)
    cases = v20.project(peer._project_verified(held), ledger)
    parts, receipts = [], {}
    for bounds in plan["training_windows"]:
        stamp = bounds["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        teacher = parent.margin._join_teacher(learn, pins)
        surface = weighting._surface_weights(learn)
        models = {arm: {} for arm in ARMS}
        for role, objective in weighting._base_objectives(
            learn, teacher, anchor
        ).items():
            models[CONTROL][role] = parent.train._fit_flat(
                learn, tune, spec, anchor, objective=objective
            )
            models[CANDIDATE][role] = parent.train._fit_flat(
                learn,
                tune,
                spec,
                anchor,
                objective=weighting._weight_objective(objective, surface),
            )
            left, left_spec = models[CONTROL][role]
            right, right_spec = models[CANDIDATE][role]
            c.require(
                left.num_trees() == right.num_trees()
                and all(
                    left_spec[k] == right_spec[k]
                    for k in (
                        "numeric",
                        "categorical",
                        "observed_categories",
                        "cat_maps",
                        "reference_offset",
                    )
                ),
                "DIRT_V20_SOFT_SURFACE_MATCH_LEARNED_STRUCTURE",
            )
        rows = fitting._rows_for_fold(cases, bounds)
        forecast = peer._predict(rows, models)
        noisy = rows.assign(
            **parent.ODDS_PROBES, **dict.fromkeys(v20.ROLES, "synthetic-unused-role")
        )
        pd.testing.assert_frame_equal(
            forecast, peer._predict(noisy, models), check_exact=True
        )
        files = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {role: ([model], meta) for role, (model, meta) in pair.items()},
            )
            for arm, pair in models.items()
        }
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": bounds,
                "learn_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "actual_model_fits": sum(len(pair) for pair in models.values()),
                "same_cutoff_training_rows": len(learn),
                "same_calibration_rows": len(tune),
                "official_fields": rows.race_id.nunique(),
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(forecast)
        print(stamp, "four matched v20 trees refit", flush=True)
    return flat._order(pd.concat(parts, ignore_index=True)), receipts


def _replay(pred, sources):
    panel, cards, global_, opponent, form, weights = sources
    scored = pred[[*KEYS, *LABELS]].copy()
    pd.testing.assert_frame_equal(
        scored, panel.rows[[*KEYS, *LABELS]], check_exact=True, check_dtype=False
    )
    mutated = cards.assign(**parent.ODDS_PROBES)
    for arm in ARMS:
        raw = graph.sources.align(panel, pred, [f"{arm}_{h}" for h in HEADS])
        model_panel = graph.replace_global(panel, cards, global_, raw)
        baseline = graph.apply(model_panel, cards, opponent, form, weights)
        perturb = graph.apply(model_panel, mutated, opponent, form, weights)
        for stage, values in baseline.items():
            np.testing.assert_array_equal(values, perturb[stage])
        graph._append(scored, arm, baseline["v13"])
    return scored


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, train, held, ledger, sources, parity, config, spec, pins = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(store, plan, train, held, ledger, config, spec, pins)
    corrected = _replay(raw, sources)
    tapes = {
        label: store.write_parquet(f"{label}.parquet", data)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        label: fitting.measure(data, reference=CONTROL, arms=ARMS)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "v20_source_sha": V20_SHA,
                "all_three_raw_and_corrected_improved": all(
                    max(item["arms"][CANDIDATE]["delta"].values()) < 0
                    for item in scores.values()
                ),
                "scores": scores,
                "actual_model_fits": sum(r["actual_model_fits"] for r in fits.values()),
                "witness_stock_correction_parity": parity,
                "witness_v19_all_correction_stages_bitwise": True,
                "same_day_jra_odds_mutations_bitwise": True,
                "saved_morning_used": False,
                "production_changed": False,
                "fit_receipts": {
                    stamp: item["fit_sha"] for stamp, item in fits.items()
                },
                "files": {path.name: c.file_sha(path) for path in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
