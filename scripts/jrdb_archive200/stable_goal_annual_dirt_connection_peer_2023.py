"""Verify the locked 2022 dirt peer/connection choice over the complete 2023 graph."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connection_peer as prior
from . import stable_goal_annual_dirt_paid_set as protocol

c, flat, parent, peer, fitting = (
    prior.c,
    prior.flat,
    prior.parent,
    prior.peer,
    prior.fitting,
)
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
CONTROL, CANDIDATE = prior.CONTROL, prior.CANDIDATE
ARMS = (CONTROL, CANDIDATE)
OUT = prior.OUT.with_name("stable-goal-annual-dirt-connection-peer-2023-20261205-v1")
PRIOR_REPORT = "bd3a9edc48481ae73c037d5e19ba70c68f199802381a70265915336a6f29a405"


def _inputs(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            prior,
            peer,
            protocol,
            protocol.correction,
            protocol.correction_source,
            fitting,
            parent.train,
            parent.margin,
            parent.adopted,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    old_plan = read(prior.OUT / "registration.json", "registration_sha", pins)
    old = read(prior.OUT / "report.json", "report_sha", pins)
    c.require(
        old["report_sha"] == PRIOR_REPORT
        and old["registration_sha"] == old_plan["registration_sha"]
        and old_plan["removed_columns"] == list(prior.connection.CONNECTIONS)
        and (old_plan["reference"], old_plan["candidate"]) == ARMS
        and old["same_day_odds_mutation_bitwise"]
        and not old["saved_morning_used"],
        "DIRT_PEER_2023_LOCKED_PREREQUISITE",
    )
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    filename = "training_full.parquet"
    all_rows = table(fitting.OUT / filename, source["files"][filename], pins)
    training = flat._order(all_rows.loc[all_rows.race_date.lt(protocol.STOP)])
    with patch.object(peer, "HOLDOUT_YEARS", (2023,)):
        held, census = peer._holdout_rosters(training, pins)
    graph_readout, graph_plan, signed, weights = protocol._graph_sources(pins)
    pd.testing.assert_frame_equal(
        held[[*KEYS, *LABELS]],
        signed[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    config = parent.train.policy()
    base = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    control = {**base, "numeric": [*base["numeric"], *peer.FEATURES]}
    reduced = {
        **control,
        "categorical": [
            col
            for col in control["categorical"]
            if col not in prior.connection.CONNECTIONS
        ],
    }
    specs = dict(zip(ARMS, (control, reduced), strict=True))
    c.require(
        len(control["categorical"]) - len(reduced["categorical"]) == 2
        and not set(parent.ODDS_PROBES).intersection(
            control["categorical"] + control["numeric"]
        ),
        "DIRT_PEER_2023_ONLY_CONNECTIONS_DIFFER",
    )
    old_fits = old["halfyear_refits"]
    for vintage in old_fits.values():
        for arm, schema in specs.items():
            roles = []
            for name, digest in vintage["files"][arm].items():
                if name.endswith("/model-inputs.json"):
                    path = protocol._file(prior.OUT, name, digest, pins)
                    model_spec = c.read(path)
                    c.require(
                        all(
                            schema[field] == model_spec[field]
                            for field in ("numeric", "categorical")
                        )
                        and model_spec["reference_offset"] == 0.65,
                        "DIRT_PEER_2023_SIGNED_2022_SCHEMA_IDENTITY",
                    )
                    roles.append(Path(name).parent.name)
            c.require(
                set(roles) == set(parent.adopted.COMPONENTS),
                "DIRT_PEER_2023_TRAINED_2022_COMPONENTS",
            )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    manifest = read(teacher.with_name("manifest.json"), "release_sha", pins)
    protocol._file(teacher.parent, teacher.name, manifest["files"][teacher.name], pins)
    windows = [parent.train.period(date(2023, m, 1), config) for m in (1, 7)]
    plan = c.seal(
        {
            "prior_2022_result_sha": PRIOR_REPORT,
            "prior_2022_registration_sha": old_plan["registration_sha"],
            "fixed_change": list(prior.connection.CONNECTIONS),
            "fixed_comparison": "Identical signed dirt peer-composition and .65 JRDB reference offset; remove two categorical IDs in the existing alternative. Refit the same two 50:50 components independently for both arms each January and July.",
            "chronological_folds": windows,
            "retrospective_robustness_interval": [protocol.START, protocol.STOP],
            "2023_reuse": "2023 was used for distinct historical candidates and was among calendar years explored for the separate peer-composition and no-connection ideas. No 2023 result for their fixed combination was read to select the scope or rule of this robustness extension.",
            "signed_2023_graph_sha": graph_readout["report_sha"],
            "correction_training_chronology": graph_readout["chronology"]["2023"],
            "census": census,
            "holdout_keys": sorted(held.race_id.unique()),
            "same_day_jra_prediction_input": False,
            "saved_morning_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, training, held, signed, graph_plan, weights, config, specs, pins


def _fit(store, plan, training, held, signed, config, specs, pins):
    training, held = peer._project_verified(training), peer._project_verified(held)
    parts, receipts = [], {}
    for bounds in plan["chronological_folds"]:
        stamp = bounds["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        models = {
            arm: peer._fit_components(learn, tune, spec, anchor, pins)
            for arm, spec in specs.items()
        }
        rows = fitting._rows_for_fold(held, bounds)
        forecast = peer._predict(rows, models)
        pd.testing.assert_frame_equal(
            forecast,
            peer._predict(rows.assign(**parent.ODDS_PROBES), models),
            check_exact=True,
        )
        mutated_ids = rows.assign(
            **{key: pd.NA for key in prior.connection.CONNECTIONS}
        )
        c.require(
            set(prior.connection.CONNECTIONS).isdisjoint(
                specs[CANDIDATE]["categorical"]
            ),
            "DIRT_PEER_2023_REDUCED_INFERENCE_CONTRACT",
        )
        pd.testing.assert_frame_equal(
            peer._predict(rows, {CANDIDATE: models[CANDIDATE]}),
            peer._predict(mutated_ids, {CANDIDATE: models[CANDIDATE]}),
            check_exact=True,
        )
        files = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {role: ([model], spec) for role, (model, spec) in components.items()},
            )
            for arm, components in models.items()
        }
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": bounds,
                "training_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "forecast_races": rows.race_id.nunique(),
                "actual_model_fits": sum(len(pair) for pair in models.values()),
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(forecast)
        print(stamp, "four paired peer trees refit", flush=True)
    forecasts = flat._order(pd.concat(parts, ignore_index=True))
    pd.testing.assert_frame_equal(
        forecasts[[*KEYS, *LABELS]],
        signed[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    return forecasts, receipts


def _correct(raw, signed, graph_plan, weights, pins):
    # Keep the sealed margin50 A/A check in the shared closure. It is a graph
    # witness, while the two peer arms below are the sole fitted comparison.
    payload = raw.assign(
        **{
            f"{protocol.CURRENT}_{h}": signed[
                f"raw_{protocol.correction.CANDIDATE}_{h}"
            ].to_numpy(float)
            for h in HEADS
        }
    )
    state = (None, None, None, None, None, signed, graph_plan, weights)
    with patch.object(protocol, "ARMS", (protocol.CURRENT, *ARMS)):
        corrected, parity = protocol._correct(payload, state, pins)
    c.require(not any(parity.values()), "DIRT_PEER_2023_CORRECTION_WITNESS_EXACT")
    return corrected[
        [*KEYS, *LABELS, *[f"{arm}_{head}" for arm in ARMS for head in HEADS]]
    ], parity


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, training, held, signed, graph_plan, weights, config, specs, pins = _inputs(
        store
    )
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(store, plan, training, held, signed, config, specs, pins)
    corrected, parity = _correct(raw, signed, graph_plan, weights, pins)
    scores = {
        name: fitting.measure(tape, reference=CONTROL, arms=ARMS)
        for name, tape in (("raw", raw), ("corrected", corrected))
    }
    tapes = (
        store.write_parquet("raw.parquet", raw),
        store.write_parquet("corrected.parquet", corrected),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fixed_pair_source_2022_sha": PRIOR_REPORT,
                "2023_deltas_all_improved": all(
                    max(stage["arms"][CANDIDATE]["delta"].values()) < 0
                    for stage in scores.values()
                ),
                "scores": scores,
                "actual_model_fits": sum(x["actual_model_fits"] for x in fits.values()),
                "fit_receipts": {
                    stamp: item["fit_sha"] for stamp, item in fits.items()
                },
                "reference_correction_stage_bitwise": parity,
                "same_day_jra_odds_mutation_bitwise": True,
                "dropped_connection_ids_mutation_bitwise": True,
                "saved_morning_used": False,
                "production_changed_in_this_run": False,
                "files": {path.name: c.file_sha(path) for path in tapes},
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
