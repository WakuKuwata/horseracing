"""Prepare the July dirt peer bundle with only the two connection IDs removed."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_foundation_serving_replay as native_clock
from . import stable_goal_annual_dirt_connection_peer as confirmation
from . import stable_goal_dirt_new_peer_july as incumbent


c, flat, train = incumbent.c, incumbent.flat, incumbent.train
peer, margin = incumbent.peer, incumbent.margin50
OUT = incumbent.OUT.with_name("stable-goal-dirt-new-peer-noids-july-20261205-v2")
RECIPE = "dirt-peer-composition-without-connection-ids-v1"
EXCLUDED = confirmation.connection.CONNECTIONS
COMPONENTS = incumbent.COMPONENTS


def _registration(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            peer,
            incumbent,
            confirmation,
            confirmation.connection,
            margin,
            train,
            native_clock,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read = flat.production._doc
    earlier = read(incumbent.OUT / "registration.json", "registration_sha", pins)
    trained = read(incumbent.OUT / "report.json", "report_sha", pins)
    archive = read(confirmation.OUT / "registration.json", "registration_sha", pins)
    config = train.policy()
    bounds = train.period(incumbent.STEP, config)
    base = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    current = {**base, "numeric": [*base["numeric"], *peer.FEATURES]}
    adjusted = {
        **current,
        "categorical": [
            name for name in current["categorical"] if name not in EXCLUDED
        ],
    }
    predictor_order = adjusted["numeric"] + adjusted["categorical"]
    c.require(
        trained["registration_sha"] == earlier["registration_sha"]
        and trained["production_margin50_training_bitwise"] is True
        and trained["same_day_odds_mutation_bitwise"] is True
        and trained["serving_activation"] is False
        and earlier["period"] == bounds
        and earlier["predictor_order"] == current["numeric"] + current["categorical"]
        and set(EXCLUDED) <= set(current["categorical"])
        and set(earlier["predictor_order"]) - set(predictor_order) == set(EXCLUDED)
        and archive["reference_foundation_peer_fit"] == trained["report_sha"]
        and archive["reference"] == confirmation.CONTROL
        and archive["candidate"] == confirmation.CANDIDATE
        and archive["removed_columns"] == list(EXCLUDED)
        and archive["candidate_blind_interval"] == ["2022-01-01", "2023-01-01"]
        and not archive["saved_morning_used"]
        and not archive["same_day_market_features_used"],
        "DIRT_PEER_NOIDS_JULY_LINEAGE",
    )
    for filename, expected in trained["files"].items():
        flat._checked_file(incumbent.OUT / filename, expected, pins)
    registration = c.seal(
        {
            "recipe": RECIPE,
            "period": bounds,
            "predictor_order": predictor_order,
            "dropped_categorical_ids": list(EXCLUDED),
            "kept_peer_features": list(peer.FEATURES),
            "training": earlier["training"],
            "calibration": earlier["calibration"],
            "weights": margin.WEIGHTS,
            "ancestor_peer_training_sha": trained["report_sha"],
            "candidate_blind_registration_sha": archive["registration_sha"],
            "candidate_blind_period": archive["candidate_blind_interval"],
            "confirmation_races": len(archive["confirmation_races"]),
            "requires_all_three_raw_and_corrected_improvements": True,
            "qualification": "Freeze the 2022 head-to-head reference, candidate, and July reconstruction now. Fit July components only after the separately locked evaluation succeeds on all three losses before and after the same correction graph. No rule or period is selected on the 2022 scores.",
            "same_day_win_or_place_odds_used": False,
            "saved_morning_used": False,
            "package_contract_prior_registration": "cc24dd846d2ed93d2b8c67dfd0d346ec56091e0998a6b6258d2fdd76731ef618",
            "package_contract_change": "Expose identical model component names and validate the existing serving clock projector on D−7 signed formal inputs. Model and annual decision contract are unchanged. No fits occurred under the prior package registration.",
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    return registration, config, base, current, adjusted, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _registration(store)
    return store.root / "registration.json"


def _require_2022(reg, pins):
    read = flat.production._doc
    reviewed = read(confirmation.OUT / "report.json", "report_sha", pins)
    c.require(
        reviewed["registration_sha"] == reg["candidate_blind_registration_sha"]
        and not reviewed["saved_morning_used"]
        and reviewed["same_day_odds_mutation_bitwise"] is True
        and bool(reviewed["signed_stock_correction_parity"]),
        "DIRT_PEER_NOIDS_JULY_ARCHIVE_PREREQUISITE",
    )
    c.require(
        all(
            stage["races"] == reg["confirmation_races"]
            and stage["against"] == confirmation.CONTROL
            and max(stage["arms"][confirmation.CANDIDATE]["delta"].values()) < 0
            and len(stage["arms"][confirmation.CANDIDATE]["delta"]) == 3
            for stage in (reviewed["raw"], reviewed["corrected"])
        ),
        "DIRT_PEER_NOIDS_JULY_FAILED_FROZEN_2022",
    )
    for name, expected in reviewed["tapes"].items():
        flat._checked_file(confirmation.OUT / name, expected, pins)
    return reviewed["report_sha"]


def load(bundle):
    bundle = Path(bundle)
    read = flat.production._doc
    reg = read(bundle / "registration.json", "registration_sha", {})
    report = read(bundle / "report.json", "report_sha", {})
    c.require(
        reg["registration_sha"] == report["registration_sha"]
        and reg["recipe"] == RECIPE
        and reg["weights"] == margin.WEIGHTS
        and reg["dropped_categorical_ids"] == list(EXCLUDED)
        and set(EXCLUDED).isdisjoint(reg["predictor_order"])
        and set(peer.FEATURES) <= set(reg["predictor_order"])
        and report["incumbent_peer_identical_before_candidate_fit"] is True
        and report["labels_connection_ids_and_same_day_odds_mutation_bitwise"] is True
        and report["serving_activation"] is False
        and set(report["files"]) == COMPONENTS,
        "DIRT_PEER_NOIDS_JULY_BUNDLE",
    )
    mods = {}
    for arm in margin.COMPONENTS:
        model_file, input_file = [
            flat._checked_file(bundle / filename, report["files"][filename], {})
            for filename in (f"{arm}/model.txt", f"{arm}/model-inputs.json")
        ]
        model, layout = lgb.Booster(model_file=str(model_file)), c.read(input_file)
        c.require(
            model.feature_name()
            == reg["predictor_order"]
            == layout["numeric"] + layout["categorical"]
            and model.current_iteration() == 82,
            "DIRT_PEER_NOIDS_JULY_SCHEMA",
        )
        mods[arm] = model, layout
    return mods, reg


def predict(rows, bundle, *, loaded=None):
    """Apply the same dirt peer projection and ignore either connection ID field."""
    models, reg = load(bundle) if loaded is None else loaded
    return margin._predict_blend(incumbent._runtime_rows(rows, reg), models, 2)


def _probe(reg, models, previous, pins):
    path = peer.fitting.OUT / "dirt_archive_full.parquet"
    read = flat.production._doc
    source = read(peer.fitting.OUT / "inputs.json", "inputs_sha", pins)
    probe_days = ["2026-07-04", "2026-11-15"]
    inputs = flat._order(
        pd.read_parquet(
            flat._checked_file(path, source["files"][path.name], pins),
            filters=[("race_date", "in", probe_days)],
        )
    )
    target, original = (models, reg), previous
    bare = inputs.drop(columns=[*peer.LABELS, *EXCLUDED])
    forecast = predict(bare, OUT, loaded=target)
    changed = inputs.assign(
        **dict.fromkeys([*EXCLUDED, *peer.LABELS], -9903), **peer.parent.ODDS_PROBES
    )
    pd.testing.assert_frame_equal(
        forecast, predict(changed, OUT, loaded=target), check_exact=True
    )
    baseline = incumbent.predict(inputs, incumbent.OUT, loaded=original)
    pd.testing.assert_frame_equal(
        forecast[peer.KEYS], baseline[peer.KEYS], check_exact=True
    )
    c.require(
        set(inputs.race_date) == set(probe_days)
        and len(inputs) == len(forecast)
        and np.any(baseline[peer.HEADS].to_numpy() != forecast[peer.HEADS].to_numpy()),
        "DIRT_PEER_NOIDS_JULY_NO_CANDIDATE_CHANGE",
    )
    archive_probe = {
        "dates": probe_days,
        "races": int(forecast.race_id.nunique()),
        "runners": len(forecast),
        "scored": False,
    }
    form_path = flat.refinement.RELEASE / "form.parquet"
    proof = read(form_path.with_name("manifest.json"), "release_sha", pins)
    form_path = flat._checked_file(form_path, proof["files"][form_path.name], pins)
    runtime = {}
    for stamp, group in inputs.groupby("race_date"):
        day = date.fromisoformat(stamp)
        history_end = (day - timedelta(days=7)).isoformat()
        history_rows = pd.read_parquet(
            form_path,
            filters=[
                (
                    "race_date",
                    ">=",
                    (day - timedelta(days=flat.clock.LOOKBACK)).isoformat(),
                ),
                ("race_date", "<=", history_end),
            ],
        )
        c.require(
            not history_rows.empty and history_rows.race_date.max() <= history_end,
            "DIRT_PEER_NOIDS_JULY_NATIVE_HISTORY",
        )
        cards = group.drop(columns=peer.LABELS).reset_index(drop=True)
        sizes = flat.refinement.odds.sizes_from_ids(cards.race_id.to_numpy())
        projected = native_clock._clock_rows(cards, sizes, history_rows, day)
        native = predict(projected.drop(columns=list(EXCLUDED)), OUT, loaded=target)
        mutation = projected.assign(
            **dict.fromkeys(EXCLUDED, -993), **peer.parent.ODDS_PROBES
        )
        pd.testing.assert_frame_equal(
            native, predict(mutation, OUT, loaded=target), check_exact=True
        )
        before = incumbent.predict(projected, incumbent.OUT, loaded=previous)
        pd.testing.assert_frame_equal(
            before[peer.KEYS], native[peer.KEYS], check_exact=True
        )
        runtime[stamp] = {
            "races": int(native.race_id.nunique()),
            "runners": len(native),
            "history_through": history_rows.race_date.max(),
            "eligible_history_end": history_end,
            "exact_ids_and_quotes_mutation": True,
            "shared_inputs_between_incumbent_and_candidate": True,
        }
    return {"archives": archive_probe, "native_projector_archive_cases": runtime}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    reg, config, base, current, adjusted, pins = _registration(store)
    validated_sha = _require_2022(reg, pins)
    period = reg["period"]
    rows, through, _ = incumbent._training_rows(period, base, pins)
    learn, tune = train._split(rows, "flat", period, config, through)
    c.require(
        incumbent.evidence.lower._counts(learn) == reg["training"]
        and incumbent.evidence.lower._counts(tune) == reg["calibration"],
        "DIRT_PEER_NOIDS_JULY_TRAINING_ROSTER",
    )
    learn, tune = peer._project_verified(learn), peer._project_verified(tune)
    baseline = peer._fit_components(learn, tune, current, incumbent.STEP, pins)
    for arm, (model, spec) in baseline.items():
        ref = incumbent.OUT / arm
        c.require(
            model.model_to_string().encode() == (ref / "model.txt").read_bytes()
            and canonical_json(spec) + b"\n"
            == (ref / "model-inputs.json").read_bytes(),
            f"DIRT_PEER_NOIDS_JULY_INCUMBENT_PARITY: {arm}",
        )
    print(
        "July peer foundation reproduced byte-for-byte before the no-ID refit",
        flush=True,
    )
    update = peer._fit_components(learn, tune, adjusted, incumbent.STEP, pins)
    proof = _probe(reg, update, incumbent.load(incumbent.OUT), pins)
    files = {}
    for arm, (model, spec) in update.items():
        path = store.write_bytes(f"{arm}/model.txt", model.model_to_string().encode())
        inputs = store.write_json(f"{arm}/model-inputs.json", spec)
        files.update(
            {str(f.relative_to(store.root)): c.file_sha(f) for f in (path, inputs)}
        )
    proof_file = store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "frozen_2022_report_sha": validated_sha,
                "files": files,
                "incumbent_peer_identical_before_candidate_fit": True,
                "labels_connection_ids_and_same_day_odds_mutation_bitwise": True,
                "archive_inference_probe": proof,
                "serving_activation": False,
                "saved_morning_used": False,
                "verified_sources": pins,
            },
            "report_sha",
        ),
    )
    load(store.root)
    return proof_file


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "run": run}[args.action](args.output), flush=True)
