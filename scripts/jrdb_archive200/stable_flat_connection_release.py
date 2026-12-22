"""Serve the signed connection-ID ablation with the unchanged v17 turf root."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_dirt_annual_adopted_runtime as native_dirt
from . import stable_flat_peer_release as peer
from . import stable_turf_annual_adopted_runtime as turf

MODEL = "jrdb-stable-pl-flat-annual-connections-v19"
ARCHIVE = Path("artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-connection-peer-20261205-v1")
ARCHIVE_REPORT = "bd3a9edc48481ae73c037d5e19ba70c68f199802381a70265915336a6f29a405"
ARCHIVE_PLAN = "bae0d1a6191965ba06849ebe5cffb5c988775a42a38bba0a97760fe90bbe4c38"
METRICS = {"winner_nll", "top2_brier", "place_brier"}
REMOVED = ("jockey_id", "trainer_id")


def _july():
    from . import stable_goal_dirt_new_peer_noids_july

    return stable_goal_dirt_new_peer_noids_july


def _path(root):
    selector = getattr(routes, "flat_connection_release_path", None)
    if selector is not None:
        return selector(root)
    return routes.artifact_root(root) / "releases" / MODEL / "manifest.json"


def _code_pins():
    runtime = _july()
    modules = (peer, turf, native_dirt, runtime, peer.july.peer, runtime.flat, runtime.flat.clock)
    pins = {Path(module.__file__).name: c.file_sha(module.__file__) for module in modules}
    pins[Path(__file__).name] = c.file_sha(__file__)
    return pins


def _archive_evidence(folder):
    report_path = folder / "archive-report.json"
    plan_path = folder / "archive-registration.json"
    report = c.sealed(c.read(report_path), "report_sha")
    plan = c.sealed(c.read(plan_path), "registration_sha")
    c.require(
        report["report_sha"] == ARCHIVE_REPORT
        and report["registration_sha"] == plan["registration_sha"] == ARCHIVE_PLAN
        and plan["removed_columns"] == list(REMOVED)
        and plan["candidate_blind_interval"] == ["2022-01-01", "2023-01-01"]
        and plan["known_2021_connection_results_excluded_from_confirmation"] is True
        and plan["all_arms_same_correction_coefficients"] is True
        and plan["information_gap_days"] >= 7
        and plan["saved_morning_used"] is False
        and plan["same_day_market_features_used"] is False
        and report["saved_morning_used"] is False
        and report["same_day_odds_mutation_bitwise"] is True
        and all(report["signed_stock_correction_parity"][stage]["bitwise_equal"] for stage in ("v12", "v13")),
        "STABLE_FLAT_CONNECTION_ARCHIVE_CONTRACT",
    )
    for stage in ("raw", "corrected"):
        result = report[stage]
        arm = result["arms"][plan["candidate"]]
        c.require(
            result["races"] == 1612 and result["against"] == plan["reference"]
            and set(arm["delta"]) == METRICS and max(arm["delta"].values()) < 0,
            "STABLE_FLAT_CONNECTION_ARCHIVE_ACCURACY",
        )
    corrected = report["corrected"]["arms"][plan["candidate"]]["paired_day95"]
    c.require(
        set(corrected) == METRICS and max(interval[1] for interval in corrected.values()) < 0,
        "STABLE_FLAT_CONNECTION_ARCHIVE_CORRECTED_INTERVAL",
    )
    return {
        "report_sha": report["report_sha"], "registration_sha": plan["registration_sha"],
        "peer_fit_sha": plan["reference_foundation_peer_fit"], "races": report["corrected"]["races"],
        "files": {path.name: c.file_sha(path) for path in (report_path, plan_path)},
    }


def _binding(folder, previous):
    runtime = _july()
    archive = _archive_evidence(folder)
    models, plan = runtime.load(folder)
    root_report = folder / "report.json"
    root_plan = folder / "registration.json"
    report = c.sealed(c.read(root_report), "report_sha")
    c.require(
        plan["registration_sha"] == report["registration_sha"]
        and set(report["files"]) == runtime.COMPONENTS
        and report["frozen_2022_report_sha"] == archive["report_sha"]
        and plan["candidate_blind_registration_sha"] == archive["registration_sha"]
        and archive["peer_fit_sha"] == plan["ancestor_peer_training_sha"] == previous["july_fit_sha"]
        and plan["saved_morning_used"] is False
        and plan["same_day_win_or_place_odds_used"] is False
        and report["saved_morning_used"] is False
        and plan["training"]["through"] < plan["calibration"]["through"]
        <= plan["period"]["results_through"] < plan["period"]["anchor"]
        and set(models) == set(peer.july.margin50.COMPONENTS)
        and all(set(model.feature_name()).isdisjoint(REMOVED) for model, _ in models.values()),
        "STABLE_FLAT_CONNECTION_DIRT_COMPONENTS",
    )
    return c.seal(
        {
            "model": plan["recipe"], "period": plan["period"],
            "july_fit_sha": report["report_sha"], "july_registration_sha": plan["registration_sha"],
            "peer_dirt_binding_sha": previous["binding_sha"],
            "archive_evidence": archive,
            "files": {
                **report["files"], **archive["files"],
                **{path.name: c.file_sha(path) for path in (root_report, root_plan)},
            },
            "target_market_prices_used": False,
        }, "binding_sha",
    )


def prepare(root, peer_marker):
    """Copy only v19's dirt component and signed evidence, without activation."""
    root = Path(root).resolve()
    now = datetime.now(UTC)
    current = routes.flat_annual_activation(root, now=now)
    stock = routes.turf_clock_profile_activation(root, now=now)
    c.require(current is not None and stock is not None, "STABLE_FLAT_CONNECTION_PARENT_MISSING")
    previous = peer.load(root, peer_marker, current, stock)
    store = ArtifactStore(_path(root).parent)
    runtime = _july()
    source = root / runtime.OUT.relative_to(c.ROOT)
    for name in ("registration.json", "report.json", *sorted(runtime.COMPONENTS)):
        store.write_bytes(f"dirt/{name}", (source / name).read_bytes())
    for name in ("registration.json", "report.json"):
        store.write_bytes(f"dirt/archive-{name}", (root / ARCHIVE / name).read_bytes())
    dirt = _binding(store.path("dirt"), previous["dirt_foundation"])
    record = c.seal(
        {
            "model": MODEL, "parent_model": routes.FLAT_PEER_MODEL,
            "parent_release_sha": previous["release_sha"],
            "annual_parent_release_sha": previous["parent_release_sha"],
            "correction_parent_release_sha": previous["correction_parent_release_sha"],
            "base_release_sha": previous["base_release_sha"], "period": previous["period"],
            "turf_foundation_sha": previous["turf_foundation_sha"], "dirt_foundation": dirt,
            "component_position": "before the existing flat correction graph",
            "target_market_prices_used": False, "code_sha": _code_pins(),
        }, "release_sha",
    )
    store.write_json("manifest.json", record)
    load(root, record, peer_marker, current, stock)
    return record


def load(root, selected, peer_marker, annual_marker, stock_marker):
    """Validate both parent releases and the copied connection-ID ablation."""
    root = Path(root).resolve()
    package = _path(root)
    record = c.sealed(c.read(package), "release_sha")
    previous = peer.load(root, peer_marker, annual_marker, stock_marker)
    dirt = _binding(package.parent / "dirt", previous["dirt_foundation"])
    c.require(
        selected["release_sha"] == record["release_sha"]
        and selected.get("model_version", selected.get("model")) == record["model"] == MODEL
        and record["parent_model"] == previous["model"] == routes.FLAT_PEER_MODEL
        and record["parent_release_sha"] == previous["release_sha"]
        and record["annual_parent_release_sha"] == previous["parent_release_sha"] == annual_marker["release_sha"]
        and record["correction_parent_release_sha"] == previous["correction_parent_release_sha"] == stock_marker["release_sha"]
        and record["base_release_sha"] == previous["base_release_sha"] == stock_marker["base_release_sha"]
        and record["turf_foundation_sha"] == previous["turf_foundation_sha"]
        and record["dirt_foundation"] == dirt
        and record["period"] == previous["period"]
        and all(value == dirt["period"][key] for key, value in record["period"].items())
        and record["target_market_prices_used"] is False
        and record["code_sha"] == _code_pins(),
        "STABLE_FLAT_CONNECTION_RELEASE_BINDING",
    )
    return record


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts):
    """Keep the same turf probabilities and inject only the new dirt root."""
    root = Path(root).resolve()
    folder = _path(root).parent / "dirt"
    turf_folder = routes.flat_annual_release_path(root).parent / "turf"
    values, turf_proof = turf.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=turf_folder, history_receipts=history_receipts,
    )
    dirt = release["dirt_foundation"]
    c.require(
        turf_proof["release_sha"] == release["turf_foundation_sha"]
        and all(c.file_sha(folder / name) == digest for name, digest in dirt["files"].items()),
        "STABLE_FLAT_CONNECTION_RUNTIME_BINDING",
    )
    mask = rows.track_code.eq(2).to_numpy()
    c.require(np.array_equal(values[mask], incumbent[mask]), "STABLE_FLAT_CONNECTION_TURF_SCOPE")
    lag = native_dirt.native.publisher.ability.LAG
    limit = (day - timedelta(days=lag)).isoformat()
    fingerprints = {}
    if mask.any():
        c.require(form.race_date.le(limit).all(), "STABLE_FLAT_CONNECTION_FORM_AFTER_CUTOFF")
        runtime = _july()
        sizes = runtime.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        target = native_dirt.native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        projection = runtime.predict(target, folder)
        pd.testing.assert_frame_equal(projection[runtime.flat.KEYS], target[runtime.flat.KEYS], check_dtype=False, check_exact=True)
        values[mask] = projection[runtime.flat.HEADS].to_numpy(float)
        columns = ["horse_id", "horse_number", *runtime.flat.HEADS]
        for race_id, race in projection.groupby("race_id", sort=False):
            fingerprints[str(race_id)] = c.digest(race[columns].to_dict("records"))
    dirt_proof = c.seal(
        {
            "model": dirt["model"], "binding_sha": dirt["binding_sha"],
            "date": day.isoformat(), "cutoff": cutoff.isoformat(),
            "formal_history_lag_days": lag, "dirt_race_predictions": fingerprints,
            "same_day_odds_used": False,
        }, "projection_sha",
    )
    return values, c.seal(
        {"turf": turf_proof, "dirt": dirt_proof, "target_market_prices_used": False},
        "foundation_sha",
    )
