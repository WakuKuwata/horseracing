"""Serve the dirt connection history estimate using signed prior JRDB records."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_dirt_annual_adopted_runtime as dirt_native
from . import stable_flat_connection_release as previous
from . import stable_goal_dirt_new_connection_history_july as july
from . import stable_turf_annual_adopted_runtime as turf

ARCHIVE_REPORT = "354258a578ab5b1a6d3052113cd3fae52ea4306bd4616d3fb0ff5041d9f5a1fb"
ARCHIVE_PLAN = "3e61d0fd00c61fa1962e5bc19fb98af3a41482a58f1153b0cfdeecca342ea839"
NATIVE_AUDIT = "ac95e62f2a675685520217ecb8eba1696898533cdae49b0b870b08bb2cc9a3d5"
METRICS = {"winner_nll", "top2_brier", "place_brier"}


def _code():
    modules = (july, july.trial, july.native, previous, dirt_native, turf)
    return {
        path.name: c.file_sha(path)
        for path in (Path(__file__), *(Path(module.__file__) for module in modules))
    }


def _evidence(folder):
    registration = c.sealed(c.read(folder / "archive-registration.json"), "registration_sha")
    report = c.sealed(c.read(folder / "archive-report.json"), "report_sha")
    check = c.sealed(c.read(folder / "native-audit.json"), "report_sha")
    c.require(
        report["report_sha"] == ARCHIVE_REPORT
        and registration["registration_sha"] == report["registration_sha"] == ARCHIVE_PLAN
        and registration["holdout_window"] == ["2023-01-01", "2024-01-01"]
        and check["report_sha"] == NATIVE_AUDIT
        and report["quote_and_direct_id_mutation_bitwise"] is True
        and report["v19_corrected_parity_bitwise"] is True
        and report["saved_morning_evidence_used"] is False
        and not any(report["graph_witness"].values())
        and check["target_results_read"] is False
        and check["stored_forecast_scores_read"] is False
        and check["same_day_odds_do_not_change_features"] is True,
        "STABLE_DAILY_CONNECTION_HISTORY_EVIDENCE",
    )
    for phase in ("raw", "corrected"):
        trial = report["paired_annual_results"][phase]
        loss = trial["arms"][registration["candidate"]]["delta"]
        c.require(
            trial["races"] == 1561 and trial["against"] == registration["control"]
            and set(loss) == METRICS and max(loss.values()) < 0,
            "STABLE_DAILY_CONNECTION_HISTORY_ALL_HEADS",
        )
    return report, registration, check


def _binding(folder, parent):
    evidence, design, check = _evidence(folder)
    _, registration = july.load(folder)
    fit = c.sealed(c.read(folder / "report.json"), "report_sha")
    c.require(
        registration["frozen_2023_report_sha"] == fit["2023_evidence_sha"] == evidence["report_sha"]
        and registration["actual_source_audit_sha"] == check["report_sha"]
        and registration["reference_july_report_sha"] == parent["dirt_foundation"]["july_fit_sha"]
        and fit["v19_july_tree_bytes_equal"] is True
        and registration["direct_connection_id_predictors"] is False
        and registration["no_same_day_jra_odds"] is True
        and registration["saved_morning_score_used"] is False
        and all(
            registration["period"][key] == value for key, value in parent["period"].items()
        ),
        "STABLE_DAILY_CONNECTION_HISTORY_ROOT_BINDING",
    )
    paths = (
        "registration.json", "report.json", "archive-registration.json", "archive-report.json",
        "native-audit.json", *july.COMPONENTS, *july.HISTORY_FILES,
    )
    return c.seal(
        {
            "model": registration["recipe"],
            "july_fit_sha": fit["report_sha"],
            "archive_report_sha": evidence["report_sha"],
            "archive_registration_sha": design["registration_sha"],
            "native_source_audit_sha": check["report_sha"],
            "parent_dirt_binding_sha": parent["dirt_foundation"]["binding_sha"],
            "files": {name: c.file_sha(folder / name) for name in sorted(paths)},
            "same_day_jra_odds_used": False,
        },
        "binding_sha",
    )


def prepare(root, parent):
    """Stage the new dirt bundle and keep the approval marker separate."""
    now = datetime.now(UTC)
    peer = routes.flat_peer_activation(root, now=now)
    annual = routes.flat_annual_activation(root, now=now)
    stock = routes.turf_clock_profile_activation(root, now=now)
    original = previous.load(root, parent, peer, annual, stock)
    store = ArtifactStore(routes.flat_connection_history_release_path(root).parent)
    for name in ("registration.json", "report.json", *sorted(july.COMPONENTS), *sorted(july.HISTORY_FILES)):
        store.write_bytes(f"dirt/{name}", (july.OUT / name).read_bytes())
    for name in ("registration.json", "report.json"):
        store.write_bytes(f"dirt/archive-{name}", (july.trial.OUT / name).read_bytes())
    store.write_bytes("dirt/native-audit.json", (july.native.OUT / "report.json").read_bytes())
    record = c.seal(
        {
            "model": routes.FLAT_CONNECTION_HISTORY_MODEL,
            "parent_model": routes.FLAT_CONNECTION_MODEL,
            "parent_release_sha": original["release_sha"],
            "correction_parent_release_sha": original["correction_parent_release_sha"],
            "base_release_sha": original["base_release_sha"],
            "period": original["period"],
            "turf_foundation_sha": original["turf_foundation_sha"],
            "dirt_foundation": _binding(store.path("dirt"), original),
            "code_sha": _code(),
            "target_market_prices_used": False,
        },
        "release_sha",
    )
    store.write_json("manifest.json", record)
    load(root, record, parent, peer, annual, stock)
    return record


def load(root, selected, parent, peer, annual, stock):
    location = routes.flat_connection_history_release_path(root)
    record = c.sealed(c.read(location), "release_sha")
    original = previous.load(root, parent, peer, annual, stock)
    c.require(
        selected["release_sha"] == record["release_sha"]
        and selected.get("model_version", selected.get("model")) == record["model"] == routes.FLAT_CONNECTION_HISTORY_MODEL
        and record["parent_release_sha"] == original["release_sha"]
        and record["parent_model"] == original["model"] == routes.FLAT_CONNECTION_MODEL
        and record["correction_parent_release_sha"] == original["correction_parent_release_sha"]
        and record["base_release_sha"] == original["base_release_sha"]
        and record["period"] == original["period"]
        and record["turf_foundation_sha"] == original["turf_foundation_sha"]
        and record["dirt_foundation"] == _binding(location.parent / "dirt", original)
        and record["code_sha"] == _code()
        and record["target_market_prices_used"] is False,
        "STABLE_DAILY_CONNECTION_HISTORY_RELEASE",
    )
    return record


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts):
    folder = routes.flat_connection_history_release_path(root).parent / "dirt"
    turf_folder = routes.flat_annual_release_path(root).parent / "turf"
    result, turf_proof = turf.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=turf_folder, history_receipts=history_receipts,
    )
    dirt = release["dirt_foundation"]
    c.require(
        turf_proof["release_sha"] == release["turf_foundation_sha"]
        and all(c.file_sha(folder / name) == digest for name, digest in dirt["files"].items()),
        "STABLE_DAILY_CONNECTION_HISTORY_PROJECTION_BINDING",
    )
    mask = rows.track_code.eq(2).to_numpy()
    c.require(np.array_equal(result[mask], incumbent[mask]), "STABLE_DAILY_CONNECTION_TURF_SCOPE")
    receipt = None
    fingerprints = {}
    if mask.any():
        sizes = july.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        projected = dirt_native.native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        history, _, proof = july.history_for(day, cutoff, bundle=folder, history_receipts=history_receipts)
        receipt = proof["history_sha"]
        forecast = july.predict(projected, folder, history=(history, proof))
        pd.testing.assert_frame_equal(
            forecast[july.flat.KEYS], projected[july.flat.KEYS], check_exact=True, check_dtype=False,
        )
        result[mask] = forecast[july.flat.HEADS].to_numpy(float)
        for race, values in forecast.groupby("race_id", sort=False):
            fingerprints[str(race)] = c.digest(
                values[["horse_id", "horse_number", *july.flat.HEADS]].to_dict("records")
            )
    return result, c.seal(
        {
            "turf": turf_proof,
            "dirt": {
                "model": dirt["model"], "binding_sha": dirt["binding_sha"],
                "history_sha": receipt, "dirt_race_predictions": fingerprints,
            },
            "target_market_prices_used": False,
        },
        "foundation_sha",
    )
