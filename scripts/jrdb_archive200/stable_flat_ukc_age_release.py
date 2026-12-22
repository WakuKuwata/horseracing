"""Serve exact JRDB birth-age features on the already validated v20 dirt root."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_dirt_annual_adopted_runtime as native_dirt
from . import stable_flat_connection_history_release as v20
from . import stable_goal_annual_dirt_v20_ukc_age as trial
from . import stable_turf_annual_adopted_runtime as turf

MODEL = "jrdb-stable-pl-flat-annual-ukc-age-v21"
ARCHIVE_REPORT = "34532bf62ff6dde577fea2c17d584a81382619acd6cb4776592c6b7c6e9b35c5"
ARCHIVE_PLAN = "faba5ecb5b6ce98fabfe85c084ddf6fb64d7b97dce17e266ae4e1b60380fc637"
METRICS = {"winner_nll", "top2_brier", "place_brier"}


def _july():
    from . import stable_goal_dirt_new_ukc_age_july

    return stable_goal_dirt_new_ukc_age_july


def _destination(root):
    resolve = getattr(routes, "flat_ukc_age_release_path", None)
    if resolve is not None:
        return resolve(root)
    return routes.artifact_root(root) / "releases" / MODEL / "manifest.json"


def _code():
    modules = (v20, v20.july, trial, trial.ukc, _july(), native_dirt, turf)
    return {path.name: c.file_sha(path) for path in (Path(__file__), *(Path(module.__file__) for module in modules))}


def _ancestor(root, parent, now):
    connection = routes.flat_connection_activation(root, now=now)
    peer = routes.flat_peer_activation(root, now=now)
    annual = routes.flat_annual_activation(root, now=now)
    stock = routes.turf_clock_profile_activation(root, now=now)
    c.require(
        parent["model_version"] == routes.FLAT_CONNECTION_HISTORY_MODEL
        and all(record is not None for record in (connection, peer, annual, stock)),
        "STABLE_FLAT_UKC_AGE_ANCESTRY_MISSING",
    )
    return v20.load(root, parent, connection, peer, annual, stock)


def _archive(folder):
    report_file = folder / "archive-report.json"
    plan_file = folder / "archive-registration.json"
    report = c.sealed(c.read(report_file), "report_sha")
    plan = c.sealed(c.read(plan_file), "registration_sha")
    c.require(
        report["report_sha"] == ARCHIVE_REPORT
        and report["registration_sha"] == plan["registration_sha"] == ARCHIVE_PLAN
        and plan["confirmation_interval"] == ["2023-01-01", "2024-01-01"]
        and plan["new_predictors"] == list(trial.ukc.AGE)
        and plan["same_day_odds_in_prediction"] is False
        and plan["saved_morning_used"] is False
        and report["saved_morning_used"] is False
        and report["same_day_quote_mutation_bitwise"] is True
        and not any(report["exact_stock_correction_parity"].values()),
        "STABLE_FLAT_UKC_AGE_ARCHIVE_EVIDENCE",
    )
    for phase in ("raw", "corrected"):
        test = report[phase]
        delta = test["arms"][plan["candidate"]]["delta"]
        c.require(
            test["races"] == 1561 and test["against"] == plan["reference"]
            and set(delta) == METRICS and max(delta.values()) < 0,
            "STABLE_FLAT_UKC_AGE_THREE_ARCHIVED_METRICS",
        )
    return {
        "report_sha": report["report_sha"], "registration_sha": plan["registration_sha"],
        "v20_comparator_sha": plan["control_report_sha"], "races": report["corrected"]["races"],
        "files": {path.name: c.file_sha(path) for path in (report_file, plan_file)},
    }


def _binding(folder, previous):
    archive = _archive(folder)
    runtime = _july()
    models, registration = runtime.load(folder)
    report = c.sealed(c.read(folder / "report.json"), "report_sha")
    technical_path = folder / runtime.PROOF
    technical = c.sealed(c.read(technical_path), "technical_sha")
    history = {name: previous["dirt_foundation"]["files"][name] for name in v20.july.HISTORY_FILES}
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and registration["current_v20_model_sha"] == previous["dirt_foundation"]["july_fit_sha"]
        and registration["frozen_2023_report_sha"] == report["frozen_2023_confirmation_sha"] == archive["report_sha"]
        and registration["current_native_source_proof_sha"] == technical["technical_sha"]
        and registration["same_day_market_inputs"] is False
        and registration["saved_forecast_outcomes_used"] is False
        and technical["native_full_decoder_and_feature_formula_exact"] is True
        and technical["quote_and_row_order_mutation_exact"] is True
        and technical["no_target_results_or_stored_forecast_scores_read"] is True
        and archive["v20_comparator_sha"] == previous["dirt_foundation"]["archive_report_sha"]
        and all(registration["period"][key] == value for key, value in previous["period"].items())
        and set(report["files"]) == runtime.COMPONENTS
        and report["history_files"] == history
        and set(models) == set(v20.july.margin.COMPONENTS)
        and all(set(trial.ukc.AGE).issubset(tree.feature_name()) for tree, _ in models.values())
        and all(set(native_dirt.MARKET_COLUMNS).isdisjoint(tree.feature_name()) for tree, _ in models.values()),
        "STABLE_FLAT_UKC_AGE_DIRT_BINDING",
    )
    return c.seal(
        {
            "model": registration["recipe"], "july_fit_sha": report["report_sha"],
            "july_registration_sha": registration["registration_sha"],
            "parent_dirt_binding_sha": previous["dirt_foundation"]["binding_sha"],
            "archive_evidence": archive, "parent_history_files": history,
            "technical_evidence_sha": technical["technical_sha"],
            "files": {**report["files"], **history, **archive["files"], **{
                name: c.file_sha(folder / name) for name in ("registration.json", "report.json", runtime.PROOF)
            }}, "target_market_prices_used": False,
        }, "binding_sha",
    )


def prepare(root, parent):
    """Copy the candidate and its evidence, leaving every active marker alone."""
    root = Path(root).resolve()
    now = datetime.now(UTC)
    original = _ancestor(root, parent, now)
    runtime = _july()
    store = ArtifactStore(_destination(root).parent)
    for name in ("report.json", "registration.json", runtime.PROOF, *sorted(runtime.COMPONENTS), *runtime.HISTORY_FILES):
        store.write_bytes(f"dirt/{name}", (runtime.OUT / name).read_bytes())
    for name in ("report.json", "registration.json"):
        store.write_bytes(f"dirt/archive-{name}", (trial.OUT / name).read_bytes())
    release = c.seal({
        "model": MODEL, "parent_model": original["model"], "parent_release_sha": original["release_sha"],
        "correction_parent_release_sha": original["correction_parent_release_sha"],
        "base_release_sha": original["base_release_sha"], "period": original["period"],
        "turf_foundation_sha": original["turf_foundation_sha"],
        "dirt_foundation": _binding(store.path("dirt"), original),
        "code_sha": _code(), "target_market_prices_used": False,
    }, "release_sha")
    store.write_json("manifest.json", release)
    load(root, release, parent, now=now)
    return release


def load(root, selected, parent, *, now):
    root = Path(root).resolve()
    location = _destination(root)
    release = c.sealed(c.read(location), "release_sha")
    original = _ancestor(root, parent, now)
    c.require(
        selected["release_sha"] == release["release_sha"]
        and selected.get("model_version", selected.get("model")) == release["model"] == MODEL
        and release["parent_model"] == original["model"] == routes.FLAT_CONNECTION_HISTORY_MODEL
        and release["parent_release_sha"] == original["release_sha"]
        and release["correction_parent_release_sha"] == original["correction_parent_release_sha"]
        and release["base_release_sha"] == original["base_release_sha"]
        and release["period"] == original["period"]
        and release["turf_foundation_sha"] == original["turf_foundation_sha"]
        and release["dirt_foundation"] == _binding(location.parent / "dirt", original)
        and release["target_market_prices_used"] is False
        and release["code_sha"] == _code(),
        "STABLE_FLAT_UKC_AGE_RELEASE_BINDING",
    )
    return release


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts, ukc_member):
    root = Path(root).resolve()
    native = native_dirt.native
    bundle = _destination(root).parent / "dirt"
    prior_bundle = routes.flat_connection_history_release_path(root).parent / "dirt"
    result, turf_proof = turf.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=routes.flat_annual_release_path(root).parent / "turf", history_receipts=history_receipts,
    )
    dirt = release["dirt_foundation"]
    c.require(
        turf_proof["release_sha"] == release["turf_foundation_sha"]
        and all(c.file_sha(bundle / name) == digest for name, digest in dirt["files"].items())
        and all(c.file_sha(prior_bundle / name) == digest for name, digest in dirt["parent_history_files"].items()),
        "STABLE_FLAT_UKC_AGE_RUNTIME_BINDING",
    )
    mask = rows.track_code.eq(2).to_numpy()
    c.require(np.array_equal(result[mask], incumbent[mask]), "STABLE_FLAT_UKC_AGE_TURF_SCOPE")
    history_sha, ukc_proof = None, None
    fingerprints = {}
    if mask.any():
        runtime = _july()
        limit = (day - timedelta(days=native.publisher.ability.LAG)).isoformat()
        c.require(form.race_date.le(limit).all(), "STABLE_FLAT_UKC_AGE_FORM_AFTER_CUTOFF")
        c.require(
            ukc_member is not None and ukc_member.kind == "UKC" and ukc_member.day == day
            and native.publisher.morning.available(ukc_member) <= cutoff,
            "STABLE_FLAT_UKC_AGE_ORIGINAL_REQUIRED_BY_CUTOFF",
        )
        ukc_proof = native.publisher.morning.reference(ukc_member)
        sizes = runtime.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        cards = native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        ledger, _, proof = v20.july.history_for(day, cutoff, bundle=prior_bundle, history_receipts=history_receipts)
        history_sha = proof["history_sha"]
        forecast = runtime.predict(cards, bundle, history=(ledger, proof), ukc_member=ukc_member)
        pd.testing.assert_frame_equal(forecast[runtime.flat.KEYS], cards[runtime.flat.KEYS], check_dtype=False, check_exact=True)
        result[mask] = forecast[runtime.flat.HEADS].to_numpy(float)
        columns = ["horse_id", "horse_number", *runtime.flat.HEADS]
        for race, probabilities in forecast.groupby("race_id", sort=False):
            fingerprints[str(race)] = c.digest(probabilities[columns].to_dict("records"))
    return result, c.seal({
        "turf": turf_proof, "dirt": {
            "model": dirt["model"], "binding_sha": dirt["binding_sha"],
            "history_sha": history_sha, "ukc": ukc_proof, "dirt_race_predictions": fingerprints,
        }, "target_market_prices_used": False,
    }, "foundation_sha")
