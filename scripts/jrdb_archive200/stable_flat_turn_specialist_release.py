"""Serve a fixed directional dirt specialist on supported whole fields."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_flat_ukc_age_release as v21

ARCHIVE = Path("artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-v21-turn-specialist-2021-20261205-v1")
ARCHIVE_REPORT = "0078d0821cf4922804e60315901c03e611f04c49699fc3b5a96de46835362219"
ARCHIVE_PLAN = "cb0b7a0565cd227807718dfa8865dccb47b90b2032dca8ba2ece76ce52f411d0"
CONTROL, CANDIDATE = "v20_with_exact_ukc_age", "v21_direction_specialist_25pct"
METRICS = {"winner_nll", "top2_brier", "place_brier"}


def _runtime():
    from . import stable_goal_dirt_new_turn_specialist_july

    return stable_goal_dirt_new_turn_specialist_july


def _code():
    from . import stable_goal_annual_dirt_v21_turn_specialist_2021 as gate
    from . import stable_goal_annual_dirt_v20_bac_turn_2023 as direction

    runtime = _runtime()
    paths = [Path(__file__), *(Path(module.__file__) for module in (v21, runtime, runtime.projection, gate, direction))]
    return {path.name: c.file_sha(path) for path in paths}


def _original(root, parent, now):
    history = routes.flat_connection_history_activation(root, now=now)
    c.require(
        parent is not None and parent["model_version"] == routes.FLAT_UKC_AGE_MODEL and history is not None,
        "STABLE_FLAT_TURN_SPECIALIST_ANCESTRY",
    )
    return v21.load(root, parent, history, now=now)


def _binding(folder, previous):
    runtime = _runtime()
    report = c.sealed(c.read(folder / "archive-report.json"), "report_sha")
    plan = c.sealed(c.read(folder / "archive-registration.json"), "registration_sha")
    c.require(
        plan["registration_sha"] == report["registration_sha"] == ARCHIVE_PLAN
        and plan["fixed_2021_full_year"] == ["2021-01-01", "2022-01-01"]
        and plan["primary_comparison"] == [CONTROL, CANDIDATE]
        and plan["fixed_specialist_share"] == 0.25
        and plan["fixed_2021_source_cutoff"] < plan["fixed_2021_full_year"][0]
        and plan["same_day_odds_predictions"] is False
        and report["report_sha"] == ARCHIVE_REPORT
        and report["actual_full_and_specialist_tree_fits"] == 12
        and report["same_day_quote_mutation_bitwise"] is True
        and report["saved_morning_scored"] is False
        and report["non_gate_races_v21_exact_before_and_all_after_stages"] is True
        and all(
            not any(stages.values()) for stages in report["sealed_graph_same_input_all_stages_max_abs_diff"].values()
        ),
        "STABLE_FLAT_TURN_SPECIALIST_ARCHIVE_EVIDENCE",
    )
    for phase in ("raw", "corrected"):
        trial = report["scores"][phase]["full_official"]
        change = trial["arms"][CANDIDATE]["delta"]
        c.require(
            trial["races"] == 1626 and trial["against"] == CONTROL
            and set(change) == METRICS and max(change.values()) < 0,
            "STABLE_FLAT_TURN_SPECIALIST_ARCHIVED_SCORES",
        )
    _, registration, _ = runtime.load(folder)
    fit = c.sealed(c.read(folder / "report.json"), "report_sha")
    c.require(
        fit["registration_sha"] == registration["registration_sha"]
        and registration["parent_v21_july_report_sha"] == previous["dirt_foundation"]["july_fit_sha"]
        and registration["frozen_2021_report_sha"] == report["report_sha"]
        and registration["frozen_2021_registration_sha"] == plan["registration_sha"]
        and registration["fixed_specialist_share"] == plan["fixed_specialist_share"]
        and registration["gate_denominator"] == 3
        and registration["same_day_jra_odds_used"] is False
        and registration["saved_morning_scores_used"] is False
        and all(registration["period"][name] == value for name, value in previous["period"].items()),
        "STABLE_FLAT_TURN_SPECIALIST_JULY_BINDING",
    )
    files = {
        name: c.file_sha(folder / name)
        for name in (
            "report.json", "registration.json", "archive-report.json", "archive-registration.json",
            *sorted(runtime.COMPONENTS), *runtime.HISTORY_FILES, *sorted(fit["support_files"]),
        )
    }
    history_files = previous["dirt_foundation"]["parent_history_files"]
    c.require(
        all(files[name] == digest for name, digest in history_files.items()),
        "STABLE_FLAT_TURN_SPECIALIST_SAME_HISTORY_PACKAGE",
    )
    return c.seal(
        {
            "model": routes.FLAT_TURN_SPECIALIST_MODEL, "july_fit_sha": fit["report_sha"],
            "archive_report_sha": report["report_sha"], "parent_dirt_binding_sha": previous["dirt_foundation"]["binding_sha"],
            "files": files, "parent_history_files": history_files, "same_day_jra_odds_used": False,
        },
        "binding_sha",
    )


def prepare(root, parent):
    now = datetime.now(UTC)
    previous = _original(root, parent, now)
    runtime = _runtime()
    store = ArtifactStore(routes.flat_turn_specialist_release_path(root).parent)
    fit = c.sealed(c.read(runtime.OUT / "report.json"), "report_sha")
    for name in (
        "registration.json", "report.json", *sorted(runtime.COMPONENTS),
        *runtime.HISTORY_FILES, *sorted(fit["support_files"]),
    ):
        store.write_bytes(f"dirt/{name}", (runtime.OUT / name).read_bytes())
    for name in ("registration.json", "report.json"):
        store.write_bytes(f"dirt/archive-{name}", (root / ARCHIVE / name).read_bytes())
    manifest = c.seal(
        {
            "model": routes.FLAT_TURN_SPECIALIST_MODEL, "parent_model": routes.FLAT_UKC_AGE_MODEL,
            "parent_release_sha": previous["release_sha"],
            "base_release_sha": previous["base_release_sha"],
            "correction_parent_release_sha": previous["correction_parent_release_sha"],
            "period": previous["period"], "turf_foundation_sha": previous["turf_foundation_sha"],
            "dirt_foundation": _binding(store.path("dirt"), previous),
            "target_market_prices_used": False, "code_sha": _code(),
        },
        "release_sha",
    )
    store.write_json("manifest.json", manifest)
    load(root, manifest, parent, now=now)
    return manifest


def load(root, selected, parent, *, now):
    location = routes.flat_turn_specialist_release_path(root)
    manifest = c.sealed(c.read(location), "release_sha")
    previous = _original(root, parent, now)
    c.require(
        selected["release_sha"] == manifest["release_sha"]
        and selected.get("model_version", selected.get("model")) == manifest["model"] == routes.FLAT_TURN_SPECIALIST_MODEL
        and manifest["parent_model"] == previous["model"]
        and manifest["parent_release_sha"] == previous["release_sha"]
        and all(
            manifest[name] == previous[name]
            for name in ("base_release_sha", "correction_parent_release_sha", "period", "turf_foundation_sha")
        )
        and manifest["dirt_foundation"] == _binding(location.parent / "dirt", previous)
        and manifest["target_market_prices_used"] is False
        and manifest["code_sha"] == _code(),
        "STABLE_FLAT_TURN_SPECIALIST_RELEASE_BINDING",
    )
    return manifest


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts, ukc_member, bac_member, form_archive_sha):
    runtime = _runtime()
    folder = routes.flat_turn_specialist_release_path(root).parent / "dirt"
    history_folder = routes.flat_connection_history_release_path(root).parent / "dirt"
    values, turf = v21.turf.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=routes.flat_annual_release_path(root).parent / "turf",
        history_receipts=history_receipts,
    )
    dirt = release["dirt_foundation"]
    mask = rows.track_code.eq(2).to_numpy()
    c.require(
        np.array_equal(values[mask], incumbent[mask])
        and turf["release_sha"] == release["turf_foundation_sha"]
        and all(c.file_sha(folder / name) == digest for name, digest in dirt["files"].items())
        and all(c.file_sha(history_folder / name) == digest for name, digest in dirt["parent_history_files"].items()),
        "STABLE_FLAT_TURN_SPECIALIST_PREDICTION_BINDING",
    )
    history_sha, source_proof = None, None
    fingerprints = {}
    if mask.any():
        native = v21.native_dirt.native
        sizes = runtime.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        cards = native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        ledger, _, receipt = v21.v20.july.history_for(
            day, cutoff, bundle=history_folder, history_receipts=history_receipts,
        )
        forecast = runtime.predict(
            cards, folder, history=(ledger, receipt), ukc_member=ukc_member, form=form,
            bac_member=bac_member, form_receipts=history_receipts, form_archive_sha=form_archive_sha,
        )
        pd.testing.assert_frame_equal(forecast[runtime.flat.KEYS], cards[runtime.flat.KEYS], check_exact=True, check_dtype=False)
        values[mask] = forecast[runtime.flat.HEADS].to_numpy(float)
        for race, field in forecast.groupby("race_id", sort=False):
            fingerprints[str(race)] = c.digest(field[["horse_id", "horse_number", *runtime.flat.HEADS]].to_dict("records"))
        history_sha = receipt["history_sha"]
        source_proof = {
            "form_archive_sha": form_archive_sha,
            "ukc": native.publisher.morning.reference(ukc_member),
            "bac": native.publisher.morning.reference(bac_member),
        }
    return values, c.seal(
        {
            "turf": turf, "dirt": {
                "model": dirt["model"], "binding_sha": dirt["binding_sha"],
                "source": source_proof, "history_sha": history_sha,
                "dirt_race_predictions": fingerprints,
            },
            "target_market_prices_used": False,
        },
        "foundation_sha",
    )
