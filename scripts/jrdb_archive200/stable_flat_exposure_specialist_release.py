"""Serve the documented-exposure expert on its disjoint dirt fields."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_dirt_documented_exposure_runtime as exposure
from . import stable_flat_turn_specialist_release as parent

NATIVE = Path("artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-v23-documented-exposure-native-20261205-v1/report.json")
NATIVE_SHA = "7edebb4cf21c3354968692935a404c16b80a0f40d001faf61497e799c31acbdd"


def _parent(root, selected, now):
    previous = routes.flat_ukc_age_activation(root, now=now)
    c.require(selected is not None and previous is not None, "STABLE_FLAT_EXPOSURE_PARENT_MISSING")
    return parent.load(root, selected, previous, now=now)


def _code():
    return {Path(__file__).name: c.file_sha(__file__), **exposure._code()}


def _binding(folder, previous):
    _, candidate, _ = exposure.load(folder)
    path = folder / "native-preflight.json"
    native = c.sealed(c.read(path), "report_sha")
    cases = native["count_independent_formal_ledger_proof"]["specialist_applies_to"]
    selected = sorted(race for race, detail in cases.items() if detail["routed_to_exposure"])
    c.require(
        native["report_sha"] == NATIVE_SHA and bool(selected)
        and len(selected) == native["actual_surface_and_route_counts"]["exposure_expert_races"]
        and native["installed_v23_release_sha"] == previous["release_sha"]
        and native["bound_archived_recipe_sha"] == candidate["frozen_rule_sha"]
        and native["bound_July_actual_exposure_fit_sha"] == candidate["july_fit_sha"]
        and native["bound_latest_annual_report_sha"] == candidate["latest_annual_report_sha"]
        and candidate["parent_July_fit_sha"] == previous["dirt_foundation"]["july_fit_sha"]
        and native["target_results_read"] is False
        and native["same_day_quote_mutation_bitwise"] is True
        and native["candidate_injection_turf_and_inactive_and_directional_dirt_bitwise"] is True
        and native["candidate_really_moves_at_least_one_race"] is True,
        "STABLE_FLAT_EXPOSURE_DATED_EVIDENCE",
    )
    return c.seal({
        "model": exposure.RECIPE,
        "july_fit_sha": candidate["july_fit_sha"],
        "archive_report_sha": candidate["latest_annual_report_sha"],
        "independent_annual_recheck_sha": candidate["confirmation_2022_report_sha"],
        "native_technical_sha": native["report_sha"],
        "verified_native_gated_fields": selected,
        "parent_dirt_binding_sha": previous["dirt_foundation"]["binding_sha"],
        "files": {**candidate["files"], "exposure-manifest.json": c.file_sha(folder / "exposure-manifest.json"),
                  path.name: c.file_sha(path)},
        "same_day_jra_odds_used": False,
    }, "binding_sha")


def prepare(root, selected_parent):
    root = Path(root).resolve()
    now = datetime.now(UTC)
    previous = _parent(root, selected_parent, now)
    store = ArtifactStore(routes.flat_exposure_specialist_release_path(root).parent)
    folder = store.path("dirt")
    exposure.prepare(folder)
    store.write_bytes("dirt/native-preflight.json", (root / NATIVE).read_bytes())
    release = c.seal({
        "model": routes.FLAT_EXPOSURE_SPECIALIST_MODEL,
        "parent_model": previous["model"],
        "parent_release_sha": previous["release_sha"],
        **{name: previous[name] for name in ("base_release_sha", "correction_parent_release_sha", "period", "turf_foundation_sha")},
        "dirt_foundation": _binding(folder, previous),
        "target_market_prices_used": False,
        "code_sha": _code(),
    }, "release_sha")
    store.write_json("manifest.json", release)
    return load(root, release, selected_parent, now=now)


def load(root, selected, selected_parent, *, now):
    path = routes.flat_exposure_specialist_release_path(root)
    release = c.sealed(c.read(path), "release_sha")
    previous = _parent(root, selected_parent, now)
    c.require(
        selected["release_sha"] == release["release_sha"]
        and selected.get("model_version", selected.get("model")) == release["model"] == routes.FLAT_EXPOSURE_SPECIALIST_MODEL
        and release["parent_model"] == previous["model"] == routes.FLAT_TURN_SPECIALIST_MODEL
        and release["parent_release_sha"] == previous["release_sha"]
        and all(release[k] == previous[k] for k in ("base_release_sha", "correction_parent_release_sha", "period", "turf_foundation_sha"))
        and release["dirt_foundation"] == _binding(path.parent / "dirt", previous)
        and release["code_sha"] == _code()
        and release["target_market_prices_used"] is False,
        "STABLE_FLAT_EXPOSURE_RELEASE_BINDING",
    )
    return release


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts, ukc_member, bac_member, form_archive_sha):
    previous_path = routes.flat_turn_specialist_release_path(root)
    previous = c.sealed(c.read(previous_path), "release_sha")
    bundle = routes.flat_exposure_specialist_release_path(root).parent / "dirt"
    dirt = release["dirt_foundation"]
    c.require(
        previous["release_sha"] == release["parent_release_sha"]
        and all(c.file_sha(bundle / name) == digest for name, digest in dirt["files"].items()),
        "STABLE_FLAT_EXPOSURE_PREDICTION_BINDING",
    )
    values, already = parent.predict(
        root, previous, day, cutoff, rows, form, incumbent, history_receipts=history_receipts,
        ukc_member=ukc_member, bac_member=bac_member, form_archive_sha=form_archive_sha,
    )
    mask = rows.track_code.eq(2).to_numpy()
    applied = ()
    if mask.any():
        direction = exposure.direction
        native = parent.v21.native_dirt.native
        sizes = direction.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        cards = native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        history_folder = routes.flat_connection_history_release_path(root).parent / "dirt"
        ledger, _, receipt = parent.v21.v20.july.history_for(day, cutoff, bundle=history_folder, history_receipts=history_receipts)
        dated = (ledger, receipt)
        projected, _, _, _ = direction.projection._projection(
            cards, dated, ukc_member, form, bac_member, history_receipts, form_archive_sha,
            direction.load(previous_path.parent / "dirt"),
        )
        pd.testing.assert_frame_equal(projected[direction.KEYS], cards[direction.KEYS], check_dtype=False, check_exact=True)
        before = cards[direction.KEYS].assign(**dict(zip(direction.HEADS, values[mask].T, strict=True)))
        mixed, applied = exposure.predict(projected, before, history=dated, loaded=exposure.load(bundle))
        values[mask] = mixed[direction.HEADS].to_numpy(float)
    return values, c.seal({
        "parent_v23": already, "dirt_exposure_specialist": {"binding_sha": dirt["binding_sha"], "gated_races": sorted(applied)},
        "target_market_prices_used": False,
    }, "foundation_sha")
