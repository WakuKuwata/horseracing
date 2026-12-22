"""Serve the fixed dirt peer foundation with the existing v17 turf foundation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_dirt_annual_adopted_runtime as primary_dirt
from . import stable_flat_annual_release as annual
from . import stable_goal_dirt_new_peer_july as july
from . import stable_turf_annual_adopted_runtime as turf

MODEL = "jrdb-stable-pl-flat-annual-peer-v18"
JULY_FIT_SHA = "d6d4da4baf08b0551c63ca8a6f6b85e42cf230e77bfd868354ff4ef7fd16128e"
JULY_REGISTRATION_SHA = "b610d7954ddcb2a43014cda6d0b7afa7f26ceebb89a1ca04d7a69587b4cf6f1f"
ARCHIVE_FIT_SHA = "5d70b228c3e76ddb6e0c0d526fb64f600d7427bb548d871497ad26da9409fb5f"
ARCHIVE_REGISTRATION_SHA = "c3193f9d473616cb7f117919d336fac802baefc5041c85677416a58758e62228"
ARCHIVE = {"archive-report.json": "report.json", "archive-registration.json": "registration.json"}
METRICS = {"winner_nll", "top2_brier", "place_brier"}


def _release_path(root):
    path = getattr(routes, "flat_peer_release_path", None)
    return (
        path(root) if path is not None
        else routes.artifact_root(root) / "releases" / MODEL / "manifest.json"
    )


def _code_pins():
    modules = (annual, turf, july, july.peer, primary_dirt, july.flat, july.flat.clock)
    pins = {Path(module.__file__).name: c.file_sha(module.__file__) for module in modules}
    pins[Path(__file__).name] = c.file_sha(__file__)
    return pins


def _dirt_binding(directory):
    paths = {name: directory / name for name in ("registration.json", "report.json", *ARCHIVE, *sorted(july.COMPONENTS))}
    plan = c.sealed(c.read(paths["registration.json"]), "registration_sha")
    report = c.sealed(c.read(paths["report.json"]), "report_sha")
    archived = c.sealed(c.read(paths["archive-report.json"]), "report_sha")
    earlier = c.sealed(c.read(paths["archive-registration.json"]), "registration_sha")
    period = plan["period"]
    c.require(
        plan["registration_sha"] == report["registration_sha"] == JULY_REGISTRATION_SHA
        and report["report_sha"] == JULY_FIT_SHA
        and plan["archive_validation_report_sha"] == archived["report_sha"] == ARCHIVE_FIT_SHA
        and earlier["registration_sha"] == archived["registration_sha"] == ARCHIVE_REGISTRATION_SHA
        and earlier["locked_primary"] == ["2019-01-01", "2021-01-01"]
        and earlier["same_coefficients_for_both_arms"] is True
        and earlier["same_day_odds_used"] is False
        and earlier["uses_saved_morning"] is False
        and archived["saved_morning_used"] is False
        and archived["same_day_odds_mutation_bitwise"] is True
        and archived["actual_historical_binary_parity_claimed"] is False
        and plan["saved_morning_used"] is False
        and plan["same_day_win_or_place_odds_used"] is False
        and report["label_free_runtime_parity"] is True
        and report["production_margin50_training_bitwise"] is True
        and report["same_day_odds_mutation_bitwise"] is True
        and plan["margin50_weights"] == july.margin50.WEIGHTS
        and plan["margin50_reference_fit_sha"] == report["production_margin50_version"]
        and plan["training"]["through"] < plan["calibration"]["through"] <= period["results_through"] < period["anchor"]
        and set(report["files"]) == july.COMPONENTS,
        "STABLE_FLAT_PEER_DIRT_PACKAGE_CONTRACT",
    )
    pooled = archived["stage_scores"]["pooled"]
    for stage in ("raw", "v13"):
        result = pooled[stage]
        delta = result["arms"][july.peer.CANDIDATE]["delta"]
        c.require(
            result["races"] == 3113 and set(delta) == METRICS and max(delta.values()) < 0,
            "STABLE_FLAT_PEER_DIRT_POOLED_ACCURACY",
        )
    hashes = {name: c.file_sha(path) for name, path in paths.items()}
    c.require(
        all(hashes[name] == digest for name, digest in report["files"].items()),
        "STABLE_FLAT_PEER_DIRT_MODEL_BYTES",
    )
    return c.seal(
        {
            "model": plan["recipe"], "period": period,
            "margin50_training_report_sha": plan["margin50_reference_fit_sha"],
            "july_fit_sha": report["report_sha"], "july_registration_sha": plan["registration_sha"],
            "archive_report_sha": archived["report_sha"], "archive_registration_sha": earlier["registration_sha"],
            "archive_races": pooled["v13"]["races"], "files": hashes,
            "target_market_prices_used": False,
        },
        "binding_sha",
    )


def prepare(root, annual_marker):
    """Package the frozen dirt trees and old-race evidence without activating."""
    root = Path(root).resolve()
    parent = routes.turf_clock_profile_activation(root, now=datetime.now(UTC))
    c.require(parent is not None, "STABLE_FLAT_PEER_V16_PARENT_MISSING")
    base = annual.load(root, annual_marker, parent)
    store = ArtifactStore(_release_path(root).parent)
    current = root / july.OUT.relative_to(c.ROOT)
    archive = root / july.evidence.OUT.relative_to(c.ROOT)
    for relative in ("registration.json", "report.json", *sorted(july.COMPONENTS)):
        store.write_bytes(f"dirt/{relative}", (current / relative).read_bytes())
    for relative, source in ARCHIVE.items():
        store.write_bytes(f"dirt/{relative}", (archive / source).read_bytes())
    dirt = _dirt_binding(store.path("dirt"))
    # Eagerly validate model serialization and feature order before creating a
    # usable compound manifest, even though no forecasts are computed here.
    july.load(store.path("dirt"))
    record = c.seal(
        {
            "model": MODEL, "parent_model": routes.FLAT_ANNUAL_MODEL,
            "parent_release_sha": base["release_sha"],
            "correction_parent_release_sha": parent["release_sha"],
            "base_release_sha": base["base_release_sha"], "period": base["period"],
            "turf_foundation_sha": base["turf_foundation_sha"], "dirt_foundation": dirt,
            "component_position": "before the existing flat correction graph",
            "target_market_prices_used": False, "code_sha": _code_pins(),
        },
        "release_sha",
    )
    store.write_json("manifest.json", record)
    load(root, record, annual_marker, parent)
    return record


def load(root, selected, annual_marker, stock_v16_marker):
    """Validate the exact v17/v16 lineage and copied dirt files."""
    package = _release_path(Path(root).resolve())
    record = c.sealed(c.read(package), "release_sha")
    base = annual.load(root, annual_marker, stock_v16_marker)
    dirt = _dirt_binding(package.parent / "dirt")
    c.require(
        selected["release_sha"] == record["release_sha"]
        and selected.get("model_version", selected.get("model")) == record["model"] == MODEL
        and record["parent_model"] == base["model"] == routes.FLAT_ANNUAL_MODEL
        and record["parent_release_sha"] == base["release_sha"]
        and record["correction_parent_release_sha"] == base["parent_release_sha"] == stock_v16_marker["release_sha"]
        and record["base_release_sha"] == base["base_release_sha"] == stock_v16_marker["base_release_sha"]
        and record["turf_foundation_sha"] == base["turf_foundation_sha"]
        and record["dirt_foundation"] == dirt
        and dirt["margin50_training_report_sha"] == base["dirt_foundation"]["training_report_sha"]
        and record["period"] == base["period"]
        and all(value == dirt["period"][key] for key, value in record["period"].items())
        and record["target_market_prices_used"] is False
        and record["code_sha"] == _code_pins(),
        "STABLE_FLAT_PEER_RELEASE_BINDING",
    )
    return record


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts):
    """Replace only the dirt counterpart of the v17 surface predictions."""
    root = Path(root).resolve()
    folder = _release_path(root).parent / "dirt"
    turf_folder = routes.flat_annual_release_path(root).parent / "turf"
    values, turf_proof = turf.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=turf_folder, history_receipts=history_receipts,
    )
    binding = _dirt_binding(folder)
    c.require(
        binding == release["dirt_foundation"]
        and turf_proof["release_sha"] == release["turf_foundation_sha"],
        "STABLE_FLAT_PEER_RUNTIME_BINDING",
    )
    mask = rows.track_code.eq(2).to_numpy()
    c.require(np.array_equal(values[mask], incumbent[mask]), "STABLE_FLAT_PEER_TURF_SCOPE")
    dirt_races = {}
    lag = primary_dirt.native.publisher.ability.LAG
    limit = (day - timedelta(days=lag)).isoformat()
    if mask.any():
        c.require(form.race_date.le(limit).all(), "STABLE_FLAT_PEER_FORM_AFTER_CUTOFF")
        sizes = july.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        cards = primary_dirt.native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        projection = july.predict(cards, folder)
        pd.testing.assert_frame_equal(projection[july.flat.KEYS], cards[july.flat.KEYS], check_dtype=False, check_exact=True)
        values[mask] = projection[july.flat.HEADS].to_numpy(float)
        cols = ["horse_id", "horse_number", *july.flat.HEADS]
        for race_id, race in projection.groupby("race_id", sort=False):
            dirt_races[str(race_id)] = c.digest(race[cols].to_dict("records"))
    dirt_proof = c.seal(
        {
            "model": binding["model"], "binding_sha": binding["binding_sha"],
            "date": day.isoformat(), "cutoff": cutoff.isoformat(),
            "formal_history_lag_days": lag, "dirt_race_predictions": dirt_races,
            "same_day_odds_used": False,
        },
        "projection_sha",
    )
    return values, c.seal(
        {"turf": turf_proof, "dirt": dirt_proof, "target_market_prices_used": False},
        "foundation_sha",
    )
