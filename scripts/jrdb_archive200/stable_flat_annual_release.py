"""Bind the two approved half-year flat foundations to the existing correction graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_dirt_annual_adopted_runtime as dirt
from . import stable_turf_annual_adopted_runtime as turf

DIRT_REPORT = Path(
    "artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-graph-full-20261205-v2/report.json"
)
DIRT_REPORT_SHA = "4721842c4578730ed2dc1116d74cabc3fef17912e69b50ab26dcb13390f2070a"


def _dirt_evidence(path):
    document = c.sealed(c.read(path), "report_sha")
    raw = document["scores"]["raw_margin_vs_small"]
    corrected = document["scores"]["corrected_margin_vs_stock"]
    c.require(
        document["report_sha"] == DIRT_REPORT_SHA
        and document["saved_morning_used"] is False
        and document["quote_mutation_additional_races_bitwise"] is True
        and raw["2022"]["all_three_improve"]
        and corrected["2022"]["all_three_improve"]
        and corrected["pooled"]["races"] == 6189
        and corrected["pooled"]["all_three_95pct_upper_below_zero"],
        "STABLE_FLAT_ANNUAL_DIRT_HISTORICAL_EVIDENCE",
    )
    return {"report_sha": document["report_sha"], "file_sha": c.file_sha(path)}


def prepare(root, parent):
    """Copy both frozen components and write an inactive compound manifest."""
    location = routes.flat_annual_release_path(root)
    store = ArtifactStore(location.parent)
    turf_release, turf_sources = turf.package(root)
    for relative, source in turf_sources.items():
        store.write_bytes(f"turf/{relative}", source.read_bytes())
    store.write_json("turf/manifest.json", turf_release)
    dirt_binding = dirt.prepare_bundle(store.path("dirt"), root=root)
    document = store.write_bytes(
        "dirt/expanded-archive-report.json", (root / DIRT_REPORT).read_bytes()
    )
    period = {key: turf_release["period"][key] for key in ("anchor", "next_anchor")}
    record = c.seal(
        {
            "model": routes.FLAT_ANNUAL_MODEL,
            "parent_model": routes.TURF_CLOCK_PROFILE_MODEL,
            "parent_release_sha": parent["release_sha"],
            "base_release_sha": parent["base_release_sha"],
            "period": period,
            "turf_foundation_sha": turf_release["release_sha"],
            "dirt_foundation": dirt_binding,
            "dirt_evidence": _dirt_evidence(document),
            "component_position": "before the existing flat correction graph",
            "target_market_prices_used": False,
            "code_sha": c.file_sha(Path(__file__)),
        },
        "release_sha",
    )
    store.write_json("manifest.json", record)
    load(root, record, parent)
    return record


def load(root, selected, parent):
    location = routes.flat_annual_release_path(root)
    record = c.sealed(c.read(location), "release_sha")
    turf_release, _ = turf.verify_release(location.parent / "turf")
    dirt_binding = dirt.binding(root, bundle_dir=location.parent / "dirt")
    c.require(
        selected["release_sha"] == record["release_sha"]
        and record["model"] == routes.FLAT_ANNUAL_MODEL
        and parent["model_version"] == record["parent_model"] == routes.TURF_CLOCK_PROFILE_MODEL
        and parent["release_sha"] == record["parent_release_sha"] == turf_release["legacy_v16_release_sha"]
        and parent["base_release_sha"] == record["base_release_sha"] == turf_release["base_release_sha"]
        and record["turf_foundation_sha"] == turf_release["release_sha"]
        and record["dirt_foundation"] == dirt_binding
        and record["dirt_evidence"] == _dirt_evidence(location.parent / "dirt/expanded-archive-report.json")
        and all(
            value == turf_release["period"][key] == dirt_binding["period"][key]
            for key, value in record["period"].items()
        )
        and record["target_market_prices_used"] is False
        and record["code_sha"] == c.file_sha(Path(__file__)),
        "STABLE_FLAT_ANNUAL_RELEASE_BINDING",
    )
    return record


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts):
    """Replace raw values by surface before invoking the existing corrections."""
    folder = routes.flat_annual_release_path(root).parent
    turf_values, turf_proof = turf.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=folder / "turf", history_receipts=history_receipts,
    )
    values, dirt_proof = dirt.predict(
        root, day, cutoff, rows, form, turf_values,
        expected_binding=release["dirt_foundation"], bundle_dir=folder / "dirt",
    )
    turf_rows = rows.track_code.eq(1).to_numpy()
    c.require(
        np.array_equal(turf_values[~turf_rows], incumbent[~turf_rows])
        and np.array_equal(values[turf_rows], turf_values[turf_rows]),
        "STABLE_FLAT_ANNUAL_FOUNDATION_SURFACE_SCOPE",
    )
    return values, c.seal(
        {"turf": turf_proof, "dirt": dirt_proof, "target_market_prices_used": False},
        "foundation_sha",
    )
