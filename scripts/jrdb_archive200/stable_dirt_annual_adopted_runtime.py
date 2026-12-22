"""Run the signed half-year dirt margin blend as the flat graph's dirt root."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_margin_shadow as existing

c, adopted, flat, native = existing.c, existing.adopted, existing.flat, existing.native
MODEL = "dirt-finish-margin-blend-v1"
ARCHIVE_REPORT = Path("artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-graph-20261205-v1/report.json")
PACKAGED_ARCHIVE_REPORT = "archive-report.json"
MARKET_COLUMNS = frozenset({
    "win_odds", "place_odds", "odds10_win", "jra_win_odds", "jra_place_odds_low", "jra_place_odds_high",
})


def _bundle(root):
    return root / existing._bundle().relative_to(c.ROOT)


def binding(root, *, bundle_dir=None):
    """Return the root, fitted-model, and performance identity for a release."""
    root = Path(root).resolve()
    bundle = _bundle(root) if bundle_dir is None else Path(bundle_dir).resolve()
    read = flat.production._doc
    report = read(bundle / "report.json", "report_sha", {})
    plan = read(bundle / "registration.json", "registration_sha", {})
    evidence_path = root / ARCHIVE_REPORT if bundle_dir is None else bundle / PACKAGED_ARCHIVE_REPORT
    historical = read(evidence_path, "report_sha", {})
    years = historical["scores"]["corrected_margin_vs_stock"]
    period = plan["period"]
    policy = adopted.policy()
    permitted = {
        f"{arm}/{name}" for arm in adopted.COMPONENTS for name in ("model.txt", "model-inputs.json")
    }
    c.require(
        report["registration_sha"] == plan["registration_sha"]
        and report["status"] == "training_recipe_adopted"
        and report["recipe"] == policy["id"] == MODEL
        and plan["policy"] == policy
        and plan["same_day_jra_odds_in_predictors"] is False
        and plan["training_through"] < plan["calibration_through"] <= period["results_through"] < period["anchor"]
        and set(report["files"]) == permitted
        and historical["saved_morning_used"] is False
        and historical["same_day_quote_mutation_bitwise"] is True
        and years["pooled"]["races"] >= 4_730
        and years["pooled"]["all_three_95pct_upper_below_zero"]
        and all(years[y]["all_three_improve"] for y in ("2022", "2023", "2024", "2025"))
        and all(stages["v13"]["bitwise_equal"] and stages["v12"]["bitwise_equal"] for stages in historical["stock_parity"].values()),
        "ANNUAL_DIRT_RUNTIME_RELEASE_EVIDENCE",
    )
    pins = {}
    for name, sha in report["files"].items():
        path = flat._checked_file(bundle / name, sha, pins)
        if path.name == "model-inputs.json":
            spec = c.read(path)
            predictors = set(spec["numeric"]) | set(spec["categorical"])
            c.require(
                predictors.isdisjoint(MARKET_COLUMNS)
                and predictors.isdisjoint(adopted.study.TEACHER)
                and all(not col.startswith("jra_") for col in predictors),
                "ANNUAL_DIRT_RUNTIME_TARGET_PRICE_OR_OUTCOME",
            )
    code = (Path(adopted.__file__), Path(native.__file__), Path(flat.__file__), Path(flat.clock.__file__))
    pins = {str(path.resolve().relative_to(c.ROOT)): c.file_sha(path) for path in code}
    pins["scripts/jrdb_archive200/stable_dirt_annual_adopted_runtime.py"] = c.file_sha(__file__)
    return c.seal(
        {
            "model": MODEL,
            "period": period,
            "weights": policy["components"],
            "track_code": policy["track_code"],
            "training_report_sha": report["report_sha"],
            "training_registration_sha": plan["registration_sha"],
            "archive_report_sha": historical["report_sha"],
            "archive_races": years["pooled"]["races"],
            "files": report["files"],
            "code_sha": pins,
            "same_day_odds_used": False,
        },
        "binding_sha",
    )


def prepare_bundle(directory, *, root):
    """Copy the verified fitted files and signed evidence into a release."""
    root = Path(root).resolve()
    source = _bundle(root)
    release = binding(root)
    store = ArtifactStore(Path(directory).resolve())
    for name in ("report.json", "registration.json", *release["files"]):
        store.write_bytes(name, (source / name).read_bytes())
    store.write_bytes(PACKAGED_ARCHIVE_REPORT, (root / ARCHIVE_REPORT).read_bytes())
    c.require(binding(root, bundle_dir=store.root) == release, "ANNUAL_DIRT_RUNTIME_PACKAGED_BUNDLE")
    return release


def predict(root, day, cutoff, feature_rows, form, incumbent, *, expected_binding=None, bundle_dir=None):
    """Replace complete dirt fields; return new probabilities and a signed receipt."""
    root = Path(root).resolve()
    release = binding(root, bundle_dir=bundle_dir)
    if expected_binding is not None:
        c.require(release == expected_binding, "ANNUAL_DIRT_RUNTIME_EXPECTED_BINDING")
    stamp = day.isoformat()
    lag = native.publisher.ability.LAG
    c.require(
        cutoff.tzinfo is not None and cutoff.astimezone(native.serving.JST).date() == day
        and release["period"]["anchor"] <= stamp < release["period"]["next_anchor"]
        and feature_rows.race_date.eq(stamp).all()
        and form.race_date.le((day - timedelta(days=lag)).isoformat()).all()
        and len(incumbent) == len(feature_rows)
        and not feature_rows.duplicated(flat.KEYS).any(),
        "ANNUAL_DIRT_RUNTIME_CLOCK_OR_ROSTER",
    )
    values = np.asarray(incumbent, dtype=float)
    sizes = flat.refinement.odds.sizes_from_ids(feature_rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    tracks = feature_rows.track_code.to_numpy()
    c.require(
        values.shape == (len(feature_rows), len(flat.HEADS))
        and np.array_equal(feature_rows.field_size.to_numpy(), np.repeat(sizes, sizes))
        and np.array_equal(tracks, np.repeat(tracks[starts], sizes))
        and np.isin(tracks, (1, 2)).all(),
        "ANNUAL_DIRT_RUNTIME_WHOLE_FIELD",
    )
    dirt = tracks == release["track_code"]
    output = values.copy()
    changed = {}
    if dirt.any():
        projected = native._clock_rows(feature_rows, sizes, form, day).loc[dirt].reset_index(drop=True)
        bundle = _bundle(root) if bundle_dir is None else Path(bundle_dir).resolve()
        prediction = adopted.predict(projected, bundle)
        pd.testing.assert_frame_equal(projected[flat.KEYS], prediction[flat.KEYS], check_dtype=False)
        output[dirt] = prediction[flat.HEADS].to_numpy(float)
        for race_id, rows in prediction.groupby("race_id", sort=False):
            changed[str(race_id)] = c.digest(rows[["horse_id", "horse_number", *flat.HEADS]].to_dict("records"))
    receipt = c.seal(
        {
            "binding_sha": release["binding_sha"], "model": release["model"], "date": stamp,
            "cutoff": cutoff.isoformat(), "formal_history_lag_days": lag, "dirt_race_predictions": changed,
            "same_day_odds_used": False,
        },
        "projection_sha",
    )
    return output, receipt
