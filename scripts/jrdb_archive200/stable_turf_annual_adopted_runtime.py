"""Load the historically qualified turf 75/25 foundation for the v17 graph."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import stable_goal_turf_long_rival_shadow as shadow

c, flat, KEYS, HEADS = shadow.c, shadow.flat, shadow.KEYS, shadow.HEADS
graph, embedding = shadow.earlier.trial, shadow.embedding
projection, serving = shadow.earlier.shadow, shadow.serving
MODEL = "jrdb-turf-v4-long2007-category2016-75-25"
REGISTRY = "200d15a7a52bc4c458c3b19c3695536a0aa6e8f6bc322ea9b29a3cf0fe30679c"
PARENT = "459047476c28dc4e4ddf5a05e773a835c42bff3e970833a9b8b7ca4912fc5202"
BASE = "3bda9f22bb5e9f5d935b321d5ec4ea80f496219b13a6cbc5a31b4fd58a9138d3"
STAGE = "raw_turf_foundation_before_v16_corrections"
PERIOD = {
    "anchor": "2026-07-01",
    "calibration_from": "2025-07-01",
    "next_anchor": "2027-01-01",
    "results_through": "2026-06-23",
}
STUDIES = {
    "historic-2022.json": (
        "stable-goal-annual-turf-early-20261205-v1",
        "53213774de321743343f9bbfd926676b3bbc32e5be9fab4bbed41b3ca712c6e6",
    ),
    "historic-2024-2025.json": (
        "stable-goal-annual-turf-v16-20261205-v1",
        "3b797a56d9c40abd6c3ef0e6ddfbac867cf996f2ad5046629e3df2dfaccd34dd",
    ),
}
LAYER_FILE = "common-upper-layers.json"
CAT_FILE = "fixed-2016-category-pl.json"
NAMES = ("model.txt", "model-inputs.json")
MODEL_FILES = tuple(
    f"{graph.CANDIDATE}/{stream}/{name}"
    for stream in graph.v2.STREAMS
    for name in NAMES
) + (LAYER_FILE, CAT_FILE)
MODEL_PINS = {
    "v4_trunk_2007/all_rival_and_pace/model-inputs.json": "854af12f552ca6fdfaab89714909a9aa609e3fd544d5517192fc9482f9581940",
    "v4_trunk_2007/all_rival_and_pace/model.txt": "cd7db1841b1aa8280c1589f25c0ed1b62feb9eddd55764d6891475d39968be74",
    "v4_trunk_2007/both_rival_sources/model-inputs.json": "68b552c327c17882d4dbf543f26c922176c5ce5b1e72d8640bae94fcb1f197be",
    "v4_trunk_2007/both_rival_sources/model.txt": "54eecc0302cd3deb2eb2552bf1f5b065f2257a3ac95e892548d1d973612aa03f",
    LAYER_FILE: "a76a786a980be2964d47e1740592489fe3690390cbe08b35d6d926b93ce9fd99",
    CAT_FILE: "bd638b7301d35afcd1e90c7a92453010c2039963bc776f6c8d6353bf65aabf7b",
}
FILES = (*MODEL_FILES, *STUDIES)
REFERENCE = "fixed_long_v4_category_vs_adopted_v4"
PROBE_COLUMNS = frozenset(graph.PRICE_MUTATION) | {
    "market_rank",
    "jra_place_odds",
    "jra_win_odds",
}


def _verified(path, digest):
    return flat._checked_file(path, digest, {})


def _document(path, key):
    return c.sealed(c.read(path), key)


def _precise_improvement(section, *, supported=False):
    result = section[REFERENCE]
    c.require(
        result["all_three"] is True
        and set(result["metrics"]) == {"winner_nll", "top2_brier", "place_brier"}
        and all(row["delta"] < 0 for row in result["metrics"].values())
        and (
            not supported
            or all(edge[1] < 0 for edge in result["paired_day95"].values())
        ),
        "TURF_ANNUAL_RUNTIME_METRIC_GATE",
    )


def _verify_historical(files):
    evidence = {}
    for name, (_, expected) in STUDIES.items():
        receipt = _document(files[name], "report_sha")
        c.require(
            receipt["report_sha"] == expected
            and receipt["saved_morning_evaluated_races"] == 0
            and receipt["production_changed"] is False,
            "TURF_ANNUAL_RUNTIME_HISTORICAL_RECEIPT",
        )
        evidence[name] = receipt
    old, recent = (evidence[name] for name in STUDIES)
    bounds = old["scope"]
    c.require(
        (
            date.fromisoformat(bounds["end_exclusive"])
            - date.fromisoformat(bounds["start_inclusive"])
        ).days
        >= 365
        and old["candidate_unused_by_previous_selection"] is True
        and old["races"] == 1552
        and old["same_day_price_mutation_bitwise_at_both_foundations"] is True
        and max(old["canonical_reference_parity"].values()) <= 2e-12
        and all(
            value <= "2021-12-28"
            for value in old["latest_correction_fit_through"].values()
        )
        and set(recent["census"]) == {"2024", "2025"}
        and all(
            record["matched"] == record["signed_v16"]
            for record in recent["census"].values()
        )
        and all(
            pair["canonical_subset_max_gap"] <= 2e-12
            for pair in recent["vintage_applied"].values()
        ),
        "TURF_ANNUAL_RUNTIME_HISTORICAL_PARITY",
    )
    for phase in ("raw", "corrected"):
        _precise_improvement(old["outcome_score"][phase], supported=True)
        for year in ("2024", "2025"):
            _precise_improvement(recent["results"][year][phase])
    return {name: record["report_sha"] for name, record in evidence.items()}


def _relative(root, path):
    return Path(root).resolve() / Path(path).resolve().relative_to(c.ROOT.resolve())


def _runtime_code():
    paths = (
        __file__,
        graph.__file__,
        graph.v3.__file__,
        graph.v4.__file__,
        projection.__file__,
        projection.native.__file__,
        embedding.__file__,
        embedding.model.__file__,
    )
    return {Path(path).name: c.file_sha(path) for path in paths}


def package(root):
    """Return the sealed component manifest and source paths for a staging writer."""
    shadow_dir = _relative(root, shadow.OUT)
    registry = _document(shadow_dir / "registry.json", "registry_sha")
    c.require(
        registry["registry_sha"] == REGISTRY
        and registry["release"]["release_sha"] == PARENT
        and registry["release"]["base_release_sha"] == BASE
        and registry["prospective_turf_candidate"] == shadow.JOINT
        and registry["signed_2016_category_probability_share"] == 0.25
        and registry["long_v4_probability_share"] == 0.75
        and registry["period"] == PERIOD,
        "TURF_ANNUAL_RUNTIME_ORIGINAL_FROZEN_REGISTRY",
    )
    files = {
        name: _verified(shadow_dir / name, MODEL_PINS[name]) for name in MODEL_FILES
    }
    c.require(
        all(registry["files"][name] == digest for name, digest in MODEL_PINS.items()),
        "TURF_ANNUAL_RUNTIME_FROZEN_MODEL_BYTES",
    )
    archive = Path(root).resolve() / "artifacts/jrdb-morning-dataset"
    files.update(
        {key: archive / folder / "report.json" for key, (folder, _) in STUDIES.items()}
    )
    evidence = _verify_historical(files)
    manifest = c.seal(
        {
            "model": MODEL,
            "source": "jrdb",
            "track_code": 1,
            "period": PERIOD,
            "foundation_stage": STAGE,
            "legacy_v16_release_sha": PARENT,
            "source_registry_sha": REGISTRY,
            "base_release_sha": registry["release"]["base_release_sha"],
            "historical_studies": evidence,
            "weights": {"long_turf_v4": 0.75, "category_2016": 0.25},
            "files": {name: c.file_sha(path) for name, path in files.items()},
            "target_market_prices_used": False,
            "saved_morning_performance_evidence": False,
            "runtime_code_sha": _runtime_code(),
        },
        "release_sha",
    )
    return manifest, files


def verify_release(directory):
    """Check immutable component files copied into a compound release directory."""
    directory = Path(directory).resolve()
    manifest = _document(directory / "manifest.json", "release_sha")
    c.require(
        manifest["model"] == MODEL
        and manifest["source"] == "jrdb"
        and type(manifest["track_code"]) is int
        and manifest["track_code"] == 1
        and manifest["period"] == PERIOD
        and manifest["source_registry_sha"] == REGISTRY
        and manifest["legacy_v16_release_sha"] == PARENT
        and manifest["base_release_sha"] == BASE
        and manifest["foundation_stage"] == STAGE
        and manifest["weights"] == {"long_turf_v4": 0.75, "category_2016": 0.25}
        and set(manifest["files"]) == set(FILES)
        and all(
            manifest["files"][name] == digest for name, digest in MODEL_PINS.items()
        )
        and manifest["runtime_code_sha"] == _runtime_code()
        and manifest["target_market_prices_used"] is False
        and manifest["saved_morning_performance_evidence"] is False,
        "TURF_ANNUAL_RUNTIME_COMPONENT_MANIFEST",
    )
    files = {}
    for name, digest in manifest["files"].items():
        path = directory / name
        c.require(path.resolve() == path, "TURF_ANNUAL_RUNTIME_COMPONENT_PATH")
        files[name] = _verified(path, digest)
    c.require(
        manifest["historical_studies"] == _verify_historical(files),
        "TURF_ANNUAL_RUNTIME_COMPONENT_STUDIES",
    )
    return manifest, files


def _forecasts(rows, sizes, paths):
    trees = {}
    for stream in graph.v2.STREAMS:
        prefix = f"{graph.CANDIDATE}/{stream}"
        spec = c.read(paths[f"{prefix}/model-inputs.json"])
        tree = lgb.Booster(model_file=str(paths[f"{prefix}/model.txt"]))
        columns = spec["numeric"] + spec["categorical"]
        c.require(
            spec["reference_offset"] == 0.65
            and tree.feature_name() == columns
            and not set(columns) & PROBE_COLUMNS,
            "TURF_ANNUAL_RUNTIME_TREE_CONTRACT",
        )
        trees[stream] = tree, spec
    stack = c.read(paths[LAYER_FILE])
    base = graph._graph(rows, trees, stack["v3"], stack["v4"])["v4"]
    network = c.read(paths[CAT_FILE])
    fit = network["fit"]
    c.require(
        not set(network["features"] + network["categorical_features"]) & PROBE_COLUMNS,
        "TURF_ANNUAL_RUNTIME_CATEGORY_CONTRACT",
    )
    data = embedding._design(rows, network["features"], fit["encoding"])
    weights = [np.asarray(values) for values in fit["weights"]]
    utility = embedding.model._embedding(data, sizes, weights, True)[3]
    pl = flat.refinement._marginals(
        utility + flat.refinement._offset(rows), sizes, fit["temperatures"]
    )
    blend = 0.75 * base + 0.25 * pl
    graph.native.Field(rows, base).check(blend)
    return blend


def predict(
    root,
    day,
    cutoff,
    feature_rows,
    form,
    incumbent,
    *,
    release_dir=None,
    history_receipts=(),
):
    """Replace complete turf fields in the aligned raw matrix and return a signed input proof."""
    manifest, paths = (
        package(root) if release_dir is None else verify_release(release_dir)
    )
    stamp = day.isoformat()
    c.require(
        cutoff.utcoffset() is not None
        and cutoff.astimezone(serving.JST).date() == day
        and manifest["period"]["anchor"] <= stamp < manifest["period"]["next_anchor"],
        "TURF_ANNUAL_RUNTIME_CUTOFF_OR_VINTAGE",
    )
    rows = feature_rows.reset_index(drop=True)
    c.require(
        isinstance(incumbent, np.ndarray)
        and incumbent.shape == (len(rows), len(HEADS))
        and incumbent.dtype == np.dtype(float)
        and np.isfinite(incumbent).all()
        and rows.race_date.eq(stamp).all()
        and not rows.duplicated(KEYS).any(),
        "TURF_ANNUAL_RUNTIME_EXPECTED_FLAT_KEYS",
    )
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]][: len(sizes)]
    track = rows.track_code.to_numpy(dtype=int)
    c.require(
        np.isin(track, (1, 2)).all()
        and rows.race_id.nunique() == len(sizes)
        and np.array_equal(track, np.repeat(track[starts], sizes))
        and np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes))
        and (sizes >= 3).all(),
        "TURF_ANNUAL_RUNTIME_WHOLE_FLAT_FIELD",
    )
    end = (day - timedelta(days=projection.rival.LAG)).isoformat()
    history_receipts = tuple(history_receipts)
    c.require(
        all(
            date.fromisoformat(item["data_date"]) <= date.fromisoformat(end)
            and (
                item.get("available_at") is None
                or datetime.fromisoformat(item["available_at"]) <= cutoff
            )
            for item in history_receipts
        ),
        "TURF_ANNUAL_RUNTIME_HISTORY_RECEIPT_BOUNDARY",
    )
    mask = track == 1
    selected = rows.loc[mask, KEYS].reset_index(drop=True)
    final = incumbent.copy()
    if mask.any():
        c.require(
            not form.empty and form.race_date.le(end).all(),
            "TURF_ANNUAL_RUNTIME_FORM_NOT_AS_OF",
        )
        card = flat._order(projection._projection(rows, sizes, form, day))
        pd.testing.assert_frame_equal(
            card[KEYS], selected, check_dtype=False, check_exact=True
        )
        final[mask] = _forecasts(card, sizes[track[starts] == 1], paths)
    return final, c.seal(
        {
            "model": MODEL,
            "release_sha": manifest["release_sha"],
            "as_of": cutoff.isoformat(),
            "history_allowed_through": end,
            "form_through": None if form.empty else str(form.race_date.max()),
            "history_receipts_sha": c.digest(list(history_receipts)),
            "races": int(selected.race_id.nunique()),
            "runners": len(selected),
            "exact_turf_input_keys_sha": c.digest(
                selected.astype(str).to_dict("records")
            ),
            "weights": manifest["weights"],
            "stage": STAGE,
            "same_day_odds_probability_input": False,
        },
        "proof_sha",
    )
