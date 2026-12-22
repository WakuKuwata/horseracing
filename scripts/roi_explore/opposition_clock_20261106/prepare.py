"""Append fixed4 opposition-clock summaries to immutable V84 materials."""
# ruff: noqa: E402 -- features constrains native threads before numerical imports.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


F = module("opposition_clock_feature_builder", HERE / "features.py")
D = module("opposition_clock_dependencies", HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py")
import numpy as np
import pandas as pd

V = ROOT / "artifacts/track-variant-20261104"
OUT = ROOT / "artifacts/opposition-clock-20261106"
PLAN = ROOT / "docs/plan/opposition-clock-20261106.md"
KEYS, EXTRA = F.KEYS, F.EXTRA
COHORTS = {"long": ("prepared-input.parquet", 918187, 64701),
           "judged389": ("replay-judged389.parquet", 5254, 389),
           "nearpost21": ("replay-nearpost21.parquet", 265, 21)}
CONFIG = {"features": F.CONFIG, "parent": "fixed track-variant20261104 corrected observations and all V84 input columns",
    "observations": 747430, "metadata_join": "race_id many-to-one unique metadata; exact normalized calendar date",
    "cohorts": {c: {"file": n, "rows": r, "races": k} for c, (n, r, k) in COHORTS.items()},
    "new_feature_dtype": "float64", "original_columns": "all values/dtypes/float bits retained; no imputation or reestimation",
    "float64_independent_tolerance": 1e-10, "float32_agreement": "diagnostic only; count,maximum absolute difference and ULP; no hard ULP bound",
    "source_and_input_freeze": "before reading numerical arrays; verify unchanged again after saving",
    "new_booster_fits": 0, "global_target_trained_parameter_fits": 0, "new_db_queries": 0, "new_external_requests": 0,
    "new_rowwise_regression_fits": 0,
    "clock_revaluation": "fixed focal-excluded peer residual medians; source graph S<R<T; all valid observations retained",
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def verify_mapping(values, base=ROOT):
    for name, expected in values.items():
        path = (base / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f"Parent/source/input SHA changed: {path}")


def parent_evidence():
    complete, protocol = read(V / "completion-validation.json"), read(V / "protocol.json")
    if (complete["status"] != "PASS" or complete["independent_preflight"] != "PASS"
            or complete["independent_full"] != "PASS" or complete["saved_body_selfcheck"] != "PASS"
            or complete["protocol_sha256"] != sha(V / "protocol.json")
            or complete["can_adopt"] or complete["eligible_for_verdict"]):
        raise ValueError("Original V84 complete/independent provenance differs")
    if read(V / "protocol-sha256.json")["sha256"] != sha(V / "protocol.json"):
        raise ValueError("Original V84 protocol sidecar differs")
    verify_mapping(protocol["input_and_source_sha256"])
    verify_mapping(read(V / "completion-output-sha256.json"))
    verify_mapping(read(V / "frozen-source-sha256.json"), V)
    summary = read(V / "input-summary.json")
    if summary["status"] != "PASS" or summary["observations"] != CONFIG["observations"]:
        raise ValueError("Original V observation pool differs")
    verify_mapping(summary["prepared_sha256"], V)
    for cohort, (_, rows, races) in COHORTS.items():
        if summary["cohorts"][cohort]["rows"] != rows or summary["cohorts"][cohort]["races"] != races:
            raise ValueError("Original V cohort receipt differs")
    paths = [V / n for n in ("completion-validation.json", "protocol.json", "protocol-sha256.json",
        "completion-output-sha256.json", "frozen-source-sha256.json", "input-summary.json")]
    paths += [ROOT / n for n in protocol["input_and_source_sha256"]]
    paths += [ROOT / n for n in read(V / "completion-output-sha256.json")]
    paths += [V / n for n in read(V / "frozen-source-sha256.json")]
    paths += [V / n for n in summary["prepared_sha256"]]
    return sorted(set(paths))


def source_paths():
    return sorted(set([Path(__file__), Path(F.__file__), Path(D.__file__), PLAN,
        ROOT / "scripts/tests/test_opposition_clock_features_20261106.py",
        ROOT / "scripts/tests/test_opposition_clock_prepare_20261106.py",
        *D.local_closure({"opposition_clock_features": Path(F.__file__), "opposition_clock_prepare": Path(__file__)})]))


def input_paths():
    return sorted(set([*parent_evidence(), V / "observations-corrected.parquet", V / "history-class-metadata.parquet",
                       *[V / n for n, _, _ in COHORTS.values()]]))


def assert_original_unchanged(original, result):
    pd.testing.assert_frame_equal(original.reset_index(drop=True), result[original.columns].reset_index(drop=True), check_exact=True)
    for column in original:
        a, b = original[column].to_numpy(), result[column].to_numpy()
        if a.dtype.kind in "fc" and a.tobytes() != b.tobytes():
            raise ValueError(f"Original numeric bits changed: {column}")


def append_features(original, observations):
    if set(EXTRA+[F.LAST]) & set(original):
        raise ValueError("New opposition clock columns cannot overwrite existing columns")
    new = F.history_features(observations, original)
    np.testing.assert_array_equal(new[KEYS].to_numpy(), original[KEYS].to_numpy())
    result = original.reset_index(drop=True).copy()
    for col in EXTRA+[F.LAST]:
        result[col] = new[col].to_numpy()
    assert_original_unchanged(original, result)
    if any(result[c].dtype != np.dtype("float64") for c in EXTRA):
        raise ValueError("New feature columns must be float64")
    return result, new.attrs["feature_audit"]


def prepare(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    paths = sorted(set(source_paths()+input_paths()))
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    original = pd.read_parquet(V / "observations-corrected.parquet")
    metadata = pd.read_parquet(V / "history-class-metadata.parquet")
    if len(original) != CONFIG["observations"]:
        raise ValueError("Fixed corrected observation pool row count changed")
    observations = F.enrich_observations(original, metadata)
    assert_original_unchanged(original, observations)
    save(out / "observations-enriched.parquet", observations)
    save(out / "prior-ability-graph.parquet", observations[F.PRIOR_GRAPH_COLUMNS])
    save(out / "clock-revaluation-graph.parquet", observations[F.CLOCK_GRAPH_COLUMNS])
    cohorts = {}
    for cohort, (name, rows, races) in COHORTS.items():
        base = pd.read_parquet(V / name)
        if len(base) != rows or base.race_id.nunique() != races:
            raise ValueError("Original cohort population changed")
        result, audit = append_features(base, observations)
        save(out / name, result)
        saved = pd.read_parquet(out / name)
        assert_original_unchanged(base, saved)
        pd.testing.assert_frame_equal(result, saved, check_exact=True)
        cohorts[cohort] = {"rows": len(result), "races": int(result.race_id.nunique()),
            "old_all_columns_float_bits_dtypes_unchanged": True, "old_variant7_count_missingness_unchanged": True,
            "nonmissing": {c: int(result[c].notna().sum()) for c in EXTRA}, "feature_audit": audit}
        print(f"opposition_clock prepared cohort={cohort} rows={len(result)} races={result.race_id.nunique()}", flush=True)
    verify_mapping(bindings)
    outputs = {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}
    summary = {"status": "PASS", "config": CONFIG, "observations": len(observations),
        "original_corrected_observations_bit_unchanged": True, "metadata_rows": len(metadata),
        "observation_audit": observations.attrs["observation_audit"],
        "cohorts": cohorts, "prepared_sha256": outputs, "elapsed_seconds": time.monotonic()-started}
    write(out / "input-summary.json", summary)
    write(out / "prepare-receipt.json", {"status": "PASS", "hashes": {**outputs,
        "input-summary.json": sha(out / "input-summary.json"), "prepare-protocol.json": sha(out / "prepare-protocol.json")},
        "new_fits": 0, "global_target_trained_parameter_fits": 0,
        "new_rowwise_regression_fits": 0, "observation_audit": observations.attrs["observation_audit"],
        "cohorts": cohorts, "observations": len(observations)})
    write(out / "prepare-output-sha256.json", {**outputs, **{n: sha(out / n) for n in
        ("input-summary.json", "prepare-protocol.json", "prepare-receipt.json")}})
    print(json.dumps({"status": "PASS", "observations": len(observations), "elapsed_seconds": time.monotonic()-started}), flush=True)


run = prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
