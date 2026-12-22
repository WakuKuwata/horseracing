"""Rebuild the complete151 calibration population and join the fixed V ability.

No database, external retrieval, fitting, or import of direct_return_model.py.
All old material is immutable; historical source recovery is receipt-only.
"""
# ruff: noqa: E402 -- constrain native numerical libraries before imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for _package in ("training", "features", "eval", "probability", "db", "serving"):
    sys.path.insert(0, str(ROOT / _package / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


INPUTS = module("v_stack_original151_inputs", HERE.parent / "roi_prediction_ablation_151/inputs.py")
D = module("v_stack_dependency_closure", HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py")
OLD = ROOT / "artifacts/151-roi-prediction-ablation"
V = ROOT / "artifacts/track-variant-mixture-20261105"
LINEAGE = ROOT / "artifacts/first3f-mixture-increment-20261103/lineage-source"
PLAN = ROOT / "docs/plan/track-variant-stack-refit-20261105.md"
OUT = ROOT / "artifacts/track-variant-stack-refit-20261105"
KEYS = ["race_id", "horse_id"]
REGIMES = ("preweight", "full")
LABELS = ["eligible", "complete_results", "y_win", "y_top2", "y_top3"]
HISTORICAL = "scripts/roi_explore/direct_return_model.py"
ORIGINAL_SHA = "caf883581ab5429172a5af5056969b4c614efb9f24ab230fd3335de23f9cb676"
CURRENT_SHA = "5221d6814d13921c7a9a17011a7d93528f3b3184d7db3ccf4fda1a2514cac08e"
CONFIG = {"candidate": "fixedV-only with chronological151 coefficient refit",
    "training_population": "original151 2020+ complete common annual OOS fields, including2020/2021 warmup",
    "expected_races": 21535, "expected_rows": 298217,
    "evaluation_races": 14893, "evaluation_rows": 205786,
    "regimes": list(REGIMES), "ability_change": "fixed prior V candidate; no U and no combination",
    "database_calls": 0, "external_requests": 0, "new_fits_by_preparation": 0,
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def verify_mapping(mapping, base=ROOT):
    for name, digest in mapping.items():
        path = (base / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != digest:
            raise ValueError(f"Frozen evidence changed: {name}")


def original151_paths():
    protocol = read(OLD / "protocol.json")
    if sha(OLD / "protocol.json") != (OLD / "protocol.sha256").read_text().strip():
        raise ValueError("Original151 protocol SHA differs")
    result = [OLD / "protocol.json", OLD / "protocol.sha256", OLD / "input_audit.json",
              OLD / "comparison/summary.json", OLD / "comparison/predictions.parquet"]
    for name, digest in protocol["inputs_and_source_sha256"].items():
        path = ROOT / name
        if sha(path) != digest:
            if name != HISTORICAL or digest != ORIGINAL_SHA or sha(path) != CURRENT_SHA:
                raise ValueError(f"Original151 source/input changed: {name}")
            receipt = read(LINEAGE / "receipt.json")
            if (receipt["status"] != "RECOVERED_EXACT_ORIGINAL_SOURCE"
                    or receipt["expected_original_sha256"] != digest
                    or receipt["current_sha256"] != sha(path) or receipt["executed_or_imported"]
                    or sha(LINEAGE / "direct_return_model.py") != digest):
                raise ValueError("Original151 unused source recovery proof differs")
            result.extend([LINEAGE / "receipt.json", LINEAGE / "direct_return_model.py",
                           LINEAGE.parent / "lineage-precheck.json"])
        result.append(path)
    for arm in ("roi_only", "plus_prediction", "plus_prediction_full"):
        for tag in ("ev1", "ev1_2"):
            result += [OLD / "comparison" / f"{arm}_{tag}_{unit}.parquet" for unit in ("bets", "races")]
    return result


def variant_paths():
    completion = read(V / "completion-validation.json")
    protocol = read(V / "protocol.json")
    complete = read(V / "mixture-complete.json")
    if (completion["status"] != "PASS" or completion["independent"] != "PASS"
            or completion["protocol_sha256"] != sha(V / "protocol.json")
            or complete["status"] != "PASS" or complete["protocol_sha256"] != sha(V / "protocol.json")
            or completion["can_adopt"] or completion["eligible_for_verdict"]):
        raise ValueError("FixedV completed/audited provenance differs")
    verify_mapping(protocol["input_and_source_sha256"])
    verify_mapping(read(V / "completion-output-sha256.json"))
    verify_mapping(read(V / "frozen-source-sha256.json"), V)
    verify_mapping(complete["hashes"], V)
    paths = [V / n for n in ("completion-validation.json", "completion-output-sha256.json",
        "frozen-source-sha256.json", "protocol.json", "protocol-sha256.json", "mixture-complete.json")]
    paths += [ROOT / n for n in protocol["input_and_source_sha256"]]
    paths += [ROOT / n for n in read(V / "completion-output-sha256.json")]
    paths += [V / n for n in read(V / "frozen-source-sha256.json")]
    return paths


def source_paths():
    return sorted(set([Path(__file__), HERE / "fit.py", PLAN,
        ROOT / "scripts/tests/test_track_variant_stack_refit_prepare_20261105.py",
        ROOT / "scripts/tests/test_track_variant_stack_refit_fit_20261105.py", Path(D.__file__),
        *D.local_closure({"vstack_input": Path(INPUTS.__file__), "vstack_prepare": Path(__file__)})]))


def input_paths():
    return sorted(set([*INPUTS.input_paths(), *original151_paths(), *variant_paths()]))


def attach_variant(frame, variants):
    """Keep every original151 value/order/dtype; reject any partial race join."""
    if frame.empty or frame.duplicated(KEYS).any() or set(REGIMES) != set(variants):
        raise ValueError("Original full population or explicit2regime inputs missing")
    result = frame.reset_index(drop=True).copy()
    original_keys = pd.MultiIndex.from_frame(result[KEYS])
    reference_labels = None
    for regime in REGIMES:
        source = variants[regime]
        if source.duplicated(KEYS).any() or not set(KEYS+LABELS+["race_date", "horse_number", "control_p_win", "candidate_p_win"]).issubset(source):
            raise ValueError("Variant identity/labels missing or duplicate")
        fields = {rid: (len(g), frozenset(g.horse_id)) for rid, g in source.groupby("race_id", sort=False)}
        for rid, group in result.groupby("race_id", sort=False):
            if fields.get(rid) != (len(group), frozenset(group.horse_id)):
                raise ValueError("Variant must cover exact full started race fields")
        indexed = source.set_index(KEYS)
        aligned = indexed.loc[original_keys]
        if (not np.array_equal(aligned.horse_number.to_numpy(), result.horse_number.to_numpy())
                or not np.array_equal(pd.to_datetime(aligned.race_date).to_numpy(dtype="datetime64[ns]"),
                                      pd.to_datetime(result.race_date).to_numpy(dtype="datetime64[ns]"))):
            raise ValueError("Variant date/horse-number identity differs")
        if not np.array_equal(aligned.control_p_win.to_numpy(float), result[f"p_pred_{regime}"].to_numpy(float)):
            raise ValueError("Original151 ability probabilities are not bitexact with V control")
        labels = aligned[LABELS].reset_index(drop=True)
        if (not labels.eligible.all() or not labels.complete_results.all()
                or not np.array_equal(labels.y_win.to_numpy(int), result.won.to_numpy(int))):
            raise ValueError("Variant eligible/full-result/winner labels differ")
        if reference_labels is not None:
            pd.testing.assert_frame_equal(labels, reference_labels, check_exact=True)
        reference_labels = labels
        p = aligned.candidate_p_win.to_numpy(float)
        if not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError("Invalid fixedV ability probability")
        if not np.allclose(pd.Series(p).groupby(result.race_id.to_numpy(), sort=False).sum(), 1., atol=1e-10, rtol=0):
            raise ValueError("FixedV full-field probability sum differs")
        result[f"p_variant_{regime}"] = p
    for label in LABELS:
        result[label] = reference_labels[label].to_numpy()
    pd.testing.assert_frame_equal(result[frame.columns], frame.reset_index(drop=True), check_exact=True)
    return result


def compare_original_evaluation(frame):
    old = pd.read_parquet(OLD / "comparison/predictions.parquet")
    evaluation = frame.loc[frame.year.between(2022, 2026)]
    if len(evaluation) != CONFIG["evaluation_rows"] or evaluation.race_id.nunique() != CONFIG["evaluation_races"]:
        raise ValueError("Original151 evaluation cohort differs")
    if old.duplicated(KEYS).any() or set(map(tuple, old[KEYS].to_numpy())) != set(map(tuple, evaluation[KEYS].to_numpy())):
        raise ValueError("Original151 evaluation identity differs")
    old = old.set_index(KEYS).loc[pd.MultiIndex.from_frame(evaluation[KEYS])].reset_index()
    # A source file's column order is independent of the reconstructed inputs' order.
    for col in frame:
        if col in LABELS or col.startswith("p_variant_"):
            continue
        if not np.array_equal(old[col].to_numpy(), evaluation[col].to_numpy(), equal_nan=old[col].dtype.kind in "fc"):
            raise ValueError(f"Original151 evaluation column changed: {col}")


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prepare-protocol.json").exists():
        raise FileExistsError("Preparation already attempted; preserve before diagnosed retry")
    started = time.monotonic()
    paths = sorted(set(source_paths()+input_paths()))
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    frame, audit = INPUTS.load_inputs()
    if audit != read(OLD / "input_audit.json"):
        raise ValueError("Original151 complete input audit changed")
    if len(frame) != CONFIG["expected_rows"] or frame.race_id.nunique() != CONFIG["expected_races"]:
        raise ValueError("Original151 full warmup/evaluation cohort differs")
    compare_original_evaluation(frame)
    result = attach_variant(frame, {r: pd.read_parquet(V / f"mixture-{r}.parquet") for r in REGIMES})
    save(out / "prepared-input.parquet", result)
    write(out / "input-audit.json", {"status": "PASS", "config": CONFIG, "original151": audit,
        "original_columns_bitexact": True, "fixedV_control_bitexact": True,
        "no_partial_field_join": True, "quality_labels_shared": True})
    verify_mapping(bindings)
    outputs = {name: sha(out / name) for name in ("prepared-input.parquet", "input-audit.json", "prepare-protocol.json")}
    write(out / "prepare-receipt.json", {"status": "PASS", "hashes": outputs,
        "elapsed_seconds": time.monotonic()-started, "all_original_columns_bitexact": True,
        "rows": len(result), "races": int(result.race_id.nunique()), "new_fits": 0})
    write(out / "prepare-output-sha256.json", {**outputs, "prepare-receipt.json": sha(out / "prepare-receipt.json")})
    print(json.dumps({"status": "PASS", "rows": len(result), "races": int(result.race_id.nunique()),
                      "elapsed_seconds": time.monotonic()-started}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
