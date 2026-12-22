"""Append two strict-prior birth maturity inputs to immutable V84 materials."""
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


F = module("birth_maturity_feature_builder", HERE / "features.py")
D = module("birth_maturity_dependencies", HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py")
import numpy as np
import pandas as pd

V = ROOT / "artifacts/track-variant-20261104"
OUT = ROOT / "artifacts/birth-maturity-20261106"
PLAN = ROOT / "docs/plan/birth-maturity-20261106.md"
KEYS, EXTRA = F.KEYS, F.EXTRA
COHORTS = {"long": ("prepared-input.parquet", 918187, 64701),
           "judged389": ("replay-judged389.parquet", 5254, 389),
           "nearpost21": ("replay-nearpost21.parquet", 265, 21)}
INVENTORY = ROOT / "artifacts/birthdate-inventory-20261106"
CONFIG = {"features": F.CONFIG, "parent": "fixed corrected V84 inputs, all old columns unchanged",
    "observations": 747430, "cohorts": {c: {"file": n, "rows": r, "races": k} for c, (n,r,k) in COHORTS.items()},
    "new_features": 2, "new_feature_dtype": "float64", "new_booster_fits": 0,
    "new_db_queries": 0, "new_external_requests": 0, "source_freeze": "before numerical reads",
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
        ROOT / "scripts/tests/test_birth_maturity_features_20261106.py",
        ROOT / "scripts/tests/test_birth_maturity_prepare_20261106.py",
        *D.local_closure({"birth_maturity_features": Path(F.__file__), "birth_maturity_prepare": Path(__file__)})]))


def inventory_evidence():
    report = read(INVENTORY / "report.json")
    protocol = read(INVENTORY / "protocol.json")
    if report["status"] != "PASS" or report["new_fits"] or report["outcome_columns_read"]:
        raise ValueError("Outcome-free birth inventory must pass")
    verify_mapping(protocol["source_and_input_sha256"])
    verify_mapping(read(INVENTORY / "output-sha256.json"))
    return sorted(set([INVENTORY / "protocol.json", INVENTORY / "report.json", INVENTORY / "output-sha256.json",
        *[ROOT / n for n in protocol["source_and_input_sha256"]],
        *[ROOT / n for n in read(INVENTORY / "output-sha256.json")]]))


def input_paths():
    return sorted(set([*parent_evidence(), *inventory_evidence(), *[V / n for n, _, _ in COHORTS.values()]]))


def assert_original_unchanged(original, result):
    pd.testing.assert_frame_equal(original.reset_index(drop=True), result[original.columns].reset_index(drop=True), check_exact=True)
    for col in original:
        if original[col].dtype.kind in "fc" and original[col].to_numpy().tobytes() != result[col].to_numpy().tobytes():
            raise ValueError(f"Original numeric bits changed: {col}")


def append_features(original, events):
    graph = F.history_features(events, original)
    pd.testing.assert_frame_equal(original[KEYS].reset_index(drop=True), graph[KEYS], check_exact=True)
    result = original.reset_index(drop=True).copy()
    for col in EXTRA + [F.LAST]:
        result[col] = graph[col].to_numpy()
    assert_original_unchanged(original, result)
    if set(result.columns) - set(original.columns) != set(EXTRA + [F.LAST]):
        raise ValueError("Exactly2 new X and one provenance column required")
    if any(result[col].dtype != np.dtype("float64") for col in EXTRA):
        raise ValueError("New columns require float64")
    return result, graph


def prepare(out=OUT):
    import shutil
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    paths = sorted(set(source_paths() + input_paths()))
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings,
        "prepare_invocations": 1, "source_freeze_before_numeric_reads": True})
    frozen = out / "prepare-source"
    frozen_bindings = {}
    for p in source_paths():
        dest = frozen / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        frozen_bindings[str(dest.relative_to(out))] = sha(dest)
    write(out / "prepare-source-sha256.json", frozen_bindings)
    events = pd.read_parquet(INVENTORY / "birth-events.parquet")
    F.event_index(events)
    cohorts = {}
    for cohort, (filename, rows, races) in COHORTS.items():
        original = pd.read_parquet(V / filename)
        if len(original) != rows or original.race_id.nunique() != races:
            raise ValueError("Original cohort population changed")
        result, graph = append_features(original, events)
        save(out / filename, result)
        save(out / f"graph-{cohort}.parquet", graph)
        assert_original_unchanged(original, pd.read_parquet(out / filename))
        pd.testing.assert_frame_equal(graph, pd.read_parquet(out / f"graph-{cohort}.parquet"), check_exact=True)
        cohorts[cohort] = {"rows": rows, "races": races, "days": int(original.race_date.nunique()),
            "min_date": str(original.race_date.min()), "max_date": str(original.race_date.max()),
            "original_all_columns_bits_unchanged": True, "new_features": 2,
            "audit": graph.attrs["feature_audit"]}
    verify_mapping(bindings)
    verify_mapping(frozen_bindings, out)
    outputs = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
    summary = {"status": "PASS", "config": CONFIG, "observations": len(events), "birth_events": len(events),
        "cohorts": cohorts, "prepare_invocations": 1, "new_fits": 0,
        "source_and_inputs_unchanged_after": True, "prepared_sha256": {n: sha(out / n) for n, _, _ in COHORTS.values()},
        "graph_sha256": {f"graph-{c}.parquet": sha(out / f"graph-{c}.parquet") for c in COHORTS},
        "inventory_report_sha256": sha(INVENTORY / "report.json"), "elapsed_seconds": time.monotonic() - started}
    write(out / "input-summary.json", summary)
    outputs["input-summary.json"] = sha(out / "input-summary.json")
    write(out / "prepare-receipt.json", {"status": "PASS", "prepare_invocations": 1, "new_fits": 0,
        "hashes": outputs, "graph_sha256": summary["graph_sha256"], "source_and_inputs_unchanged_after": True})
    outputs["prepare-receipt.json"] = sha(out / "prepare-receipt.json")
    write(out / "prepare-output-sha256.json", outputs)
    print(json.dumps({"status": "PASS", "birth_events": len(events), "cohorts": cohorts,
        "elapsed_seconds": time.monotonic() - started}), flush=True)


run = prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)


