"""Freeze the two-column birth maturity bundle before its24 main native fits."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/birth-maturity-20261106"
QA = ROOT / "artifacts/birth-maturity-independent-20261106"
QA_SOURCE = ROOT / "scripts/roi_explore/birth_maturity_independent_20261106"
QA_CORE = ("common", "features_oracle", "selftest", "metrics_oracle", "preflight", "full", "annual_review")
CORE = ("features", "prepare", "run", "metrics", "replay", "protocol", "decide")
TESTS = ("features", "prepare", "run", "metrics", "replay", "decide")
PLAN = ROOT / "docs/plan/birth-maturity-20261106.md"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


T = module("birth_maturity_protocol_training", HERE / "run.py")
R = module("birth_maturity_protocol_replay", HERE / "replay.py")
F = module("birth_maturity_protocol_prepare", HERE / "prepare.py")
sha, read, write = F.sha, F.read, F.write
CONFIG = {"training": T.CONFIG, "replay": R.CONFIG, "preparation": F.CONFIG,
    "main_new_booster_fits": 24, "smoke_booster_fits": 1, "neutral_aa_booster_fits": 1,
    "total_new_booster_fits": 26, "new_calibrator_fits": 0, "extension_fits": 0,
    "can_adopt": False, "eligible_for_verdict": False}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def source_paths():
    return sorted(set([PLAN, *[HERE / f"{n}.py" for n in
        CORE],
        *F.source_paths(), *T.source_paths(), *R.source_paths(),
        *[QA_SOURCE / f"{name}.py" for name in QA_CORE],
        *[ROOT / f"scripts/tests/test_birth_maturity_{name}_20261106.py" for name in TESTS]]))


def verify(out=OUT):
    out = Path(out).resolve()
    document = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Main protocol SHA changed")
    if canonical(document["config"]) != canonical(CONFIG) or document["runtime"] != T.runtime():
        raise ValueError("Frozen training/scoring/preparation config or runtime changed")
    for path in source_paths()+T.input_paths(out)+R.input_paths():
        if str(path.relative_to(ROOT)) not in document["input_and_source_sha256"]:
            raise ValueError(f"Unfrozen dependency: {path}")
    F.verify_mapping(document["input_and_source_sha256"])
    return document


def freeze(out=OUT):
    out = Path(out).resolve()
    if (out / "fits").exists() and any(p.is_file() for p in (out / "fits").rglob("*")):
        raise ValueError("Main fit artifacts must not predate the protocol freeze")
    prepare = read(out / "prepare-receipt.json")
    smoke = read(out / "smoke-report.json")
    neutral = read(out / "neutral-aa-report.json")
    unit = read(out / "unit-validation.json")
    independent = read(QA / "preflight.json")
    if any(v["status"].upper() != "PASS" for v in (prepare, smoke, neutral, unit, independent)):
        raise ValueError("Preparation, smoke, neutral AA, tests and independent inputs must pass")
    if unit["test_exit_code"] or unit["ruff_exit_code"]:
        raise ValueError("Tests must pass before main fits")
    if smoke["new_booster_fits"] != 1 or smoke["rounds"] != 3 or len(smoke["fits"]) != 1:
        raise ValueError("Exactly one three-round smoke fit is required")
    if neutral["new_booster_fits"] != 1 or neutral["rounds"] != 300:
        raise ValueError("Exactly one300round neutral fit is required")
    if not neutral["native_model_byte_equal"] or not neutral["all_target_raw_and_p_bit_equal"]:
        raise ValueError("Neutral model bytes and all raw/p must match")
    if smoke["runtime"] != T.runtime() or neutral["runtime"] != T.runtime():
        raise ValueError("Preflight runtime must match main runtime")
    F.verify_mapping(unit["logs_sha256"])
    F.verify_mapping(read(out / "prepare-output-sha256.json"), out)
    prep_protocol = read(out / "prepare-protocol.json")
    F.verify_mapping(prep_protocol["input_and_source_sha256"])
    for report in (smoke, neutral):
        F.verify_mapping(report["source_sha256"])
        for key in ("input_sha256", "artifacts_sha256"):
            if key in report:
                F.verify_mapping(report[key])
    independent_sources = read(QA / "source-sha256.json")
    F.verify_mapping(independent_sources)
    paths = set(source_paths()+T.input_paths(out)+R.input_paths())
    for archive_name in ("birth-maturity-feature-unit-20261106", "birth-maturity-runner-unit-20261106"):
        archive = ROOT / "artifacts" / archive_name
        paths.update(p for p in archive.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    paths.update(ROOT / n for n in prep_protocol["input_and_source_sha256"])
    paths.update(ROOT / n for n in independent_sources)
    for folder in (out, QA):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                paths.add(path)
    # Direct stdout is required: every log included here is already closed.
    document = {"experiment": "birth-maturity-fixed-two-columns-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "config": CONFIG,
        "runtime": T.runtime(), "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
    write(out / "protocol.json", document)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    verify(out)
    print(f"Frozen {len(paths)} input/source bindings before24 main native fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else verify)(args.out)
