"""Freeze the one conditional-history bundle before its24 main native fits."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/joint-condition-speed-20261106"
QA = ROOT / "artifacts/joint-condition-speed-independent-20261106"
PLAN = ROOT / "docs/plan/joint-condition-speed-20261106.md"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


T = module("joint_condition_protocol_training", HERE / "run.py")
R = module("joint_condition_protocol_replay", HERE / "replay.py")
F = module("joint_condition_protocol_prepare", HERE / "prepare.py")
sha, read, write = F.sha, F.read, F.write
CONFIG = {"training": T.CONFIG, "replay": R.CONFIG, "preparation": F.CONFIG,
    "main_new_booster_fits": 24, "smoke_booster_fits": 1, "neutral_aa_booster_fits": 1,
    "new_calibrator_fits": 0, "extension_fits": 0,
    "can_adopt": False, "eligible_for_verdict": False}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def source_paths():
    return sorted(set([PLAN, *[HERE / f"{n}.py" for n in
        ("features", "prepare", "run", "metrics", "replay", "protocol", "decide")],
        *F.source_paths(), *T.source_paths(), *R.source_paths(), *QA.glob("*.py"),
        *ROOT.glob("scripts/tests/test_joint_condition_speed_*_20261106.py")]))


def verify(out=OUT):
    out = Path(out).resolve()
    document = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Main protocol SHA changed")
    if canonical(document["config"]) != canonical(CONFIG) or document["runtime"] != T.runtime():
        raise ValueError("Frozen training/scoring/preparation config or runtime changed")
    for path in source_paths()+T.input_paths()+R.input_paths():
        if str(path.relative_to(ROOT)) not in document["input_and_source_sha256"]:
            raise ValueError(f"Unfrozen dependency: {path}")
    F.verify_mapping(document["input_and_source_sha256"])
    return document


def freeze(out=OUT):
    out = Path(out).resolve()
    prepare = read(out / "prepare-receipt.json")
    smoke = read(out / "smoke-report.json")
    neutral = read(out / "neutral-aa-report.json")
    unit = read(out / "unit-validation.json")
    independent = read(QA / "preflight.json")
    if any(v["status"].upper() != "PASS" for v in (prepare, smoke, neutral, unit, independent)):
        raise ValueError("Preparation, smoke, neutral AA, tests and independent inputs must pass")
    if unit["test_exit_code"] or unit["ruff_exit_code"]:
        raise ValueError("Tests must pass before main fits")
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
    paths = set(source_paths()+T.input_paths()+R.input_paths())
    paths.update(ROOT / n for n in prep_protocol["input_and_source_sha256"])
    paths.update(ROOT / n for n in independent_sources)
    for folder in (out, QA):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                paths.add(path)
    # Direct stdout is required: every log included here is already closed.
    document = {"experiment": "joint-condition-speed-fixed-four-columns-v1",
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
