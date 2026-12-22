"""Freeze27-fit CatBoost family protocol before24 main models."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/catboost-family-20261107"
QA = ROOT / "artifacts/catboost-family-independent-20261107"
QA_SOURCE = ROOT / "scripts/roi_explore/catboost_family_independent_20261107"
CORE = ("materials", "prepare", "run", "metrics", "replay", "protocol", "decide")
TESTS = ("materials", "prepare", "run", "metrics", "replay", "decide")
QA_CORE = ("common", "features_oracle", "selftest", "metrics_oracle", "preflight", "full", "annual_review")
PLAN = ROOT / "docs/plan/catboost-family-20261107.md"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


T = module("catboost_family_protocol_training", HERE / "run.py")
R = module("catboost_family_protocol_replay", HERE / "replay.py")
F = module("catboost_family_protocol_prepare", HERE / "prepare.py")
sha, read, write = F.sha, F.read, F.write
CONFIG = {"training": T.CONFIG, "replay": R.CONFIG, "preparation": F.CONFIG,
    "main_new_booster_fits": 24, "smoke_booster_fits": 1, "repeat_aa_booster_fits": 2,
    "total_new_booster_fits": 27, "new_lightgbm_fits": 0, "new_calibrator_fits": 0, "extension_fits": 0,
    "can_adopt": False, "eligible_for_verdict": False}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def source_paths():
    return sorted(set([PLAN, *[HERE / f"{n}.py" for n in CORE], *F.source_paths(), *T.source_paths(), *R.source_paths(),
        *[QA_SOURCE / f"{n}.py" for n in QA_CORE],
        *[ROOT / f"scripts/tests/test_catboost_family_{n}_20261107.py" for n in TESTS]]))


def verify(out=OUT):
    out = Path(out).resolve()
    value = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Main protocol hash changed")
    if canonical(value["config"]) != canonical(CONFIG) or value["runtime"] != T.runtime():
        raise ValueError("Frozen config/runtime changed")
    for path in source_paths() + T.input_paths(out) + R.input_paths(out):
        if str(path.relative_to(ROOT)) not in value["input_and_source_sha256"]:
            raise ValueError(f"Unfrozen dependency: {path}")
    F.verify_mapping(value["input_and_source_sha256"])
    return value


def freeze(out=OUT):
    out = Path(out).resolve()
    if (out / "fits").exists() and any(p.is_file() for p in (out / "fits").rglob("*")):
        raise ValueError("Main model artifacts cannot precede freeze")
    prepare, smoke, aa, unit = (read(out / name) for name in
        ("prepare-receipt.json", "smoke-report.json", "repeat-aa-report.json", "unit-validation.json"))
    preflight = read(QA / "preflight.json")
    if any(v["status"].upper() != "PASS" for v in (prepare, smoke, aa, unit, preflight)):
        raise ValueError("Preparation/smoke/repeat-AA/units/independent inputs must pass")
    if unit["test_exit_code"] or unit["ruff_exit_code"]:
        raise ValueError("Tests/lint must pass")
    if smoke["new_booster_fits"] != 1 or smoke["rounds"] != 3 or len(smoke["fits"]) != 1:
        raise ValueError("Exactly one three-round smoke required")
    if (aa["new_booster_fits"] != 2 or aa["rounds"] != 300 or aa["year"] != 2018
            or not aa["predictive_payload_equal"] or not aa["all_target_raw_and_p_bit_equal"]):
        raise ValueError("Exactly two equal predictive 2018 repeat-AA models required")
    if smoke["runtime"] != T.runtime() or aa["runtime"] != T.runtime():
        raise ValueError("Preflight runtime must match")
    F.verify_mapping(unit["logs_sha256"])
    F.verify_mapping(read(out / "prepare-output-sha256.json"), out)
    preparation = read(out / "prepare-protocol.json")
    F.verify_mapping(preparation["input_and_source_sha256"])
    for v in (smoke, aa):
        for name in ("source_sha256", "input_sha256", "artifacts_sha256"):
            if name in v:
                F.verify_mapping(v[name])
    independent = read(QA / "source-sha256.json")
    F.verify_mapping(independent)
    paths = set(source_paths() + T.input_paths(out) + R.input_paths(out))
    paths.update(ROOT / n for n in preparation["input_and_source_sha256"])
    paths.update(ROOT / n for n in independent)
    archives = [ROOT / "artifacts" / f"catboost-family-{n}-unit-20261107" for n in ("materials", "runner")]
    for folder in (out, QA, *archives):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    value = {"experiment": "catboost-family-fixed-300-onehot-v1", "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": CONFIG, "runtime": T.runtime(),
        "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
    write(out / "protocol.json", value)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    verify(out)
    print(f"Frozen {len(paths)} input/source bindings before24 main CatBoost fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else verify)(args.out)
