"""Freeze the one V-only stack-refit study before the25 historical optimizations."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/track-variant-stack-refit-20261105"
QA = ROOT / "artifacts/track-variant-stack-refit-independent-20261105"
PLAN = ROOT / "docs/plan/track-variant-stack-refit-20261105.md"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


F = module("stack_refit_protocol_fit", HERE / "fit.py")
S = module("stack_refit_protocol_score", HERE / "score.py")
sha, read, write = F.sha, F.read, F.write
CONFIG = {"preparation": F.P.CONFIG, "training": F.CONFIG, "scoring": S.CONFIG,
    "new_historical_coefficient_optimizations": 25, "author_synthetic_optimizations": 5,
    "independent_historical_optimizations": 25, "independent_synthetic_optimizations": 4,
    "new_booster_fits": 0, "new_isotonic_fits": 0, "extension_fits": 0,
    "can_adopt": False, "eligible_for_verdict": False}


def runtime():
    import numpy
    import pandas
    import scipy
    import lightgbm
    import sklearn
    import threadpoolctl
    native = Path(lightgbm.basic._LIB._name).resolve()
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
        "scipy": scipy.__version__, "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
        "threadpoolctl": threadpoolctl.__version__, "native_path": str(native), "native_sha256": sha(native),
        "max_heavy_workers": 2, "threads_each": 1}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def source_paths():
    return sorted(set([PLAN, *[HERE / f"{n}.py" for n in ("prepare", "fit", "score", "protocol", "decision")],
        *F.source_paths(), *S.source_paths(), *QA.glob("*.py"),
        *ROOT.glob("scripts/tests/test_track_variant_stack_refit_*_20261105.py")]))


def verify(out=OUT):
    out = Path(out).resolve()
    document = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Main protocol SHA changed")
    if canonical(CONFIG) != canonical(document["config"]) or runtime() != document["runtime"]:
        raise ValueError("Frozen study config/runtime changed")
    for path in source_paths():
        if str(path.relative_to(ROOT)) not in document["input_and_source_sha256"]:
            raise ValueError(f"Source was not frozen: {path}")
    F.P.verify_mapping(document["input_and_source_sha256"])
    return document


def freeze(out=OUT):
    out = Path(out).resolve()
    prepare, smoke = read(out / "prepare-receipt.json"), read(out / "smoke-report.json")
    preflight = read(QA / "preflight.json")
    if any(v["status"].upper() != "PASS" for v in (prepare, smoke, preflight)):
        raise ValueError("Preparation, smoke and independent input audit must pass")
    if smoke["new_coefficient_fits"] != 5 or not smoke["synthetic_only"]:
        raise ValueError("Exactly five synthetic author smoke fits required")
    F.P.verify_mapping(smoke["source_sha256"])
    F.P.verify_mapping(smoke["hashes"], out)
    F.P.verify_mapping(read(out / "prepare-output-sha256.json"), out)
    prep_protocol = read(out / "prepare-protocol.json")
    F.P.verify_mapping(prep_protocol["input_and_source_sha256"])
    independent_sources = read(QA / "source-sha256.json")
    F.P.verify_mapping(independent_sources)
    paths = set(source_paths()+S.input_paths()+F.input_paths(out))
    paths.update(ROOT / n for n in prep_protocol["input_and_source_sha256"])
    paths.update(ROOT / n for n in independent_sources)
    for folder in (out, QA):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                paths.add(path)
    # Run freeze with direct stdout; existing phase logs must all be closed.
    document = {"experiment": "track-variant-final-market-stack-refit-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "config": CONFIG, "runtime": runtime(),
        "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
    write(out / "protocol.json", document)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    verify(out)
    print(f"Frozen {len(paths)} input/source bindings before25 historical coefficient fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else verify)(args.out)
