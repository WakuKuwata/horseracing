"""Freeze saved-prediction U and its single fixed scoring procedure."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/heterogeneous-mixture-20261105"
QA = ROOT / "artifacts/heterogeneous-mixture-independent-20261105"
PLAN = ROOT / "docs/plan/heterogeneous-mixture-20261105.md"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def config():
    score = module("heterogeneous_protocol_score", HERE / "score.py")
    return {"scoring": score.CONFIG, "candidate": "136_U_registered_allocation_all_seeds",
            "weights_original_members": [1/8]*6, "weights_candidate_members": [1/24]*6,
            "candidate_correction": "joint-42 annual coefficients for every A/B seed",
            "all_new_fits": 0, "can_adopt": False, "eligible_for_verdict": False}


def runtime():
    import numpy
    import pandas
    import scipy
    import lightgbm
    import sklearn
    native = Path(lightgbm.basic._LIB._name).resolve()
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__,
            "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
            "native_path": str(native), "native_sha256": sha(native),
            "max_heavy_workers": 2, "threads_each": 1}


def source_paths():
    score = module("heterogeneous_protocol_score_sources", HERE / "score.py")
    quote = module("heterogeneous_protocol_quote_sources", HERE / "quote151.py")
    return sorted(set([PLAN, *[HERE / f"{n}.py" for n in ("prepare", "score", "quote151", "protocol", "decision")],
        *ROOT.glob("scripts/tests/test_heterogeneous_mixture_*_20261105.py"),
        *score.source_paths(), *quote.source_paths(), *QA.glob("*.py")]))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def verify(out=OUT):
    out = Path(out).resolve()
    document = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Frozen protocol digest changed")
    if canonical(document["config"]) != canonical(config()) or document["runtime"] != runtime():
        raise ValueError("Frozen config/runtime changed")
    for path in source_paths():
        if str(path.relative_to(ROOT)) not in document["input_and_source_sha256"]:
            raise ValueError(f"Unfrozen source: {path}")
    for name, digest in document["input_and_source_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != digest:
            raise ValueError(f"Frozen input/source changed: {name}")
    return document


def freeze(out=OUT):
    out = Path(out).resolve()
    score = module("heterogeneous_protocol_score_inputs", HERE / "score.py")
    quote = module("heterogeneous_protocol_quote_inputs", HERE / "quote151.py")
    preflight = read(QA / "preflight.json")
    if preflight["status"].upper() != "PASS":
        raise ValueError("Independent component/head preflight must pass first")
    paths = set(source_paths()+score.input_paths()+score.provenance_paths()+quote.input_paths())
    # Preparation fixes its complete source/input closure before cached arrays are read.
    prep = read(out / "prepare-protocol.json")
    for name, digest in prep["input_and_source_sha256"].items():
        path = ROOT / name
        if sha(path) != digest:
            raise ValueError(f"Preparation dependency changed: {name}")
        paths.add(path)
    for path in out.rglob("*"):
        if path.is_file() and path.suffix != ".log":
            paths.add(path)
    for path in (QA / "preflight.json", QA / "source-sha256.json"):
        paths.add(path)
    # Bind any failed attempt and its diagnosis before the main scoring run.
    for path in QA.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            paths.add(path)
    for name, digest in read(QA / "source-sha256.json").items():
        path = ROOT / name
        if sha(path) != digest:
            raise ValueError(f"Independent source changed: {name}")
        paths.add(path)
    document = {"experiment": "heterogeneous-136-U-mixture-increment-v1",
                "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "config": config(), "runtime": runtime(),
                "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
                "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
    write(out / "protocol.json", document)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    verify(out)
    print(f"Frozen {len(paths)} source/input bindings; all new fits=0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else verify)(args.out)
