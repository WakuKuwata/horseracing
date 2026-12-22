"""Freeze the one track-variant joint125 candidate before its168 main native fits."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


F = module("track_variant_mixture_protocol_training", HERE / "run.py")
M = module("track_variant_mixture_protocol_mixture", HERE / "mixture.py")
S = module("track_variant_mixture_protocol_score", HERE / "score.py")
Q = module("track_variant_mixture_protocol_quote", HERE / "quote151.py")
P = module("track_variant_mixture_protocol_preparation", HERE / "prepare.py")
OUT = F.OUT
QA = ROOT / "artifacts/track-variant-mixture-independent-20261105"
sha, read, write = M.sha, M.read, M.write
PLAN = ROOT / "docs/plan/track-variant-mixture-20261105.md"
CONFIG = {"training": F.CONFIG, "preparation": P.CONFIG, "mixture": M.CONFIG, "scoring": S.CONFIG, "quote151": Q.CONFIG}


def source_paths():
    paths = [Path(__file__), PLAN, HERE / "decision.py", HERE / "selfcheck.py", *F.source_paths(), *M.source_paths(), *S.source_paths(), *Q.source_paths(), HERE / "prepare.py"]
    paths += [ROOT / f"scripts/tests/test_track_variant_mixture_{name}_20261105.py" for name in ("mix", "score", "quote151", "decision")]
    preflight = QA / "preflight/result.json"
    if preflight.exists():
        paths.extend(ROOT / name for name in read(preflight)["source_sha256"])
    full_freeze = QA / "audit-source-freeze.json"
    if full_freeze.exists():
        paths.extend(ROOT / name for name in read(full_freeze))
    return sorted(set(p.resolve() for p in paths))


def input_paths():
    preflight = [QA / "preflight" / n for n in ("result.json", "output-sha256.json", "oracle-source-sha256.json")]
    return sorted(set(p.resolve() for p in F.input_paths()+M.input_paths()+S.input_paths()+Q.input_paths()+S.provenance_paths()+preflight+[QA / "audit-source-freeze.json"]))


def canonical(value):
    import json
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def verify(out=OUT):
    out = Path(out).resolve()
    document = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Protocol changed")
    if canonical(document["config"]) != canonical(CONFIG) or canonical(document["runtime"]) != canonical(F.runtime()):
        raise ValueError("Fixed recipe or runtime changed")
    hashes = document["input_and_source_sha256"]
    for path in source_paths()+input_paths():
        if str(path.relative_to(ROOT)) not in hashes:
            raise ValueError(f"Missing fixed dependency: {path}")
    for name, digest in hashes.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != digest:
            raise ValueError(f"Fixed dependency changed: {name}")
    return document


def freeze(out=OUT):
    out = Path(out).resolve()
    smoke, aa = read(out / "smoke-report.json"), read(out / "neutral-aa-report.json")
    if smoke["status"].upper() != "PASS" or aa["status"].upper() != "PASS":
        raise ValueError("Small smoke and real900round neutral AA must pass first")
    independent = read(QA / "preflight/result.json")
    if independent["status"].upper() != "PASS":
        raise ValueError("Independent preflight must pass before main training")
    if independent["prepare_protocol_sha256"] != sha(out / "prepare-protocol.json"):
        raise ValueError("Independent preflight belongs to another prepared input")
    for name, expected in read(QA / "preflight/output-sha256.json").items():
        if sha(QA / "preflight" / name) != expected:
            raise ValueError("Independent preflight output changed")
    for name, expected in read(QA / "preflight/oracle-source-sha256.json").items():
        if sha(ROOT / name) != expected:
            raise ValueError("Independent preflight source changed")
    for name, expected in read(QA / "audit-source-freeze.json").items():
        if sha(ROOT / name) != expected:
            raise ValueError("Independent full audit source changed before main training")
    for report in (smoke, aa):
        for field in ("source_sha256", "input_sha256"):
            for name, digest in report[field].items():
                if sha(ROOT / name) != digest:
                    raise ValueError(f"Preflight evidence changed: {name}")
    for regime in ("preweight", "full"):
        M.load_baseline(regime)
    preflight_outputs = [p for p in (QA / "preflight").rglob("*") if p.is_file()]
    author_preflight = [p for p in out.rglob("*") if p.is_file()]
    paths = sorted(set(source_paths()+input_paths()+preflight_outputs+author_preflight))
    document = {"experiment": "track-variant-joint125-six-member-increment-v1", "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": CONFIG, "runtime": F.runtime(),
        "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "main_booster_fits": 168, "main_isotonic_fits": 21, "smoke_booster_fits": 6, "neutral_aa_booster_fits": 1,
        "successful_smoke_isotonic_fits": 3,
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
    write(out / "protocol.json", document)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    verify(out)
    print(f"Frozen {len(document['input_and_source_sha256'])} bindings before168 main boosters", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    arguments = parser.parse_args()
    (freeze if arguments.command == "freeze" else verify)(arguments.out)
