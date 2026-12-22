"""Freeze core experiment before any main OOF/calibration fit."""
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


F = module("member_calibration_protocol_oof", HERE / "oof.py")
M = module("member_calibration_protocol_mix", HERE / "mixture.py")
S = module("member_calibration_protocol_score", HERE / "score.py")
Q = module("member_calibration_protocol_quote", HERE / "quote151.py")
OUT, sha, read, write = F.OUT, F.sha, F.read, F.write
PLAN = ROOT / "docs/plan/member-preweight-calibration-20261104.md"
CONFIG = {"oof": F.CONFIG, "mixture": M.CONFIG, "scoring": S.CONFIG, "quote151": Q.CONFIG}


def source_paths():
    paths = [Path(__file__), PLAN, HERE / "decision.py", *F.source_paths(), *M.source_paths(), *S.source_paths(), *Q.source_paths()]
    return sorted(set(p.resolve() for p in paths))


def input_paths():
    return sorted(set(p.resolve() for p in F.input_paths()+M.input_paths()+S.input_paths()+Q.input_paths()+S.provenance_paths()))


def verify(out):
    out = Path(out).resolve()
    document = F.verify(out)
    if F.canonical(document["config"]) != F.canonical(CONFIG):
        raise ValueError("Experiment config changed after freeze")
    for p in source_paths()+input_paths():
        name = str(p.relative_to(ROOT))
        if name not in document["input_and_source_sha256"] or sha(p) != document["input_and_source_sha256"][name]:
            raise ValueError(f"Missing or changed core dependency: {name}")
    return document


def freeze(out):
    out = Path(out).resolve()
    smoke = read(out / "smoke-report.json")
    if smoke["status"] != "PASS" or smoke["new_booster_fits"] or smoke["isotonic_fits"]:
        raise ValueError("Result-blind batch equivalence smoke must pass first")
    for field in ("source_sha256", "input_sha256"):
        for name, expected in smoke[field].items():
            if sha(ROOT / name) != expected:
                raise ValueError("Smoke source/input changed")
    # The old parent outputs are reused under their existing immutable receipts.
    for r in ("preweight", "full"):
        M.load_baseline(r)
    paths = source_paths()+input_paths()+[out / "smoke-report.json"]
    paths = sorted(set(paths))
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    document = {"experiment": "member-preweight-oof-isotonic-v1", "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": CONFIG, "oof_runtime": F.runtime(), "input_and_source_sha256": bindings,
        "additional_booster_fits": 0, "new_isotonic_fits": 21, "aa_isotonic_refits": 21,
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
    write(out / "protocol.json", document)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    verify(out)
    print(f"Frozen {len(bindings)} dependencies before21AA/21new calibrators; booster0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    arguments = parser.parse_args()
    (freeze if arguments.command == "freeze" else verify)(arguments.out)
