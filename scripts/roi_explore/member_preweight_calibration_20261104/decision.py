"""Finalize the predeclared continuation/support criteria after independent audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/member-preweight-calibration-20261104"
AUDIT = ROOT / "artifacts/member-preweight-calibration-independent-20261104/full/result.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate(score, independent_pass):
    d = dict(score["decision"])
    d["independent_validation_pass"] = bool(independent_pass)
    d["continuation_allowed"] = d["continuation_points_pass"] and bool(independent_pass)
    d["joint_accuracy_roi_supported"] = d["accuracy_increment_supported"] and d["historical_roi_increment_supported"] and bool(independent_pass)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    score = json.loads((out / "score-report.json").read_text())
    audit = json.loads(AUDIT.read_text())
    if audit["status"].upper() != "PASS":
        raise ValueError("Independent audit must pass first")
    result = evaluate(score, True)
    paths = [Path(__file__), out / "protocol.json", out / "score-report.json", AUDIT]
    result["evidence_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    with (out / "decision.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
