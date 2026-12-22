"""Finalize the finite study's two comparisons after the independent audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/track-variant-stack-refit-20261105"
AUDIT = ROOT / "artifacts/track-variant-stack-refit-independent-20261105/full/result.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate(score, independent_pass):
    result = dict(score["decision"])
    result["independent_validation_pass"] = bool(independent_pass)
    result["joint_accuracy_roi_supported"] = bool(independent_pass) and result["joint_accuracy_roi_supported_before_independent_audit"]
    result["main_coefficient_fits"] = 25
    result["author_synthetic_coefficient_fits"] = 5
    result["independent_historical_coefficient_fits"] = 25
    result["independent_synthetic_coefficient_fits"] = 4
    result["total_numerical_coefficient_optimizations"] = 59
    result["new_booster_fits"] = 0
    result["new_isotonic_fits"] = 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    score, audit = json.loads((out / "score-report.json").read_text()), json.loads(AUDIT.read_text())
    if (audit["status"].upper() != "PASS" or audit["frozen"]["protocol_sha256"] != sha(out / "protocol.json")
            or audit["frozen"]["score_sha256"] != sha(out / "score-report.json")):
        raise ValueError("Independent PASS must bind this protocol and score")
    result = evaluate(score, True)
    paths = [Path(__file__), out / "protocol.json", out / "score-report.json", AUDIT]
    result["evidence_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    with (out / "decision.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
