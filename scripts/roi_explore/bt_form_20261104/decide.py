"""Predeclared research screen conditions, evaluated only after independent audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/bt-form-20261104"
PLAN = ROOT / "docs/plan/bt-form-validation-20261104.md"
AUDIT = ROOT / "artifacts/bt-form-independent-20261104/full/result.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, document):
    with Path(path).open("x") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def lower_positive(interval):
    return interval is not None and interval[0] is not None and interval[0] > 0


def evaluate(long, judged, independent_pass):
    quality = long["accuracy"]["differences"]
    primary = long["policies"]["budget1000"]["comparison"]
    recent = judged["cohorts"]["judged389"]
    recent_primary = recent["policies"]["flat100"]
    conditions = {
        "long_nll_negative": quality["winner_nll"] < 0,
        "long_win_ece_guard": quality["win_ece"] <= .001,
        "long_primary_roi_positive": primary["roi_difference"] is not None and primary["roi_difference"] > 0,
        "long_primary_profit_positive": primary["profit_difference_yen"] > 0,
        "judged_nll_nonpositive": recent["accuracy"]["differences"]["winner_nll"] <= 0,
        "judged_primary_profit_nonnegative": recent_primary["comparison"]["profit_difference_yen"] >= 0,
        "judged_candidate_nonzero_bets": recent_primary["arms"]["candidate"]["n_bets"] > 0,
        "independent_validation_pass": independent_pass,
    }
    nll_ci = long["accuracy"]["nll_difference_ci95"]
    return {"promotion_conditions": conditions, "extension_allowed": all(conditions.values()),
        "accuracy_supported": conditions["long_nll_negative"] and conditions["long_win_ece_guard"]
            and nll_ci is not None and nll_ci[1] < 0,
        "historical_roi_supported": lower_positive(primary["roi_difference_family95_ci"])
            and lower_positive(primary["profit_difference_per_race_family95_ci"]),
        "judged_roi_supported": lower_positive(recent_primary["comparison"]["roi_difference_family95_ci"])
            and lower_positive(recent_primary["comparison"]["profit_difference_per_race_family95_ci"]),
        "can_adopt": False, "eligible_for_verdict": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-rules", "decide"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "freeze-rules":
        write(out / "decision-protocol.json", {"scope": "Fixed plan conditions; no model or policy changes",
            "input_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                [Path(__file__).resolve(), PLAN, out / "protocol.json"]},
            "long_primary": "budget1000", "judged_primary": "flat100", "new_fits": 0})
        return
    rule = read(out / "decision-protocol.json")
    for name, digest in rule["input_source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Fixed decision rule or experiment changed")
    audit = read(AUDIT)
    if audit["status"] != "PASS":
        raise ValueError("Cannot finish decision before independent audit passes")
    long, judged = read(out / "report.json"), read(out / "replay-report.json")
    result = evaluate(long, judged, True)
    result["evidence_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in
        [out / "decision-protocol.json", out / "report.json", out / "replay-report.json", AUDIT]}
    write(out / "decision.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
