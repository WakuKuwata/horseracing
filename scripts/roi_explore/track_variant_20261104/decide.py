"""Fixed two-comparison continuation rules; evaluate after independent full audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/track-variant-20261104"
PLAN = ROOT / "docs/plan/track-variant-validation-20261104.md"
AUDIT = ROOT / "artifacts/track-variant-independent-20261104/full/result.json"
CONTRASTS = ("variant_minus_static", "variant_minus_control")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def positive_lower(interval):
    return interval is not None and interval[0] is not None and interval[0] > 0


def negative_upper(interval):
    return interval is not None and interval[1] is not None and interval[1] < 0


def evaluate(long, replay, independent_pass):
    recent = replay["cohorts"]["judged389"]
    result = {}
    for name in CONTRASTS:
        quality = long["accuracy"]["contrasts"][name]
        change = quality["differences"]
        primary = long["policies"]["budget1000"]["contrasts"][name]
        judged = recent["policies"]["flat100"]["contrasts"][name]
        conditions = {
            "long_nll_negative": change["winner_nll"] < 0,
            "long_win_ece_guard": change["win_ece"] <= .001,
            "long_primary_roi_positive": primary["roi_difference"] is not None and primary["roi_difference"] > 0,
            "long_primary_profit_positive": primary["profit_difference_yen"] > 0,
            "judged_nll_nonpositive": recent["accuracy"]["contrasts"][name]["differences"]["winner_nll"] <= 0,
            "judged_primary_profit_nonnegative": judged["profit_difference_yen"] >= 0,
            "judged_variant_nonzero_bets": recent["policies"]["flat100"]["arms"]["variant"]["n_bets"] > 0,
            "independent_validation_pass": bool(independent_pass),
        }
        result[name] = {"promotion_conditions": conditions, "extension_allowed": all(conditions.values()),
            "accuracy_supported": conditions["long_nll_negative"] and conditions["long_win_ece_guard"]
                and negative_upper(quality["nll_difference_family95_ci"]),
            "historical_roi_supported": positive_lower(primary["roi_difference_family95_ci"])
                and positive_lower(primary["profit_difference_per_race_family95_ci"]),
            "judged_roi_supported": positive_lower(judged["roi_difference_family95_ci"])
                and positive_lower(judged["profit_difference_per_race_family95_ci"])}
    return {"contrasts": result, "extension_allowed": all(x["extension_allowed"] for x in result.values()),
            "can_adopt": False, "eligible_for_verdict": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-rules", "decide"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "freeze-rules":
        write(out / "decision-protocol.json", {"scope": "Fixed track-variant plan; no model/policy re-selection",
            "source_and_protocol_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                [Path(__file__).resolve(), PLAN, out / "protocol.json"]},
            "contrasts": list(CONTRASTS), "long_primary": "budget1000", "judged_primary": "flat100"})
        return
    rule = read(out / "decision-protocol.json")
    for name, expected in rule["source_and_protocol_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen decision rule changed")
    audit = read(AUDIT)
    if audit["status"] != "PASS":
        raise ValueError("Independent audit must pass before final decision")
    result = evaluate(read(out / "report.json"), read(out / "replay-report.json"), True)
    result["evidence_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in
        [out / "decision-protocol.json", out / "report.json", out / "replay-report.json", AUDIT]}
    write(out / "decision.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
