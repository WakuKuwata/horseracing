"""Separate fixed screen support from point estimates and future candidate status."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/quarterly-refresh-20261106"
QA = ROOT / "artifacts/quarterly-refresh-independent-20261106"
CONTRASTS = ("variant_minus_static", "variant_minus_control")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lower_positive(interval):
    return interval is not None and interval[0] is not None and interval[0] > 0


def upper_negative(interval):
    return interval is not None and interval[1] is not None and interval[1] < 0


def evaluate(long, replay, independent_pass):
    recent = replay["cohorts"]["judged389"]
    result = {}
    for name in CONTRASTS:
        quality = long["accuracy"]["contrasts"][name]
        change = quality["differences"]
        primary = long["policies"]["budget1000"]["contrasts"][name]
        judged = recent["policies"]["flat100"]["contrasts"][name]
        guards = (change["win_ece"] <= .001 and change["implied_top2_logloss"] is not None
                  and change["implied_top3_logloss"] is not None
                  and change["implied_top2_logloss"] <= .0005 and change["implied_top3_logloss"] <= .0005)
        conditions = {
            "long_nll_negative": change["winner_nll"] < 0,
            "long_quality_guards": guards,
            "long_primary_roi_positive": primary["roi_difference"] is not None and primary["roi_difference"] > 0,
            "long_primary_profit_positive": primary["profit_difference_yen"] > 0,
            "judged_nll_nonpositive": recent["accuracy"]["contrasts"][name]["differences"]["winner_nll"] <= 0,
            "judged_primary_profit_nonnegative": judged["profit_difference_yen"] >= 0,
            "judged_variant_nonzero_bets": recent["policies"]["flat100"]["arms"]["variant"]["n_bets"] > 0,
            "independent_validation_pass": bool(independent_pass)}
        accuracy_support = (conditions["long_nll_negative"] and guards
                            and upper_negative(quality["nll_difference_family95_ci"]))
        roi_support = lower_positive(primary["roi_difference_family95_ci"]) and lower_positive(primary["profit_difference_per_race_family95_ci"])
        result[name] = {"followup_conditions": conditions, "followup_eligible": all(conditions.values()),
            "accuracy_supported": accuracy_support, "historical_roi_supported": roi_support,
            "joint_accuracy_roi_supported": bool(independent_pass) and accuracy_support and roi_support,
            "judged_roi_supported": lower_positive(judged["roi_difference_family95_ci"])
                and lower_positive(judged["profit_difference_per_race_family95_ci"])}
    return {"contrasts": result, "followup_eligible": all(v["followup_eligible"] for v in result.values()),
        "joint_accuracy_roi_supported": all(v["joint_accuracy_roi_supported"] for v in result.values()),
        "main_booster_fits": 66, "fixed_replay_booster_fits": 3, "smoke_booster_fits": 1, "neutral_aa_booster_fits": 1,
        "total_new_booster_fits": 71, "new_calibrator_fits": 0, "extension_fits_executed": 0,
        "independent_validation_pass": bool(independent_pass), "can_adopt": False,
        "eligible_for_verdict": False, "untouched_holdout": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    import protocol as P
    P.verify(out)
    audit_path = QA / "full/result.json"
    audit = read(audit_path)
    expected = {"protocol_sha256": sha(out / "protocol.json"), "report_sha256": sha(out / "report.json"),
                "replay_sha256": sha(out / "replay-report.json")}
    if audit["status"].upper() != "PASS" or any(audit["frozen"].get(k) != v for k, v in expected.items()):
        raise ValueError("Independent PASS must bind this protocol and both scored cohorts")
    result = evaluate(read(out / "report.json"), read(out / "replay-report.json"), True)
    paths = [Path(__file__), out / "protocol.json", out / "report.json", out / "replay-report.json", audit_path]
    result["evidence_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    with (out / "decision.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
