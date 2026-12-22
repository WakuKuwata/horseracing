"""Fixed independent gates for the two predeclared CatBoost-family alternatives."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/catboost-family-20261107"
QA = ROOT / "artifacts/catboost-family-independent-20261107"
CONTRASTS = {"catboost_minus_baseline": ("baseline", "catboost"), "hybrid_minus_baseline": ("baseline", "hybrid")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lower_positive(ci):
    return ci is not None and ci[0] is not None and ci[0] > 0


def evaluate(long, replay, independent_pass):
    judged = replay["cohorts"]["judged389"]
    candidates = {}
    for name, (_, candidate) in CONTRASTS.items():
        a = long["accuracy"]["contrasts"][name]
        d = a["differences"]
        primary = long["policies"]["budget1000"]["contrasts"][name]
        recent = judged["policies"]["flat100"]["contrasts"][name]
        guard = (d["win_ece"] <= .001 and d["implied_top2_logloss"] is not None
            and d["implied_top3_logloss"] is not None and d["implied_top2_logloss"] <= .0005 and d["implied_top3_logloss"] <= .0005)
        conditions = {"long_nll_negative": d["winner_nll"] < 0, "long_quality_guards": guard,
            "long_primary_roi_positive": primary["roi_difference"] is not None and primary["roi_difference"] > 0,
            "long_primary_profit_positive": primary["profit_difference_yen"] > 0,
            "judged_nll_nonpositive": judged["accuracy"]["contrasts"][name]["differences"]["winner_nll"] <= 0,
            "judged_primary_profit_nonnegative": recent["profit_difference_yen"] >= 0,
            "judged_candidate_nonzero_bets": judged["policies"]["flat100"]["arms"][candidate]["n_bets"] > 0,
            "independent_validation_pass": bool(independent_pass)}
        ci = a["nll_difference_family95_ci"]
        acc = conditions["long_nll_negative"] and guard and ci is not None and ci[1] is not None and ci[1] < 0
        roi = lower_positive(primary["roi_difference_family95_ci"]) and lower_positive(primary["profit_difference_per_race_family95_ci"])
        candidates[name] = {"candidate_arm": candidate, "followup_conditions": conditions,
            "followup_eligible": all(conditions.values()), "accuracy_supported": bool(acc),
            "historical_roi_supported": bool(roi), "joint_accuracy_roi_supported": bool(independent_pass) and acc and roi,
            "judged_roi_supported": lower_positive(recent["roi_difference_family95_ci"])
                and lower_positive(recent["profit_difference_per_race_family95_ci"])}
    return {"candidates": candidates, "eligible_any": any(c["followup_eligible"] for c in candidates.values()),
        "support_any": any(c["joint_accuracy_roi_supported"] for c in candidates.values()),
        "main_booster_fits": 24, "smoke_booster_fits": 1, "repeat_aa_booster_fits": 2,
        "total_new_booster_fits": 27, "new_calibrator_fits": 0, "new_lightgbm_fits": 0,
        "extension_fits_executed": 0, "independent_validation_pass": bool(independent_pass),
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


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
    if audit["status"] != "PASS" or any(audit["frozen"].get(k) != v for k, v in expected.items()):
        raise ValueError("Independent full PASS must bind this protocol and both reports")
    result = evaluate(read(out / "report.json"), read(out / "replay-report.json"), True)
    paths = [Path(__file__), out / "protocol.json", out / "report.json", out / "replay-report.json", audit_path]
    result["evidence_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    with (out / "decision.json").open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
