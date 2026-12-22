"""Finalize immutable V-transfer mixture experiment evidence; no fitting or prediction."""
from __future__ import annotations

from pathlib import Path
import os
import shutil

import protocol as P

ROOT, OUT = P.ROOT, P.OUT
QA = ROOT / "artifacts/track-variant-mixture-independent-20261105"
REPORT = ROOT / "docs/research/track-variant-mixture-20261105.md"


def manifest(path, base, field=None):
    values = P.read(path)
    if field is not None:
        values = values[field]
    for name, expected in values.items():
        if P.sha(base / name) != expected:
            raise ValueError(f"Evidence changed: {name}")
    return len(values)


def require_closed_logs():
    active = {(os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (1, 2)}
    for path in [*OUT.rglob("*.log"), *QA.rglob("*.log")]:
        stat = path.stat()
        if (stat.st_dev, stat.st_ino) in active:
            raise ValueError("Run finalization without redirecting to a log it hashes")


def main():
    require_closed_logs()
    frozen = P.verify(OUT)
    smoke, aa = P.read(OUT / "smoke-report.json"), P.read(OUT / "neutral-aa-report.json")
    if (smoke["status"] != "PASS" or smoke["new_small_booster_fits"] != 6
            or smoke["outer_jobs"] != 3 or smoke["rounds"] != 5
            or len(smoke["fits"]) != 3
            or sum(v["actual_booster_fits"] for v in smoke["fits"].values()) != 6
            or aa["status"] != "PASS" or aa["new_booster_fits"] != 1
            or aa["isotonic_fits"] != 0 or not aa["native_model_byte_equal"]):
        raise ValueError("Small smoke or neutral900 actual fit counts differ")
    fits = P.read(OUT / "fit-complete.json")
    if (fits["status"] != "PASS" or fits["outer_jobs"] != 21 or fits["actual_booster_fits"] != 168
            or fits["new_isotonic_fits"] != 21 or len(fits["receipts"]) != 21):
        raise ValueError("Main fit counts differ")
    boosters = oof_rows = 0
    for name, digest in fits["receipts"].items():
        path = OUT / name
        if P.sha(path) != digest:
            raise ValueError("Fit receipt changed")
        receipt = P.read(path)
        if (receipt["protocol_sha256"] != P.sha(OUT / "protocol.json") or receipt["te_policy"] != "original_oof" or receipt["feature_mode"] != "candidate"
                or receipt["smoke"] or receipt["actual_booster_fits"] != 8 or receipt["outer_rounds"] != 900):
            raise ValueError("Fit receipt scope differs")
        for leaf, expected in receipt["hashes"].items():
            if P.sha(path.parent / leaf) != expected:
                raise ValueError(f"Fit artifact changed: {leaf}")
        trace = P.read(path.parent / "fit_trace.json")
        if trace["actual_booster_fits"] != 8 or len(trace["fits"]) != 8:
            raise ValueError("Observed training trace count differs")
        for i, entry in enumerate(trace["fits"]):
            role = "outer" if i == 0 else f"inner_{i:02}"
            if entry["role"] != role or entry["actual_rounds"] != 900 or entry["actual_trees"] != 900:
                raise ValueError("Actual model roles or capacity differ")
            if entry["training_te_policy"] != "original_oof":
                raise ValueError("Original training TE policy changed")
            boosters += 1
        info = P.read(path.parent / "oof_info.json")
        if not info["sufficient"] or info["calibrator_degenerate"]:
            raise ValueError("OOF calibration insufficient")
        oof_rows += info["n_oof_rows"]
    if boosters != 168 or oof_rows != 14357673:
        raise ValueError("Main population or material count differs")
    mix = P.read(OUT / "mixture-complete.json")
    if mix["status"] != "PASS" or mix["protocol_sha256"] != P.sha(OUT / "protocol.json"):
        raise ValueError("Mixture identity differs")
    for name, expected in mix["hashes"].items():
        if P.sha(OUT / name) != expected:
            raise ValueError("Mixture artifact changed")
    audit = P.read(QA / "full/result.json")
    if audit["status"] != "PASS" or audit["total_distinct_native_models"] != 351:
        raise ValueError("All351 native artifact checks must pass")
    recovery = P.read(QA / "score-recovery/result.json")
    if (recovery["status"] != "PASS" or recovery["original_saved_ledgers_verified"] != 16
            or recovery["original_saved_race_day_ledgers_verified"] != 32
            or recovery["original_scorer_third_invocations"] != 0
            or not recovery["original_author_unpersisted_numbers_not_recoverable"]
            or not recovery["numeric_recomputation_performed"]
            or recovery["canonical_score_sha256"] != P.sha(OUT / "score-report.json")
            or recovery["canonical_output_manifest_sha256"] != P.sha(OUT / "score-output-sha256.json")
            or recovery["recovery_protocol_sha256"] != P.sha(QA / "score-recovery/protocol.json")):
        raise ValueError("Independent score reconstruction receipt differs")
    for field in ("source_sha256", "input_sha256"):
        for name, expected in recovery[field].items():
            if P.sha(ROOT / name) != expected:
                raise ValueError("Independent score reconstruction evidence changed")
    checks = {"score": manifest(OUT / "score-output-sha256.json", OUT),
              "selfcheck": manifest(OUT / "selfcheck-output-sha256.json", ROOT),
              "selfcheck_evidence": manifest(OUT / "selfcheck-evidence-sha256.json", ROOT),
              "independent_outputs": manifest(QA / "full/output-sha256.json", QA / "full"),
              "independent_sources": manifest(QA / "full/oracle-source-sha256.json", ROOT),
              "audit_source_freeze": manifest(QA / "audit-source-freeze.json", ROOT),
              "independent_supplement": manifest(QA / "full/supplemental-output-sha256.json", ROOT),
              "independent_final_evidence": manifest(QA / "full/final-evidence-sha256.json", ROOT),
              "independent_supplement_execution": manifest(QA / "full/supplement-execution-receipt.json", ROOT, "hashes"),
              "score_recovery": manifest(QA / "score-recovery/output-sha256.json", ROOT),
              "score_recovery_execution": manifest(QA / "score-recovery/execution-receipt.json", ROOT, "hashes")}
    execution = P.read(QA / "score-recovery/execution-receipt.json")
    if execution["status"] != "PASS" or execution["exit_code"] != 0:
        raise ValueError("Independent score reconstruction did not finish successfully")
    supplement = P.read(QA / "full/supplement-execution-receipt.json")
    if (supplement["status"] != "PASS" or supplement["exit_code"] != 0
            or supplement["source_sha256_before"] != supplement["source_sha256_after"]):
        raise ValueError("Independent supplement execution or source differs")
    if P.read(OUT / "selfcheck-report.json")["status"] != "PASS":
        raise ValueError("Saved model roundtrip selfcheck must pass")
    if P.read(QA / "full/supplemental-validation.json")["status"] != "PASS":
        raise ValueError("Independent final decision parity must pass")
    for name, expected in P.read(QA / "full/audit-protocol.json")["source_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Independent transitive source changed")
    decision = P.read(OUT / "decision.json")
    for name, expected in decision["evidence_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Final decision evidence changed")
    paths = {name: value for name, value in frozen["input_and_source_sha256"].items()
             if Path(name).suffix in (".py", ".md") and "/.venv/" not in name}
    paths.update(P.read(QA / "full/audit-protocol.json")["source_sha256"])
    paths.update(recovery["source_sha256"])
    paths.update({name: digest for name, digest in recovery["input_sha256"].items()
                  if Path(name).suffix in (".py", ".md")})
    paths.update({name: digest for name, digest in P.read(QA / "full/final-evidence-sha256.json").items()
                  if Path(name).suffix in (".py", ".md")})
    for name, digest in P.read(QA / "full/supplemental-output-sha256.json").items():
        if Path(name).suffix == ".py":
            paths[name] = digest
    for path in [Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve(),
                 Path(__file__).with_name("selfcheck.py").resolve(),
                 ROOT / "scripts/roi_explore/member_preweight_calibration_20261104/report.py"]:
        paths[str(path.relative_to(ROOT))] = P.sha(path)
    copied = {}
    destination = OUT / "frozen-source"
    destination.mkdir(exist_ok=False)
    for name, digest in paths.items():
        if Path(name).suffix not in (".py", ".md") or "/.venv/" in name:
            continue
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
        if P.sha(path) != digest:
            raise ValueError("Source copy differs")
        copied[str(path.relative_to(OUT))] = digest
    P.write(OUT / "frozen-source-sha256.json", copied)
    result = {"status": "PASS", "protocol_sha256": P.sha(OUT / "protocol.json"),
        "bindings": len(frozen["input_and_source_sha256"]), "main_booster_fits": boosters, "main_isotonic_fits": 21,
        "successful_smoke_booster_fits": 6, "neutral_aa_booster_fits": 1,
        "successful_smoke_isotonic_fits": 3,
        "total_research_booster_fits": 175, "total_research_isotonic_fits": 24,
        "neutral_aa_resume_booster_fits": 0, "oof_rows_including_year_seed_reuse": oof_rows,
        "original_training_te_unchanged": True, "native_models_audited": 351, "independent": "PASS", "manifest_checks": checks,
        "score_publication": "independent reconstruction from immutable predictions and original ledgers",
        "original_author_unpersisted_metric_dictionary_not_recovered": True,
        "full_statistics_are_same_oracle_consistency": True,
        "source_copies": len(copied), "research_report_sha256": P.sha(REPORT), "decision_sha256": P.sha(OUT / "decision.json"),
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    P.write(OUT / "completion-validation.json", result)
    files = [OUT / "completion-validation.json", OUT / "frozen-source-sha256.json", REPORT,
             Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve()]
    files += [OUT / name for name in ("protocol-sha256.json", "fit-complete.json", "mixture-complete.json",
        "score-output-sha256.json", "selfcheck-output-sha256.json", "selfcheck-evidence-sha256.json", "decision.json")]
    files += [QA / name for name in ("audit-source-freeze.json", "preflight/output-sha256.json",
        "preflight/oracle-source-sha256.json", "full/output-sha256.json", "full/oracle-source-sha256.json",
        "full/supplemental-output-sha256.json", "full/supplement-execution-receipt.json", "full/final-evidence-sha256.json")]
    files += [QA / "score-recovery" / name for name in ("protocol.json", "result.json", "output-sha256.json", "execution-receipt.json")]
    files += [*OUT.rglob("*.log"), *QA.rglob("*.log")]
    files += [p for p in (OUT / "score-attempt01").rglob("*") if p.is_file()]
    files += [p for p in (OUT / "score-attempt02").rglob("*") if p.is_file()]
    require_closed_logs()
    files = sorted(set(files))
    P.write(OUT / "completion-output-sha256.json", {str(p.relative_to(ROOT)): P.sha(p) for p in files})
    print(P.canonical(result), flush=True)


if __name__ == "__main__":
    main()
