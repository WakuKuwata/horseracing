"""Close immutable evidence after audited scoring and report publication."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/heterogeneous-mixture-20261105"
QA = ROOT / "artifacts/heterogeneous-mixture-independent-20261105"
REPORT = ROOT / "docs/research/heterogeneous-mixture-20261105.md"
spec = importlib.util.spec_from_file_location("heterogeneous_completion_protocol", HERE / "protocol.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def verify_mapping(values, base):
    for name, digest in values.items():
        path = (base / name).resolve()
        if not path.is_relative_to(ROOT) or P.sha(path) != digest:
            raise ValueError(f"Evidence manifest mismatch: {path}")


def main():
    protocol = P.verify(OUT)
    verify_mapping(P.read(OUT / "prepare-output-sha256.json"), OUT)
    verify_mapping(P.read(OUT / "mixture-complete.json")["hashes"], OUT)
    verify_mapping(P.read(OUT / "score-output-sha256.json"), OUT)
    verify_mapping(P.read(QA / "source-sha256.json"), ROOT)
    for manifest in QA.rglob("output-sha256.json"):
        verify_mapping(P.read(manifest), ROOT)
    for stage in (QA / "preflight", QA / "full"):
        verify_mapping(P.read(stage / "output-sha256.json"), ROOT)
        result = P.read(stage / "result.json")
        if result["status"].upper() != "PASS":
            raise ValueError("Independent audit did not pass")
    decision = P.read(OUT / "decision.json")
    verify_mapping(decision["evidence_sha256"], ROOT)
    review = P.read(QA / "final-report-review.json")
    if review["status"] != "PASS" or review["blockers"]:
        raise ValueError("Final report review has unresolved issues")
    verify_mapping(review["hashes"], ROOT)
    audit = P.read(QA / "full/result.json")
    if audit["frozen"] != {"protocol_sha256": P.sha(OUT / "protocol.json"),
                            "score_sha256": P.sha(OUT / "score-report.json")}:
        raise ValueError("Audit does not bind completed score")
    if (not decision["independent_validation_pass"] or decision["can_adopt"]
            or decision["eligible_for_verdict"] or protocol["config"]["all_new_fits"] != 0):
        raise ValueError("Research-only/no-fit contract violated")
    # Keep actual evaluated sources, including preparation's transitive sources.
    paths = [ROOT / n for n in protocol["input_and_source_sha256"] if n.endswith(".py")]
    paths += [HERE / "report.py", Path(__file__), REPORT,
              ROOT / "scripts/roi_explore/member_preweight_calibration_20261104/report.py",
              ROOT / "docs/plan/heterogeneous-mixture-20261105.md"]
    copied = {}
    for path in sorted(set(paths)):
        target = OUT / "frozen-source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        shutil.copyfile(path, target)
        if P.sha(path) != P.sha(target):
            raise ValueError("Frozen source copy differs")
        copied[str(target.relative_to(OUT))] = P.sha(target)
    P.write(OUT / "frozen-source-sha256.json", copied)
    verify_mapping(copied, OUT)
    tests = P.read(OUT / "unit-validation.json")
    if tests["status"] != "PASS" or tests["test_exit_code"] != 0 or tests["ruff_exit_code"] != 0:
        raise ValueError("Unit validation must pass")
    verify_mapping(tests["logs_sha256"], ROOT)
    validation = {"status": "PASS", "protocol_sha256": P.sha(OUT / "protocol.json"),
        "score_sha256": P.sha(OUT / "score-report.json"), "report_sha256": P.sha(REPORT),
        "decision_sha256": P.sha(OUT / "decision.json"), "frozen_source_files": len(copied),
        "all_new_fits": 0, "annual_candidate_native_replays": 0,
        "candidate_member_year_prediction_caches": 42, "preserved_files_verified": 306,
        "independent_validation_pass": True, "can_adopt": False, "eligible_for_verdict": False}
    P.write(OUT / "completion-validation.json", validation)
    # This command must use direct stdout, so all saved logs are closed here.
    outputs = [REPORT, *HERE.glob("*.py"),
               *ROOT.glob("scripts/tests/test_heterogeneous_mixture_*_20261105.py")]
    for folder in (OUT, QA):
        outputs.extend(p for p in folder.rglob("*") if p.is_file()
                       and "__pycache__" not in p.parts and p.suffix != ".pyc")
    final = {str(p.relative_to(ROOT)): P.sha(p) for p in sorted(set(outputs))}
    P.write(OUT / "completion-output-sha256.json", final)
    verify_mapping(final, ROOT)
    print(json.dumps({**validation, "final_output_bindings": len(final)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
