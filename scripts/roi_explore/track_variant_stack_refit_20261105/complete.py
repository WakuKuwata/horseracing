"""Close saved coefficient fits, independent recovery, metrics and publication."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/track-variant-stack-refit-20261105"
QA = ROOT / "artifacts/track-variant-stack-refit-independent-20261105"
REPORT = ROOT / "docs/research/track-variant-stack-refit-20261105.md"
spec = importlib.util.spec_from_file_location("vstack_completion_protocol", HERE / "protocol.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def verify(values, base=ROOT):
    for name, digest in values.items():
        path = (base / name).resolve()
        if not path.is_relative_to(ROOT) or P.sha(path) != digest:
            raise ValueError(f"Evidence changed: {path}")


def main():
    frozen = P.verify(OUT)
    verify(P.read(OUT / "prepare-output-sha256.json"), OUT)
    smoke = P.read(OUT / "smoke-report.json")
    if smoke["status"] != "PASS" or smoke["new_coefficient_fits"] != 5:
        raise ValueError("Five successful synthetic author fits required")
    verify(smoke["source_sha256"])
    verify(smoke["hashes"], OUT)
    fitted = P.read(OUT / "fit-complete.json")
    if fitted["status"] != "PASS" or fitted["new_coefficient_fits"] != 25 or len(fitted["receipts"]) != 25:
        raise ValueError("All25 main coefficient fits required")
    verify(fitted["hashes"], OUT)
    verify(fitted["receipts"], OUT)
    max_projected = 0.
    for name in fitted["receipts"]:
        r = P.read(OUT / name)
        # Author detail.status shadows its phase status; preserve the original receipt.
        if (type(r["status"]) is not int or r["status"] != 0 or r["success"] is not True
                or not r["fit_metadata"]["converged"] or r["new_coefficient_fits"] != 1
                or r["new_booster_fits"] or r["new_calibrator_fits"]
                or r["protocol_sha256"] != P.sha(OUT / "protocol.json")
                or r["prepared_input_sha256"] != P.sha(OUT / "prepared-input.parquet")):
            raise ValueError("Original coefficient receipt must prove optimizer success")
        verify(r["train_test_key_hashes"], OUT)
        max_projected = max(max_projected, max(abs(v) for v in r["projected_gradient"]))
    if max_projected > 2e-6 or P.read(OUT / "control-aa.json")["status"] != "PASS":
        raise ValueError("Main optimizer or original151 AA did not pass")
    verify(P.read(OUT / "score-output-sha256.json"), OUT)
    verify(P.read(QA / "source-sha256.json"))
    for manifest in QA.rglob("output-sha256.json"):
        verify(P.read(manifest))
    for manifest in QA.rglob("final-evidence-sha256.json"):
        verify(P.read(manifest))
    for stage in (QA / "preflight", QA / "full"):
        protocol = P.read(stage / "protocol.json")
        verify(protocol["source_sha256"])
        verify(protocol["input_sha256"])
        if P.read(stage / "result.json")["status"] != "PASS":
            raise ValueError("Independent audit must pass")
    full = P.read(QA / "full/result.json")
    if (full["frozen"]["protocol_sha256"] != P.sha(OUT / "protocol.json")
            or full["frozen"]["score_sha256"] != P.sha(OUT / "score-report.json")
            or full["independent_numerical_coefficient_fits"] != 25
            or full["synthetic_qa_coefficient_fits"] != 4 or full["new_booster_fits"] or full["new_isotonic_fits"]):
        raise ValueError("Independent result does not bind the finite study")
    audit_protocol = P.read(QA / "full/protocol.json")
    supplemental = QA / "receipt-status-recovery/full.py"
    if audit_protocol["source_sha256"].get(str(supplemental.relative_to(ROOT))) != P.sha(supplemental):
        raise ValueError("Actual supplemental audit method was not frozen for its execution")
    recovery = supplemental.parent
    verify(P.read(recovery / "source-sha256.json"))
    verify(P.read(recovery / "input-sha256.json"))
    certificate = P.read(recovery / "certificate.json")
    if (certificate["status"] != "PASS" or certificate["scientific_math_recipe_thresholds_and_fit_data_changed"]
            or certificate["main_protocol_sha256"] != P.sha(OUT / "protocol.json")
            or certificate["original_full_source_sha256"] != P.sha(QA / "full.py")
            or certificate["helper_source_sha256"] != P.sha(supplemental)
            or certificate["independent_historical_fits_in_failed_attempt"] != 0):
        raise ValueError("Limited schema recovery evidence does not match the executed method")
    expected = (QA / "full.py").read_text()
    for before, after in certificate["exact_text_replacements"]:
        if expected.count(before) != 1:
            raise ValueError("Recovery edit certificate is ambiguous")
        expected = expected.replace(before, after)
    if expected != supplemental.read_text():
        raise ValueError("Supplemental audit differs from its explicit limited changes")
    review = P.read(QA / "final-report-review.json")
    if review["status"] != "PASS" or review["blockers"]:
        raise ValueError("Report has unresolved review issues")
    verify(review["hashes"])
    verdict = P.read(OUT / "decision.json")
    verify(verdict["evidence_sha256"])
    if (not verdict["independent_validation_pass"] or verdict["can_adopt"] or verdict["eligible_for_verdict"]
            or verdict["total_numerical_coefficient_optimizations"] != 59 or verdict["extension_fits"] != 0):
        raise ValueError("Research scope or optimizer cost contract violated")
    unit = P.read(OUT / "unit-validation.json")
    if unit["status"] != "PASS" or unit["test_exit_code"] or unit["ruff_exit_code"] or unit["real_fit_count"]:
        raise ValueError("Author unit validation failed")
    verify(unit["logs_sha256"])
    # Preserve both original and supplemental methods, with their actual distinct paths.
    sources = [ROOT / n for n in frozen["input_and_source_sha256"] if n.endswith(".py")]
    sources += [p for p in QA.rglob("*.py") if "__pycache__" not in p.parts]
    sources += [Path(__file__), HERE / "report.py", REPORT,
                ROOT / "docs/plan/track-variant-stack-refit-20261105.md",
                ROOT / "scripts/roi_explore/member_preweight_calibration_20261104/report.py"]
    copied = {}
    for path in sorted(set(sources)):
        target = OUT / "frozen-source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            with path.open("rb") as src:
                shutil.copyfileobj(src, stream)
        if P.sha(path) != P.sha(target):
            raise ValueError("Source copy differs")
        copied[str(target.relative_to(OUT))] = P.sha(target)
    P.write(OUT / "frozen-source-sha256.json", copied)
    verify(copied, OUT)
    final = {"status": "PASS", "protocol_sha256": P.sha(OUT / "protocol.json"),
        "score_sha256": P.sha(OUT / "score-report.json"), "report_sha256": P.sha(REPORT),
        "decision_sha256": P.sha(OUT / "decision.json"), "main_coefficient_fits": 25,
        "synthetic_author_coefficient_fits": 5, "independent_coefficient_fits": 25,
        "synthetic_independent_coefficient_fits": 4, "total_coefficient_optimizations": 59,
        "new_booster_fits": 0, "new_isotonic_fits": 0, "extension_fits": 0,
        "source_copies": len(copied), "independent_validation_pass": True,
        "independent_completion_method": "single supplemental status-schema recovery; original frozen method unchanged",
        "author_receipt_status_semantics": "optimizer int0 and successTrue; top fit-complete PASS",
        "can_adopt": False, "eligible_for_verdict": False}
    P.write(OUT / "completion-validation.json", final)
    # Run directly through tool stdout: no open log may hash its own current bytes.
    outputs = [REPORT, *HERE.glob("*.py"), *ROOT.glob("scripts/tests/test_track_variant_stack_refit_*_20261105.py")]
    for folder in (OUT, QA):
        outputs += [p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    hashes = {str(p.relative_to(ROOT)): P.sha(p) for p in sorted(set(outputs))}
    P.write(OUT / "completion-output-sha256.json", hashes)
    verify(hashes)
    print(json.dumps({**final, "output_bindings": len(hashes)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
