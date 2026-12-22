"""Finalize immutable TE experiment evidence; no fitting or prediction."""
from __future__ import annotations

from pathlib import Path
import shutil

import protocol as P

ROOT, OUT = P.ROOT, P.OUT
QA = ROOT / "artifacts/strict-past-te-independent-20261104"
REPORT = ROOT / "docs/research/strict-past-te-20261104.md"


def manifest(path, base, field=None):
    values = P.read(path)
    if field is not None:
        values = values[field]
    for name, expected in values.items():
        if P.sha(base / name) != expected:
            raise ValueError(f"Evidence changed: {name}")
    return len(values)


def main():
    frozen = P.verify(OUT)
    fits = P.read(OUT / "fit-complete.json")
    if (fits["status"] != "PASS" or fits["outer_jobs"] != 21 or fits["actual_booster_fits"] != 168
            or fits["new_isotonic_fits"] != 21 or len(fits["receipts"]) != 21):
        raise ValueError("Main fit counts differ")
    boosters = oof_rows = te_tables = 0
    for name, digest in fits["receipts"].items():
        path = OUT / name
        if P.sha(path) != digest:
            raise ValueError("Fit receipt changed")
        receipt = P.read(path)
        if (receipt["protocol_sha256"] != P.sha(OUT / "protocol.json") or receipt["te_policy"] != "candidate"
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
            if set(entry["te_audit"]) != {"jockey_id", "trainer_id"}:
                raise ValueError("A fit missed a training TE column")
            te_tables += len(entry["te_audit"])
            boosters += 1
        info = P.read(path.parent / "oof_info.json")
        if not info["sufficient"] or info["calibrator_degenerate"]:
            raise ValueError("OOF calibration insufficient")
        oof_rows += info["n_oof_rows"]
    if boosters != 168 or te_tables != 336 or oof_rows != 14357673:
        raise ValueError("Main population or material count differs")
    mix = P.read(OUT / "mixture-complete.json")
    if mix["status"] != "PASS" or mix["protocol_sha256"] != P.sha(OUT / "protocol.json"):
        raise ValueError("Mixture identity differs")
    for name, expected in mix["hashes"].items():
        if P.sha(OUT / name) != expected:
            raise ValueError("Mixture artifact changed")
    audit = P.read(QA / "full/result.json")
    if audit["status"] != "PASS" or audit["total_distinct_native_models"] != 204:
        raise ValueError("All204 native artifact checks must pass")
    checks = {"score": manifest(OUT / "score-output-sha256.json", OUT),
              "selfcheck": manifest(OUT / "selfcheck-output-sha256.json", ROOT),
              "selfcheck_evidence": manifest(OUT / "selfcheck-evidence-sha256.json", ROOT),
              "independent_outputs": manifest(QA / "full/output-sha256.json", QA / "full"),
              "independent_sources": manifest(QA / "full/oracle-source-sha256.json", QA),
              "audit_source_freeze": manifest(QA / "audit-source-freeze-v2.json", QA, field="sources"),
              "independent_supplement": manifest(QA / "full/supplemental-output-sha256.json", ROOT)}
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
        "successful_smoke_booster_fits": 6, "failed_initial_smoke_booster_fits": 2, "neutral_aa_booster_fits": 1,
        "successful_smoke_isotonic_fits": 3, "failed_initial_smoke_isotonic_fits": 1,
        "total_research_booster_fits": 177, "total_research_isotonic_fits": 25,
        "neutral_aa_resume_booster_fits": 0, "oof_rows_including_year_seed_reuse": oof_rows,
        "training_te_audit_tables": te_tables, "native_models_audited": 204, "independent": "PASS", "manifest_checks": checks,
        "source_copies": len(copied), "research_report_sha256": P.sha(REPORT), "decision_sha256": P.sha(OUT / "decision.json"),
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    P.write(OUT / "completion-validation.json", result)
    files = [OUT / "completion-validation.json", OUT / "frozen-source-sha256.json", REPORT,
             Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve()]
    files += [p for p in (OUT / "finalization-attempt01").rglob("*") if p.is_file()]
    P.write(OUT / "completion-output-sha256.json", {str(p.relative_to(ROOT)): P.sha(p) for p in files})
    print(P.canonical(result), flush=True)


if __name__ == "__main__":
    main()
