"""Final immutable evidence checks and source copies; zero learning or prediction."""
from __future__ import annotations

from pathlib import Path
import shutil

import protocol as P

ROOT, OUT = P.ROOT, P.OUT
QA = ROOT / "artifacts/member-preweight-calibration-independent-20261104"
REPORT = ROOT / "docs/research/member-preweight-calibration-20261104.md"


def manifest(path, base):
    value = P.read(path)
    for name, expected in value.items():
        if P.sha(base / name) != expected:
            raise ValueError(f"Output/source changed: {name}")
    return len(value)


def main():
    document = P.verify(OUT)
    oof = P.read(OUT / "oof-complete.json")
    if (oof["status"] != "PASS" or oof["additional_booster_fits"] != 0 or oof["new_isotonic_fits"] != 21
            or oof["aa_isotonic_refits"] != 21 or len(oof["receipts"]) != 21):
        raise ValueError("Calibration run count differs")
    rows = 0
    for name, digest in oof["receipts"].items():
        receipt_path = OUT / name
        if P.sha(receipt_path) != digest:
            raise ValueError("OOF receipt changed")
        receipt = P.read(receipt_path)
        if receipt["protocol_sha256"] != P.sha(OUT / "protocol.json") or receipt["new_booster_fits"]:
            raise ValueError("Calibration receipt has changed scope")
        for leaf, expected in receipt["hashes"].items():
            if P.sha(receipt_path.parent / leaf) != expected:
                raise ValueError("Calibration/OOF artifact changed")
        rows += receipt["original_full_oof"]["n_oof_rows"]
    if rows != 14357673:
        raise ValueError("OOF count differs from original21 control receipts")
    mixed = P.read(OUT / "mixture-complete.json")
    for name, expected in mixed["hashes"].items():
        if P.sha(OUT / name) != expected:
            raise ValueError("Mixture evidence changed")
    checks = {"score": manifest(OUT / "score-output-sha256.json", OUT),
              "selfcheck": manifest(OUT / "selfcheck-output-sha256.json", ROOT),
              "selfcheck_evidence": manifest(OUT / "selfcheck-evidence-sha256.json", ROOT),
              "independent_outputs": manifest(QA / "full/output-sha256.json", QA / "full"),
              "independent_sources": manifest(QA / "full/oracle-source-sha256.json", QA),
              "audit_source_freeze": manifest(QA / "audit-source-freeze.json", QA),
              "independent_supplement": manifest(QA / "full/supplemental-output-sha256.json", ROOT)}
    audit, selfcheck = P.read(QA / "full/result.json"), P.read(OUT / "selfcheck-report.json")
    if audit["status"] != "PASS" or selfcheck["status"] != "PASS" or audit["total_distinct_native_models"] != 183:
        raise ValueError("Full183-body independent validation must pass")
    if P.read(QA / "full/supplemental-validation.json")["status"] != "PASS":
        raise ValueError("Independent final decision parity must pass")
    for name, expected in P.read(QA / "full/audit-protocol.json")["source_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Independent transitive source changed")
    decision = P.read(OUT / "decision.json")
    for name, expected in decision["evidence_sha256"].items():
        if P.sha(ROOT / name) != expected:
            raise ValueError("Final decision evidence changed")
    copied = {}
    dest = OUT / "frozen-source"
    dest.mkdir(exist_ok=False)
    sources = {name: value for name, value in document["input_and_source_sha256"].items()
               if Path(name).suffix in (".py", ".md") and "/.venv/" not in name}
    for name, digest in P.read(QA / "full/audit-protocol.json")["source_sha256"].items():
        sources[name] = digest
    for name, digest in P.read(QA / "full/supplemental-output-sha256.json").items():
        if Path(name).suffix == ".py":
            sources[name] = digest
    for path in (Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve(), Path(__file__).with_name("selfcheck.py").resolve()):
        sources[str(path.relative_to(ROOT))] = P.sha(path)
    for name, digest in sources.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
        if P.sha(path) != digest:
            raise ValueError("Frozen source copy differs")
        copied[str(path.relative_to(OUT))] = digest
    P.write(OUT / "frozen-source-sha256.json", copied)
    result = {"status": "PASS", "protocol_sha256": P.sha(OUT / "protocol.json"), "bindings": len(document["input_and_source_sha256"]),
        "additional_booster_fits": 0, "new_isotonic_fits": 21, "aa_isotonic_refits": 21,
        "oof_rows_including_year_seed_reuse": rows, "distinct_native_bodies_audited": 183,
        "selfcheck": "PASS", "independent": "PASS", "manifest_checks": checks,
        "source_copies": len(copied), "research_report_sha256": P.sha(REPORT), "decision_sha256": P.sha(OUT / "decision.json"),
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    P.write(OUT / "completion-validation.json", result)
    files = [OUT / "completion-validation.json", OUT / "frozen-source-sha256.json", REPORT,
             Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve()]
    P.write(OUT / "completion-output-sha256.json", {str(p.relative_to(ROOT)): P.sha(p) for p in files})
    print(P.F.canonical(result), flush=True)


if __name__ == "__main__":
    main()
