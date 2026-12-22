"""Close audited evidence and copy sources. No training, scoring, or selection."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import protocol as P

ROOT, OUT, QA = P.ROOT, P.OUT, P.QA
REPORT = ROOT / "docs/research/actual3-speed-20261106.md"
sha, read, write = P.sha, P.read, P.write


def verify_manifest(path, base, field=None):
    values = read(path)
    if field is not None:
        values = values[field]
    P.F.verify_mapping(values, base)
    return len(values)


def main():
    frozen = P.verify(OUT)
    checks = {}
    for name in ("prepare-output-sha256.json", "long-output-sha256.json", "replay-output-sha256.json"):
        checks[name] = verify_manifest(OUT / name, OUT)
    checks["prepare-protocol"] = verify_manifest(OUT / "prepare-protocol.json", ROOT, "input_and_source_sha256")
    checks["unit-logs"] = verify_manifest(OUT / "unit-validation.json", ROOT, "logs_sha256")
    assert read(OUT / "unit-validation.json")["status"] == "PASS"
    for name in ("source-sha256.json", "preflight/output-sha256.json"):
        checks["QA/" + name] = verify_manifest(QA / name, ROOT)
    checks["QA/full/outputs"] = verify_manifest(QA / "full/output-sha256.json", QA / "full")
    checks["QA/full/sources"] = verify_manifest(QA / "full/audit-protocol.json", ROOT, "source_sha256")
    checks["QA/replay-annual-review/outputs"] = verify_manifest(QA / "replay-annual-review/output-sha256.json", ROOT)
    checks["QA/replay-annual-review/inputs"] = verify_manifest(QA / "replay-annual-review/protocol.json", ROOT, "source_and_input_sha256")
    assert read(QA / "preflight.json")["status"] == read(QA / "preflight/result.json")["status"] == "PASS"
    audit = read(QA / "full/result.json")
    assert audit["status"] == "PASS" and audit["new_fits"] == 0 and audit["native_long"]["native_models"] == 72
    assert audit["purchase_ledgers_verified"] == 18 and audit["race_and_day_ledgers_verified"] == 36
    annual = read(QA / "replay-annual-review/result.json")
    assert annual["status"] == "PASS" and annual["new_fits"] == annual["new_bootstrap_runs"] == 0
    assert annual["frozen"]["replay_sha256"] == sha(OUT / "replay-report.json")
    assert annual["frozen"]["independent_full_sha256"] == sha(QA / "full/result.json")
    for name, key in (("protocol.json", "protocol_sha256"), ("report.json", "report_sha256"), ("replay-report.json", "replay_sha256")):
        assert sha(OUT / name) == audit["frozen"][key]
    review = read(OUT / "report-review.json")
    assert review["status"] == "PASS" and review["report_sha256"] == sha(REPORT)
    checks["report-review"] = verify_manifest(OUT / "report-review.json", ROOT, "evidence_sha256")
    checks["decision"] = verify_manifest(OUT / "decision.json", ROOT, "evidence_sha256")
    decision = read(OUT / "decision.json")
    assert {k: v for k, v in decision.items() if k != "evidence_sha256"} == audit["decision"]
    assert decision["total_new_booster_fits"] == 26 and not decision["can_adopt"] and not decision["eligible_for_verdict"]
    fits = read(OUT / "fit-complete.json")
    assert fits["status"] == "PASS" and fits["new_fits"] == len(fits["receipts"]) == 24
    checks["fit-receipts"] = verify_manifest(OUT / "fit-complete.json", OUT, "receipts")
    for name in fits["receipts"]:
        receipt = OUT / name
        value = read(receipt)
        assert not value["smoke"] and value["rounds"] == 300 and value["roundtrip_raw_bit_equal"]
        assert value["protocol_sha256"] == sha(OUT / "protocol.json")
        verify_manifest(receipt, receipt.parent, "hashes")
    smoke, neutral = (read(OUT / n) for n in ("smoke-report.json", "neutral-aa-report.json"))
    assert smoke["status"] == neutral["status"] == "PASS"
    assert smoke["new_booster_fits"] == 1 and smoke["rounds"] == 3 and len(smoke["fits"]) == 1
    assert neutral["new_booster_fits"] == 1 and neutral["rounds"] == 300
    assert neutral["native_model_byte_equal"] and neutral["all_target_raw_and_p_bit_equal"]
    checks["neutral-artifacts"] = verify_manifest(OUT / "neutral-aa-report.json", ROOT, "artifacts_sha256")
    smoke_receipts = list((OUT / "smoke").rglob("receipt.json"))
    assert len(smoke_receipts) == 1
    assert read(smoke_receipts[0])["smoke"] and read(smoke_receipts[0])["rounds"] == 3
    verify_manifest(smoke_receipts[0], smoke_receipts[0].parent, "hashes")
    unit = ROOT / "artifacts/actual3-speed-feature-unit-20261106"
    runner = ROOT / "artifacts/actual3-speed-runner-unit-20261106"
    checks["feature-unit-evidence"] = verify_manifest(unit / "evidence-sha256.json", ROOT)
    archive_manifest = unit / "attempt01/output-sha256.json"
    archive_map = read(archive_manifest)
    self_key = str(archive_manifest.relative_to(ROOT))
    assert archive_map[self_key] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    nonself = {n: h for n, h in archive_map.items() if n != self_key}
    assert len(nonself) == 7
    P.F.verify_mapping(nonself)
    assert read(unit / "evidence-sha256.json")[self_key] == sha(archive_manifest)
    assert frozen["input_and_source_sha256"][self_key] == sha(archive_manifest)
    checks["feature-unit-attempt01-nonself"] = len(nonself)
    supplement = QA / "unit-archive-manifest-review"
    assert read(supplement / "result.json")["status"] == "PASS"
    checks["unit-archive-supplement-outputs"] = verify_manifest(supplement / "output-sha256.json", ROOT)
    checks["unit-archive-supplement-inputs"] = verify_manifest(supplement / "protocol.json", ROOT, "source_and_input_sha256")
    assert read(unit / "attempt02.json")["status"] == read(runner / "result.json")["status"] == "PASS"
    checks["runner-unit-sources"] = verify_manifest(runner / "result.json", ROOT, "source_sha256")
    assert read(runner / "result.json")["closed_log_sha256"] == sha(runner / "tests.log")
    diagnostic = QA / "recent3-comparison-review"
    checks["recent3-diagnostic-outputs"] = verify_manifest(diagnostic / "output-sha256.json", ROOT)
    checks["recent3-diagnostic-inputs"] = verify_manifest(diagnostic / "protocol.json", ROOT, "source_and_input_sha256")
    diag = read(diagnostic / "result.json")
    assert diag["status"] == "PASS" and diag["new_fits"] == diag["new_feature_calculations"] == 0
    assert diag["frozen"]["input_summary_sha256"] == sha(OUT / "input-summary.json")
    assert diag["frozen"]["independent_preflight_sha256"] == sha(QA / "preflight/result.json")
    assert read(OUT / "prepare-execution.json")["invocations"] == 1
    old_bodies = 0
    for arm in ("control", "static"):
        for year in P.T.YEARS:
            for seed in P.T.SEEDS:
                folder = P.T.member_dir(arm, seed, year)
                verify_manifest(folder / "receipt.json", folder, "hashes")
                old_bodies += 1
    assert old_bodies == 48
    paths = {ROOT / n for n in frozen["input_and_source_sha256"]
             if Path(n).suffix in (".py", ".md") and "/.venv/" not in n}
    paths.update(Path(__file__).resolve().parent.glob("*.py"))
    paths.update(p for p in QA.rglob("*.py") if "__pycache__" not in p.parts)
    paths.add(REPORT)
    target = OUT / "frozen-source"
    target.mkdir(exist_ok=False)
    copies = {}
    for path in sorted(paths):
        copy = target / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)
        assert sha(copy) == sha(path)
        copies[str(copy.relative_to(OUT))] = sha(copy)
    write(OUT / "frozen-source-sha256.json", copies)
    result = {"status": "PASS", "protocol_sha256": sha(OUT / "protocol.json"),
        "protocol_bindings": len(frozen["input_and_source_sha256"]), "manifest_checks": checks,
        "source_copies": len(copies), "main_new_booster_fits": 24, "smoke_fits": 1,
        "neutral_aa_fits": 1, "total_new_booster_fits": 26, "feature_unit_fixture_retry": 1,
        "new_calibrator_fits": 0, "saved_control_bodies": 48, "native_bodies_audited": 72,
        "independent_preflight": "PASS", "independent_full": "PASS", "report_review": "PASS",
        "report_sha256": sha(REPORT), "decision_sha256": sha(OUT / "decision.json"),
        "metadata_exceptions": [{"manifest": self_key, "self_entry_valid": False,
            "invalid_expected_empty_sha256": archive_map[self_key], "preserved_manifest_sha256": sha(archive_manifest),
            "nonself_entries_verified": len(nonself), "outer_and_main_bind_actual_manifest": True,
            "independent_supplement_sha256": sha(supplement / "result.json")}],
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    write(OUT / "completion-validation.json", result)
    # Direct stdout only: every included execution log has already closed.
    files = {p for folder in (OUT, QA, unit, runner) for p in folder.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    files.update(paths)
    manifest_path = OUT / "completion-output-sha256.json"
    assert manifest_path not in files
    write(manifest_path, {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)})
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
