"""Close audited quarterly evidence and copy sources; no fit, score or selection."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import protocol as P

ROOT, OUT, QA = P.ROOT, P.OUT, P.QA
REPORT = ROOT / "docs/research/quarterly-refresh-20261106.md"
sha, read, write = P.sha, P.read, P.write


def verify_manifest(path, base=ROOT, field=None):
    values = read(path)
    if field is not None:
        values = values[field]
    P.F.verify_mapping(values, base)
    return len(values)


def main():
    frozen = P.verify(OUT)
    checks = {}
    for name in ("prepare-output-sha256.json", "long-output-sha256.json", "replay-output-sha256.json", "prepare-source-sha256.json"):
        checks[name] = verify_manifest(OUT / name, OUT)
    checks["prepare-protocol"] = verify_manifest(OUT / "prepare-protocol.json", field="input_and_source_sha256")
    unit_validation = read(OUT / "unit-validation.json")
    assert unit_validation["status"] == "PASS" and unit_validation["test_exit_code"] == unit_validation["ruff_exit_code"] == 0
    checks["unit-logs"] = verify_manifest(OUT / "unit-validation.json", field="logs_sha256")
    for name in ("source-sha256.json", "preflight/output-sha256.json", "full/output-sha256.json", "replay-annual-review/output-sha256.json"):
        checks["QA/" + name] = verify_manifest(QA / name)
    for phase in ("preflight", "full", "replay-annual-review"):
        checks["QA/" + phase + "/inputs"] = verify_manifest(QA / phase / "protocol.json", field="source_and_input_sha256")
    assert read(QA / "preflight.json")["status"] == read(QA / "preflight/result.json")["status"] == "PASS"
    audit = read(QA / "full/result.json")
    assert audit["status"] == "PASS" and audit["new_fits"] == 0
    assert audit["native_long"]["native_models"] == 114
    assert audit["native_unique_bodies"] == 117
    assert audit["native_long"]["saved_raw_models"] == 90
    assert audit["purchase_ledgers_verified"] == 18 and audit["race_and_day_ledgers_verified"] == 36
    annual = read(QA / "replay-annual-review/result.json")
    assert annual["status"] == "PASS" and annual["new_fits"] == annual["new_bootstrap_runs"] == 0
    assert annual["frozen"]["replay_sha256"] == sha(OUT / "replay-report.json")
    assert annual["frozen"]["independent_full_sha256"] == sha(QA / "full/result.json")
    for name, key in (("protocol.json", "protocol_sha256"), ("report.json", "report_sha256"), ("replay-report.json", "replay_sha256")):
        assert sha(OUT / name) == audit["frozen"][key]
    review = read(OUT / "report-review.json")
    assert review["status"] == "PASS" and review["report_sha256"] == sha(REPORT)
    checks["report-review"] = verify_manifest(OUT / "report-review.json", field="evidence_sha256")
    checks["decision"] = verify_manifest(OUT / "decision.json", field="evidence_sha256")
    decision = read(OUT / "decision.json")
    assert {k: v for k, v in decision.items() if k != "evidence_sha256"} == audit["decision"]
    assert decision["main_booster_fits"] == 66 and decision["fixed_replay_booster_fits"] == 3
    assert decision["total_new_booster_fits"] == 71 and not decision["can_adopt"] and not decision["eligible_for_verdict"]
    fits = P.T.require_complete(OUT)
    assert fits["status"] == "PASS" and fits["new_fits"] == len(fits["receipts"]) == 69
    checks["fit-receipts"] = verify_manifest(OUT / "fit-complete.json", OUT, "receipts")
    roles = {"main": 0, "replay": 0}
    for name in fits["receipts"]:
        receipt = OUT / name
        value = read(receipt)
        assert not value["smoke"] and value["rounds"] == 300 and value["roundtrip_raw_bit_equal"]
        assert value["protocol_sha256"] == sha(OUT / "protocol.json")
        assert value["cutoff"] in P.T.CUTOFFS
        role = "replay" if value["cutoff"] == P.T.REPLAY_CUTOFF else "main"
        assert value["role"] == role
        assert set(value["targets"]) == ({"judged389", "nearpost21"} if role == "replay" else {"main"})
        roles[role] += 1
        verify_manifest(receipt, receipt.parent, "hashes")
    assert roles == {"main": 66, "replay": 3}
    smoke, neutral = (read(OUT / n) for n in ("smoke-report.json", "neutral-aa-report.json"))
    assert smoke["status"] == neutral["status"] == "PASS"
    assert smoke["new_booster_fits"] == 1 and smoke["rounds"] == 3 and len(smoke["fits"]) == 1
    assert neutral["new_booster_fits"] == 1 and neutral["rounds"] == 300
    assert neutral["native_model_byte_equal"] and neutral["all_target_raw_and_p_bit_equal"]
    checks["neutral-artifacts"] = verify_manifest(OUT / "neutral-aa-report.json", field="artifacts_sha256")
    smoke_receipts = list((OUT / "smoke").rglob("receipt.json"))
    assert len(smoke_receipts) == 1
    assert read(smoke_receipts[0])["smoke"] and read(smoke_receipts[0])["rounds"] == 3
    verify_manifest(smoke_receipts[0], smoke_receipts[0].parent, "hashes")
    unit_dirs = [ROOT / f"artifacts/quarterly-refresh-{name}-unit-20261106" for name in ("materials", "runner")]
    for folder in unit_dirs:
        value = read(folder / "result.json")
        assert value["status"] == "PASS" and value["test_exit_code"] == value["ruff_exit_code"] == 0
        checks[folder.name + "/logs"] = verify_manifest(folder / "result.json", field="logs_sha256")
        manifest = folder / ("retry01-output-sha256.json" if value.get("limited_retry") else "output-sha256.json")
        checks[folder.name + "/outputs"] = verify_manifest(manifest)
        scope = read(folder / "source-scope.json")
        assert scope["status"] == "PASS"
        excluded = scope["excluded_unimported_auxiliary_sha256"]
        allowed_auxiliary = {str((P.T.HERE / f"{name}.py").relative_to(ROOT)) for name in ("complete", "report")}
        assert set(excluded) <= allowed_auxiliary
        expected_core = {str((P.T.HERE / f"{name}.py").relative_to(ROOT)) for name in P.CORE}
        expected_tests = {str((ROOT / f"scripts/tests/test_quarterly_refresh_{name}_20261106.py").relative_to(ROOT))
                          for name in (("materials", "prepare") if "materials-unit" in folder.name else ("run", "replay", "metrics", "decide"))}
        numerical = {k: v for k, v in value["source_sha256"].items() if k not in excluded}
        assert set(numerical) == expected_core | expected_tests
        assert numerical == scope["verified_imported_source_sha256"]
        P.F.verify_mapping(numerical)
        for name, digest in excluded.items():
            assert value["source_sha256"][name] == digest
            assert sha(folder / "historical-auxiliary" / Path(name).name) == digest
        checks[folder.name + "/sources"] = len(numerical)
        if (folder / "evidence-sha256.json").exists():
            checks[folder.name + "/evidence"] = verify_manifest(folder / "evidence-sha256.json")
            assert str((folder / "evidence-sha256.json").relative_to(ROOT)) not in read(folder / "evidence-sha256.json")
    assert read(OUT / "prepare-execution.json")["prepare_invocations"] == 1
    proof = read(OUT / "annual-reuse-proof.json")
    assert proof["status"] == "PASS" and proof["reused_V_annual_bodies"] == 24 and proof["q1_new_fits"] == 0
    assert len(proof["matched_annual_receipt_sha256"]) == 48
    checks["matched-annual-receipts"] = len(proof["matched_annual_receipt_sha256"])
    P.F.verify_mapping(proof["matched_annual_receipt_sha256"])
    old_bodies = 0
    for arm in ("control", "static"):
        for year in P.T.YEARS:
            for seed in P.T.SEEDS:
                folder = P.T.old_member_dir(arm, seed, year)
                verify_manifest(folder / "receipt.json", folder, "hashes")
                old_bodies += 1
    assert old_bodies == 48
    paths = {ROOT / n for n in frozen["input_and_source_sha256"]
             if Path(n).suffix in (".py", ".md") and "/.venv/" not in n}
    paths.update(Path(__file__).resolve().parent.glob("*.py"))
    paths.update(p for p in QA.rglob("*.py") if "__pycache__" not in p.parts)
    paths.update(p for p in P.QA_SOURCE.rglob("*.py") if "__pycache__" not in p.parts)
    paths.update(P.QA_SOURCE.rglob("*.txt"))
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
        "source_copies": len(copies), "main_new_booster_fits": 66, "fixed_replay_booster_fits": 3,
        "smoke_fits": 1, "neutral_aa_fits": 1, "total_new_booster_fits": 71, "preparation_invocations": 1,
        "new_calibrator_fits": 0, "saved_control_bodies": 48, "native_long_bodies_audited": 114,
        "native_bodies_audited": 117, "saved_long_raw_bodies_audited": 90,
        "independent_preflight": "PASS", "independent_full": "PASS", "report_review": "PASS",
        "report_sha256": sha(REPORT), "decision_sha256": sha(OUT / "decision.json"),
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    write(OUT / "completion-validation.json", result)
    # Direct stdout only: every included execution log has already closed.
    files = {p for folder in (OUT, QA, *unit_dirs) for p in folder.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    files.update(paths)
    manifest_path = OUT / "completion-output-sha256.json"
    assert manifest_path not in files
    write(manifest_path, {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)})
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
