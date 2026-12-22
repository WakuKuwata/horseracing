"""Close audited fixed-family evidence. No fit, score or candidate selection."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import materials as M
import protocol as P

ROOT, OUT, QA = P.ROOT, P.OUT, P.QA
REPORT = ROOT / "docs/research/catboost-family-20261107.md"
sha, read, write = M.sha, M.read, M.write


def verify_manifest(path, base=ROOT, field=None):
    mapping = read(path)
    if field is not None:
        mapping = mapping[field]
    M.verify_mapping(mapping, base)
    return len(mapping)


def verify_compatibility():
    """Check the supplemental certificate without changing any native prediction."""
    folder = OUT / "compatibility"
    protocol_path = folder / "compatibility-protocol.json"
    doc = read(protocol_path)
    assert sha(protocol_path) == read(folder / "compatibility-protocol-sha256.json")["sha256"]
    assert doc["main_protocol_sha256"] == sha(OUT / "protocol.json")
    assert doc["new_fits"] == doc["new_predictions"] == 0
    assert not doc["original_core_changed"] and not doc["training_recipe_changed"] and not doc["purchase_policy_changed"]
    assert set(doc["rule"]["allowlist"]) == {"bayesian_matrix_reg", "learning_rate", "rsm", "subsample"}
    assert doc["rule"]["policy_changes"] == 0
    M.verify_mapping(doc["source_and_input_sha256"])
    compatibility_plan = ROOT / "docs/plan/catboost-family-compatibility-20261107.md"
    assert str(compatibility_plan.relative_to(ROOT)) in doc["source_and_input_sha256"]
    compat_unit = ROOT / "artifacts/catboost-family-compat-unit-20261107"
    unit = read(compat_unit / "result.json")
    assert unit["status"] == "PASS" and unit["test_exit_code"] == unit["ruff_exit_code"] == 0
    checks = {"protocol-bindings": len(doc["source_and_input_sha256"]),
              "audit-outputs": verify_manifest(folder / "output-sha256.json"),
              "compat-unit-logs": verify_manifest(compat_unit / "result.json", field="logs_sha256"),
              "compat-unit-sources": verify_manifest(compat_unit / "result.json", field="source_sha256")}
    audit = read(folder / "model-audit.json")
    assert audit["status"] == "PASS" and audit["models_audited"] == len(audit["models"]) == 27
    assert set(audit["models"]) == set(doc["model_folders"])
    assert audit["compatibility_protocol_sha256"] == sha(protocol_path)
    assert audit["new_fits"] == audit["new_predictions"] == audit["original_model_or_core_changes"] == audit["gate_changes"] == 0
    for source, record in audit["models"].items():
        assert record["status"] == "PASS" and record["native_predictive_payload_exact"]
        M.verify_mapping(record["original_artifacts_sha256"], ROOT / source)
        assert sha(ROOT / record["reloaded_json"]) == record["reloaded_json_sha256"]
        original = P.T.model_payload(read(ROOT / source / "model.json"))
        reloaded = P.T.model_payload(read(ROOT / record["reloaded_json"]))
        assert M.canonical(original) == M.canonical(reloaded)
        assert P.T.hashlib.sha256(M.canonical(original).encode()).hexdigest() == record["predictive_payload_sha256"]
        assert set(record["metadata_differences"]) <= set(doc["rule"]["allowlist"])
        for difference in record["metadata_differences"].values():
            assert difference["exact_10_significant_digit_equivalence"] and difference["float32_bits_equal"]
    recovery = read(folder / "recovery-receipt.json")
    assert recovery["status"] == "PASS" and recovery["recovery_attempt"] == 1
    assert recovery["main_protocol_sha256"] == sha(OUT / "protocol.json")
    assert recovery["compatibility_protocol_sha256"] == sha(protocol_path)
    assert recovery["native_payload_audit_sha256"] == sha(folder / "model-audit.json")
    assert recovery["replay_report_sha256"] == sha(OUT / "replay-report.json")
    assert recovery["replay_output_manifest_sha256"] == sha(OUT / "replay-output-sha256.json")
    assert recovery["new_fits"] == recovery["model_or_policy_changes"] == recovery["original_core_changes"] == 0
    assert recovery["metadata_equivalence_only"]
    failed = read(OUT / "replay-execution.json")
    assert failed["status"] == "FAIL" and failed["exit_code"] == 1
    M.verify_mapping(failed["closed_log_sha256"])
    retry_path = OUT / "replay-retry01-execution.json"
    retry = read(retry_path)
    assert retry["status"] == "PASS" and retry["exit_code"] == 0
    assert set(retry["closed_log_sha256"]) == {str((OUT / "replay-retry01-execution.log").relative_to(ROOT))}
    M.verify_mapping(retry["closed_log_sha256"])
    archive_dir = OUT / "failed-replay-attempt01"
    archived = read(OUT / "failed-cache-archive.json")
    assert M.canonical(archived) == M.canonical(read(archive_dir / "archive-manifest.json"))
    assert archived["status"] == "PASS" and archived["cache_files"] == len(archived["records"]) == 3
    assert archived["main_protocol_sha256"] == sha(OUT / "protocol.json")
    assert archived["no_model_or_core_changes"]
    assert archived["first_failed_log_sha256"] == sha(OUT / "replay-execution.log") == sha(archive_dir / "replay-execution.log")
    assert sha(archive_dir / "replay-execution.json") == sha(OUT / "replay-execution.json")
    M.verify_mapping(archived["original_core_sha256"])
    assert set(archived["original_core_sha256"]) == {str((P.HERE / f"{name}.py").relative_to(ROOT)) for name in P.CORE}
    for original, digest in archived["original_core_sha256"].items():
        assert sha(archive_dir / "source" / Path(original).name) == digest
    expected_cache_paths = {str((OUT / f"replay-predictions/judged389/baseline/seed_{seed:02}.parquet").relative_to(ROOT)) for seed in M.SEEDS}
    assert {record["original_path"] for record in archived["records"]} == expected_cache_paths
    for record in archived["records"]:
        path = ROOT / record["archive_path"]
        assert path.is_relative_to(archive_dir) and sha(path) == record["sha256"]
    checks["replay-retry-closed-logs"] = len(retry["closed_log_sha256"])
    checks["archived-baseline-caches"] = 3
    parity = read(OUT / "failed-cache-parity.json")
    assert parity["status"] == "PASS" and parity["files_checked"] == len(parity["records"]) == 3
    assert parity["new_fits"] == parity["native_predictions"] == 0
    assert {record["new"] for record in parity["records"]} == expected_cache_paths
    M.verify_mapping(parity["evidence_sha256"])
    for record in parity["records"]:
        assert record["byte_equal"] and record["all_columns_exact"]
        assert sha(ROOT / record["old"]) == sha(ROOT / record["new"])
    checks["archived-vs-retried-cache-parity"] = 3
    restoration = read(QA / "aux/source-restoration.json")
    assert restoration["status"] == "PASS" and not restoration["unused_draft_applied_to_real_pipeline"]
    assert restoration["new_fits"] == restoration["new_native_predictions"] == restoration["real_QA_compatibility_execution_attempts"] == restoration["scientific_core_changes"] == 0
    assert restoration["frozen_source_sha256"] == restoration["restored_source_sha256"] == sha(ROOT / restoration["bound_source"])
    assert sha(ROOT / restoration["restoration_snapshot"]) == restoration["frozen_source_sha256"]
    assert sha(ROOT / restoration["unused_draft"]) == restoration["unused_draft_sha256"]
    assert doc["source_and_input_sha256"][restoration["bound_source"]] == restoration["frozen_source_sha256"]
    for name in ("compatibility-selftest", "compatibility-selftest-v2"):
        checks[name + "/outputs"] = verify_manifest(QA / name / "output-sha256.json")
        execution = read(QA / name / "execution.json")
        assert execution["exit_code"] == execution["new_fits"] == execution["new_predictions"] == 0
        assert execution["source_sha256"] == sha(QA / name / "source.py")
        assert execution["closed_log_sha256"] == sha(QA / name / "run.log")
    qa_protocol_path = QA / "full-compat-protocol.json"
    qa_protocol = read(qa_protocol_path)
    assert sha(qa_protocol_path) == read(QA / "full-compat-protocol-sha256.json")["sha256"]
    assert qa_protocol["original_main_protocol_sha256"] == sha(OUT / "protocol.json")
    assert qa_protocol["original_full_source_sha256"] == sha(P.QA_SOURCE / "full.py")
    assert qa_protocol["AST_assertions_changed"] == 1 and qa_protocol["numerical_functions_changed"] == 0
    assert qa_protocol["native_parameter_fits"] == qa_protocol["policy_threshold_changes"] == 0
    assert qa_protocol["calibration_changes"] == qa_protocol["CI_or_gate_changes"] == 0
    assert set(qa_protocol["allowed_fields"]) == set(doc["rule"]["allowlist"])
    M.verify_mapping(qa_protocol["source_and_input_sha256"])
    qa_prepare = QA / "compatibility-preparation"
    checks["independent-protocol-bindings"] = len(qa_protocol["source_and_input_sha256"])
    checks["independent-payload-outputs"] = verify_manifest(qa_prepare / "output-sha256.json")
    checks["independent-payload-inputs"] = verify_manifest(qa_prepare / "protocol.json", field="source_and_input_sha256")
    qa_proof = read(qa_prepare / "result.json")
    assert qa_proof["status"] == "PASS" and qa_proof["models_checked"] == len(qa_proof["members"]) == 27
    assert qa_protocol["metadata_preparation_sha256"] == sha(qa_prepare / "result.json")
    assert qa_proof["new_fits"] == qa_proof["new_predictions"] == 0
    assert qa_proof["predictive_parameter_changes"] == qa_proof["model_file_changes"] == 0
    for relative, record in qa_proof["members"].items():
        assert record["predictive_payload_exact"]
        source = OUT / relative
        assert sha(source / "model.cbm") == record["model_sha256"]
        assert sha(source / "model.json") == record["saved_json_sha256"]
        assert sha(ROOT / record["loaded_json"]) == record["loaded_json_sha256"]
        assert M.canonical(P.T.model_payload(read(source / "model.json"))) == M.canonical(P.T.model_payload(read(ROOT / record["loaded_json"])))
    return checks


def main():
    frozen = P.verify(OUT)
    checks = {"compatibility": verify_compatibility()}
    for name in ("prepare-output-sha256.json", "long-output-sha256.json", "replay-output-sha256.json", "prepare-source-sha256.json"):
        checks[name] = verify_manifest(OUT / name, OUT)
    checks["prepare-protocol"] = verify_manifest(OUT / "prepare-protocol.json", field="input_and_source_sha256")
    checks["runtime-site"] = verify_manifest(M.RUNTIME / "site-sha256.json")
    runtime_record = read(M.RUNTIME / "runtime.json")
    install = read(M.RUNTIME / "install-catboost.json")
    assert runtime_record["status"] == "PASS" and runtime_record["base_distributions_unchanged"]
    assert runtime_record["native_fits"] == 0 and runtime_record["native_sha256"] == M.CB_NATIVE_SHA
    assert install["exit_code"] == 0 and install["log_sha256"] == sha(M.RUNTIME / "install-catboost.log")
    assert M.base_distributions_unchanged()
    M.assert_native()
    checks["unit-logs"] = verify_manifest(OUT / "unit-validation.json", field="logs_sha256")
    unit_value = read(OUT / "unit-validation.json")
    assert unit_value["status"] == "PASS" and unit_value["test_exit_code"] == unit_value["ruff_exit_code"] == 0
    for name in ("source-sha256.json", "preflight/output-sha256.json", "full/output-sha256.json", "replay-annual-review/output-sha256.json"):
        checks["QA/" + name] = verify_manifest(QA / name)
    for phase in ("preflight", "full", "replay-annual-review"):
        checks["QA/" + phase + "/inputs"] = verify_manifest(QA / phase / "protocol.json", field="source_and_input_sha256")
    assert read(QA / "preflight.json")["status"] == read(QA / "preflight/result.json")["status"] == "PASS"
    audit = read(QA / "full/result.json")
    assert audit["status"] == "PASS" and audit["new_fits"] == 0
    assert audit["native_long"]["native_models"] == audit["native_long"]["saved_raw_models"] == 48
    assert audit["purchase_ledgers_verified"] == 18 and audit["race_and_day_ledgers_verified"] == 36
    metadata = audit["metadata_compatibility"]
    assert metadata["status"] == "PASS" and metadata["models_checked"] == 27
    assert metadata["protocol_sha256"] == sha(QA / "full-compat-protocol.json")
    assert metadata["metadata_preparation_sha256"] == sha(QA / "compatibility-preparation/result.json")
    assert metadata["AST_assertions_changed"] == 1 and metadata["numerical_functions_changed"] == metadata["new_fits"] == metadata["predictive_parameter_changes"] == 0
    assert metadata["frozen_core_source_unchanged"]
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
    assert decision["total_new_booster_fits"] == 27 and not decision["can_adopt"] and not decision["eligible_for_verdict"]
    assert set(decision["candidates"]) == {"catboost_minus_baseline", "hybrid_minus_baseline"}
    assert decision["eligible_any"] == any(v["followup_eligible"] for v in decision["candidates"].values())
    assert decision["support_any"] == any(v["joint_accuracy_roi_supported"] for v in decision["candidates"].values())
    assert decision["main_booster_fits"] == 24 and decision["smoke_booster_fits"] == 1
    assert decision["repeat_aa_booster_fits"] == 2 and decision["new_lightgbm_fits"] == decision["new_calibrator_fits"] == 0
    fits = read(OUT / "fit-complete.json")
    expected = {f"fits/year_{year}/catboost/seed_{seed:02}/receipt.json" for year in M.YEARS for seed in M.SEEDS}
    assert fits["status"] == "PASS" and fits["new_fits"] == len(fits["receipts"]) == 24
    assert set(fits["receipts"]) == expected
    checks["fit-receipts"] = verify_manifest(OUT / "fit-complete.json", OUT, "receipts")
    for name in fits["receipts"]:
        path = OUT / name
        receipt = read(path)
        assert not receipt["smoke"] and receipt["rounds"] == 300 and receipt["roundtrip_raw_bit_equal"]
        assert receipt["protocol_sha256"] == sha(OUT / "protocol.json")
        assert receipt["roundtrip_p_bit_equal"] and receipt["native_probability_max_abs_difference"] <= 1e-14
        assert receipt["no_ctr_audit"]["no_target_ctr"] and receipt["no_ctr_audit"]["tree_count"] == 300
        assert set(receipt["no_ctr_audit"]["split_types"]) <= {"FloatFeature", "OneHotFeature"}
        verify_manifest(path, path.parent, "hashes")
    smoke, aa = (read(OUT / name) for name in ("smoke-report.json", "repeat-aa-report.json"))
    assert smoke["status"] == aa["status"] == "PASS"
    assert smoke["new_booster_fits"] == 1 and smoke["rounds"] == 3 and len(smoke["fits"]) == 1
    assert aa["new_booster_fits"] == 2 and aa["rounds"] == 300
    assert aa["predictive_payload_equal"] and aa["all_target_raw_and_p_bit_equal"]
    checks["repeat-aa-artifacts"] = verify_manifest(OUT / "repeat-aa-report.json", field="artifacts_sha256")
    smoke_receipts = list((OUT / "smoke").rglob("receipt.json"))
    repeat_receipts = list((OUT / "repeat-aa").rglob("receipt.json"))
    assert len(smoke_receipts) == 1 and len(repeat_receipts) == 2
    assert all(read(p)["role"] == "repeat-aa" and read(p)["year"] == 2018 and read(p)["rounds"] == 300 for p in repeat_receipts)
    assert read(smoke_receipts[0])["smoke"] and read(smoke_receipts[0])["rounds"] == 3
    for path in [*smoke_receipts, *repeat_receipts]:
        verify_manifest(path, path.parent, "hashes")
    unit_dirs = [ROOT / f"artifacts/catboost-family-{name}-unit-20261107" for name in ("materials", "runner")]
    for folder in unit_dirs:
        result_path = folder / ("retry01-result.json" if (folder / "retry01-result.json").exists() else "result.json")
        value = read(result_path)
        assert value["status"] == "PASS" and value["test_exit_code"] == value["ruff_exit_code"] == 0
        checks[folder.name + "/logs"] = verify_manifest(result_path, field="logs_sha256")
        manifest = folder / ("retry01-output-sha256.json" if result_path.name == "retry01-result.json" else "output-sha256.json")
        checks[folder.name + "/outputs"] = verify_manifest(manifest)
        expected_core = {str((P.HERE / f"{name}.py").relative_to(ROOT)) for name in P.CORE}
        names = ("materials", "prepare") if "materials-unit" in folder.name else ("run", "replay", "metrics", "decide")
        tests = {f"scripts/tests/test_catboost_family_{name}_20261107.py" for name in names}
        assert set(value["source_sha256"]) == expected_core | tests
        checks[folder.name + "/sources"] = verify_manifest(result_path, field="source_sha256")
    assert read(OUT / "prepare-execution.json")["prepare_invocations"] == 1
    unit_results = {str((folder / ("retry01-result.json" if (folder / "retry01-result.json").exists() else "result.json")).relative_to(ROOT)):
                    sha(folder / ("retry01-result.json" if (folder / "retry01-result.json").exists() else "result.json"))
                    for folder in unit_dirs}
    assert unit_value["unit_results_sha256"] == unit_results
    M.verify_mapping(unit_value["unit_results_sha256"])
    summary = read(OUT / "input-summary.json")
    assert summary["status"] == "PASS" and summary["new_features"] == 0
    assert all(v["parquet_byte_equal"] and v["original_all_columns_bits_unchanged"] for v in summary["cohorts"].values())
    checks["prepared-frames"] = verify_manifest(OUT / "input-summary.json", OUT, "prepared_sha256")
    proof = read(OUT / "annual-reuse-proof.json")
    assert proof["status"] == "PASS" and proof["baseline_members"] == 24 and proof["new_fits"] == 0
    assert set(proof["years"]) == {str(year) for year in M.YEARS}
    for year, value in proof["years"].items():
        assert set(value["members"]) == {str(seed) for seed in M.SEEDS}
        for seed, member in value["members"].items():
            assert ROOT / member["source_dir"] == M.baseline_dir(int(year), int(seed))
            M.verify_mapping(member["sha256"], ROOT / member["source_dir"])
    baseline_bodies = 0
    for year in M.YEARS:
        for seed in M.SEEDS:
            folder = M.baseline_dir(year, seed)
            verify_manifest(folder / "receipt.json", folder, "hashes")
            baseline_bodies += 1
    assert baseline_bodies == 24
    paths = {ROOT / name for name in frozen["input_and_source_sha256"]
             if Path(name).suffix in (".py", ".md") and "/.venv/" not in name}
    paths.update(Path(__file__).resolve().parent.rglob("*.py"))
    paths.update(p for p in QA.rglob("*.py") if "__pycache__" not in p.parts)
    paths.update(p for p in P.QA_SOURCE.rglob("*.py") if "__pycache__" not in p.parts)
    paths.update(P.QA_SOURCE.rglob("*.txt"))
    paths.add(ROOT / "docs/plan/catboost-family-compatibility-20261107.md")
    paths.add(REPORT)
    paths = {p for p in paths if "__pycache__" not in p.parts}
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
        "source_copies": len(copies), "main_new_catboost_fits": 24, "smoke_catboost_fits": 1,
        "repeat_aa_catboost_fits": 2, "total_new_booster_fits": 27, "new_lightgbm_fits": 0,
        "new_calibrator_fits": 0, "preparation_invocations": 1, "saved_baseline_bodies": 24,
        "native_bodies_audited": 48, "saved_long_raw_bodies_audited": 48,
        "independent_preflight": "PASS", "independent_full": "PASS", "report_review": "PASS",
        "compatibility_replay_recovery": "PASS", "author_payload_bodies_rechecked": 27, "independent_payload_bodies_rechecked": 27,
        "base_distributions_unchanged": True, "runtime_site_sha256": sha(M.RUNTIME / "site-sha256.json"),
        "report_sha256": sha(REPORT), "decision_sha256": sha(OUT / "decision.json"),
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    write(OUT / "completion-validation.json", result)
    # Direct stdout only: every included execution log has already closed.
    auxiliary_lint = ROOT / "artifacts/catboost-family-auxiliary-lint-20261107"
    compatibility_unit = ROOT / "artifacts/catboost-family-compat-unit-20261107"
    files = {p for folder in (OUT, QA, *unit_dirs, M.RUNTIME, auxiliary_lint, compatibility_unit) for p in folder.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    files.update(paths)
    manifest_path = OUT / "completion-output-sha256.json"
    assert manifest_path not in files
    write(manifest_path, {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)})
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
