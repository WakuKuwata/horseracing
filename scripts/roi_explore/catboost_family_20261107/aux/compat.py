"""Strict metadata serialization compatibility; never modify a predictive model."""
# ruff: noqa: E402 -- original runtime sets native thread limits before imports.
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
ROOT = SOURCE.parents[2]
OUT = ROOT / "artifacts/catboost-family-20261107"
UNIT = ROOT / "artifacts/catboost-family-compat-unit-20261107"
PLAN = ROOT / "docs/plan/catboost-family-compatibility-20261107.md"
QA_COMPAT_SOURCE = ROOT / "scripts/roi_explore/catboost_family_independent_20261107/aux/full_compat.py"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


T = module("catboost_family_compat_original_run", SOURCE / "run.py")
P = module("catboost_family_compat_original_protocol", SOURCE / "protocol.py")
sha, read, write, canonical = T.sha, T.read, T.write, T.canonical
ALLOW = frozenset(("bayesian_matrix_reg", "learning_rate", "rsm", "subsample"))
RULE = {"allowlist": sorted(ALLOW), "exception": "Python float only; loaded == float(format(saved,'.10g')) and identical IEEEfloat32 bytes",
    "other_values": "canonical JSON exact, including bool/int distinction", "keys": "exact set",
    "requested_params": "exact canonical JSON; spec and receipt resolved values must be exact each other",
    "predictions": "unchanged native model/raw/sigmoid; no fit or adjustment", "policy_changes": 0}


def exact(a, b):
    return canonical(a) == canonical(b)


def check_resolved(saved, loaded):
    if not isinstance(saved, dict) or not isinstance(loaded, dict) or set(saved) != set(loaded):
        raise ValueError("Resolved parameter key sets differ")
    differences = {}
    for key in saved:
        a, b = saved[key], loaded[key]
        if exact(a, b):
            continue
        if (key not in ALLOW or type(a) is not float or type(b) is not float
                or not math.isfinite(a) or not math.isfinite(b)
                or b != float(format(a, ".10g")) or struct.pack("<f", a) != struct.pack("<f", b)):
            raise ValueError(f"Parameter difference is not an approved serialization equivalence: {key}")
        differences[key] = {"saved": a, "loaded": b, "exact_10_significant_digit_equivalence": True,
            "float32_bits_equal": True}
    return differences


def check_requested_and_resolved(receipt, spec, loaded):
    requested = dict(T.M.CB_PARAMS, iterations=receipt["rounds"], random_seed=receipt["seed"])
    if not exact(receipt["requested_params"], requested) or not exact(spec["params"], requested):
        raise ValueError("Requested parameters changed")
    if not exact(spec["resolved_params"], receipt["resolved_params"]):
        raise ValueError("Spec/receipt resolved parameters disagree")
    return check_resolved(spec["resolved_params"], loaded)


def check_payload(saved, loaded):
    a, b = T.model_payload(saved), T.model_payload(loaded)
    if not exact(a, b):
        raise ValueError("Native predictive tree/borders/scale-bias payload changed")
    return hashlib.sha256(canonical(a).encode()).hexdigest()


def model_folders(out=OUT):
    out = Path(out)
    return ([T.member_dir("catboost", seed, year, out) for year in T.YEARS for seed in T.SEEDS]
        + [out / "smoke/year_2026/catboost/seed_01", out / "repeat-aa/repeat_01", out / "repeat-aa/repeat_02"])


def sources():
    return [HERE / n for n in ("compat.py", "replay_recovery.py", "test_compat.py")]


def freeze(out=OUT):
    out = Path(out).resolve()
    if (out / "replay-predictions").exists():
        raise ValueError("Preserve and relocate the failed replay cache before compatibility freeze")
    main = P.verify(out)
    unit = read(UNIT / "result.json")
    if unit["status"] != "PASS" or unit["test_exit_code"] or unit["ruff_exit_code"]:
        raise ValueError("Compatibility unit tests must pass before supplemental freeze")
    T.M.verify_mapping(unit["source_sha256"])
    T.M.verify_mapping(unit["logs_sha256"])
    folders = model_folders(out)
    if len(folders) != 27 or any(not p.is_dir() for p in folders):
        raise ValueError("Expected exactly24 main plus smoke and two AA directories")
    paths = set(sources() + [PLAN, QA_COMPAT_SOURCE, out / "protocol.json", out / "protocol-sha256.json", out / "fit-complete.json",
        out / "replay-execution.log", out / "replay-execution.json", out / "replay-diagnosis/result.json",
        out / "replay-diagnosis/serialization-equivalence.json", UNIT / "result.json"])
    paths.update(ROOT / name for name in main["input_and_source_sha256"])
    paths.update(p for p in UNIT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    failed = out / "failed-replay-attempt01"
    if not failed.exists():
        raise ValueError("First failed replay artifacts must be preserved")
    paths.update(p for p in failed.rglob("*") if p.is_file())
    for folder in folders:
        paths.update(folder / n for n in ("model.cbm", "model.json", "feature_spec.json", "receipt.json", "predictions.parquet"))
    compatibility = out / "compatibility"
    compatibility.mkdir(exist_ok=False)
    document = {"status": "FROZEN", "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "main_protocol_sha256": sha(out / "protocol.json"), "rule": RULE,
        "source_and_input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
        "model_folders": [str(p.relative_to(ROOT)) for p in folders], "new_fits": 0, "new_predictions": 0,
        "original_core_changed": False, "training_recipe_changed": False, "purchase_policy_changed": False}
    write(compatibility / "compatibility-protocol.json", document)
    write(compatibility / "compatibility-protocol-sha256.json", {"sha256": sha(compatibility / "compatibility-protocol.json")})
    verify(out)
    print(f"Frozen compatibility-only recovery for27 existing models; {len(paths)} bindings; new fits0", flush=True)


def verify(out=OUT):
    out = Path(out).resolve()
    P.verify(out)
    folder = out / "compatibility"
    document = read(folder / "compatibility-protocol.json")
    if (sha(folder / "compatibility-protocol.json") != read(folder / "compatibility-protocol-sha256.json")["sha256"]
            or document["main_protocol_sha256"] != sha(out / "protocol.json") or not exact(document["rule"], RULE)
            or document["model_folders"] != [str(p.relative_to(ROOT)) for p in model_folders(out)]):
        raise ValueError("Compatibility protocol or rule changed")
    T.M.verify_mapping(document["source_and_input_sha256"])
    return document


def audit(out=OUT):
    out = Path(out).resolve()
    document = verify(out)
    folder = out / "compatibility"
    records, exports = {}, []
    for relative in document["model_folders"]:
        source = ROOT / relative
        receipt, spec = T.checked_member(source)
        model = T.cb.CatBoostClassifier().load_model(str(source / "model.cbm"))
        if (model.tree_count_ != receipt["rounds"] or model.feature_names_ != T.FEATURES
                or model.get_cat_feature_indices() != list(range(len(T.NUM), len(T.FEATURES)))):
            raise ValueError("Loaded native model shape differs")
        differences = check_requested_and_resolved(receipt, spec, model.get_all_params())
        export = folder / "reloaded-json" / source.relative_to(out) / "model.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        if export.exists():
            raise FileExistsError(export)
        model.save_model(str(export), format="json")
        saved, loaded = read(source / "model.json"), read(export)
        payload = check_payload(saved, loaded)
        T.assert_no_ctr(saved, receipt["rounds"])
        T.assert_no_ctr(loaded, receipt["rounds"])
        exports.append(export)
        records[relative] = {"status": "PASS", "year": receipt["year"], "seed": receipt["seed"],
            "role": receipt["role"], "rounds": receipt["rounds"], "metadata_differences": differences,
            "predictive_payload_sha256": payload, "native_predictive_payload_exact": True,
            "original_artifacts_sha256": {n: sha(source / n) for n in ("model.cbm", "model.json", "feature_spec.json", "receipt.json")},
            "reloaded_json": str(export.relative_to(ROOT)), "reloaded_json_sha256": sha(export)}
    verify(out)
    report = {"status": "PASS", "models_audited": len(records), "models": records,
        "compatibility_protocol_sha256": sha(folder / "compatibility-protocol.json"),
        "new_fits": 0, "new_predictions": 0, "original_model_or_core_changes": 0, "gate_changes": 0}
    write(folder / "model-audit.json", report)
    paths = [folder / "compatibility-protocol.json", folder / "compatibility-protocol-sha256.json", folder / "model-audit.json", *exports]
    write(folder / "output-sha256.json", {str(p.relative_to(ROOT)): sha(p) for p in paths})
    print("PASS compatibility audit:27 frozen native payloads unchanged; predictions/fits0", flush=True)
    return report


def audit_record(folder, out=OUT):
    out = Path(out).resolve()
    report = read(out / "compatibility/model-audit.json")
    if report["status"] != "PASS" or report["models_audited"] != 27:
        raise ValueError("Full27 model compatibility audit required")
    key = str(Path(folder).resolve().relative_to(ROOT))
    record = report["models"].get(key)
    if record is None or not record["native_predictive_payload_exact"]:
        raise ValueError("Native model absent from compatibility audit")
    for name, digest in record["original_artifacts_sha256"].items():
        if sha(Path(folder) / name) != digest:
            raise ValueError("Audited model artifact changed")
    if sha(ROOT / record["reloaded_json"]) != record["reloaded_json_sha256"]:
        raise ValueError("Audited native export changed")
    return record
