"""Final evidence-chain validation and frozen source copies, without fitting/scoring."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import run as T

ROOT, OUT = T.ROOT, T.OUT
QA = ROOT / "artifacts/speed-state-independent-20261104"
REPORT = ROOT / "docs/research/speed-state-validation-20261104.md"


def read(path):
    return json.loads(Path(path).read_text())


def check_manifest(path, base):
    value = read(path)
    for name, expected in value.items():
        if T.sha(base / name) != expected:
            raise ValueError(f"Output/source changed: {name}")
    return len(value)


def main():
    protocol = T.verify(OUT)
    counts = {}
    for name in ("long-output-sha256.json", "replay-output-sha256.json"):
        counts[name] = check_manifest(OUT / name, OUT)
    counts["selfcheck-output-sha256.json"] = check_manifest(OUT / "selfcheck-output-sha256.json", ROOT)
    if read(OUT / "selfcheck-report.json")["status"] != "PASS":
        raise ValueError("Saved body self-check not passed")
    for stage in ("preflight", "full"):
        if read(QA / stage / "result.json")["status"] != "PASS":
            raise ValueError(f"Independent {stage} has not passed")
        for name in ("output-sha256.json", "oracle-source-sha256.json"):
            counts[f"{stage}/{name}"] = check_manifest(QA / stage / name, QA / stage if name.startswith("output") else QA)
    counts["full-audit-source-freeze.json"] = check_manifest(QA / "full-audit-source-freeze.json", QA)
    counts["full/supplemental-output-sha256.json"] = check_manifest(QA / "full/supplemental-output-sha256.json", ROOT)
    counts["label-diagnostic/output-sha256.json"] = check_manifest(QA / "label-diagnostic/output-sha256.json", QA / "label-diagnostic")
    for name, expected in read(QA / "label-diagnostic/protocol.json")["input_source_sha256"].items():
        if T.sha(ROOT / name) != expected:
            raise ValueError("Additional label diagnostic source/input changed")
    for name, expected in read(QA / "full/audit-protocol.json")["source_sha256"].items():
        if T.sha(ROOT / name) != expected:
            raise ValueError("Independent full-audit dependency changed")
    attempt = OUT / "selfcheck-attempt01"
    failure = read(attempt / "manifest.json")
    for name, expected in failure["files"].items():
        if T.sha(attempt / name) != expected:
            raise ValueError("Initial self-check failure evidence changed")
    smoke = read(OUT / "selfcheck-hash-api-smoke.json")
    original = (attempt / "selfcheck.py").read_text()
    current = Path(__file__).with_name("selfcheck.py")
    if (failure["frozen_protocol_sha256"] != T.sha(OUT / "protocol.json")
            or smoke["status"] != "PASS" or smoke["old_source_sha256"] != T.sha(attempt / "selfcheck.py")
            or smoke["new_source_sha256"] != T.sha(current)
            or original.count("T.sha(__file__)") != 2
            or original.replace("T.sha(__file__)", "T.sha(Path(__file__))") != current.read_text()):
        raise ValueError("Self-check auxiliary repair exceeded the two Path conversions")
    completion = read(OUT / "fit-complete.json")
    if completion["new_fits"] != 48 or len(completion["receipts"]) != 48:
        raise ValueError("Unexpected actual fit count")
    for name, expected in completion["receipts"].items():
        folder = OUT / name
        if T.sha(folder) != expected:
            raise ValueError("Saved fit receipt changed")
        for leaf, digest in read(folder)["hashes"].items():
            if T.sha(folder.parent / leaf) != digest:
                raise ValueError("Saved model body/spec/prediction changed")
    decision = read(OUT / "decision.json")
    for name, expected in decision["evidence_sha256"].items():
        if T.sha(ROOT / name) != expected:
            raise ValueError("Decision evidence changed")
    for name, expected in read(OUT / "decision-protocol.json")["source_and_protocol_sha256"].items():
        if T.sha(ROOT / name) != expected:
            raise ValueError("Decision rule changed")
    target = OUT / "frozen-source"
    target.mkdir(exist_ok=False)
    copies = {}
    for name, digest in protocol["input_and_source_sha256"].items():
        p = Path(name)
        if p.parts[0] in {"scripts", "features", "db", "eval", "docs"} or (p.suffix == ".py" and "speed-state-independent-20261104" in name):
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
            if T.sha(dest) != digest:
                raise ValueError("Frozen source copy differs")
            copies[str(dest.relative_to(OUT))] = digest
    auxiliary = Path(__file__).resolve()
    extra_sources = [ROOT / name for name in read(OUT / "selfcheck-report.json")["source_sha256"]]
    extra_sources += [QA / name for name in read(QA / "full/oracle-source-sha256.json")]
    extra_sources += [ROOT / name for name in read(QA / "full/audit-protocol.json")["source_sha256"]]
    extra_sources += [auxiliary, auxiliary.with_name("report.py"), ROOT / "scripts/tests/test_speed_state_going_20261104.py"]
    extra_sources += [attempt / "selfcheck.py", QA / "supplement.py"]
    for source in extra_sources:
        name = str(source.relative_to(ROOT))
        dest = target / name
        digest = T.sha(source)
        if dest.exists():
            if T.sha(dest) != digest:
                raise ValueError("Conflicting auxiliary source snapshot")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if T.sha(dest) != digest:
            raise ValueError("Auxiliary source copy differs")
        copies[str(dest.relative_to(OUT))] = digest
    T.write(OUT / "frozen-source-sha256.json", copies)
    status = {"status": "PASS", "protocol_sha256": T.sha(OUT / "protocol.json"),
        "protocol_bindings": len(protocol["input_and_source_sha256"]), "new_full_fits": 48,
        "saved_control_bodies": 24, "small_smoke_fits": 2, "source_copies": len(copies),
        "manifest_checks": counts, "independent_preflight": "PASS", "independent_full": "PASS",
        "saved_body_selfcheck": "PASS", "new_fits_by_finalization": 0,
        "research_report_sha256": T.sha(REPORT), "decision_sha256": T.sha(OUT / "decision.json"),
        "completion_source_sha256": T.sha(auxiliary), "can_adopt": False, "eligible_for_verdict": False}
    status["selfcheck_initial_failure_manifest_sha256"] = T.sha(attempt / "manifest.json")
    status["selfcheck_hash_api_smoke_sha256"] = T.sha(OUT / "selfcheck-hash-api-smoke.json")
    T.write(OUT / "completion-validation.json", status)
    paths = [OUT / "completion-validation.json", OUT / "frozen-source-sha256.json", REPORT, auxiliary]
    T.write(OUT / "completion-output-sha256.json", {str(p.relative_to(ROOT)): T.sha(p) for p in paths})
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
