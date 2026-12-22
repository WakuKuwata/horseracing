"""Final immutable evidence checks and source copies; zero prediction or fitting."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import run as T

ROOT, OUT = T.ROOT, T.OUT
QA = ROOT / "artifacts/track-variant-independent-20261104"
REPORT = ROOT / "docs/research/track-variant-validation-20261104.md"


def read(path):
    return json.loads(path.read_text())


def manifest(path, base, field=None):
    values = read(path)
    if field is not None:
        values = values[field]
    for name, expected in values.items():
        if T.sha(base / name) != expected:
            raise ValueError(f"Evidence changed: {name}")
    return len(values)


def main():
    protocol = T.verify(OUT)
    counts = {}
    for name in ("long-output-sha256.json", "replay-output-sha256.json"):
        counts[name] = manifest(OUT / name, OUT)
    for name in ("selfcheck-output-sha256.json", "selfcheck-evidence-sha256.json"):
        counts[name] = manifest(OUT / name, ROOT)
    if read(OUT / "selfcheck-report.json")["status"] != "PASS":
        raise ValueError("Author saved-model selfcheck must pass")
    for stage in ("preflight", "full"):
        if read(QA / stage / "result.json")["status"] != "PASS":
            raise ValueError(f"Independent {stage} must pass")
        counts[stage+"/outputs"] = manifest(QA / stage / "output-sha256.json", QA / stage)
        counts[stage+"/sources"] = manifest(QA / stage / "oracle-source-sha256.json", QA)
    counts["full_source_freeze"] = manifest(QA / "full-audit-source-freeze.json", QA)
    counts["full_supplement"] = manifest(QA / "full/supplemental-output-sha256.json", ROOT)
    counts["supplement_execution"] = manifest(QA / "full/supplement-execution-receipt.json", ROOT, "hashes")
    supplement = read(QA / "full/supplement-execution-receipt.json")
    if supplement["status"] != "PASS" or supplement["exit_code"] != 0:
        raise ValueError("Independent supplement must finish successfully")
    if read(QA / "full-audit-source-freeze-receipt.json")["source_manifest_sha256"] != T.sha(QA / "full-audit-source-freeze.json"):
        raise ValueError("Independent source freeze receipt differs")
    for name, expected in read(QA / "full/audit-protocol.json")["source_sha256"].items():
        if T.sha(ROOT / name) != expected:
            raise ValueError("Independent transitive source changed")
    fits = read(OUT / "fit-complete.json")
    if fits["new_fits"] != 24 or len(fits["receipts"]) != 24:
        raise ValueError("Main fit count differs")
    for name, expected in fits["receipts"].items():
        path = OUT / name
        if T.sha(path) != expected:
            raise ValueError("Training receipt changed")
        value = read(path)
        if value["smoke"] or value["rounds"] != 300 or value["arm"] != "variant" or value["protocol_sha256"] != T.sha(OUT / "protocol.json"):
            raise ValueError("Main model scope differs")
        for leaf, digest in value["hashes"].items():
            if T.sha(path.parent / leaf) != digest:
                raise ValueError("Main model/prediction artifact changed")
    old_bodies = 0
    for arm in ("control", "static"):
        for year in T.YEARS:
            for seed in T.SEEDS:
                folder = T.member_dir(arm, seed, year)
                for leaf, expected in read(folder / "receipt.json")["hashes"].items():
                    if T.sha(folder / leaf) != expected:
                        raise ValueError("Original matched control changed")
                old_bodies += 1
    if old_bodies != 48:
        raise ValueError("Control count differs")
    for report in (read(OUT / "decision-protocol.json")["source_and_protocol_sha256"],
                   read(OUT / "decision.json")["evidence_sha256"]):
        for name, expected in report.items():
            if T.sha(ROOT / name) != expected:
                raise ValueError("Decision evidence or rule changed")
    paths = {name: digest for name, digest in protocol["input_and_source_sha256"].items()
             if Path(name).suffix in (".py", ".md") and "/.venv/" not in name}
    paths.update(read(QA / "full/audit-protocol.json")["source_sha256"])
    for name, digest in read(QA / "full/supplemental-output-sha256.json").items():
        if Path(name).suffix == ".py":
            paths[name] = digest
    for path in (Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve(), Path(__file__).with_name("selfcheck.py").resolve()):
        paths[str(path.relative_to(ROOT))] = T.sha(path)
    target = OUT / "frozen-source"
    target.mkdir(exist_ok=False)
    copied = {}
    for name, digest in paths.items():
        if Path(name).suffix not in (".py", ".md") or "/.venv/" in name:
            continue
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
        if T.sha(path) != digest:
            raise ValueError("Frozen source copy differs")
        copied[str(path.relative_to(OUT))] = digest
    T.write(OUT / "frozen-source-sha256.json", copied)
    result = {"status": "PASS", "protocol_sha256": T.sha(OUT / "protocol.json"),
        "protocol_bindings": len(protocol["input_and_source_sha256"]), "main_new_booster_fits": 24,
        "saved_control_bodies": old_bodies, "native_bodies_audited": 72,
        "small_smoke_fits": 1, "neutral_300round_aa_fits": 1, "total_booster_fits": 26,
        "new_calibrator_fits": 0, "manifest_checks": counts, "source_copies": len(copied),
        "independent_preflight": "PASS", "independent_full": "PASS", "saved_body_selfcheck": "PASS",
        "report_sha256": T.sha(REPORT), "decision_sha256": T.sha(OUT / "decision.json"),
        "new_fits_by_finalization": 0, "can_adopt": False, "eligible_for_verdict": False}
    T.write(OUT / "completion-validation.json", result)
    files = [OUT / "completion-validation.json", OUT / "frozen-source-sha256.json", REPORT,
             Path(__file__).resolve(), Path(__file__).with_name("report.py").resolve()]
    # Close the chain to each verified receipt/output manifest and closed log.
    files += [OUT / name for name in (
        "fit-complete.json", "long-output-sha256.json", "replay-output-sha256.json",
        "selfcheck-output-sha256.json", "selfcheck-evidence-sha256.json",
        "decision-protocol.json", "decision.json", "protocol-sha256.json")]
    files += [QA / name for name in ("full-audit-source-freeze.json", "full-audit-source-freeze-receipt.json",
        "preflight/output-sha256.json", "preflight/oracle-source-sha256.json",
        "full/output-sha256.json", "full/oracle-source-sha256.json",
        "full/supplemental-output-sha256.json", "full/supplement-execution-receipt.json")]
    files += [*OUT.glob("*.log"), *QA.rglob("*.log")]
    files = sorted(set(files))
    T.write(OUT / "completion-output-sha256.json", {str(p.relative_to(ROOT)): T.sha(p) for p in files})
    print(T.canonical(result), flush=True)


if __name__ == "__main__":
    main()
