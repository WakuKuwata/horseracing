"""Qualify native-source input and freeze the bounded 180 training registration."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import pandas as pd

from horseracing_training.jrdb_feature_cycle179 import (
    availability,
    binding,
    features,
    model,
    records,
    store,
)
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import (
    contract,
    dataset,
    evaluate,
    runner,
    schema,
)
from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
    require,
)

from .export import file_sha


def register(
    *, base_root, additions_root, qualification_path, additions_audit_path, out
):
    base_root, additions_root, out = [
        Path(p).absolute() for p in (base_root, additions_root, out)
    ]
    require(not (out / "registration.json").exists(), "REGISTRATION_ALREADY_EXISTS")
    base_receipt = json.loads((base_root / "export-receipt.json").read_bytes())
    qualification = json.loads(Path(qualification_path).read_bytes())
    require(
        qualification.get("status") == "SOURCE_QUALIFIED"
        and qualification.get("source_contract_sha") == CONTRACT_SHA
        and qualification.get("identity_bytes_verified") is True
        and qualification.get("legacy_mapping_reads") == 0
        and qualification.get("raw_coverage_complete") is True
        and qualification.get("base_features_file_sha")
        == file_sha(base_root / "features77.parquet")
        and qualification.get("export_receipt_file_sha")
        == file_sha(base_root / "export-receipt.json"),
        "BASE_SOURCE_PROOF_INCOMPLETE",
    )
    for source, expected in qualification["code_hashes"].items():
        require(
            file_sha(Path(__file__).resolve().parents[2] / source) == expected,
            "BASE_QUALIFICATION_SOURCE_CHANGED",
        )
    for name, digest in base_receipt["files"].items():
        require(file_sha(base_root / name) == digest, "BASE_EXPORT_CHANGED")
    additions = json.loads((additions_root / "manifest.json").read_bytes())
    audit = json.loads(Path(additions_audit_path).read_bytes())
    require(
        additions.get("status") == "ADDITIONS_COMPLETE"
        and additions.get("source_contract_sha") == CONTRACT_SHA
        and additions.get("legacy_derived_rows_read") == 0
        and additions.get("base_file_sha") == file_sha(base_root / "features77.parquet")
        and additions.get("rows_file_sha")
        == file_sha(additions_root / "features100.parquet")
        and audit.get("status") == "PASS"
        and audit.get("source_contract_sha") == CONTRACT_SHA
        and audit.get("additions_manifest_file_sha")
        == file_sha(additions_root / "manifest.json"),
        "ADDITIONS_SOURCE_PROOF_INCOMPLETE",
    )
    frame = pd.read_parquet(additions_root / "features100.parquet")
    require(
        len(frame) == base_receipt["rows"] == additions["rows"],
        "REGISTERED_FIELD_CHANGED",
    )
    final = schema.finalize_native_features(frame)
    require(
        all(
            set(sum(runner.features_for(head), [])) <= set(final)
            for head in runner.HEADS
        ),
        "REGISTERED_FEATURE_COLUMNS_MISSING",
    )
    output = ArtifactStore(out)
    output.write_parquet("dataset/features100.parquet", final)
    rows_path = output.path("dataset/features100.parquet")
    proof = {
        "status": "DATA_READY",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "identity_bytes_verified": True,
        "legacy_mapping_reads": 0,
        "historical_point_in_time_proven": False,
        "rows_file_sha": file_sha(rows_path),
        "rows": len(final),
        "races": int(final.race_id.nunique()),
        "feature_semantics": schema.DEFINITION,
        "feature_semantics_sha": identity_sha(schema.DEFINITION),
        "base_qualification_path": str(Path(qualification_path).absolute()),
        "base_qualification_sha": file_sha(qualification_path),
        "base_export_file_sha": file_sha(base_root / "export-receipt.json"),
        "additions_manifest_file_sha": file_sha(additions_root / "manifest.json"),
        "additions_audit_file_sha": file_sha(additions_audit_path),
    }
    output.write_json("dataset/manifest.json", proof)
    # Include direct numerical helpers and generators; future serving modules are independent.
    from horseracing_training import market_ev
    from horseracing_eval import bootstrap, metrics
    from horseracing_scrape.jrdb.research179 import decode, layouts, receipts

    modules = (
        availability,
        binding,
        features,
        model,
        records,
        store,
        contract,
        dataset,
        evaluate,
        runner,
        schema,
        market_ev,
        bootstrap,
        metrics,
        decode,
        layouts,
        receipts,
    )
    paths = [Path(inspect.getfile(module)).absolute() for module in modules]
    paths.extend(
        Path(__file__).parent / name
        for name in ("register.py", "additions.py", "export.py", "quality.py")
    )
    reg = {
        "schema_version": "source-exclusive180-training-v1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "artifact_root": str(output.path("training")),
        "rows_path": str(rows_path),
        "rows_file_sha": proof["rows_file_sha"],
        "dataset_manifest_path": str(output.path("dataset/manifest.json")),
        "dataset_manifest_sha": file_sha(output.path("dataset/manifest.json")),
        "runtime": runner.runtime(),
        "jobs": runner.jobs(),
        "params": runner.FIXED_PARAMS,
        "rounds": runner.ROUNDS,
        "limits": runner.LIMITS,
        "quality_gate": evaluate.GATE,
        "feature_schema": {
            head: dict(
                zip(("numeric", "categorical"), runner.features_for(head), strict=True)
            )
            for head in runner.HEADS
        },
        "feature_semantics_sha": proof["feature_semantics_sha"],
        "train_from": "2007-01-01",
        "evaluation_through": "2026-11-08",
        "code_hashes": {str(p): file_sha(p) for p in paths},
    }
    # These bytes are evaluation references only; final feature rows already exist above.
    repo = Path(__file__).resolve().parents[2]
    references = {
        "v5_own_predictions": repo
        / "artifacts/jrdb-feature-cycle179/operations/supplement-v5-20261115-v2/v5-native-predictions.parquet",
        "v5_own_inputs": repo / "artifacts/market_ev/mev-ens15-jrdb-v5/rows_v5.parquet",
        "independent_heads_own_predictions": repo
        / "artifacts/roi-place-separate-20261115/quality-predictions.parquet",
    }
    reg["evaluation_references"] = {
        name: {"path": str(path), "file_sha": file_sha(path), "generation_input": False}
        for name, path in references.items()
    }
    reg["registration_sha"] = identity_sha(reg)
    output.write_json("registration.json", reg)
    runner.validate_registration(output.path("registration.json"))
    return reg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "base-root",
        "additions-root",
        "qualification",
        "additions-audit",
        "out",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    reg = register(
        base_root=args.base_root,
        additions_root=args.additions_root,
        qualification_path=args.qualification,
        additions_audit_path=args.additions_audit,
        out=args.out,
    )
    print(
        json.dumps(
            {
                "status": "REGISTERED",
                "jobs": len(reg["jobs"]),
                "registration_sha": reg["registration_sha"],
            }
        )
    )


if __name__ == "__main__":
    main()
