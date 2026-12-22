"""Create a source qualification only after native base and raw-column proofs pass."""

from scripts.source_exclusive180.export import ROOT, file_sha, require


def qualify(
    root,
    *,
    proof_name="raw-column-proof.v2.json",
    members_name="adopted-bundle-files.v2.json",
):
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from horseracing_training.source_exclusive180.contract import CONTRACT_SHA

    store = ArtifactStore(root, owner_root=ROOT)
    audit = store.read_json("audit.json")
    export = store.read_json("export-receipt.json")
    proof = store.read_json(proof_name)
    require(
        proof["status"] == "SUPPORTING_RAW_COLUMNS_VERIFIED",
        "RAW_COLUMN_PROOF_UNRESOLVED",
    )
    require(
        not proof["comparison"]["column_missing"]
        and not proof["comparison"]["column_mismatched"],
        "RAW_COLUMN_COVERAGE_INCOMPLETE",
    )
    require(
        audit["source_contract_sha"] == export["source_contract_sha"] == CONTRACT_SHA,
        "QUALIFICATION_CONTRACT_DIFFERS",
    )
    require(audit["identity_bytes_verified"] is True, "IDENTITY_BYTES_NOT_VERIFIED")
    require(
        all(n == 0 for n in export["legacy_source_guards"].values())
        and all(n == 0 for n in proof["legacy_source_guards"].values()),
        "FORBIDDEN_SOURCE_ACCESS_RECORDED",
    )
    require(
        proof["source_bytes_at_start"] == proof["source_bytes_at_end"]
        and proof["source_start_end_byte_equality_verified"] is True,
        "PROOF_SOURCE_BYTES_CHANGED",
    )
    require(
        all(
            file_sha(ROOT / path) == sha
            for path, sha in proof["source_bytes_at_end"].items()
        ),
        "QUALIFICATION_SOURCE_BYTES_CHANGED",
    )
    require(
        all(file_sha(store.path(name)) == sha for name, sha in export["files"].items()),
        "QUALIFICATION_BASE_BYTES_CHANGED",
    )
    require(
        proof["base_export_receipt_sha256"]
        == file_sha(store.path("export-receipt.json")),
        "QUALIFICATION_EXPORT_RECEIPT_CHANGED",
    )
    kinds = proof["adopted_bundle_kind_counts"]
    require(
        all(kinds.get(kind, 0) > 0 for kind in ["BAC", "KYI", "UKC", "SED", "HJC"]),
        "ADOPTED_KIND_COVERAGE_INCOMPLETE",
    )
    result = {
        "status": "SOURCE_QUALIFIED",
        "source_contract_sha": CONTRACT_SHA,
        "identity_bytes_verified": True,
        "legacy_mapping_reads": 0,
        "base_features_file_sha": file_sha(store.path("features77.parquet")),
        "export_receipt_file_sha": file_sha(store.path("export-receipt.json")),
        "raw_lineage_file_sha": file_sha(store.path("column-lineage-v2.json")),
        "raw_column_proof_file_sha": file_sha(store.path(proof_name)),
        "raw_column_proof_file": proof_name,
        "adopted_bundle_files_file_sha": file_sha(store.path(members_name)),
        "adopted_bundle_files_file": members_name,
        "raw_coverage_complete": True,
        "raw_coverage": {
            "adopted_bundle_kind_counts": kinds,
            "all_adopted_bundle_bytes_verified": True,
            "native_identity_full_key_overlay": True,
            "supporting_raw_columns": proof["comparison"],
            "tyb_adopted": kinds.get("TYB", 0) > 0,
        },
        "rows": audit["rows"],
        "races": audit["races"],
        "code_hashes": {
            **proof["source_bytes_at_end"],
            str(__file__).removeprefix(str(ROOT) + "/"): file_sha(__file__),
        },
        "original_export_source_start_hash_was_not_captured": True,
        "export_end_source_bytes_matched_verification_source_start": all(
            proof["source_bytes_at_start"].get(path) == sha
            for path, sha in export["source_code_hashes"].items()
        ),
        "verification_source_start_end_bytes_equal": True,
        "historical_revised": True,
        "point_in_time_verified": False,
        "database_writes": 0,
        "http_requests": 0,
        "new_fits": 0,
    }
    require(
        result["export_end_source_bytes_matched_verification_source_start"],
        "EXPORTED_SOURCE_BYTES_UNBOUND",
    )
    store.write_json("qualification.final.json", result)
    return result
