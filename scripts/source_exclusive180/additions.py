"""Rebuild T2/M1 from raw member receipts on the new native base; no old shards."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from horseracing_scrape.jrdb.archive import extract
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.research179.collector import member_identity
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import digest, make_binding
from horseracing_training.jrdb_feature_cycle179.binding import bind_observations
from horseracing_training.jrdb_feature_cycle179.features import (
    GROUP_FEATURES,
    build_features,
)
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, require

from .export import deny_legacy_and_external_access, file_sha, safe_progress

KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
GROUPS = ("T2", "M1")
EXTRA = [c for group in GROUPS for c in GROUP_FEATURES[group]]
REST_CODEBOOK_SHA = "ae62b0574595ef5290da73ede30a8ec3e9c128d0468456d3928f50aac92de0c1"
BOOKS = {
    "rest_reason": {f"{n:02d}" for n in (*range(1, 8), *range(11, 17), 21)},
    "course_type": {"1", "2", "3"},
}


def check_member(member, store):
    require(
        member["member_receipt_id"]
        == digest({k: v for k, v in member.items() if k != "member_receipt_id"}),
        "MEMBER_RECEIPT_CHANGED",
    )
    raw = store.get_blob(member["member_sha256"])
    require(
        hashlib.sha256(raw).hexdigest() == member["member_sha256"],
        "MEMBER_BYTES_CHANGED",
    )
    return raw


def verify_raw_sources(members, store, provenance):
    canonical = {
        (r["kind"], r["data_date"]): r["sha256"]
        for r in provenance["canonical_raw_watermark"]
        if r["bytes_verified"] is True and r["source"] == "jrdb"
    }
    parent_members = defaultdict(list)
    kyi_count = 0
    for member in members:
        if member["kind"] == "KYI":
            require(
                canonical.get(("KYI", member["filename_date"]))
                == member["member_sha256"],
                "KYI_CANONICAL_ORIGINAL_DIFFERS",
            )
            kyi_count += 1
        else:
            require(member.get("target_match") is True, "CYB_SOURCE_TARGET_UNPROVEN")
            parent_members[member["parent_archive_receipt_id"]].append(member)
    archives = {
        r["receipt_id"]: r
        for r in (
            store.read_json(p) for p in store.path("receipts").glob("archive-*.json")
        )
    }
    parents = []
    for parent_id, selected in parent_members.items():
        parent = archives[parent_id]
        require(
            parent_id == digest({k: v for k, v in parent.items() if k != "receipt_id"}),
            "CYB_ARCHIVE_RECEIPT_CHANGED",
        )
        raw = store.get_blob(parent["archive_sha256"])
        expected, quarantined = {}, []
        for name, content in extract(
            raw, "member.zip" if raw.startswith(b"PK") else "member.lzh"
        ):
            if not name.lower().endswith(".txt"):
                continue
            try:
                kind, day = member_identity(name, 2026)
            except ValueError:
                quarantined.append(
                    {
                        "name_sha": hashlib.sha256(name.encode()).hexdigest(),
                        "sha": hashlib.sha256(content).hexdigest(),
                    }
                )
                continue
            if kind == "CYB" and "2007-01-01" <= day.isoformat() <= "2026-11-08":
                expected[name] = hashlib.sha256(content).hexdigest()
        actual = {r["member_name"]: r["member_sha256"] for r in selected}
        require(expected == actual, "CYB_ARCHIVE_MEMBERS_INCOMPLETE")
        parents.append(
            {
                "archive_receipt_id": parent_id,
                "archive_sha256": parent["archive_sha256"],
                "members": len(actual),
                "quarantined_names": quarantined,
            }
        )
    return {
        "kyi_canonical_raw_matches": kyi_count,
        "cyb_closed_archives": parents,
        "raw_receipts_sha": identity_sha(members),
    }


def decode_year(base, members, store):
    """Bindings are regenerated from blood numbers, never from a stored crosswalk."""
    observations, mappings, quarantine = [], [], []
    facts = Counter()
    kyi = [m for m in members if m["kind"] == "KYI"]
    cyb = [m for m in members if m["kind"] == "CYB"]
    ready = dt.datetime.now(dt.UTC)
    for member in kyi:
        raw = check_member(member, store)
        decoded = decode_research_bytes(
            raw, "KYI", data_date=member["filename_date"], codebooks=BOOKS
        )
        require(not decoded.rejected_rows, "KYI_RAW_KEYS_REJECTED")
        day = dt.date.fromisoformat(member["filename_date"])
        assumed = (
            dt.datetime.combine(
                day - dt.timedelta(days=1),
                dt.time(23, 59, 59),
                dt.timezone(dt.timedelta(hours=9)),
            )
            if day.weekday() in (5, 6)
            else None
        )
        for row in decoded.rows:
            hid = horse_id_from_blood_no(
                row["validated_values"].get("blood_reg_no") or "", race_year=day.year
            )
            mappings.append(
                {
                    "race_id": row["race_id"],
                    "horse_id": hid,
                    "horse_number": row["horse_number"],
                    "race_date": day.isoformat(),
                    "member_sha256": member["member_sha256"],
                }
            )
            observations.append(
                make_binding(
                    member,
                    row,
                    selected_kyi_member_sha=member["member_sha256"],
                    horse_id=hid,
                    ready_at=ready,
                    assumed_available_at=assumed,
                )
            )
        facts["kyi_rows"] += len(decoded.rows)
    mapping = pd.DataFrame(mappings)
    require(
        not mapping.empty and not mapping.duplicated(["race_id", "horse_number"]).any(),
        "KYI_NATIVE_BINDING_AMBIGUOUS",
    )
    by_key = {(r["race_id"], r["horse_number"]): r for r in mappings}
    for member in cyb:
        raw = check_member(member, store)
        try:
            decoded = decode_research_bytes(
                raw, "CYB", data_date=member["filename_date"], codebooks=BOOKS
            )
        except (ValueError, JrdbDecodeError) as error:
            quarantine.append(
                {
                    "member_receipt_id": member["member_receipt_id"],
                    "sha": member["member_sha256"],
                    "reason": type(error).__name__,
                    "rows": len(raw.splitlines()),
                }
            )
            continue
        facts["cyb_rows"] += len(decoded.rows)
        facts["cyb_rejected_rows"] += len(decoded.rejected_rows)
        day = dt.date.fromisoformat(member["filename_date"])
        assumed = (
            dt.datetime.combine(
                day - dt.timedelta(days=1),
                dt.time(23, 59, 59),
                dt.timezone(dt.timedelta(hours=9)),
            )
            if day.weekday() in (5, 6)
            else None
        )
        for row in decoded.rows:
            target = by_key.get((row["race_id"], row["horse_number"]))
            if target is None or target["race_date"] != day.isoformat():
                facts["cyb_missing_kyi"] += 1
                continue
            observations.append(
                make_binding(
                    member,
                    row,
                    selected_kyi_member_sha=target["member_sha256"],
                    horse_id=target["horse_id"],
                    ready_at=ready,
                    assumed_available_at=assumed,
                )
            )
    bound = bind_observations(base, pd.DataFrame(observations), mapping)
    built = build_features(
        base, bound.observations, groups=GROUPS, mode="historical_revised"
    )
    require(
        built.frame[KEYS].equals(base[KEYS].reset_index(drop=True)),
        "NATIVE_FIELD_CHANGED",
    )
    return built.frame[KEYS + EXTRA], {
        "decode_counts": dict(facts),
        "quarantine": quarantine,
        "binding": bound.audit,
        "features": built.audit,
        "schema_sha": built.schema_sha,
    }


def materialize(*, base_path, original_root, out, base_provenance_path):
    original = ArtifactStore(Path(original_root).absolute())
    require(
        file_sha(original.path("blobs/sha256/" + REST_CODEBOOK_SHA))
        == REST_CODEBOOK_SHA,
        "REST_CODEBOOK_CHANGED",
    )
    base = pd.read_parquet(base_path)
    require(not any(c.startswith("jrdb179_") for c in base), "BASE_ALREADY_DERIVED")
    base["race_date"] = pd.to_datetime(base.race_date).dt.strftime("%Y-%m-%d")
    receipts = defaultdict(list)
    for path in sorted(original.path("receipts").glob("member-*.json")):
        member = original.read_json(path)
        if (
            member.get("kind") in {"KYI", "CYB"}
            and "2007-01-01" <= member["filename_date"] <= "2026-11-08"
        ):
            receipts[int(member["filename_date"][:4])].append(member)
    store = ArtifactStore(Path(out).absolute())
    require(not store.path("manifest.json").exists(), "ADDITIONS_ALREADY_COMPLETE")
    raw_proof = verify_raw_sources(
        [m for year in sorted(receipts) for m in receipts[year]],
        original,
        json.loads(Path(base_provenance_path).read_bytes()),
    )
    root_proof = {
        "base_path": str(Path(base_path).resolve()),
        "base_file_sha": file_sha(base_path),
        "source_contract_sha": CONTRACT_SHA,
        "groups": GROUPS,
        "codebooks": {k: sorted(v) for k, v in BOOKS.items()},
        "codebook_sha": REST_CODEBOOK_SHA,
        "script_sha": file_sha(__file__),
        "historical_point_in_time_proven": False,
        "legacy_derived_rows_read": 0,
        "base_provenance_sha": file_sha(base_provenance_path),
        "raw_source_verification": raw_proof,
    }
    years, frames = [], []
    for year in range(2007, 2027):
        rows = base.loc[
            base.race_date.str.startswith(str(year)), KEYS + ["days_since_last"]
        ].reset_index(drop=True)
        identity = {
            **root_proof,
            "year": year,
            "members_sha": identity_sha(receipts[year]),
        }
        prefix = f"years/{year}"
        if store.path(prefix + "/manifest.json").exists():
            proof = store.read_json(prefix + "/manifest.json")
            require(
                proof["identity"] == json.loads(json.dumps(identity)),
                "ADDITIONS_REGISTRATION_CHANGED",
            )
            require(
                file_sha(store.path(prefix + "/features.parquet"))
                == proof["features_file_sha"],
                "ADDITIONS_CHANGED",
            )
            additions = store.read_parquet(prefix + "/features.parquet")
        else:
            additions, audit = decode_year(rows, receipts[year], original)
            store.write_parquet(prefix + "/features.parquet", additions)
            proof = {
                "identity": identity,
                "rows": len(additions),
                "features_file_sha": file_sha(store.path(prefix + "/features.parquet")),
                "audit": audit,
                "member_receipts": receipts[year],
            }
            store.write_json(prefix + "/manifest.json", proof)
        require(additions[KEYS].equals(rows[KEYS]), "ADDITIONS_KEYS_CHANGED")
        frames.append(additions)
        years.append(
            {
                "year": year,
                "manifest_sha": file_sha(store.path(prefix + "/manifest.json")),
                "rows": len(rows),
            }
        )
        safe_progress("ADDITIONS_YEAR_COMPLETE", year=year, rows=len(rows))
    additions = pd.concat(frames, ignore_index=True)
    result = base.merge(
        additions, on=KEYS, how="left", validate="one_to_one", sort=False
    )
    require(
        len(result) == len(base) and result[KEYS].equals(base[KEYS]),
        "NATIVE_DATASET_CHANGED",
    )
    store.write_parquet("features100.parquet", result)
    proof = {
        **root_proof,
        "status": "ADDITIONS_COMPLETE",
        "rows": len(result),
        "years": years,
        "rows_file_sha": file_sha(store.path("features100.parquet")),
        "features": EXTRA,
    }
    store.write_json("manifest.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-provenance", type=Path, required=True)
    args = parser.parse_args()
    with deny_legacy_and_external_access() as guards:
        proof = materialize(
            base_path=args.base,
            original_root=args.original_root,
            out=args.out,
            base_provenance_path=args.base_provenance,
        )
    safe_progress("ADDITIONS_COMPLETE", rows=proof["rows"], guards=guards)


if __name__ == "__main__":
    main()
