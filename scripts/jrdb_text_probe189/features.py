"""Read-only, source-bound past SRB race-context text for research189.

Every text method receives exactly the same normalized and masked document.
This selects a prior native record before testing whether its commentary exists.
The commentary describes that source race, not an individual horse assessment.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb import decode, ids
from horseracing_scrape.jrdb.layout import kyi, srb
from horseracing_scrape.jrdb.research179 import receipts
from horseracing_training.jrdb_feature_cycle179 import records, store
from horseracing_training.source_exclusive180.runner import _eligible
from scripts.jrdb_feature_probe185 import runner as parent_runner

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("race_id", "horse_id", "horse_number", "race_date")
META_NUM = (
    "jrdb189_text_source_exists",
    "jrdb189_text_available",
    "jrdb189_text_log1p_chars",
    "jrdb189_text_at_byte_limit",
)
TEXT_SHA = "jrdb189_text_sha"
SOURCE_RULE = "latest native row of same horse with source date <= target date - 7 calendar days; select before text missingness"
DEFINITION = {
    "version": "jrdb-text-probe189-past-srb-v1",
    "source_rule": SOURCE_RULE,
    "source_level": "source-race context, not individual horse assessment",
    "source_field": {"kind": "SRB", "start_1based": 343, "bytes": 500},
    "source_lag_calendar_days": 7,
    "normalization": "NFKC, collapse Unicode whitespace, strip",
    "name_mask": "[NAME] for exact full canonical source-race KYI horse/jockey/trainer names, longest first; no inferred aliases",
    "name_fields": {"horse": [19, 36], "jockey": [172, 12], "trainer": [188, 12]},
    "identifier_mask": "standalone 12-digit race and 10-digit horse identifiers starting19/20; explicit valid YYYY calendar dates",
    "keep_other_numbers_and_katakana": True,
    "byte_limit_flag": "original stripped CP932 text fills500bytes; not proven truncation",
    "text_sha": "SHA256 of normalized masked UTF8; None if unavailable",
    "latest_blank_fallback_to_older_text": False,
    "same_race_target_text": False,
    "target_labels_used": False,
    "text_chunking": "one whole source comment; maximum500rawbytes",
    "complete_anonymization_proven": False,
    "historical_point_in_time_proven": False,
    "automatic_adoption": False,
    "meta_numeric": META_NUM,
}
SCHEMA_SHA = records.identity_sha(DEFINITION)
PARENT_REGISTRATION = ROOT / "artifacts/jrdb-feature-probe185/training/registration.json"
PARENT_REGISTRATION_SHA = "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585"
INVENTORY = ROOT / "artifacts/jrdb-text-probe189/inventory/manifest.json"
INVENTORY_FILE_SHA = "17ef139cca766c1eff6024622e7f86d8b263dd0e0e8f8843e0c9af07c86a3c59"
SELECTED = ROOT / "artifacts/jrdb-text-probe189/inventory/srb-selected-origin-files.json"
PROVENANCE = ROOT / "artifacts/source-exclusive180/dataset-base/provenance.json"
PROVENANCE_FILE_SHA = "7f2a5b371449f07fd4d6554a9f4fe3f9ce3f707182eedfbfd3056770ade5cfc6"
ORIGINAL_ROOT = ROOT / "artifacts/jrdb-feature-cycle179"
read, regular, file_sha, sealed = (
    parent_runner.read,
    parent_runner.regular,
    parent_runner.file_sha,
    parent_runner.sealed,
)


class TextNotReady(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise TextNotReady(reason)


def required_code_paths():
    paths = set(read(PARENT_REGISTRATION)["code_hashes"])
    paths.update(
        str(Path(module.__file__).resolve())
        for module in (decode, ids, kyi, srb, receipts, records, store)
    )
    paths.add(str(Path(__file__).resolve()))
    return paths


def normalize_text(text):
    require(isinstance(text, str), "TEXT_STRING_REQUIRED")
    return " ".join(unicodedata.normalize("NFKC", text).split())


RACE_ID = re.compile(r"(?<!\d)(?:19|20)\d{10}(?!\d)")
HORSE_ID = re.compile(r"(?<!\d)(?:19|20)\d{8}(?!\d)")
DATE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})(?:年(\d{1,2})月(\d{1,2})日|[./-](\d{1,2})[./-](\d{1,2})|(\d{2})(\d{2}))(?!\d)"
)


def mask_text(text, full_names):
    """Mask exact source-race names/explicit IDs/dates; retain pace/distances."""
    value = normalize_text(text)
    normalized = {normalize_text(n) for n in full_names if n}
    names = sorted((n for n in normalized if n), key=lambda x: (-len(x), x))
    counts = Counter()
    if names:
        pattern = re.compile("|".join(re.escape(n) for n in names if n))
        value, counts["name_occurrences"] = pattern.subn("[NAME]", value)
    value, counts["race_ids"] = RACE_ID.subn("[RACE_ID]", value)
    value, counts["horse_ids"] = HORSE_ID.subn("[HORSE_ID]", value)

    def date_match(match):
        parts = match.groups()
        month, day = next((parts[i], parts[i + 1]) for i in (1, 3, 5) if parts[i])
        try:
            dt.date(int(parts[0]), int(month), int(day))
        except ValueError:
            return match.group(0)
        counts["dates"] += 1
        return "[DATE]"

    value = DATE.sub(date_match, value)
    return normalize_text(value), dict(counts)


def _keys(frame):
    require(set(KEYS) <= set(frame), "NATIVE_TEXT_KEYS_MISSING")
    result = frame[list(KEYS)].copy().reset_index(drop=True)
    dates = pd.to_datetime(result.race_date, errors="raise")
    require(dates.notna().all(), "NATIVE_TEXT_DATE_MISSING")
    result["race_date"] = dates.dt.date.astype(str)
    number = pd.to_numeric(result.horse_number, errors="raise")
    require(
        result.race_id.astype(str).str.fullmatch(r"\d{12}").all()
        and result.horse_id.astype(str).str.fullmatch(r"\d{10}").all()
        and number.between(1, 18).all()
        and number.eq(np.floor(number)).all(),
        "NATIVE_TEXT_KEY_FORMAT_INVALID",
    )
    require(
        not result.duplicated(["race_id", "horse_id"]).any()
        and not result.duplicated(["race_id", "horse_number"]).any()
        and not result.duplicated(["horse_id", "race_date"]).any(),
        "NATIVE_TEXT_KEYS_AMBIGUOUS",
    )
    return result


def latest_source_positions(base):
    keys = _keys(base)
    days = pd.to_datetime(keys.race_date).to_numpy(dtype="datetime64[D]")
    ordered = keys.assign(_position=np.arange(len(keys))).sort_values(
        ["horse_id", "race_date", "race_id"]
    )
    chosen = np.full(len(keys), -1, dtype=np.int64)
    for _, block in ordered.groupby("horse_id", sort=False):
        indexes = block._position.to_numpy(int)
        dates = days[indexes]
        offsets = np.searchsorted(dates, dates - np.timedelta64(7, "D"), side="right") - 1
        known = offsets >= 0
        chosen[indexes[known]] = indexes[offsets[known]]
    return chosen


def build_rows(base, source_texts):
    """Pure alignment; source_texts keys are (source race_id, source calendar date)."""
    require(not set(META_NUM + (TEXT_SHA,)).intersection(base), "TEXT_COLUMNS_PREEXIST")
    keys, positions = _keys(base), latest_source_positions(base)
    values = np.full((len(base), len(META_NUM)), np.nan)
    values[:, 0] = 0.0
    hashes = [None] * len(base)
    lineage = base[list(KEYS)].copy()
    data = {name: [None] * len(base) for name in (
        "source_race_id", "source_race_date", "srb_member_sha", "raw_comment_sha", "masked_sha"
    )}
    documents = {}
    for target in np.flatnonzero(positions >= 0):
        source = keys.iloc[int(positions[target])]
        source_key = (str(source.race_id), str(source.race_date))
        data["source_race_id"][target], data["source_race_date"][target] = source_key
        item = source_texts.get(source_key)
        if item is None:
            continue
        text = item["text"]
        require(isinstance(text, str), "MASKED_TEXT_REQUIRED")
        require(text == normalize_text(text), "MASKED_TEXT_NOT_NORMALIZED")
        values[target, :2] = [1.0, float(bool(text))]
        values[target, 2:] = [float(np.log1p(len(text))), float(item["at_byte_limit"])]
        data["srb_member_sha"][target] = item["member_sha"]
        data["raw_comment_sha"][target] = item["raw_comment_sha"]
        if text:
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            hashes[target] = sha
            data["masked_sha"][target] = sha
            require(sha not in documents or documents[sha] == text, "TEXT_SHA_COLLISION")
            documents[sha] = text
    result = base.copy()
    for column, name in enumerate(META_NUM):
        result[name] = values[:, column]
    result[TEXT_SHA] = pd.Series(hashes, index=base.index, dtype="string")
    for name, items in data.items():
        lineage[name] = pd.Series(items, index=base.index, dtype="string")
    docs = pd.DataFrame(
        sorted(documents.items()), columns=["text_sha", "text"]
    ).astype({"text_sha": "string", "text": "string"})
    require(result[list(base)].equals(base), "TEXT_EXISTING_CELLS_CHANGED")
    return result, docs, lineage


def _load_kyi_names(base):
    require(file_sha(PROVENANCE) == PROVENANCE_FILE_SHA, "KYI_PROVENANCE_CHANGED")
    proof = read(PROVENANCE)
    require(
        proof["canonical_raw_watermark_sha"] == records.identity_sha(proof["canonical_raw_watermark"]),
        "KYI_CANONICAL_WATERMARK_CHANGED",
    )
    canonical = {
        (r["kind"], r["data_date"]): r["sha256"] for r in proof["canonical_raw_watermark"]
        if r["source"] == "jrdb" and r["bytes_verified"] is True
    }
    names, identities, references, seen = defaultdict(set), {}, {}, set()
    for path in sorted((ORIGINAL_ROOT / "receipts").glob("member-*.json")):
        member = read(path)
        if member["kind"] != "KYI" or not "2007-01-01" <= member["filename_date"] <= "2026-11-08":
            continue
        require(
            member["member_receipt_id"] == receipts.digest({k: v for k, v in member.items() if k != "member_receipt_id"})
            and canonical.get(("KYI", member["filename_date"])) == member["member_sha256"]
            and member.get("target_match") is not False
            and member["filename_date"] not in seen,
            "CANONICAL_KYI_RECEIPT_INVALID",
        )
        seen.add(member["filename_date"])
        blob = regular(ORIGINAL_ROOT / "blobs/sha256" / member["member_sha256"])
        require(file_sha(blob) == member["member_sha256"], "KYI_ORIGINAL_CHANGED")
        framed, rejected, _ = decode.split_records(blob.read_bytes(), 1022)
        require(not rejected, "KYI_NAME_FRAMING_INVALID")
        day = member["filename_date"]
        for _, _, raw in framed:
            rid = ids.race_id_from_key(raw[:8].decode("ascii"), file_year=int(day[:4]))
            number = int(raw[8:10].decode("ascii"))
            hid = ids.horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=int(day[:4]))
            require(rid is not None and 1 <= number <= 18, "KYI_NAME_KEY_INVALID")
            key = (rid, number, day)
            require(key not in identities, "KYI_NAME_KEY_DUPLICATED")
            identities[key] = hid
            for start, size in ((19, 36), (172, 12), (188, 12)):
                value = normalize_text(raw[start - 1:start - 1 + size].decode("cp932"))
                if value:
                    names[(rid, day)].add(value)
        references[str(path)] = file_sha(path)
        references[str(blob)] = member["member_sha256"]
    require(len(seen) == 2144, "KYI_SOURCE_DAY_COVERAGE_CHANGED")
    for row in _keys(base).itertuples(index=False, name=None):
        rid, hid, number, day = row
        require(identities.get((rid, int(number), day)) == hid, "KYI_NATIVE_HORSE_NAME_BINDING_DIFFERS")
    return names, references, {"KYI_files": len(seen), "KYI_rows": len(identities), "native_rows_bound": len(base)}


def load_source_texts(base, names):
    """Only metadata-selected archive bytes; no content-based version preference."""
    require(file_sha(INVENTORY) == INVENTORY_FILE_SHA, "TEXT_INVENTORY_CHANGED")
    inventory = sealed(read(INVENTORY), "inventory_sha")
    require(
        inventory["status"] == "INVENTORY_COMPLETE_PAST_SRB_TEXT_AVAILABLE"
        and all(file_sha(p) == h for p, h in inventory["physical_references"].items()),
        "TEXT_INVENTORY_PROOF_CHANGED",
    )
    selected = json.loads(regular(SELECTED).read_bytes())
    require(len(selected) == 2144, "SRB_ORIGIN_DAY_COVERAGE_CHANGED")
    sources, refs, counts = {}, {}, Counter()
    native = _keys(base)
    native_days = native.groupby("race_id").race_date.agg(["first", "nunique"])
    require(native_days["nunique"].eq(1).all(), "NATIVE_SOURCE_RACE_DATE_AMBIGUOUS")
    native_dates = dict(native_days["first"])
    for item in selected:
        day = item["day"]
        path = regular(item["path"])
        origin = item["db_origin"]
        require(
            origin["kind"] == "SRB" and origin["data_date"] == day
            and origin["variant"] == "archive" and origin["status"] == "fetched"
            and item["file_sha"] == origin["sha256"] == file_sha(path)
            and path.stat().st_size == origin["size_bytes"]
            and origin["record_length"] == 852,
            "SRB_ORIGIN_BINDING_CHANGED",
        )
        framed, rejected, _ = decode.split_records(path.read_bytes(), 850)
        require(not rejected, "SRB_TEXT_FRAMING_INVALID")
        refs[str(path)] = item["file_sha"]
        for _, _, raw in framed:
            rid = ids.race_id_from_key(raw[:8].decode("ascii"), file_year=int(day[:4]))
            require(rid is not None and (rid, day) not in sources, "SRB_TEXT_KEY_AMBIGUOUS")
            original = raw[342:842]
            plain = original.decode("cp932").strip()
            if rid in native_dates:
                require(native_dates[rid] == day, "SRB_NATIVE_SOURCE_DAY_DIFFERS")
                require((rid, day) in names, "SRB_SOURCE_RACE_NAMES_MISSING")
            masked, audit = mask_text(plain, names.get((rid, day), ()))
            counts.update(audit)
            counts["source_races"] += 1
            counts["source_nonempty"] += bool(plain)
            counts["source_at_byte_limit"] += len(plain.encode("cp932")) == 500
            sources[(rid, day)] = {
                "text": masked, "member_sha": item["file_sha"],
                "raw_comment_sha": hashlib.sha256(original).hexdigest(),
                "at_byte_limit": len(plain.encode("cp932")) == 500,
            }
    require(set(native_dates) <= {rid for rid, _ in sources}, "NATIVE_SOURCE_TEXT_RACE_MISSING")
    return sources, refs, dict(counts)


def prepare(out, *, clock=lambda: dt.datetime.now(dt.UTC)):
    out = Path(out).absolute()
    require(
        out == ROOT / "artifacts/jrdb-text-probe189/dataset" and ".." not in out.parts,
        "TEXT_DATASET_OUTPUT_SCOPE_INVALID",
    )
    require(not (out / "manifest.json").exists(), "TEXT_DATASET_ALREADY_COMPLETE")
    started = records.aware_utc(clock())
    pins = {p: file_sha(regular(p)) for p in sorted(required_code_paths())}
    parent = parent_runner.validate_registration(PARENT_REGISTRATION)
    require(parent["registration_sha"] == PARENT_REGISTRATION_SHA, "TEXT_PARENT_REGISTRATION_CHANGED")
    info = parent["dataset"]["P128"]
    require(file_sha(regular(info["path"])) == info["file_sha"], "TEXT_PARENT_DATA_CHANGED")
    base = pd.read_parquet(info["path"])
    require(len(base) == 937475 and len(base.columns) == 172, "TEXT_PARENT_POPULATION_CHANGED")
    input_files = {
        str(PARENT_REGISTRATION): file_sha(PARENT_REGISTRATION),
        info["path"]: info["file_sha"], str(INVENTORY): file_sha(INVENTORY),
        str(SELECTED): file_sha(SELECTED), str(PROVENANCE): file_sha(PROVENANCE),
    }
    names, kyi_refs, kyi_audit = _load_kyi_names(base)
    sources, srb_refs, source_audit = load_source_texts(base, names)
    rows, documents, lineage = build_rows(base, sources)
    require(rows[list(base)].equals(base), "TEXT_EXISTING172_CELLS_CHANGED")
    require(_eligible(rows)[list(base)].equals(_eligible(base)), "TEXT_ELIGIBLE_POPULATION_CHANGED")
    require(len(rows.columns) == 177 and len(_eligible(rows)) == 895515, "TEXT_OUTPUT_POPULATION_CHANGED")
    destination = store.ArtifactStore(out)
    outputs = {}
    for name, frame in (("rows", rows), ("documents", documents), ("lineage", lineage)):
        path = destination.write_parquet(name + ".parquet", frame)
        require(pd.read_parquet(path).equals(frame), "TEXT_PARQUET_PERSISTENCE_CHANGED")
        outputs[name] = {"path": str(path), "file_sha": file_sha(path), "rows": len(frame), "columns": len(frame.columns)}
    raw_refs = {**kyi_refs, **srb_refs}
    raw_proof = {"status": "PAST_SRB_TEXT_SOURCE_VERIFIED", "KYI": kyi_audit, "SRB": source_audit,
                 "physical_references": raw_refs, "input_files": input_files}
    raw_proof["source_sha"] = records.identity_sha(raw_proof)
    raw_path = destination.write_json("sources.json", raw_proof)
    require(all(file_sha(regular(p)) == h for p, h in {**pins, **input_files, **raw_refs}.items()), "TEXT_INPUT_OR_CODE_CHANGED_DURING_PREPARE")
    coverage = {}
    for year, block in rows.groupby(pd.to_datetime(rows.race_date).dt.year):
        coverage[str(year)] = {"rows": len(block), "source_exists": int(block[META_NUM[0]].eq(1).sum()),
                               "text_available": int(block[META_NUM[1]].eq(1).sum())}
    value = {
        "status": "DATA_READY", "experiment": "189", "started_at": started.isoformat(),
        "observed_at": records.aware_utc(clock()).isoformat(), "definition": DEFINITION,
        "source_rule": SOURCE_RULE, "schema_sha": SCHEMA_SHA, "code_hashes": pins,
        "input_files": input_files, "base_rows": len(base), "columns": len(rows.columns),
        "eligible_rows": len(_eligible(rows)), "dataset": outputs["rows"],
        "documents": outputs["documents"], "lineage": outputs["lineage"],
        "meta_numeric": list(META_NUM), "text_sha_column": TEXT_SHA,
        "source_audit_path": str(raw_path), "source_audit_file_sha": file_sha(raw_path),
        "parent_registration_path": str(PARENT_REGISTRATION), "parent_registration_sha": parent["registration_sha"],
        "parent_dataset": info, "inventory_manifest_path": str(INVENTORY),
        "inventory_manifest_file_sha": INVENTORY_FILE_SHA,
        "base172_values_dtypes_order_identical": True, "eligible_population_identical": True,
        "annual_coverage": coverage, "complete_anonymization_proven": False,
        "historical_revised": True, "historical_point_in_time_proven": False,
        "prospective_improvement_proven": False, "automatic_adoption": False,
        "supplier_HTTP": 0, "database_connections": 0, "database_writes": 0, "fits": 0,
    }
    value["manifest_sha"] = records.identity_sha(value)
    destination.write_json("manifest.json", value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    value = prepare(args.out)
    print(json.dumps({"status": value["status"], "manifest_sha": value["manifest_sha"], "rows": value["base_rows"], "documents": value["documents"]["rows"]}))


if __name__ == "__main__":
    main()
