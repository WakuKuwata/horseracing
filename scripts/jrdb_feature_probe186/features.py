"""Separate186 raw-KYI facility facts and strictly preceding-start workout deltas.

No results select the predecessor and no within-race aggregation is performed.
The historical native dataset contains starters, not the full morning KYI field.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.layouts import research_layout_sha
from horseracing_training.jrdb_feature_cycle179.features import normalize_facility
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.runner import _eligible

from scripts.jrdb_feature_probe181 import features as prior
from scripts.jrdb_feature_probe185 import runner as parent_runner
from scripts.source_exclusive180.export import deny_legacy_and_external_access

ROOT = Path(__file__).resolve().parents[2]
DECODER_DEPENDENCY_PATHS = tuple(
    ROOT / "scrape/src/horseracing_scrape/jrdb" / name
    for name in (
        "ids.py",
        "decode.py",
        "models.py",
        "errors.py",
        "profile.py",
        "layout/__init__.py",
    )
)
KEYS = tuple(prior.KEYS)
P_NUM = tuple(prior.P_FEATURES)
F_NUM = ("jrdb186_facility_changed", "jrdb186_facility_changed_x_rest56")
F_CAT = ("jrdb179_facility_name",)
D_SOURCES = (
    "jrdb179_workout_index",
    "jrdb179_finish_index",
    "jrdb179_week_before_index",
    "jrdb179_workout_days",
    "jrdb179_reps",
    "jrdb179_furlongs",
)
D_NUM = tuple("jrdb186_delta_prev_" + x.removeprefix("jrdb179_") for x in D_SOURCES)
RECIPES = {
    "F": {"numeric": list(F_NUM), "categorical": list(F_CAT)},
    "D": {"numeric": list(D_NUM), "categorical": []},
    "FD": {"numeric": list(F_NUM + D_NUM), "categorical": list(F_CAT)},
    "PF": {"numeric": list(P_NUM + F_NUM), "categorical": list(F_CAT)},
    "L31": {"numeric": [], "categorical": []},
    "FF1": {"numeric": [], "categorical": []},
}
DEFINITION = {
    "version": "jrdb-feature-probe186-facility-deltas-v1",
    "facility_field": {"kind": "KYI", "version": "11a", "start": 573, "bytes": 50},
    "facility_normalization": "NFKC and collapse Unicode whitespace; no aliases",
    "facility_semantics": "reported farm/recent farm; not current location",
    "facility_unknown": "blank/invalid/unbound remains NA; no facility-none inference",
    "facility_category_training": "train-only min50 rare mapping, unseen target NA",
    "facility_change": "compare normalized names before any train-only rare mapping",
    "delta_sources": D_SOURCES,
    "predecessor": "immediate earlier native start; fixed before value/missing checks",
    "predecessor_max_days": 365,
    "predecessor_gap_match": "exact match to native days_since_last; otherwise NA",
    "same_horse_date_ambiguity": "refuse",
    "source_missing": "either current or immediate preceding value NA => delta/change NA",
    "delta_definition": "current minus immediate preceding value",
    "race_relative_features": False,
    "label_result_price_inputs": False,
    "historical_revised": True,
    "historical_point_in_time_proven": False,
    "automatic_adoption": False,
    "recipes": RECIPES,
}
SCHEMA_SHA = identity_sha(DEFINITION)
PARENT_REGISTRATION = (
    ROOT / "artifacts/jrdb-feature-probe185/training/registration.json"
)
PROVENANCE = ROOT / "artifacts/source-exclusive180/dataset-base/provenance.json"
ORIGINAL_ROOT = ROOT / "artifacts/jrdb-feature-cycle179"
EXPECTED_PARENT_REGISTRATION_SHA = (
    "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585"
)
EXPECTED_PROVENANCE_FILE_SHA = (
    "7f2a5b371449f07fd4d6554a9f4fe3f9ce3f707182eedfbfd3056770ade5cfc6"
)
read, sealed, require, file_sha = (
    parent_runner.read,
    parent_runner.sealed,
    parent_runner.require,
    parent_runner.file_sha,
)


def _missing(value):
    return bool(pd.isna(value))


def decoder_dependency_hashes():
    """Bind the previously unpinned raw-decoder and blood-ID dependency closure."""
    return {str(p): file_sha(prior.regular(p)) for p in DECODER_DEPENDENCY_PATHS}


def require_decoder_dependencies(expected):
    require(decoder_dependency_hashes() == expected, "DECODER_DEPENDENCY_CHANGED")


def predecessors(base):
    """Select actual previous starts using identifiers/dates only, never a valid-value search."""
    require(
        set(KEYS + ("days_since_last",)) <= set(base), "PREVIOUS_INPUT_KEYS_MISSING"
    )
    require(not base.duplicated(list(KEYS)).any(), "DUPLICATE_NATIVE_KEYS")
    require(
        not base.duplicated(["horse_id", "race_date"]).any(), "AMBIGUOUS_HORSE_DATE"
    )
    dates = pd.to_datetime(base.race_date, errors="raise")
    require(dates.notna().all(), "NATIVE_DATES_REQUIRED")
    order = pd.DataFrame(
        {"position": np.arange(len(base)), "horse_id": base.horse_id, "date": dates}
    ).sort_values(["horse_id", "date", "position"])
    grouped = order.groupby("horse_id", sort=False)
    order["previous_position"] = grouped.position.shift(1)
    order["previous_date"] = grouped.date.shift(1)
    order = order.sort_values("position")
    gap = (order.date - order.previous_date).dt.days.to_numpy(float)
    provided = pd.to_numeric(base.days_since_last, errors="coerce").to_numpy(float)
    good = np.isfinite(gap) & (gap > 0) & (gap <= 365) & (provided == gap)
    indexes = order.previous_position.to_numpy(float)
    return indexes, good, gap


def build_additions(base, facilities):
    require(
        set(KEYS + D_SOURCES + ("days_since_last",)) <= set(base),
        "INPUT_SCHEMA_CHANGED",
    )
    require(not set(F_NUM + F_CAT + D_NUM).intersection(base), "EXTRA_COLUMNS_PREEXIST")
    require(set(KEYS + (F_CAT[0],)) <= set(facilities), "FACILITY_COLUMNS_MISSING")
    require(not facilities.duplicated(list(KEYS)).any(), "FACILITY_KEYS_AMBIGUOUS")
    positions, eligible, gaps = predecessors(base)
    source = facilities[list(KEYS) + list(F_CAT)].copy()
    joined = base[list(KEYS)].merge(
        source,
        on=list(KEYS),
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    require(
        joined[list(KEYS)].equals(base[list(KEYS)].reset_index(drop=True)),
        "FACILITY_KEY_ORDER_CHANGED",
    )
    require(joined._merge.eq("both").all(), "NATIVE_KYI_BINDING_MISSING")
    current = pd.Series([normalize_facility(v) for v in joined[F_CAT[0]]], dtype="str")
    require(not current.dropna().eq("__RARE__").any(), "RESERVED_FACILITY_TOKEN")
    result = pd.DataFrame(index=base.index)
    result[F_CAT[0]] = pd.Series(current.array, index=base.index, dtype="str")
    changed = np.full(len(base), np.nan)
    indexes = np.flatnonzero(eligible)
    if len(indexes):
        previous = positions[indexes].astype(int)
        for target, prior_index in zip(indexes, previous, strict=True):
            now, prev = current.iloc[target], current.iloc[prior_index]
            if not _missing(now) and not _missing(prev):
                changed[target] = float(now != prev)
    rest = pd.to_numeric(base.days_since_last, errors="coerce").to_numpy(float)
    rest56 = np.where(np.isfinite(rest), (rest >= 56).astype(float), np.nan)
    result[F_NUM[0]], result[F_NUM[1]] = changed, changed * rest56
    for original, derived in zip(D_SOURCES, D_NUM, strict=True):
        values = pd.to_numeric(base[original], errors="coerce").to_numpy(float)
        require(np.isfinite(values[~np.isnan(values)]).all(), "NONFINITE_DELTA_SOURCE")
        delta = np.full(len(base), np.nan)
        if len(indexes):
            previous = positions[indexes].astype(int)
            valid = np.isfinite(values[indexes]) & np.isfinite(values[previous])
            delta[indexes[valid]] = values[indexes[valid]] - values[previous[valid]]
        result[derived] = delta
    audit = {
        "rows": len(base),
        "immediate_predecessor_rows": int(np.isfinite(positions).sum()),
        "eligible_predecessor_rows": int(eligible.sum()),
        "gap_or_age_unavailable_rows": int((np.isfinite(positions) & ~eligible).sum()),
        "facility_known_rows": int(current.notna().sum()),
        "facility_change_known_rows": int(np.isfinite(changed).sum()),
        "facility_changed_rows": int(np.nansum(changed)),
        "D_known_rows": {c: int(result[c].notna().sum()) for c in D_NUM},
        "gap_checks": {
            "strictly_positive": bool((gaps[eligible] > 0).all()),
            "max365": bool((gaps[eligible] <= 365).all()),
        },
        "labels_used": False,
        "race_relative_features": False,
    }
    return result, audit


def decode_kyi_facilities(members, original):
    """Only canonical selected KYI bytes can define a current facility or horse identity."""
    rows, summaries = [], []
    for member in sorted(members, key=lambda m: m["filename_date"]):
        require(member["kind"] == "KYI", "KYI_MEMBER_REQUIRED")
        raw = prior.check_member(member, original)
        decoded = decode_research_bytes(raw, "KYI", data_date=member["filename_date"])
        require(not decoded.rejected_rows, "KYI_KEYS_REJECTED")
        day = dt.date.fromisoformat(member["filename_date"])
        invalid_names = 0
        for row in decoded.rows:
            values = row["validated_values"]
            hid = horse_id_from_blood_no(values["blood_reg_no"], race_year=day.year)
            require(hid is not None, "KYI_NATIVE_HORSE_UNRESOLVED")
            name = normalize_facility(values.get("facility_name"))
            if row["field_missing_reasons"].get("facility_name") == "INVALID":
                invalid_names += 1
                require(_missing(name), "INVALID_FACILITY_NOT_MISSING")
            else:
                raw_name = normalize_facility(
                    row["raw_field_codes"].get("facility_name")
                )
                require(
                    (_missing(name) and _missing(raw_name)) or name == raw_name,
                    "RAW_FACILITY_VALUE_DIFFERS",
                )
            rows.append(
                {
                    "race_id": row["race_id"],
                    "horse_id": hid,
                    "horse_number": int(row["horse_number"]),
                    "race_date": day.isoformat(),
                    F_CAT[0]: name,
                    "member_sha256": member["member_sha256"],
                    "member_receipt_id": member["member_receipt_id"],
                    "decoded_row_id": row["decoded_row_id"],
                    "record_number": row["record_number"],
                }
            )
        summaries.append(
            {
                "day": day.isoformat(),
                "member_sha256": member["member_sha256"],
                "member_receipt_id": member["member_receipt_id"],
                "rows": len(decoded.rows),
                "invalid_facility_rows": invalid_names,
                "layout_sha": decoded.layout_sha,
            }
        )
    frame = pd.DataFrame(rows)
    frame[F_CAT[0]] = frame[F_CAT[0]].astype("str")
    require(
        len(frame) > 0 and not frame.duplicated(list(KEYS)).any(),
        "KYI_NATIVE_KEYS_AMBIGUOUS",
    )
    require(
        not frame.duplicated(["race_id", "horse_number"]).any(),
        "KYI_NATIVE_NUMBERS_AMBIGUOUS",
    )
    return frame, summaries


def prepare(out):
    out = Path(out).absolute()
    require(
        out.is_relative_to(ROOT / "artifacts/jrdb-feature-probe186")
        and ".." not in out.parts,
        "SEPARATE_186_ARTIFACT_ROOT_REQUIRED",
    )
    store = ArtifactStore(out)
    require(
        not store.path("manifest.json").exists(), "FEATURE_DATASET_ALREADY_COMPLETE"
    )
    decoder_hashes = decoder_dependency_hashes()
    parent = parent_runner.validate_registration(PARENT_REGISTRATION)
    require(
        parent["registration_sha"] == EXPECTED_PARENT_REGISTRATION_SHA,
        "PARENT_REGISTRATION_CHANGED",
    )
    parent_manifest = sealed(read(parent["dataset_manifest_path"]), "manifest_sha")
    require(
        file_sha(parent["dataset_manifest_path"])
        == parent["dataset_manifest_file_sha"],
        "PARENT_MANIFEST_CHANGED",
    )
    require(
        file_sha(PROVENANCE) == EXPECTED_PROVENANCE_FILE_SHA,
        "NATIVE_PROVENANCE_CHANGED",
    )
    base_info = parent["dataset"]["P128"]
    require(file_sha(base_info["path"]) == base_info["file_sha"], "PARENT_DATA_CHANGED")
    base = pd.read_parquet(base_info["path"])
    prior.validate_base(base)
    require(len(base.columns) == 172, "PARENT_PT_SCHEMA_CHANGED")
    t_info = parent_manifest["parent_data"]["T"]
    require(file_sha(t_info["path"]) == t_info["file_sha"], "BASE112_DATA_CHANGED")
    incumbent = pd.read_parquet(t_info["path"])
    require(base[list(incumbent)].equals(incumbent), "BASE112_CELLS_CHANGED")
    del incumbent
    provenance = read(PROVENANCE)
    original = ArtifactStore(ORIGINAL_ROOT)
    by_year = prior.research_members(original)
    members = [m for y in sorted(by_year) for m in by_year[y] if m["kind"] == "KYI"]
    source_proof = prior.verify_research_sources(members, original, provenance)
    raw_frame, summaries = decode_kyi_facilities(members, original)
    raw_path = store.write_parquet("raw-kyi-facilities.parquet", raw_frame)
    require(
        pd.read_parquet(raw_path).equals(raw_frame), "RAW_FACILITY_PERSISTENCE_CHANGED"
    )
    additions, audit = build_additions(base, raw_frame)
    combined = base.copy()
    for name in F_CAT + F_NUM + D_NUM:
        combined[name] = additions[name].copy()
    require(combined[list(base)].equals(base), "EXISTING_CELLS_CHANGED")
    require(
        _eligible(combined)[list(base)].equals(_eligible(base)),
        "ELIGIBLE_POPULATION_CHANGED",
    )
    path = store.write_parquet("features186.parquet", combined)
    require(pd.read_parquet(path).equals(combined), "DATA_PERSISTENCE_CHANGED")
    source = {
        "status": "RAW_KYI_VERIFIED",
        "canonical_source": str(PROVENANCE),
        "canonical_provenance_file_sha": file_sha(PROVENANCE),
        "canonical_receipts": source_proof,
        "files": summaries,
        "rows": len(raw_frame),
        "file": {"path": str(raw_path), "file_sha": file_sha(raw_path)},
        "research_layout_sha": research_layout_sha("KYI"),
    }
    source["raw_source_sha"] = identity_sha(source)
    source_path = store.write_json("raw-source-audit.json", source)
    require_decoder_dependencies(decoder_hashes)
    dataset = {
        arm: {
            "path": str(path),
            "file_sha": file_sha(path),
            "rows": len(combined),
            **recipe,
        }
        for arm, recipe in RECIPES.items()
    }
    coverage = {}
    for year, block in combined.groupby(pd.to_datetime(combined.race_date).dt.year):
        coverage[str(year)] = {
            "rows": len(block),
            "nonmissing": {
                c: int(block[c].notna().sum()) for c in F_CAT + F_NUM + D_NUM
            },
        }
    value = {
        "status": "DATA_READY",
        "experiment": "186",
        "base_rows": len(base),
        "columns": len(combined.columns),
        "eligible_rows": len(_eligible(base)),
        "base_and_existing112_cells_identical": True,
        "P16_cells_identical": True,
        "eligible_population_identical": True,
        "definition": DEFINITION,
        "schema_sha": SCHEMA_SHA,
        "script_sha": file_sha(__file__),
        "decoder_dependency_hashes": decoder_hashes,
        "dataset": dataset,
        "features": {
            "F_numeric": list(F_NUM),
            "F_categorical": list(F_CAT),
            "D_numeric": list(D_NUM),
            "P_numeric": list(P_NUM),
        },
        "raw_source_audit_path": str(source_path),
        "raw_source_audit_file_sha": file_sha(source_path),
        "parents": {
            str(PARENT_REGISTRATION): file_sha(PARENT_REGISTRATION),
            parent["dataset_manifest_path"]: file_sha(parent["dataset_manifest_path"]),
            str(PROVENANCE): file_sha(PROVENANCE),
        },
        "base_file": base_info,
        "baseline112_file": t_info,
        "audit": audit,
        "annual_coverage": coverage,
        "historical_revised": True,
        "historical_point_in_time_proven": False,
        "automatic_adoption": False,
        "HTTP": 0,
        "database_connections": 0,
        "database_writes": 0,
        "fits": 0,
    }
    value["manifest_sha"] = identity_sha(value)
    manifest = store.write_json("manifest.json", value)
    require_decoder_dependencies(decoder_hashes)
    return manifest, value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with deny_legacy_and_external_access():
        path, proof = prepare(args.out)
    print(
        json.dumps(
            {
                "status": proof["status"],
                "path": str(path),
                "rows": proof["base_rows"],
                "columns": proof["columns"],
                "arms": sorted(proof["dataset"]),
            }
        )
    )


if __name__ == "__main__":
    main()
