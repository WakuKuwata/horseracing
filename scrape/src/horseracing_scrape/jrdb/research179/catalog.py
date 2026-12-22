"""Public field metadata and inventory funnels, independent of production writers."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..layout import all_layouts
from .layouts import LAYOUTS


def build_catalog() -> list[dict]:
    out = []
    for lay in all_layouts():
        for field in lay.fields:
            if field.target not in {"skip", "canonical_only"}:
                continue
            out.append(
                {
                    "kind": lay.kind,
                    "field_name": field.name,
                    "start": field.start,
                    "length": field.length,
                    "source": lay.doc,
                    "version": lay.version,
                    "meaning": "reserved" if field.name.startswith("reserved") else field.name,
                    "unit_status": "UNVERIFIED",
                    "availability": "NOT_PROVEN",
                    "storage_status": "RAW_ONLY_OR_CANONICAL",
                    "feature_permission": "EXCLUDED",
                    "missing_policy": "UNKNOWN_IS_NOT_ZERO",
                    "existing_target": field.target,
                }
            )
    known = {(item["kind"], item["field_name"]) for item in out}
    for lay in LAYOUTS.values():
        for field in lay.fields:
            if (lay.kind, field.name) in known:
                continue
            out.append(
                {
                    "kind": lay.kind,
                    "field_name": field.name,
                    "start": field.start,
                    "length": field.length,
                    "source": lay.source,
                    "version": lay.version,
                    "meaning": field.name,
                    "unit_status": "UNVERIFIED",
                    "availability": "NOT_PROVEN",
                    "storage_status": "RESEARCH_ONLY",
                    "feature_permission": "SEMANTIC_GATE_REQUIRED",
                    "missing_policy": "UNKNOWN_IS_NOT_ZERO",
                }
            )
    for name in ("birth_date", "owner_name", "breeder_name", "dam_name", "damsire_name"):
        out.append(
            {
                "kind": "DB",
                "field_name": name,
                "source": "core horses / v5 input audit",
                "meaning": "stored or source-dependent, unused directly by v5",
                "unit_status": "NOT_APPLICABLE",
                "availability": "NOT_PROVEN",
                "storage_status": "STORED_OR_SOURCE_DEPENDENT",
                "feature_permission": "EXCLUDED",
                "missing_policy": "UNKNOWN_IS_NOT_ZERO",
            }
        )
    field_groups = {
        "blinker": "E1",
        "blinker_code": "E1",
        "transport_kubun": "M2",
        "transport_code": "M2",
        "hoboku_saki": "M2",
        "facility_name": "M2",
        "nyukyu_nth": "M1",
        "nyukyu_date": "M1",
        "nyukyu_days_before": "M1",
        "rest_reason_code": "M1",
        "entry_date": "M1",
        "provided_stable_days": "M1",
        "starts_since_entry": "M1",
        "rest_reason": "M1",
    }
    for item in out:
        kind = item["kind"]
        item.update(
            {
                "public_spec_version": item.get("version"),
                "group": "T1"
                if kind == "CHA"
                else "T2"
                if kind == "CYB"
                else field_groups.get(item["field_name"]),
                "unit": None,
                "codebook_sha": None,
                "first_supported_year": None,
                "semantic_status": "NOT_AUDITED",
                "coverage_by_year": {},
                "evidence_rule": "CONTENT_AND_ACTUAL_AVAILABILITY_REQUIRED",
                "existing_feature_overlap": "REQUIRES_GROUP_ABLATION",
                "expected_publication": {
                    "KYI": "Fri19/Sat20_JST",
                    "CYB": "Fri19/Sat19_JST",
                    "CHA": "Fri20/Sat20_JST",
                    "SKB": "following_Thu16_JST_spec_schedule_only",
                }.get(kind, "SEE_PUBLIC_SPEC_NOT_ACTUAL_PROOF"),
            }
        )
    return out


def summarize_inventory(rows) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["kind"]].append(row)
    out = {}
    for kind in LAYOUTS:
        mine = grouped[kind]
        counts, valid, missing = Counter(), Counter(), Counter()
        for row in mine:
            counts.update(k for k, v in row.get("raw_field_codes", {}).items() if v is not None)
            valid.update(
                k
                for k, v in row.get("validated_values", {}).items()
                if v is not None and row.get("field_permissions", {}).get(k) != "UNVERIFIED"
            )
            missing.update(row.get("field_missing_reasons", {}).values())
        years = defaultdict(list)
        for item in mine:
            year = str(item.get("race_date") or item.get("race_id", ""))[:4]
            years[year if year.isdigit() else "UNKNOWN"].append(item)
        by_year = {}
        for year, items in sorted(years.items()):
            nonblank, interpreted, reasons = Counter(), Counter(), Counter()
            for item in items:
                nonblank.update(
                    k for k, v in item.get("raw_field_codes", {}).items() if v is not None
                )
                interpreted.update(
                    k
                    for k, v in item.get("validated_values", {}).items()
                    if v is not None and item.get("field_permissions", {}).get(k) != "UNVERIFIED"
                )
                reasons.update(item.get("field_missing_reasons", {}).values())
            by_year[year] = {
                "records": len(items),
                "nonblank": dict(nonblank),
                "semantically_valid": dict(interpreted),
                "missing_reasons": dict(reasons),
                "nonblank_rates": {k: v / len(items) for k, v in nonblank.items()},
                "semantic_rates": {k: v / len(items) for k, v in interpreted.items()},
                "availability_status": "NOT_PROVEN",
            }
        out[kind] = {
            "status": "MEASURED" if mine else "NOT_FETCHED",
            "records": len(mine),
            "coverage": None,
            "nonblank": dict(counts),
            "semantically_valid": dict(valid),
            "missing_reasons": dict(missing),
            "availability_status": "NOT_PROVEN",
            "by_year": by_year,
        }
    return out
