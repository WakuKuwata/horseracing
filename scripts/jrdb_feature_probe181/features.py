"""Raw-only historical feature probes on the immutable native180 population.

No HTTP, database, model fitting, legacy crosswalk or derived179 shard is read.
The seven-day SED lag is a conservative availability proxy, not a PIT proof.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.archive import extract
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.sed import LAYOUT as SED_LAYOUT
from horseracing_scrape.jrdb.research179.collector import member_identity
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.layouts import (
    research_layout,
    research_layout_sha,
)
from horseracing_scrape.jrdb.research179.receipts import digest, make_binding
from horseracing_training.jrdb_feature_cycle179.binding import bind_observations
from horseracing_training.jrdb_feature_cycle179.features import (
    CATEGORICAL_FEATURES,
    GROUP_FEATURES,
    build_features,
)
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from scripts.source_exclusive180.export import deny_legacy_and_external_access

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
MIN_SED_LAG_DAYS = 7
NATIVE_REGISTRATION_SHA = (
    "7a8df3b03669427ec74568d29aa3b5a23d4e63ea88cce404562d0811ef824489"
)
METRICS = (
    "early_position_frac",
    "final_recorded_position_frac",
    "position_gain_frac",
    "estimated_first3f_rank_frac",
    "last3f_rank_frac",
    "pace_rank_balance",
    "finish_gain_from_final_corner_frac",
)
P_FEATURES = tuple(
    [f"jrdb181_p_prev_{name}" for name in METRICS]
    + [f"jrdb181_p_mean3_{name}" for name in METRICS]
    + ["jrdb181_p_eligible_source_count_max3", "jrdb181_p_days_since_source_race"]
)
T_FEATURES = GROUP_FEATURES["T1"]
T_CATEGORICAL = tuple(name for name in T_FEATURES if name in CATEGORICAL_FEATURES)
DEFINITION = {
    "version": "jrdb181-raw-facts-v1",
    "P": P_FEATURES,
    "T": T_FEATURES,
    "T_categorical": T_CATEGORICAL,
    "sed_lag_calendar_days": MIN_SED_LAG_DAYS,
    "sed_last3": "last three eligible source races; mean over valid values, min_periods=1",
    "sed_count": "eligible source races, capped at 3; not valid measurement count",
    "sed_age": "target race date minus source race date; never an observed timestamp",
    "corner_semantics": "packed from first recorded corner; final is last nonmissing position",
    "early_position": "first packed slot only; a missing first slot remains unknown",
    "positions": "one-based position divided by native active field size",
    "rank_semantics": "ascending average tied rank / native active field size; complete field only",
    "first3f": "JRDB estimated first 3F; not an official measured split",
    "clock_values_allowed": False,
    "lead_differences_allowed": False,
    "provider_indices_allowed": False,
    "t_future_workout_date": "known workout date after target date excludes the entire CHA observation",
    "t_unsupported_payload_bytes": (54,),
    "t_padding_allowed": False,
    "historical_point_in_time_proven": False,
    "automatic_production_adoption": False,
}
SCHEMA_SHA = identity_sha(DEFINITION)


class FeatureNotReady(ValueError):
    pass


def require(value, code):
    if not value:
        raise FeatureNotReady(code)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "SOURCE_REGULAR_FILE_REQUIRED",
    )
    return path


def safe_progress(stage, **facts):
    print(json.dumps({"stage": stage, **facts}, sort_keys=True), flush=True)


def validate_base(base):
    require(
        set(KEYS + ["field_size", "result_status"]) <= set(base), "BASE_COLUMNS_MISSING"
    )
    require(
        not base.duplicated(["race_id", "horse_id"]).any()
        and not base.duplicated(["race_id", "horse_number"]).any()
        and not base.duplicated(["horse_id", "race_date"]).any(),
        "BASE_KEYS_AMBIGUOUS",
    )
    require(
        base.race_id.str.fullmatch(r"[0-9]{12}").fillna(False).all(),
        "BASE_RACE_KEYS_INVALID",
    )
    require(
        base.horse_id.str.fullmatch(r"[0-9]{10}").fillna(False).all(),
        "BASE_HORSE_KEYS_INVALID",
    )
    number = pd.to_numeric(base.horse_number, errors="coerce")
    require(
        number.between(1, 18).all() and number.eq(np.floor(number)).all(),
        "BASE_NUMBER_INVALID",
    )
    days = pd.to_datetime(base.race_date, errors="raise")
    require(days.between("2007-01-01", "2026-11-08").all(), "BASE_WINDOW_INVALID")


def decode_sed_bytes(raw, *, day):
    """Decode only facts from a verified formal SED original; never any provider index."""
    day = dt.date.fromisoformat(day) if isinstance(day, str) else day
    records, rejected, _framing = split_records(raw, SED_LAYOUT.record_length - 2)
    require(not rejected, "SED_FRAMING_REJECTED")
    names = {
        "horse_number",
        "blood_reg_no",
        "race_date",
        "head_count",
        "finish_order",
        "first_3f",
        "last_3f",
        "corner_1",
        "corner_2",
        "corner_3",
        "corner_4",
    }
    fields = [field for field in SED_LAYOUT.fields if field.name in names]
    rows = []
    for line, _record, data in records:
        values = {f.name: decode_field(data, f, line) for f in fields}
        rid = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        source_day = values["race_date"]
        require(source_day == day, "SED_ROW_DAY_DIFFERS")
        require(1 <= int(values["horse_number"]) <= 18, "SED_HORSE_NUMBER_INVALID")
        hid = horse_id_from_blood_no(values["blood_reg_no"], race_year=day.year)
        rows.append(
            {
                "race_id": rid,
                "horse_id": hid,
                "horse_number": int(values["horse_number"]),
                "race_date": day.isoformat(),
                **{
                    name: values.get(name)
                    for name in names - {"horse_number", "blood_reg_no", "race_date"}
                },
            }
        )
    return rows


def read_sed_sources(selected_path, *, provenance):
    selected_path = regular(selected_path)
    refs = json.loads(selected_path.read_bytes())
    require(isinstance(refs, list) and bool(refs), "SED_SELECTED_FILES_REQUIRED")
    require(
        provenance.get("canonical_raw_watermark_sha")
        == identity_sha(provenance.get("canonical_raw_watermark")),
        "CANONICAL_WATERMARK_CHANGED",
    )
    canonical = {
        (r["kind"], r["data_date"]): r["sha256"]
        for r in provenance["canonical_raw_watermark"]
        if r["bytes_verified"] is True and r["source"] == "jrdb"
    }
    frames, proof = [], []
    seen = set()
    for ref in refs:
        receipt = ref["receipt"]
        require(
            ref.get("receipt_sha") == identity_sha(receipt)
            and "2007-01-01" <= receipt.get("data_date", "") <= "2026-11-08"
            and receipt.get("kind") == "SED"
            and receipt.get("edition") == "formal"
            and receipt.get("source") == "jrdb"
            and receipt.get("selected") is True
            and receipt.get("status") in {"applied", "partially_applied"},
            "FORMAL_SED_SELECTION_REQUIRED",
        )
        day = receipt["data_date"]
        require(
            canonical.get(("SED", day)) == receipt["sha256"],
            "SED_CANONICAL_ORIGINAL_DIFFERS",
        )
        require(day not in seen, "SED_DAY_AMBIGUOUS")
        seen.add(day)
        path = regular(ref["path"])
        raw = path.read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == receipt["sha256"], "SED_BYTES_CHANGED"
        )
        rows = decode_sed_bytes(raw, day=day)
        frames.extend(rows)
        proof.append(
            {"day": day, "source_file_sha": receipt["sha256"], "rows": len(rows)}
        )
    result = pd.DataFrame(frames)
    require(not result.duplicated(KEYS).any(), "SED_KEYS_AMBIGUOUS")
    return result, {"selected_file_sha": file_sha(selected_path), "files": proof}


def build_sed_facts(base, sed):
    """Compute within-source-race facts before any horse/date as-of join."""
    wanted = KEYS + ["field_size", "result_status"]
    source = base[wanted].merge(
        sed, on=KEYS, how="left", validate="one_to_one", sort=False, indicator=True
    )
    require(
        source[KEYS].equals(base[KEYS].reset_index(drop=True)), "SED_JOIN_CHANGED_BASE"
    )
    if "finish_order" in base:
        original = pd.to_numeric(source.finish_order, errors="coerce")
        existing = pd.to_numeric(base.finish_order, errors="coerce")
        checked = source.result_status.eq("finished") & source["_merge"].eq("both")
        require(
            original.loc[checked].eq(existing.loc[checked]).all(),
            "SED_FINISH_LABEL_DIFFERS",
        )
    sizes = pd.to_numeric(source.field_size, errors="coerce")
    native_count = source.groupby("race_id").horse_id.transform("size")
    full = native_count.eq(sizes) & source["_merge"].eq("both")
    full = full.groupby(source.race_id).transform("all")
    corners = pd.DataFrame(index=source.index)
    for name in ("corner_1", "corner_2", "corner_3", "corner_4"):
        value = pd.to_numeric(source[name], errors="coerce")
        corners[name] = value.where(
            value.ge(1) & value.le(sizes) & value.eq(np.floor(value))
        )
    # JRDB packs from the first recorded corner: a missing first slot is unknown,
    # never permission to relabel a later corner as the early position.
    early = corners.corner_1
    final = corners.ffill(axis=1).iloc[:, -1]
    facts = source[KEYS].copy()
    facts["early_position_frac"] = early / sizes
    facts["final_recorded_position_frac"] = final / sizes
    facts["position_gain_frac"] = (early - final) / sizes
    for original, name in (
        ("first_3f", "estimated_first3f_rank_frac"),
        ("last_3f", "last3f_rank_frac"),
    ):
        values = pd.to_numeric(source[original], errors="coerce")
        valid = full & values.gt(0) & np.isfinite(values)
        valid = valid.groupby(source.race_id).transform("all")
        rank = values.groupby(source.race_id).rank(method="average", ascending=True)
        facts[name] = (rank / sizes).where(valid)
    facts["pace_rank_balance"] = (
        facts.estimated_first3f_rank_frac - facts.last3f_rank_frac
    )
    finish = pd.to_numeric(source.finish_order, errors="coerce")
    finish = finish.where(
        source.result_status.eq("finished")
        & finish.ge(1)
        & finish.le(sizes)
        & finish.eq(np.floor(finish))
    )
    facts["finish_gain_from_final_corner_frac"] = (final - finish) / sizes
    facts["source_exists"] = source["_merge"].eq("both")
    require(
        not facts.duplicated(["horse_id", "race_date"]).any(), "SED_HORSE_DAY_AMBIGUOUS"
    )
    return facts, {
        "base_rows": len(base),
        "raw_joined_rows": int(facts.source_exists.sum()),
        "native_races": int(base.race_id.nunique()),
        "first3f_complete_field_rows": int(
            facts.estimated_first3f_rank_frac.notna().sum()
        ),
        "last3f_complete_field_rows": int(facts.last3f_rank_frac.notna().sum()),
    }


def build_p_features(base, facts, *, lag_days=MIN_SED_LAG_DAYS):
    """Select only a formal source race at least seven calendar days old."""
    require(lag_days == MIN_SED_LAG_DAYS, "SED_LAG_NOT_REGISTERED")
    validate_base(base)
    require(
        not facts.duplicated(["horse_id", "race_date"]).any(), "SED_HORSE_DAY_AMBIGUOUS"
    )
    require(
        set(KEYS + list(METRICS) + ["source_exists"]) <= set(facts), "SED_FACTS_MISSING"
    )
    values = np.full((len(base), len(P_FEATURES)), np.nan)
    valid_measurement_counts = np.zeros(len(METRICS), dtype=np.int64)
    rolling_measurement_counts = np.zeros((len(METRICS), 4), dtype=np.int64)
    indexed = base[KEYS].reset_index(drop=True).assign(_row=np.arange(len(base)))
    sources = facts.loc[facts.source_exists].copy()
    sources["_day"] = pd.to_datetime(sources.race_date).to_numpy(dtype="datetime64[D]")
    sources = sources.sort_values(["horse_id", "_day", "race_id"])
    groups = {hid: part for hid, part in sources.groupby("horse_id", sort=False)}
    nmetrics = len(METRICS)
    for hid, targets in indexed.groupby("horse_id", sort=False):
        history = groups.get(hid)
        if history is None or history.empty:
            continue
        dates = history._day.to_numpy(dtype="datetime64[D]")
        target_dates = pd.to_datetime(targets.race_date).to_numpy(dtype="datetime64[D]")
        cutoff = target_dates - np.timedelta64(lag_days, "D")
        prior = np.searchsorted(dates, cutoff, side="right") - 1
        found = prior >= 0
        if not found.any():
            continue
        locations = targets._row.to_numpy()[found]
        offsets = prior[found]
        matrix = history[list(METRICS)].to_numpy(dtype=float)
        rolling = pd.DataFrame(matrix).rolling(3, min_periods=1).mean().to_numpy(float)
        measured = (
            pd.DataFrame(np.isfinite(matrix).astype(int))
            .rolling(3, min_periods=1)
            .sum()
            .to_numpy(int)
        )
        values[locations, :nmetrics] = matrix[offsets]
        values[locations, nmetrics : 2 * nmetrics] = rolling[offsets]
        values[locations, -2] = np.minimum(offsets + 1, 3)
        ages = (target_dates[found] - dates[offsets]).astype(int)
        require((ages >= lag_days).all(), "SED_FUTURE_SOURCE")
        values[locations, -1] = ages
        valid_measurement_counts += np.isfinite(matrix[offsets]).sum(axis=0)
        for i in range(nmetrics):
            rolling_measurement_counts[i] += np.bincount(
                measured[offsets, i], minlength=4
            )
    frame = pd.DataFrame(values, columns=P_FEATURES)
    require(len(frame) == len(base), "P_BASE_ROWS_CHANGED")
    return frame, {
        "source_lag_days": lag_days,
        "any_feature_rows": int(frame.notna().any(axis=1).sum()),
        "valid_previous_measurements": dict(
            zip(METRICS, map(int, valid_measurement_counts), strict=True)
        ),
        "mean3_valid_measurement_count_distribution": {
            name: {str(n): int(rolling_measurement_counts[i, n]) for n in range(4)}
            for i, name in enumerate(METRICS)
        },
        "historical_point_in_time_proven": False,
    }


def check_member(member, store):
    require(
        member.get("member_receipt_id")
        == digest({k: v for k, v in member.items() if k != "member_receipt_id"}),
        "MEMBER_RECEIPT_CHANGED",
    )
    require(member.get("kind") in {"KYI", "CHA"}, "MEMBER_KIND_NOT_REGISTERED")
    if member["kind"] == "CHA":
        require(member.get("target_match") is True, "MEMBER_TARGET_UNPROVEN")
    else:
        # Imported KYI originals predate the research collector. None is proven
        # below by native canonical day/SHA; an explicit False is never ignored.
        require(
            member.get("target_match") is not False, "KYI_TARGET_EXPLICITLY_NEGATED"
        )
    return store.get_blob(member["member_sha256"])


def research_members(original):
    by_year = defaultdict(list)
    for path in sorted(original.path("receipts").glob("member-*.json")):
        member = original.read_json(path)
        if (
            member.get("kind") in {"KYI", "CHA"}
            and "2007-01-01" <= member["filename_date"] <= "2026-11-08"
        ):
            by_year[int(member["filename_date"][:4])].append(member)
    signatures = [
        (m["kind"], m["filename_date"]) for ms in by_year.values() for m in ms
    ]
    require(len(signatures) == len(set(signatures)), "RESEARCH_MEMBER_DAY_AMBIGUOUS")
    return by_year


def verify_research_sources(members, original, provenance):
    canonical = {
        (r["kind"], r["data_date"]): r["sha256"]
        for r in provenance["canonical_raw_watermark"]
        if r["bytes_verified"] is True and r["source"] == "jrdb"
    }
    archive_refs = {
        r["receipt_id"]: r
        for r in (
            original.read_json(p)
            for p in original.path("receipts").glob("archive-*.json")
        )
    }
    parents = defaultdict(list)
    kyi_canonical_matches = 0
    for member in members:
        check_member(member, original)
        if member["kind"] == "KYI":
            require(
                canonical.get(("KYI", member["filename_date"]))
                == member["member_sha256"],
                "KYI_CANONICAL_BYTES_DIFFER",
            )
            kyi_canonical_matches += 1
        else:
            parents[member["parent_archive_receipt_id"]].append(member)
    closures = []
    for parent_id, chosen in parents.items():
        parent = archive_refs[parent_id]
        require(
            parent_id == digest({k: v for k, v in parent.items() if k != "receipt_id"}),
            "ARCHIVE_RECEIPT_CHANGED",
        )
        raw = original.get_blob(parent["archive_sha256"])
        expected = {}
        for name, data in extract(
            raw, "archive.zip" if raw.startswith(b"PK") else "archive.lzh"
        ):
            if not name.lower().endswith(".txt"):
                continue
            try:
                kind, day = member_identity(name, 2026)
            except ValueError:
                continue
            if kind == "CHA" and "2007-01-01" <= day.isoformat() <= "2026-11-08":
                expected[name] = hashlib.sha256(data).hexdigest()
        actual = {m["member_name"]: m["member_sha256"] for m in chosen}
        require(expected == actual, "RESEARCH_ARCHIVE_CLOSURE_DIFFERS")
        closures.append(
            {
                "receipt_id": parent_id,
                "archive_sha256": parent["archive_sha256"],
                "members": len(chosen),
            }
        )
    return {
        "member_count": len(members),
        "kyi_canonical_matches": kyi_canonical_matches,
        "member_receipts_sha": identity_sha(members),
        "archives": closures,
    }


def build_t_year(base, members, original):
    mappings, observations = [], []
    counts = Counter()
    quarantined = []
    ready = dt.datetime.now(dt.UTC)
    for member in (m for m in members if m["kind"] == "KYI"):
        raw = check_member(member, original)
        decoded = decode_research_bytes(raw, "KYI", data_date=member["filename_date"])
        require(not decoded.rejected_rows, "KYI_RAW_KEYS_REJECTED")
        day = dt.date.fromisoformat(member["filename_date"])
        for row in decoded.rows:
            hid = horse_id_from_blood_no(
                row["validated_values"]["blood_reg_no"], race_year=day.year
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
        counts["kyi_rows"] += len(decoded.rows)
    keys = {(r["race_id"], r["horse_number"]): r for r in mappings}
    require(len(keys) == len(mappings), "KYI_NATIVE_KEYS_AMBIGUOUS")
    for member in (m for m in members if m["kind"] == "CHA"):
        raw = check_member(member, original)
        framed, rejected, _framing = split_records(
            raw, research_layout("CHA").record_length - 2
        )
        # Four observed 2008 originals have an unsupported 54-byte payload.
        # Never infer their version or pad them into the verified 62-byte layout.
        # Only this structural case is quarantined; arbitrary decode errors stay fatal.
        if (
            not framed
            and rejected
            and all(r.reason == "length" and r.actual_length == 54 for r in rejected)
        ):
            counts["cha_unsupported_layout_members"] += 1
            counts["cha_unsupported_layout_rows"] += len(rejected)
            quarantined.append(
                {
                    "member_receipt_id": member["member_receipt_id"],
                    "member_sha256": member["member_sha256"],
                    "day": member["filename_date"],
                    "reason": "UNSUPPORTED_RECORD_LENGTH",
                    "rows": len(rejected),
                    "payload_bytes": 54,
                }
            )
            continue
        decoded = decode_research_bytes(raw, "CHA", data_date=member["filename_date"])
        counts["cha_rejected_rows"] += len(decoded.rejected_rows)
        counts["cha_rows"] += len(decoded.rows)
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
            workout_day = row["validated_values"].get("workout_date")
            if isinstance(workout_day, str):
                workout_day = dt.date.fromisoformat(workout_day)
            if workout_day is not None and workout_day > day:
                counts["cha_future_workout_rows"] += 1
                continue
            target = keys.get((row["race_id"], row["horse_number"]))
            if target is None or target["race_date"] != day.isoformat():
                counts["cha_missing_kyi"] += 1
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
    observation_frame = pd.DataFrame(observations)
    if observation_frame.empty:
        result = pd.DataFrame(index=base.index)
        for name in T_FEATURES:
            result[name] = pd.Series(
                np.nan,
                index=base.index,
                dtype=object if name in T_CATEGORICAL else float,
            )
        return result, {
            "decode_counts": dict(counts),
            "bound": 0,
            "all_missing": True,
            "quarantined_members": quarantined,
        }
    bound = bind_observations(base, observation_frame, pd.DataFrame(mappings))
    built = build_features(
        base, bound.observations, groups=("T1",), mode="historical_revised"
    )
    require(
        built.frame[KEYS].equals(base[KEYS].reset_index(drop=True)), "T_KEYS_CHANGED"
    )
    return built.frame[list(T_FEATURES)], {
        "decode_counts": dict(counts),
        "binding": bound.audit,
        "feature_schema_sha": built.schema_sha,
        "features": {
            k: v for k, v in built.audit.items() if k != "used_observation_ids"
        },
        "quarantined_members": quarantined,
    }


def coverage(frame, base):
    years = pd.to_datetime(base.race_date).dt.year
    return {
        str(year): {
            "rows": int(mask.sum()),
            "any": int(frame.loc[mask].notna().any(axis=1).sum()),
            "nonmissing": {c: int(frame.loc[mask, c].notna().sum()) for c in frame},
        }
        for year in sorted(years.unique())
        for mask in [years.eq(year)]
    }


def native_anchor(base_path, provenance_path):
    """Bind both inputs to the already qualified immutable native180 registration."""
    registration_path = regular(
        ROOT / "artifacts/source-exclusive180/registration.json"
    )
    registration = json.loads(registration_path.read_bytes())
    require(
        registration.get("registration_sha") == NATIVE_REGISTRATION_SHA
        and registration["registration_sha"]
        == identity_sha(
            {k: v for k, v in registration.items() if k != "registration_sha"}
        )
        and registration.get("source_contract_sha") == CONTRACT_SHA
        and Path(registration["rows_path"]).resolve() == base_path.resolve()
        and registration["rows_file_sha"] == file_sha(base_path),
        "NATIVE_BASE_REGISTRATION_DIFFERS",
    )
    dataset_path = regular(registration["dataset_manifest_path"])
    require(
        file_sha(dataset_path) == registration["dataset_manifest_sha"],
        "NATIVE_MANIFEST_CHANGED",
    )
    dataset = json.loads(dataset_path.read_bytes())
    require(
        dataset.get("status") == "DATA_READY"
        and dataset.get("identity_bytes_verified") is True,
        "NATIVE_BASE_NOT_QUALIFIED",
    )
    export_path = regular(provenance_path.parent / "export-receipt.json")
    require(
        file_sha(export_path) == dataset["base_export_file_sha"],
        "NATIVE_EXPORT_CHANGED",
    )
    exported = json.loads(export_path.read_bytes())
    require(
        exported["files"]["provenance.json"] == file_sha(provenance_path),
        "NATIVE_PROVENANCE_CHANGED",
    )
    return {
        "registration_path": str(registration_path),
        "registration_file_sha": file_sha(registration_path),
        "registration_sha": NATIVE_REGISTRATION_SHA,
        "dataset_manifest_sha": file_sha(dataset_path),
        "export_receipt_sha": file_sha(export_path),
        "provenance_file_sha": file_sha(provenance_path),
    }


def lineage_description():
    return {
        "P": {
            "primary_spec": SED_LAYOUT.doc,
            "layout_code_sha": file_sha(
                ROOT / "scrape/src/horseracing_scrape/jrdb/layout/sed.py"
            ),
            "raw_fields": [
                "corner_1",
                "corner_2",
                "corner_3",
                "corner_4",
                "first_3f",
                "last_3f",
                "finish_order",
            ],
            "availability": "formal SED; target race date minus at least 7 days; availability proxy only",
            "current_result_as_feature": False,
            "historical_point_in_time_proven": False,
        },
        "T": {
            "primary_spec": "https://jrdb.com/program/Cha/cha_doc.txt",
            "research_layout_sha": research_layout_sha("CHA"),
            "raw_fields": [
                "workout_date",
                "reps",
                "furlongs",
                "paired_age",
                "weekday",
                "course",
                "work_kind",
                "work_state",
                "rider",
                "paired_result",
                "paired_kind",
                "paired_class",
            ],
            "availability": "historical revised pre-race CHA; prospective same-day pre09 original seal not implemented here",
            "clock_values_allowed": False,
            "provider_indices_allowed": False,
            "unverified_codes_kept_unknown": ["course", "work_state", "paired_class"],
        },
    }


def component_identity(*, base_sha, selected_path, anchor):
    return {
        "base_file_sha": base_sha,
        "sed_selected_file_sha": file_sha(selected_path),
        "native_registration_sha": anchor["registration_sha"],
        "provenance_file_sha": anchor["provenance_file_sha"],
        "schema_sha": SCHEMA_SHA,
        "source_sha": file_sha(__file__),
    }


def write_group(store, group, base, extra):
    require(not set(extra) & set(base), "FEATURE_NAME_COLLISION")
    require(
        len(extra) == len(base) and extra.index.equals(base.index),
        "ADDITION_ORDER_CHANGED",
    )
    output = pd.concat([base, extra], axis=1)
    require(output[list(base)].equals(base), "BASE_VALUES_CHANGED")
    name = f"features{group}.parquet"
    store.write_parquet(name, output)
    return {
        "path": str(store.path(name)),
        "file_sha": file_sha(store.path(name)),
        "rows": len(output),
        "numeric": list(P_FEATURES)
        if group == "P"
        else [x for x in T_FEATURES if x not in T_CATEGORICAL],
        "categorical": [] if group == "P" else list(T_CATEGORICAL),
        "coverage_by_year": coverage(extra, base),
    }


def validate_component(value, identity, group):
    require(
        value.get("status") == "COMPONENT_READY"
        and value.get("component") == group
        and value.get("identity") == identity,
        "COMPONENT_IDENTITY_CHANGED",
    )
    require(
        file_sha(regular(value["file"]["path"])) == value["file"]["file_sha"],
        "COMPONENT_FILE_CHANGED",
    )
    return value


def materialize(
    *, base_path, selected_path, original_root, provenance_path, out, component
):
    """Build one recoverable component or close verified components; never rerun a whole cycle."""
    require(component in {"P", "T", "assemble"}, "EXPLICIT_COMPONENT_REQUIRED")
    base_path, selected_path, provenance_path = map(
        regular, (base_path, selected_path, provenance_path)
    )
    base_sha = file_sha(base_path)
    anchor = native_anchor(base_path, provenance_path)
    store = ArtifactStore(Path(out).absolute())
    require(
        not store.path("manifest.json").exists(), "FEATURE_DATASET_ALREADY_COMPLETE"
    )
    identity = component_identity(
        base_sha=base_sha, selected_path=selected_path, anchor=anchor
    )
    target = f"components/{component}.json"
    if component != "assemble" and store.path(target).exists():
        return validate_component(store.read_json(target), identity, component)
    base = pd.read_parquet(base_path)
    validate_base(base)
    provenance = json.loads(provenance_path.read_bytes())
    if component == "P":
        sed, sed_proof = read_sed_sources(selected_path, provenance=provenance)
        facts, facts_audit = build_sed_facts(base, sed)
        del sed
        extra, audit = build_p_features(base, facts)
        del facts
        safe_progress(
            "P_FEATURES_BUILT",
            rows=len(base),
            features=len(P_FEATURES),
            any_rows=audit["any_feature_rows"],
        )
        file_proof = write_group(store, "P", base, extra)
        require(file_sha(base_path) == base_sha, "BASE_FILE_CHANGED_DURING_EXPORT")
        proof = {
            "status": "COMPONENT_READY",
            "component": "P",
            "identity": identity,
            "base_rows": len(base),
            "file": file_proof,
            "P_facts": facts_audit,
            "P_audit": audit,
            "SED_raw": sed_proof,
            "schema_sha": SCHEMA_SHA,
        }
        store.write_json(target, proof)
        return proof
    if component == "T":
        original_root = Path(original_root).absolute()
        require(
            original_root.is_dir() and not original_root.is_symlink(),
            "ORIGINAL_STORE_REQUIRED",
        )
        original = ArtifactStore(original_root)
        members = research_members(original)
        research_proof = verify_research_sources(
            [m for year in sorted(members) for m in members[year]], original, provenance
        )
        safe_progress(
            "RAW_RESEARCH_SOURCES_VERIFIED",
            members=research_proof["member_count"],
            kyi_canonical_matches=research_proof["kyi_canonical_matches"],
        )
        base_years = pd.to_datetime(base.race_date).dt.year
        t_frames, year_proofs = [], []
        for year in sorted(base_years.unique()):
            block = base.loc[
                base_years.eq(year), KEYS + ["days_since_last"]
            ].reset_index(drop=True)
            prefix = f"components/T-years/{year}"
            year_identity = {
                **identity,
                "year": int(year),
                "member_receipts_sha": identity_sha(members[year]),
            }
            if store.path(prefix + "/receipt.json").exists():
                proof = store.read_json(prefix + "/receipt.json")
                require(proof["identity"] == year_identity, "T_YEAR_IDENTITY_CHANGED")
                require(
                    file_sha(store.path(prefix + "/features.parquet"))
                    == proof["file_sha"],
                    "T_YEAR_FILE_CHANGED",
                )
                stored = store.read_parquet(prefix + "/features.parquet")
                require(stored[KEYS].equals(block[KEYS]), "T_YEAR_KEYS_CHANGED")
                extra = stored[list(T_FEATURES)]
            else:
                extra, audit = build_t_year(block, members[year], original)
                require(len(extra) == len(block), "T_ROWS_CHANGED")
                store.write_parquet(
                    prefix + "/features.parquet",
                    pd.concat([block[KEYS], extra], axis=1),
                )
                proof = {
                    "status": "T_YEAR_COMPLETE",
                    "identity": year_identity,
                    "rows": len(block),
                    "audit": audit,
                    "file_sha": file_sha(store.path(prefix + "/features.parquet")),
                }
                store.write_json(prefix + "/receipt.json", proof)
            extra.index = base.index[base_years.eq(year)]
            t_frames.append(extra)
            year_proofs.append(
                {
                    "year": int(year),
                    "receipt_file_sha": file_sha(store.path(prefix + "/receipt.json")),
                    "receipt_path": str(store.path(prefix + "/receipt.json")),
                    **proof,
                }
            )
            safe_progress(
                "T_YEAR_BUILT",
                year=int(year),
                rows=len(block),
                any_rows=int(extra.notna().any(axis=1).sum()),
            )
        extra = pd.concat(t_frames).reindex(base.index)
        require(len(extra) == len(base), "T_TOTAL_ROWS_CHANGED")
        file_proof = write_group(store, "T", base, extra)
        require(file_sha(base_path) == base_sha, "BASE_FILE_CHANGED_DURING_EXPORT")
        proof = {
            "status": "COMPONENT_READY",
            "component": "T",
            "identity": identity,
            "base_rows": len(base),
            "file": file_proof,
            "schema_sha": SCHEMA_SHA,
            "research_raw": research_proof,
            "T_years": year_proofs,
        }
        store.write_json(target, proof)
        return proof
    components = {
        g: validate_component(store.read_json(f"components/{g}.json"), identity, g)
        for g in ("P", "T")
    }
    for group, part in components.items():
        output = pd.read_parquet(part["file"]["path"])
        require(output[list(base)].equals(base), "ASSEMBLED_BASE_VALUES_CHANGED")
        columns = P_FEATURES if group == "P" else T_FEATURES
        require(list(output) == [*list(base), *columns], "ASSEMBLED_SCHEMA_CHANGED")
        del output
    lineage = lineage_description()
    store.write_json("lineage.json", lineage)
    store.write_json(
        "raw-source-audit.json",
        {
            "SED": components["P"]["SED_raw"],
            "KYI_CHA": components["T"]["research_raw"],
            "T_years": components["T"]["T_years"],
        },
    )
    require(file_sha(base_path) == base_sha, "BASE_FILE_CHANGED_DURING_EXPORT")
    proof = {
        "status": "DATA_READY",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "definition": DEFINITION,
        "schema_sha": SCHEMA_SHA,
        "script_sha": file_sha(__file__),
        "base_path": str(base_path),
        "base_file_sha": base_sha,
        "native_anchor": anchor,
        "base_columns_unchanged": list(base),
        "base_rows": len(base),
        "files": {g: part["file"] for g, part in components.items()},
        "P_facts": components["P"]["P_facts"],
        "P_audit": components["P"]["P_audit"],
        "lineage_sha": file_sha(store.path("lineage.json")),
        "raw_source_audit_sha": file_sha(store.path("raw-source-audit.json")),
        "component_receipts": {
            g: {
                "path": str(store.path(f"components/{g}.json")),
                "file_sha": file_sha(store.path(f"components/{g}.json")),
            }
            for g in ("P", "T")
        },
        "attempt_evidence": [
            {"path": str(path), "file_sha": file_sha(path)}
            for path in sorted(store.root.glob("attempt-*.json"))
        ],
        "historical_point_in_time_proven": False,
        "legacy_mapping_reads": 0,
        "legacy_derived_shard_reads": 0,
        "HTTP": 0,
        "database_reads": 0,
        "database_writes": 0,
        "fits": 0,
    }
    store.write_json("manifest.json", proof)
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--sed-selected", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--base-provenance", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--component", choices=("P", "T", "assemble"), required=True)
    args = parser.parse_args(argv)
    store = ArtifactStore(args.out.absolute())
    attempt = 1
    while list(store.root.glob(f"attempt-{attempt:04d}.*.json")):
        attempt += 1
    prefix = f"attempt-{attempt:04d}"
    started = {
        "status": "STARTED",
        "component": args.component,
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "source_sha": file_sha(__file__),
        "schema_sha": SCHEMA_SHA,
        "HTTP": 0,
        "database_writes": 0,
        "fits": 0,
    }
    store.write_json(prefix + ".started.json", started)
    try:
        with deny_legacy_and_external_access() as guards:
            proof = materialize(
                base_path=args.base,
                selected_path=args.sed_selected,
                original_root=args.original_root,
                provenance_path=args.base_provenance,
                out=args.out,
                component=args.component,
            )
        safe_progress(
            "FEATURE_DATASET_COMPLETE"
            if args.component == "assemble"
            else "FEATURE_COMPONENT_COMPLETE",
            rows=proof["base_rows"],
            schema_sha=SCHEMA_SHA,
            guards=guards,
        )
        store.write_json(
            prefix + ".complete.json",
            {
                "status": "COMPLETE",
                "result_file_sha": file_sha(
                    store.path(
                        "manifest.json"
                        if args.component == "assemble"
                        else f"components/{args.component}.json"
                    )
                ),
                "guards": guards,
            },
        )
        return 0
    except Exception as error:
        reason = (
            str(error) if isinstance(error, FeatureNotReady) else type(error).__name__
        )
        store.write_json(
            prefix + ".refused.json",
            {
                "status": "REFUSED",
                "reason": reason,
                "source_sha": started["source_sha"],
                "schema_sha": SCHEMA_SHA,
                "at": dt.datetime.now(dt.UTC).isoformat(),
                "HTTP": 0,
                "database_writes": 0,
                "fits": 0,
            },
        )
        safe_progress(
            "FEATURE_DATASET_REFUSED",
            reason=reason,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
