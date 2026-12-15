"""Formal-SED past facts for the explicitly adopted native112/P128 blend.

The independent history watermark below is deliberately distinct from the77
history. JRA official results may verify identities/results, never supply JRDB
estimated first3f or corner positions. Only the target-day morning coordinator
can collect a missing current-year formal source and seal a whole entry field.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.sed import LAYOUT as SED_LAYOUT
from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.dataset import native_frame_sha
from horseracing_live.source_exclusive180_seal import fast_frame_sha

from . import past_io as C

ROOT = Path(__file__).resolve().parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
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
    [f"jrdb181_p_prev_{x}" for x in METRICS]
    + [f"jrdb181_p_mean3_{x}" for x in METRICS]
    + ["jrdb181_p_eligible_source_count_max3", "jrdb181_p_days_since_source_race"]
)
FACT_COLUMNS = KEYS + list(METRICS) + ["source_exists"]
SCHEMA_SHA = identity_sha(
    {
        "version": "source-adoption187-formal-sed-p16-v1",
        "features": P_FEATURES,
        "metrics": METRICS,
        "lag_days": 7,
        "last_n": 3,
        "mean": "valid values,min_periods1",
        "source_count": "eligible formal source races,max3",
        "unknown_measurements_skip_source": False,
        "official_estimated_first3f_substitute": False,
        "morning_cutoff": "strictly before09:00JST",
        "request_cutoff": "08:55JST",
    }
)
SELECTED = ROOT / "artifacts/source-exclusive180/dataset-base/selected-files.json"
PROVENANCE = ROOT / "artifacts/source-exclusive180/dataset-base/provenance.json"
REFERENCE_MANIFEST = ROOT / "artifacts/jrdb-feature-probe181/dataset/manifest.json"
REFERENCE_MANIFEST_SHA = (
    "ad3eb5be57c533bf6eeea2e7b1d3aa5f6c88c44a067a747e62da754ce9d9328b"
)
BASE_THROUGH = dt.date(2026, 11, 8)


class PastNotReady(ValueError):
    """Only fixed first-party codes leave an unattended run."""


def require(ok, code):
    if not ok:
        raise PastNotReady(code)


def file_sha(path):
    return C.file_sha(path)


def read(path):
    return C.read(path)


def sealed(value, key):
    require(
        value.get(key) == identity_sha({k: v for k, v in value.items() if k != key}),
        "PAST_SELF_SEAL_CHANGED",
    )
    return value


def required_code_paths():
    from horseracing_scrape.jrdb import (
        decode,
        ids,
        models,
        errors,
        profile,
        files,
        fetch,
        request_gate,
        policy,
        blackout,
    )
    from horseracing_scrape import fetch as common_fetch
    from horseracing_scrape.jrdb import layout
    from horseracing_scrape.jrdb.layout import sed
    from horseracing_training.jrdb_feature_cycle179 import records, store
    from horseracing_training.source_exclusive180 import dataset
    from horseracing_live import source_exclusive180_seal
    from scripts.jrdb179_forward import capture, common as forward_common

    return {
        str(Path(p).resolve())
        for p in (
            __file__,
            C.__file__,
            decode.__file__,
            ids.__file__,
            models.__file__,
            errors.__file__,
            profile.__file__,
            files.__file__,
            fetch.__file__,
            request_gate.__file__,
            layout.__file__,
            sed.__file__,
            records.__file__,
            store.__file__,
            dataset.__file__,
            source_exclusive180_seal.__file__,
            capture.__file__,
            policy.__file__,
            blackout.__file__,
            forward_common.__file__,
            common_fetch.__file__,
        )
    }


def _pins():
    return {p: file_sha(p) for p in sorted(required_code_paths())}


def _verify_pins(value):
    pins = value.get("code_hashes", {})
    require(
        set(pins) == required_code_paths()
        and all(file_sha(p) == h for p, h in pins.items()),
        "PAST_BUILDER_SOURCE_CHANGED",
    )


def _now(clock, day=None, *, creating=False, sending=False):
    now = aware_utc(clock())
    if day is not None:
        local = now.astimezone(JST)
        require(local.date() == day, "PAST_ACTUAL_TARGET_DAY_REQUIRED")
        if creating:
            require(
                local.time().replace(tzinfo=None) < dt.time(9), "PAST_SEAL_AFTER_0900"
            )
        if sending:
            require(
                local.time().replace(tzinfo=None) <= dt.time(8, 55),
                "PAST_REQUEST_CUTOFF",
            )
    return now


def _wall_now():
    return dt.datetime.now(dt.UTC)


def _real_record_clock(clock, day):
    """Genuine transport cannot use an injected receipt or generation time."""
    wall = _now(_wall_now, day)
    require(
        abs((_now(clock, day) - wall).total_seconds()) <= 2,
        "PAST_REAL_CLOCK_DIFFERS",
    )
    return _wall_now


def _keys(frame, *, unique_horse_date=True):
    require(
        set(KEYS) <= set(frame) and not frame.duplicated(KEYS[:3]).any(),
        "PAST_NATIVE_KEYS_AMBIGUOUS",
    )
    result = frame[KEYS].copy().reset_index(drop=True)
    result["race_date"] = pd.to_datetime(result.race_date).dt.date.astype(str)
    require(
        result.race_id.astype(str).str.fullmatch(r"[0-9]{12}").all()
        and result.horse_id.astype(str).str.fullmatch(r"[0-9]{10}").all()
        and pd.to_numeric(result.horse_number).between(1, 18).all(),
        "PAST_NATIVE_KEY_FORMAT_INVALID",
    )
    if unique_horse_date:
        require(
            not result.duplicated(["horse_id", "race_date"]).any(),
            "PAST_HORSE_DATE_AMBIGUOUS",
        )
    return result


def decode_sed(raw, day):
    """The181 allowlist and missing-value semantics, without its historical date cap."""
    records, bad, _ = split_records(raw, SED_LAYOUT.record_length - 2)
    require(not bad and len(records) > 0, "PAST_SED_FRAMING_INVALID")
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
    fields = [f for f in SED_LAYOUT.fields if f.name in names]
    rows = []
    for line, _number, data in records:
        values = {f.name: decode_field(data, f, line) for f in fields}
        rid = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue  # Same181 handling of an out-of-native-scope race key.
        require(values["race_date"] == day, "PAST_SED_ROW_DAY_DIFFERS")
        hid = horse_id_from_blood_no(values["blood_reg_no"], race_year=day.year)
        require(
            hid is not None
            and values["horse_number"] is not None
            and 1 <= int(values["horse_number"]) <= 18,
            "PAST_SED_NATIVE_ID_INVALID",
        )
        rows.append(
            {
                "race_id": rid,
                "horse_id": hid,
                "horse_number": int(values["horse_number"]),
                "race_date": day.isoformat(),
                **{
                    x: values[x]
                    for x in names - {"horse_number", "blood_reg_no", "race_date"}
                },
            }
        )
    frame = pd.DataFrame(rows)
    _keys(frame, unique_horse_date=False)
    return frame


def facts_from_sed(native, sed):
    """Exactly181 facts: first packed corner stays missing, final uses last valid slot."""
    base = native.copy().reset_index(drop=True)
    base["race_date"] = pd.to_datetime(base.race_date).dt.date.astype(str)
    _keys(base)
    if "field_size" not in base:
        base["field_size"] = base.groupby("race_id").horse_id.transform("size")
    source = base[KEYS + ["field_size", "result_status"]].merge(
        sed, on=KEYS, how="left", validate="one_to_one", sort=False, indicator=True
    )
    require(source[KEYS].equals(base[KEYS]), "PAST_SED_KEY_JOIN_CHANGED")
    if "finish_order" in base:
        checked = source.result_status.eq("finished") & source._merge.eq("both")
        require(
            pd.to_numeric(source.finish_order, errors="coerce")
            .loc[checked]
            .eq(pd.to_numeric(base.finish_order, errors="coerce").loc[checked])
            .all(),
            "PAST_FORMAL_FINISH_DIFFERS",
        )
    sizes = pd.to_numeric(source.field_size, errors="coerce")
    full = source.groupby("race_id").horse_id.transform("size").eq(
        sizes
    ) & source._merge.eq("both")
    full = full.groupby(source.race_id).transform("all")
    corners = pd.DataFrame(index=source.index)
    for name in ("corner_1", "corner_2", "corner_3", "corner_4"):
        value = pd.to_numeric(source[name], errors="coerce")
        corners[name] = value.where(
            value.ge(1) & value.le(sizes) & value.eq(np.floor(value))
        )
    early, final = corners.corner_1, corners.ffill(axis=1).iloc[:, -1]
    result = source[KEYS].copy()
    result["early_position_frac"] = early / sizes
    result["final_recorded_position_frac"] = final / sizes
    result["position_gain_frac"] = (early - final) / sizes
    for original, name in (
        ("first_3f", "estimated_first3f_rank_frac"),
        ("last_3f", "last3f_rank_frac"),
    ):
        values = pd.to_numeric(source[original], errors="coerce")
        valid = (
            (full & values.gt(0) & np.isfinite(values))
            .groupby(source.race_id)
            .transform("all")
        )
        result[name] = (
            values.groupby(source.race_id).rank(method="average", ascending=True)
            / sizes
        ).where(valid)
    result["pace_rank_balance"] = (
        result.estimated_first3f_rank_frac - result.last3f_rank_frac
    )
    finish = pd.to_numeric(source.finish_order, errors="coerce")
    finish = finish.where(
        source.result_status.eq("finished")
        & finish.ge(1)
        & finish.le(sizes)
        & finish.eq(np.floor(finish))
    )
    result["finish_gain_from_final_corner_frac"] = (final - finish) / sizes
    result["source_exists"] = source._merge.eq("both")
    return result


def p_features(targets, facts):
    """Seven-day as-of, source-count max3, valid-value mean of last three sources."""
    base = _keys(targets)
    _keys(facts)
    require(set(FACT_COLUMNS) <= set(facts), "PAST_FACT_COLUMNS_MISSING")
    # Target-only filtering is lossless and bounds live per-race memory/work.
    sources = facts.loc[facts.source_exists & facts.horse_id.isin(base.horse_id)].copy()
    sources["_day"] = pd.to_datetime(sources.race_date).to_numpy(dtype="datetime64[D]")
    sources = sources.sort_values(["horse_id", "_day", "race_id"])
    groups = {hid: part for hid, part in sources.groupby("horse_id", sort=False)}
    result = np.full((len(base), len(P_FEATURES)), np.nan)
    indexed = base.assign(_row=np.arange(len(base)))
    for hid, targets in indexed.groupby("horse_id", sort=False):
        past = groups.get(hid)
        if past is None or past.empty:
            continue
        dates = past._day.to_numpy(dtype="datetime64[D]")
        days = pd.to_datetime(targets.race_date).to_numpy(dtype="datetime64[D]")
        previous = (
            np.searchsorted(dates, days - np.timedelta64(7, "D"), side="right") - 1
        )
        found = previous >= 0
        if not found.any():
            continue
        loc, offsets = targets._row.to_numpy()[found], previous[found]
        matrix = past[list(METRICS)].to_numpy(float)
        means = pd.DataFrame(matrix).rolling(3, min_periods=1).mean().to_numpy(float)
        result[loc, :7] = matrix[offsets]
        result[loc, 7:14] = means[offsets]
        result[loc, 14] = np.minimum(offsets + 1, 3)
        age = (days[found] - dates[offsets]).astype(int)
        require((age >= 7).all(), "PAST_FUTURE_SOURCE")
        result[loc, 15] = age
    return pd.concat([base, pd.DataFrame(result, columns=P_FEATURES)], axis=1)


def _metadata(path, doc):
    return {
        "manifest_path": str(Path(path).absolute()),
        "file_sha": file_sha(path),
        "receipt_sha": doc["receipt_sha"],
    }


def build_base(out, *, clock=lambda: dt.datetime.now(dt.UTC)):
    out = Path(out).absolute()
    require(
        out.is_relative_to(ROOT / "artifacts/source-adoption187")
        and ".." not in out.parts,
        "PAST_BASE_OUTPUT_SCOPE_INVALID",
    )
    started = _now(clock)
    require(
        file_sha(REFERENCE_MANIFEST) == REFERENCE_MANIFEST_SHA,
        "PAST_PARENT_PROOF_CHANGED",
    )
    reference = read(REFERENCE_MANIFEST)
    require(reference["status"] == "DATA_READY", "PAST_PARENT_NOT_READY")
    require(
        file_sha(reference["base_path"]) == reference["base_file_sha"],
        "PAST_BASE_DATA_CHANGED",
    )
    provenance = read(PROVENANCE)
    require(
        provenance["canonical_raw_watermark_sha"]
        == identity_sha(provenance["canonical_raw_watermark"]),
        "PAST_CANONICAL_WATERMARK_CHANGED",
    )
    canonical = {
        (x["kind"], x["data_date"]): x["sha256"]
        for x in provenance["canonical_raw_watermark"]
        if x["source"] == "jrdb" and x["bytes_verified"] is True
    }
    selected = json.loads(C.regular(SELECTED).read_bytes())
    refs, frames, days = [], [], set()
    pins = _pins()
    for item in selected:
        receipt = item["receipt"]
        if receipt["kind"] != "SED":
            continue
        day = dt.date.fromisoformat(receipt["data_date"])
        require(
            item["receipt_sha"] == identity_sha(receipt)
            and receipt["source"] == "jrdb"
            and receipt["edition"] == "formal"
            and receipt["selected"] is True
            and receipt["status"] in {"applied", "partially_applied"}
            and day <= BASE_THROUGH
            and day not in days
            and aware_utc(receipt["fetched_at"]) <= started
            and canonical.get(("SED", day.isoformat())) == receipt["sha256"]
            and file_sha(item["path"]) == receipt["sha256"],
            "PAST_BASE_FORMAL_SOURCE_INVALID",
        )
        frames.append(decode_sed(C.regular(item["path"]).read_bytes(), day))
        refs.append(copy.deepcopy(item))
        days.add(day)
    require(
        len(refs) == 2144 and max(days) == BASE_THROUGH,
        "PAST_BASE_DAY_COVERAGE_CHANGED",
    )
    native = pd.read_parquet(reference["base_path"])
    facts = facts_from_sed(native, pd.concat(frames, ignore_index=True))
    require(facts.source_exists.all(), "PAST_BASE_NATIVE_SOURCE_MISSING")
    # A fresh implementation cannot enter service on merely matching column names.
    expected_info = reference["files"]["P"]
    require(
        file_sha(expected_info["path"]) == expected_info["file_sha"],
        "PAST_REFERENCE_FEATURES_CHANGED",
    )
    expected = pd.read_parquet(expected_info["path"], columns=list(P_FEATURES))
    actual = p_features(native[KEYS], facts)[list(P_FEATURES)]
    require(actual.equals(expected), "PAST_181_ALL_CELL_REPLAY_DIFFERS")
    store = ArtifactStore(Path(out).absolute())
    require(not store.path("base-bundle.json").exists(), "PAST_BASE_OUTPUT_USED")
    facts_path = store.write_parquet(
        "formal-facts.parquet",
        facts.sort_values(["horse_id", "race_date", "race_id"]).reset_index(drop=True),
    )
    require(
        native_frame_sha(pd.read_parquet(facts_path)) == native_frame_sha(facts),
        "PAST_BASE_PERSISTENCE_CHANGED",
    )
    proof_path = store.write_json("formal-originals.json", {"selected": refs})
    completed = _now(clock)
    require(_pins() == pins and started <= completed, "PAST_BASE_BUILD_SOURCE_CHANGED")
    doc = {
        "status": "SEALED_FORMAL_PAST_BASE",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "schema_sha": SCHEMA_SHA,
        "started_at": started.isoformat(),
        "observed_at": completed.isoformat(),
        "through": BASE_THROUGH.isoformat(),
        "days": sorted(d.isoformat() for d in days),
        "facts_path": str(facts_path),
        "facts_file_sha": file_sha(facts_path),
        "facts_rows": len(facts),
        "facts_frame_sha": native_frame_sha(facts),
        "proof_path": str(proof_path),
        "proof_file_sha": file_sha(proof_path),
        "reference_manifest_file_sha": REFERENCE_MANIFEST_SHA,
        "reference_181_all_cells_equal": True,
        "code_hashes": pins,
        "historical_point_in_time_proven": False,
        "availability_evidence": "OBSERVED_AND_SEALED_NOW",
        "HTTP": 0,
        "database_reads": 0,
        "new_fits": 0,
    }
    doc["receipt_sha"] = identity_sha(doc)
    path = store.write_json("base-bundle.json", doc)
    return _metadata(path, doc), path


def _read_base_facts(path, horse_ids):
    if horse_ids is not None and not horse_ids:
        import pyarrow.parquet as parquet

        # Arrow infers an empty ``in`` set as null, which cannot bind to
        # large_string horse IDs. Read only the schema; preserve its exact
        # pandas dtypes without scanning any fact data pages.
        return (
            parquet.ParquetFile(path)
            .schema_arrow.empty_table()
            .select(FACT_COLUMNS)
            .to_pandas()
        )
    filters = [("horse_id", "in", sorted(horse_ids))] if horse_ids is not None else None
    return pd.read_parquet(path, columns=FACT_COLUMNS, filters=filters)


def _open_base(metadata, clock, *, horse_ids=None):
    path = C.regular(metadata["manifest_path"])
    require(file_sha(path) == metadata["file_sha"], "PAST_BASE_MANIFEST_CHANGED")
    doc = sealed(read(path), "receipt_sha")
    require(
        doc["receipt_sha"] == metadata["receipt_sha"]
        and doc["status"] == "SEALED_FORMAL_PAST_BASE"
        and doc["schema_sha"] == SCHEMA_SHA
        and doc["source_contract_sha"] == CONTRACT_SHA
        and doc["source_contract_version"] == VERSION
        and doc["through"] == BASE_THROUGH.isoformat()
        and doc["reference_manifest_file_sha"] == REFERENCE_MANIFEST_SHA
        and doc["reference_181_all_cells_equal"] is True,
        "PAST_BASE_CONTRACT_INVALID",
    )
    _verify_pins(doc)
    require(
        aware_utc(doc["started_at"]) <= aware_utc(doc["observed_at"]) <= _now(clock),
        "PAST_BASE_AVAILABILITY_IN_FUTURE",
    )
    require(
        file_sha(doc["facts_path"]) == doc["facts_file_sha"]
        and file_sha(doc["proof_path"]) == doc["proof_file_sha"],
        "PAST_BASE_FILES_CHANGED",
    )
    proof = read(doc["proof_path"])
    refs = proof["selected"]
    require(
        len(refs) == 2144
        and {x["receipt"]["data_date"] for x in refs} == set(doc["days"]),
        "PAST_BASE_SOURCE_CLOSURE_INVALID",
    )
    # A sealed facts file remains tied to the originals, not only to an old path.
    for item in refs:
        receipt = item["receipt"]
        require(
            item["receipt_sha"] == identity_sha(receipt)
            and receipt["edition"] == "formal"
            and receipt["source"] == "jrdb"
            and file_sha(item["path"]) == receipt["sha256"]
            and aware_utc(receipt["fetched_at"]) <= aware_utc(doc["observed_at"]),
            "PAST_BASE_ORIGINAL_CHANGED",
        )
    facts = _read_base_facts(doc["facts_path"], horse_ids)
    _keys(facts)
    return doc, facts


def required_days(activation, day):
    cutoff = day - dt.timedelta(days=7)
    calendar = activation["official_calendar"]
    require(
        calendar["source"] == "jra_official"
        and calendar["status"] == "OFFICIAL_CALENDAR_VERIFIED"
        and dt.date.fromisoformat(calendar["coverage_from"])
        <= BASE_THROUGH + dt.timedelta(days=1)
        and dt.date.fromisoformat(calendar["coverage_through"]) >= cutoff,
        "PAST_VERIFIED_CALENDAR_REQUIRED",
    )
    return sorted(
        dt.date.fromisoformat(d)
        for d in calendar["venues_by_day"]
        if BASE_THROUGH < dt.date.fromisoformat(d) <= cutoff
    )


def _entry(activation, entry):
    day = dt.date.fromisoformat(entry["day"])
    meta = activation.get("entry_receipts", {}).get(day.isoformat(), {})
    require(
        meta.get("semantic_sha") == identity_sha(entry)
        and entry.get("status") == "COMMITTED"
        and entry.get("decode_profile") == "jrdb_canonical"
        and entry.get("legacy_mapping_dependency") is False
        and entry.get("source_contract_sha") == CONTRACT_SHA
        and entry.get("source_contract_version") == VERSION,
        "PAST_NATIVE_ENTRY_NOT_REGISTERED",
    )
    require(
        aware_utc(entry["observed_at"]) <= dt.datetime.combine(day, dt.time(9), JST),
        "PAST_ENTRY_AFTER_0900",
    )
    rows = pd.DataFrame(entry["native_rows"])
    require(
        len(rows) == entry["entries"]
        and rows.race_id.nunique() == entry["races"]
        and rows.entry_status.isin(["started", "cancelled", "excluded"]).all(),
        "PAST_ENTRY_SCOPE_INCOMPLETE",
    )
    rows = _keys(rows.loc[rows.entry_status.eq("started")])
    require(
        len(rows) > 0 and rows.race_date.eq(day.isoformat()).all(),
        "PAST_ENTRY_DAY_DIFFERS",
    )
    return day, rows, meta["semantic_sha"]


def _history(history, activation):
    raw = history.raw_rows if hasattr(history, "raw_rows") else history
    require(
        isinstance(raw, pd.DataFrame)
        and set(KEYS + ["result_status", "finish_order"]) <= set(raw),
        "PAST_NATIVE_HISTORY_REQUIRED",
    )
    _keys(raw)
    if hasattr(history, "audit"):
        require(
            history.audit.get("raw_rows_sha") == activation["history_raw_rows_sha"]
            and history.audit.get("fast_frame_sha") == fast_frame_sha(raw),
            "PAST_NATIVE_HISTORY_CHANGED",
        )
    else:
        require(
            file_sha(activation["history_raw_path"])
            == activation["history_raw_file_sha"],
            "PAST_HISTORY_BYTES_CHANGED",
        )
    require(
        pd.to_datetime(raw.race_date).dt.date.max()
        < dt.date.fromisoformat(activation["serving_through"]) + dt.timedelta(days=1),
        "PAST_HISTORY_SCOPE_INVALID",
    )
    return raw


def _contract(activation):
    require(
        activation.get("source_contract_sha") == CONTRACT_SHA
        and activation.get("source_contract_version") == VERSION
        and activation.get("past_schema_sha") == SCHEMA_SHA
        and isinstance(activation.get("past_base_bundle"), dict),
        "PAST_REGISTERED_CONTRACT_REQUIRED",
    )


def _unpack_sed(packed, name, day):
    require(name == f"SED{day:%y%m%d}.zip", "PAST_ARCHIVE_NAME_DIFFERS")
    try:
        with zipfile.ZipFile(io.BytesIO(packed)) as archive:
            names = archive.namelist()
            require(
                len(names) == len(set(names))
                and all("/" not in n and "\\" not in n for n in names),
                "PAST_ARCHIVE_MEMBER_PATH_INVALID",
            )
            expected = f"SED{day:%y%m%d}.txt"
            allowed = {expected.lower(), f"SRB{day:%y%m%d}.txt".lower()}
            texts = [n for n in names if n.lower().endswith(".txt")]
            require(
                expected.lower() in {n.lower() for n in texts}
                and all(n.lower() in allowed for n in texts)
                and len([n for n in names if n.lower() == expected.lower()]) == 1,
                "PAST_ARCHIVE_MEMBER_SCOPE_INVALID",
            )
            return archive.read(next(n for n in names if n.lower() == expected.lower()))
    except (zipfile.BadZipFile, KeyError, RuntimeError):
        raise PastNotReady("PAST_ARCHIVE_INVALID") from None


def _source_replay(path, native, clock, target_day):
    from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single
    from horseracing_scrape.jrdb.files import sed_edition

    doc = sealed(read(path), "receipt_sha")
    require(
        doc["status"] == "CAPTURED_FORMAL_NATIVE_SED"
        and doc["kind"] == "SED"
        and doc["source"] == "jrdb"
        and doc["schema_sha"] == SCHEMA_SHA,
        "PAST_FORMAL_RECEIPT_INVALID",
    )
    day = dt.date.fromisoformat(doc["data_date"])
    times = [aware_utc(doc[k]) for k in ("requested_at", "fetched_at", "processed_at")]
    require(
        times == sorted(times)
        and times[-1] <= _now(clock)
        and times[-1] <= dt.datetime.combine(target_day, dt.time(9), JST)
        and day.year == target_day.year
        and day <= target_day - dt.timedelta(days=7)
        and sed_edition(day, times[1]) == "formal"
        and doc["source_url_sha256"] == source_url_sha256(url_single("SED", day)),
        "PAST_FORMAL_AVAILABILITY_INVALID",
    )
    require(
        file_sha(doc["archive_path"]) == doc["archive_sha"]
        and file_sha(doc["member_path"]) == doc["member_sha"],
        "PAST_FORMAL_BYTES_CHANGED",
    )
    raw = _unpack_sed(
        C.regular(doc["archive_path"]).read_bytes(), doc["archive_name"], day
    )
    require(
        hashlib.sha256(raw).hexdigest() == doc["member_sha"],
        "PAST_ARCHIVE_MEMBER_DIFFERS",
    )
    sed = decode_sed(raw, day)
    # A merely successful ZIP GET cannot relabel an empty速報 as a formal source.
    require(
        pd.to_numeric(sed.first_3f, errors="coerce").gt(0).any()
        and pd.to_numeric(sed.last_3f, errors="coerce").gt(0).any(),
        "PAST_FORMAL_DETAIL_UNAVAILABLE",
    )
    selected = native.loc[pd.to_datetime(native.race_date).dt.date.eq(day)].copy()
    require(len(selected) > 0, "PAST_NATIVE_SOURCE_DAY_MISSING")
    facts = facts_from_sed(selected, sed)
    require(facts.source_exists.all(), "PAST_FORMAL_NATIVE_FIELD_INCOMPLETE")
    return doc, facts


def _policy(settings, day, clock, *, sending=False):
    now = _now(clock, day, creating=True, sending=sending)
    if settings.get("policy_file_sha") is not None:
        require(
            file_sha(settings["policy_path"]) == settings["policy_file_sha"],
            "PAST_POLICY_CHANGED",
        )
    policy = read(settings["policy_path"])
    require(
        policy.get("jrdb_enabled") is True
        and policy.get("collection_paused") is False
        and day.isoformat() in policy.get("capture_only_dates", [])
        and float(policy.get("jrdb_interval_seconds", 0)) >= 5,
        "PAST_COLLECTION_POLICY_REFUSED",
    )
    return policy, now


def _capture_one(
    settings, day, source_day, target, state_path, state, fetcher, clock, native
):
    from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single

    # The URL is shared across forecast days. A fresh day directory must never
    # reset a supplier refusal, an unconfirmed send or the four-attempt budget.
    with C.lock(target / "source.lock"):
        existing = target / "source.json"
        if existing.exists():
            return existing
        control_path = target / "control.json"
        control = (
            sealed(read(control_path), "control_sha")
            if control_path.exists()
            else {
                "kind": "SED",
                "source_day": source_day.isoformat(),
                "source_url_sha256": source_url_sha256(url_single("SED", source_day)),
                "attempts": 0,
                "status": "READY",
            }
        )
        require(
            control.get("kind") == "SED"
            and control.get("source_day") == source_day.isoformat()
            and control.get("source_url_sha256")
            == source_url_sha256(url_single("SED", source_day))
            and type(control.get("attempts")) is int
            and 0 <= control["attempts"] <= 4
            and control.get("status") in {
                "READY", "STARTED", "TERMINAL", "NOT_PUBLISHED",
                "NOT_PUBLISHED_DETAIL", "CAPTURED",
            }
            and (control["status"] != "READY" or control["attempts"] == 0),
            "PAST_SOURCE_CONTROL_INVALID",
        )
        return _capture_locked(
            settings, day, source_day, target, state_path, state, fetcher,
            clock, native, control,
        )


def _save_source_control(target, control):
    control["control_sha"] = identity_sha(
        {k: v for k, v in control.items() if k != "control_sha"}
    )
    C.write(target / "control.json", control)


def _capture_locked(
    settings, day, source_day, target, state_path, state, fetcher, clock, native, item
):
    from horseracing_scrape.jrdb.fetch import JrdbFetcher, source_url_sha256, url_single
    from horseracing_scrape.jrdb.files import sed_edition
    from horseracing_scrape.jrdb.errors import JrdbNotFound
    from horseracing_scrape.fetch import FetchRefused
    from horseracing_scrape.jrdb.request_gate import GateRefused

    real_transport = isinstance(fetcher, JrdbFetcher)
    if real_transport:
        clock = _real_record_clock(clock, day)
    source_key = source_day.isoformat()
    state.setdefault("sources", {})[source_key] = copy.deepcopy(item)
    require(
        item.get("status") in {"READY", "NOT_PUBLISHED", "NOT_PUBLISHED_DETAIL"},
        "PAST_SEND_REQUIRES_RECONCILIATION",
    )
    require(item["attempts"] < 4, "PAST_SOURCE_ATTEMPTS_EXHAUSTED")
    _policy(settings, day, clock, sending=True)
    require(
        sed_edition(source_day, _now(clock)) == "formal",
        "PAST_FORMAL_NOT_YET_AVAILABLE",
    )
    url = url_single("SED", source_day)
    request_times = []
    original = getattr(fetcher, "_before_send", None)
    original_clock = getattr(fetcher, "_clock", None)

    def before_send(actual):
        require(
            actual == url and not request_times, "PAST_UNREGISTERED_OR_REPEATED_SEND"
        )
        policy, now = _policy(settings, day, clock, sending=True)
        require(
            float(fetcher.min_interval_s) >= float(policy["jrdb_interval_seconds"]),
            "PAST_SHARED_INTERVAL_INVALID",
        )
        require(
            sed_edition(source_day, now) == "formal", "PAST_FORMAL_NOT_YET_AVAILABLE"
        )
        if original is not None:
            original(actual)
        # Reservation precedes the only send; a crash is never automatically repeated.
        item.update(
            attempts=item["attempts"] + 1,
            status="STARTED",
            requested_at=now.isoformat(),
        )
        # This fsynced source-wide reservation survives both a process crash
        # and switching the target day before any transport may occur.
        _save_source_control(target, item)
        state["sources"][source_key] = copy.deepcopy(item)
        state["state_sha"] = identity_sha(
            {k: v for k, v in state.items() if k != "state_sha"}
        )
        C.write(state_path, state)
        request_times.append(now)

    fetcher._before_send = before_send
    if real_transport:
        # JrdbFetcher stamps its response only after the real GET completes.
        fetcher._clock = _wall_now
    count = fetcher.requests_sent
    try:
        response = fetcher.get(url)
        require(
            len(request_times) == 1 and fetcher.requests_sent - count == 1,
            "PAST_EXACTLY_ONE_GET_REQUIRED",
        )
        require(
            response is not None and response.url_sha256 == source_url_sha256(url),
            "PAST_RESPONSE_ENDPOINT_DIFFERS",
        )
        store = ArtifactStore(target / f"attempts/{day.isoformat()}-{item['attempts']}")
        archive = store.write_bytes("archive.zip", response.raw)
        member = _unpack_sed(response.raw, response.name, source_day)
        member_path = store.write_bytes(f"SED{source_day:%y%m%d}.txt", member)
        processed = _now(clock, day, creating=True)
        fetched = aware_utc(response.fetched_at)
        require(
            request_times[0] <= fetched <= processed
            and sed_edition(source_day, fetched) == "formal",
            "PAST_FORMAL_FETCH_TIMING_INVALID",
        )
        doc = {
            "status": "CAPTURED_FORMAL_NATIVE_SED",
            "kind": "SED",
            "source": "jrdb",
            "schema_sha": SCHEMA_SHA,
            "data_date": source_key,
            "archive_name": response.name,
            "source_url_sha256": response.url_sha256,
            "requested_at": request_times[0].isoformat(),
            "fetched_at": fetched.isoformat(),
            "processed_at": processed.isoformat(),
            "archive_path": str(archive),
            "archive_sha": file_sha(archive),
            "member_path": str(member_path),
            "member_sha": file_sha(member_path),
        }
        decoded = decode_sed(member, source_day)
        details = (
            pd.to_numeric(decoded.first_3f, errors="coerce").gt(0).any()
            and pd.to_numeric(decoded.last_3f, errors="coerce").gt(0).any()
        )
        if not details:
            doc.update(
                status="CAPTURED_SED_DETAIL_UNPROVEN",
                reason="PAST_FORMAL_DETAIL_UNAVAILABLE",
            )
            doc["receipt_sha"] = identity_sha(doc)
            store.write_json("capture.json", doc)
            item.update(
                status="NOT_PUBLISHED_DETAIL", reason="PAST_FORMAL_DETAIL_UNAVAILABLE"
            )
            return None
        selected = native.loc[
            pd.to_datetime(native.race_date).dt.date.eq(source_day)
        ].copy()
        require(len(selected) > 0, "PAST_NATIVE_SOURCE_DAY_MISSING")
        require(
            facts_from_sed(selected, decoded).source_exists.all(),
            "PAST_FORMAL_NATIVE_FIELD_INCOMPLETE",
        )
        doc["receipt_sha"] = identity_sha(doc)
        path = target / "source.json"
        C.write(path, doc, immutable=True)
        item.update(
            status="CAPTURED", source_path=str(path), source_file_sha=file_sha(path)
        )
        return path
    except JrdbNotFound:
        item.update(status="NOT_PUBLISHED")
        return None
    except (FetchRefused, GateRefused):
        item.update(status="TERMINAL", reason="PAST_SUPPLIER_REFUSED")
        raise PastNotReady("PAST_SUPPLIER_REFUSED") from None
    except PastNotReady as error:
        item.update(status="TERMINAL", reason=str(error))
        raise
    except Exception:
        item.update(status="TERMINAL", reason="PAST_CAPTURE_UNCONFIRMED")
        raise PastNotReady("PAST_CAPTURE_UNCONFIRMED") from None
    finally:
        fetcher._before_send = original
        if real_transport:
            fetcher._clock = original_clock
        _save_source_control(target, item)
        state["sources"][source_key] = copy.deepcopy(item)
        state["requests_sent"] = (
            state.get("requests_sent", 0) + fetcher.requests_sent - count
        )
        state["state_sha"] = identity_sha(
            {k: v for k, v in state.items() if k != "state_sha"}
        )
        C.write(state_path, state)


def _load_native_history(activation):
    from horseracing_training.source_exclusive180.dataset import NativeDataset

    require(
        file_sha(activation["history_raw_path"]) == activation["history_raw_file_sha"]
        and file_sha(activation["history_manifest_path"])
        == activation["history_manifest_file_sha"]
        and file_sha(activation["history_fast_seal_path"])
        == activation["history_fast_seal_file_sha"],
        "PAST_REGISTERED_HISTORY_BYTES_CHANGED",
    )
    manifest = read(activation["history_manifest_path"])
    fast = sealed(read(activation["history_fast_seal_path"]), "seal_sha")
    require(
        manifest["status"] == "DATA_READY"
        and manifest["identity_bytes_verified"] is True
        and manifest["legacy_id_fallback"] is False
        and manifest["raw_rows_sha"] == activation["history_raw_rows_sha"]
        and fast["raw_file_sha"] == activation["history_raw_file_sha"]
        and fast["raw_rows_sha"] == activation["history_raw_rows_sha"]
        and fast["canonical_verified_before_sealing"] is True,
        "PAST_HISTORY_CLOSURE_INVALID",
    )
    raw = pd.read_parquet(activation["history_raw_path"])
    require(fast_frame_sha(raw) == fast["fast_frame_sha"], "PAST_FAST_HISTORY_CHANGED")
    return NativeDataset(
        raw,
        pd.DataFrame(),
        pd.DataFrame(),
        {**manifest, "fast_frame_sha": fast["fast_frame_sha"]},
    )


def _entry_from_config(activation, day):
    meta = activation.get("entry_receipts", {}).get(day.isoformat(), {})
    require(
        set(meta) >= {"path", "file_sha", "semantic_sha"}, "PAST_ENTRY_NOT_REGISTERED"
    )
    require(file_sha(meta["path"]) == meta["file_sha"], "PAST_ENTRY_BYTES_CHANGED")
    entry = read(meta["path"])
    _entry(activation, entry)
    return entry


def _source_cache(settings):
    path = Path(
        settings.get(
            "past_source_root", ROOT / "artifacts/source-adoption187/formal-sources"
        )
    ).absolute()
    require(
        path.is_relative_to(ROOT / "artifacts")
        and ".." not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "PAST_SOURCE_CACHE_SCOPE_INVALID",
    )
    return path


def _build_day(activation, history, entry, source_metadata, clock):
    _contract(activation)
    day, targets, entry_sha = _entry(activation, entry)
    raw = _history(history, activation)
    require(
        pd.to_datetime(raw.race_date).dt.date.lt(day).all(),
        "PAST_HISTORY_CONTAINS_TARGET_OR_FUTURE",
    )
    required = required_days(activation, day)
    require(
        set(source_metadata) == {d.isoformat() for d in required},
        "PAST_FORMAL_COVERAGE_INCOMPLETE",
    )
    base, facts = _open_base(
        activation["past_base_bundle"], clock, horse_ids=set(targets.horse_id)
    )
    require(
        aware_utc(base["observed_at"]) <= dt.datetime.combine(day, dt.time(9), JST),
        "PAST_BASE_NOT_AVAILABLE_BEFORE_CUTOFF",
    )
    pieces = [facts]
    for source_day in required:
        metadata = source_metadata[source_day.isoformat()]
        require(
            file_sha(metadata["manifest_path"]) == metadata["file_sha"],
            "PAST_SOURCE_MANIFEST_CHANGED",
        )
        source, additional = _source_replay(metadata["manifest_path"], raw, clock, day)
        require(
            source["receipt_sha"] == metadata["receipt_sha"]
            and source["data_date"] == source_day.isoformat(),
            "PAST_SOURCE_METADATA_CHANGED",
        )
        pieces.append(additional.loc[additional.horse_id.isin(targets.horse_id)])
    combined = pd.concat(pieces, ignore_index=True)
    require(
        not combined.duplicated(["horse_id", "race_date"]).any(),
        "PAST_SOURCE_DAY_AMBIGUOUS",
    )
    frame = p_features(targets, combined)
    require(frame[KEYS].equals(targets), "PAST_TARGET_FIELD_CHANGED")
    return frame, {
        "day": day.isoformat(),
        "entry_receipt_sha": entry_sha,
        "entry_kyi_sha": entry["raw_sha256"]["KYI"],
        "history_raw_file_sha": activation["history_raw_file_sha"],
        "history_raw_rows_sha": activation["history_raw_rows_sha"],
        "history_fast_frame_sha": fast_frame_sha(raw),
        "formal_cutoff": (day - dt.timedelta(days=7)).isoformat(),
        "base_bundle_file_sha": activation["past_base_bundle"]["file_sha"],
        "required_formal_days": [d.isoformat() for d in required],
        "source_metadata": copy.deepcopy(source_metadata),
        "field": frame[KEYS].to_dict("records"),
        "rows": len(frame),
        "per_horse_missing_retained": True,
        "legacy_mapping_reads": 0,
        "new_fits": 0,
    }


def _load_past(metadata, history, entry, activation, *, clock):
    _contract(activation)
    day, _targets, _entry_sha = _entry(activation, entry)
    require(
        activation.get("past_inputs", {}).get(day.isoformat()) == metadata,
        "PAST_INPUT_NOT_REGISTERED",
    )
    path = C.regular(metadata["manifest_path"])
    require(
        not path.with_name("unusable.json").exists(), "PAST_DAY_PUBLICATION_UNUSABLE"
    )
    require(file_sha(path) == metadata["file_sha"], "PAST_DAY_MANIFEST_CHANGED")
    doc = sealed(read(path), "receipt_sha")
    require(
        doc["receipt_sha"] == metadata["receipt_sha"]
        and doc["status"] == "SEALED_NATIVE_P16"
        and doc["schema_sha"] == SCHEMA_SHA
        and doc["source_contract_sha"] == CONTRACT_SHA
        and doc["source_contract_version"] == VERSION
        and doc["day"] == day.isoformat(),
        "PAST_DAY_CONTRACT_INVALID",
    )
    _verify_pins(doc)
    times = [aware_utc(doc[k]) for k in ("started_at", "inputs_durable_at")]
    require(
        times == sorted(times)
        and times[0].astimezone(JST).date() == day
        and times[-1] < dt.datetime.combine(day, dt.time(9), JST)
        and times[-1] <= _now(clock, day),
        "PAST_DAY_TIMING_INVALID",
    )
    require(
        file_sha(doc["frame_path"]) == doc["frame_file_sha"], "PAST_P16_BYTES_CHANGED"
    )
    actual, audit = _build_day(
        activation, history, entry, doc["audit"]["source_metadata"], lambda: times[-1]
    )
    frame = pd.read_parquet(doc["frame_path"])
    require(
        actual.equals(frame)
        and audit == doc["audit"]
        and native_frame_sha(actual) == doc["frame_sha"],
        "PAST_RAW_P16_REPLAY_DIFFERS",
    )
    return {
        "frame": frame,
        "seal": doc,
        "metadata": copy.deepcopy(metadata),
        "history": history,
        "entry": copy.deepcopy(entry),
    }


def load_past(
    metadata, history, entry, activation, *, clock=lambda: dt.datetime.now(dt.UTC)
):
    try:
        return _load_past(metadata, history, entry, activation, clock=clock)
    except PastNotReady:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise PastNotReady("PAST_INPUT_INVALID") from None


def validate_past(projection, bundle, activation):
    try:
        now = aware_utc(projection.audit["cutoff"])
        loaded = load_past(
            bundle["metadata"],
            bundle["history"],
            bundle["entry"],
            activation,
            clock=lambda: now,
        )
        require(
            loaded["frame"].equals(bundle["frame"])
            and loaded["seal"] == bundle["seal"],
            "PAST_LOADED_BUNDLE_CHANGED",
        )
        require(
            loaded["seal"]["day"] == projection.audit["day"]
            and loaded["seal"]["audit"]["entry_receipt_sha"]
            == projection.audit["entry_receipt_sha"]
            and loaded["seal"]["audit"]["entry_kyi_sha"]
            == projection.audit["entry_raw_sha256"]["KYI"],
            "PAST_PROJECTION_CONTEXT_DIFFERS",
        )
        frame = loaded["frame"]
        wanted = set(
            map(
                tuple,
                _keys(projection.current_rows)[KEYS[:3]].itertuples(
                    index=False, name=None
                ),
            )
        )
        actual = set(map(tuple, frame[KEYS[:3]].itertuples(index=False, name=None)))
        require(wanted <= actual, "PAST_CURRENT_HORSE_MISSING")
        # Whole morning scope survives later official cancellations as an allowed subset.
        return frame[KEYS + list(P_FEATURES)].copy()
    except PastNotReady:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise PastNotReady("PAST_PROJECTION_INVALID") from None


def _register(config_path, manifest_path, original_activation, history, entry, clock):
    day = dt.date.fromisoformat(entry["day"])
    _now(clock, day, creating=True)
    path = C.regular(config_path)
    with C.lock(path.with_name(path.name + ".morning180.lock")):
        before = path.read_bytes()
        activation = sealed(read(path), "activation_sha")
        _contract(activation)
        require(
            activation["history_raw_file_sha"]
            == original_activation["history_raw_file_sha"]
            and activation["history_raw_rows_sha"]
            == original_activation["history_raw_rows_sha"]
            and activation["past_base_bundle"]
            == original_activation["past_base_bundle"]
            and activation["entry_receipts"][day.isoformat()]
            == original_activation["entry_receipts"][day.isoformat()],
            "PAST_REGISTRATION_CONTEXT_CHANGED",
        )
        doc = sealed(read(manifest_path), "receipt_sha")
        metadata = _metadata(manifest_path, doc)
        existing = activation.get("past_inputs", {}).get(day.isoformat())
        require(existing is None or existing == metadata, "PAST_DAY_ALREADY_REGISTERED")
        candidate = copy.deepcopy(activation)
        candidate.setdefault("past_inputs", {})[day.isoformat()] = metadata
        load_past(metadata, history, entry, candidate, clock=clock)
        _now(clock, day, creating=True)
        candidate["activation_sha"] = identity_sha(
            {k: v for k, v in candidate.items() if k != "activation_sha"}
        )
        require(path.read_bytes() == before, "PAST_CONFIG_CONCURRENTLY_CHANGED")
        C.write(path, candidate)
        try:
            _now(clock, day, creating=True)
        except PastNotReady:
            # The shared lock still excludes cooperating writers. A publication
            # which crossed09 never leaves an eligible pointer in activation.
            C.write(path, activation)
            C.write(
                Path(manifest_path).with_name("unusable.json"),
                {"usable": False, "reason": "PAST_REGISTRATION_DURABLE_AFTER_0900"},
                immutable=True,
            )
            raise
        return metadata


def prepare_day(
    settings, day, out, *, clock=lambda: dt.datetime.now(dt.UTC), fetcher=None
):
    """Call after native112 morning inputs;404/detail-unavailable only may retry."""
    out = Path(out).absolute()
    require(
        out.is_relative_to(ROOT / "artifacts") and ".." not in out.parts,
        "PAST_OUTPUT_SCOPE_INVALID",
    )
    config_path = Path(settings["model_config_path"])
    requests_before = 0
    with C.lock(out / "past.lock"):
        state_path = out / "state.json"
        state = (
            sealed(read(state_path), "state_sha")
            if state_path.exists()
            else {"day": day.isoformat(), "sources": {}, "requests_sent": 0}
        )
        require(state["day"] == day.isoformat(), "PAST_STATE_DAY_CHANGED")
        requests_before = state.get("requests_sent", 0)
        try:
            from horseracing_scrape.jrdb.fetch import JrdbFetcher

            if fetcher is None or isinstance(fetcher, JrdbFetcher):
                # Keep source receipts, replay availability, generation and the
                # registered seal on the same actual clock as genuine transport.
                clock = _real_record_clock(clock, day)
            now = _now(clock, day)
            activation = sealed(read(config_path), "activation_sha")
            _contract(activation)
            entry = _entry_from_config(activation, day)
            history = _load_native_history(activation)
            existing = activation.get("past_inputs", {}).get(day.isoformat())
            if existing is not None:
                load_past(existing, history, entry, activation, clock=clock)
                return {
                    "status": "READY_B50_INPUTS",
                    "metadata": existing,
                    "actual_prediction": False,
                    "requests_sent": 0,
                    "retryable": False,
                    "terminal_refusal": False,
                    "reasons": [],
                }
            if now.astimezone(JST).time().replace(tzinfo=None) >= dt.time(9):
                return {
                    "status": "NOT_READY",
                    "requests_sent": 0,
                    "retryable": False,
                    "terminal_refusal": False,
                    "reasons": ["PAST_NO_MORNING_SEAL_BEFORE_0900"],
                }
            checkpoint = out / "sealed/past-input.json"
            if checkpoint.exists():
                metadata = _register(
                    config_path, checkpoint, activation, history, entry, clock
                )
                return {
                    "status": "READY_B50_INPUTS",
                    "metadata": metadata,
                    "manifest_path": str(checkpoint),
                    "actual_prediction": False,
                    "requests_sent": 0,
                    "retryable": False,
                    "terminal_refusal": False,
                    "reasons": [],
                }
            _policy(settings, day, clock)
            needed = required_days(activation, day)
            source_metadata = {}
            cache = _source_cache(settings)

            def collect(active_fetcher):
                for source_day in needed:
                    target = cache / source_day.isoformat()
                    path = target / "source.json"
                    if not path.exists():
                        path = _capture_one(
                            settings,
                            day,
                            source_day,
                            target,
                            state_path,
                            state,
                            active_fetcher,
                            clock,
                            history.raw_rows,
                        )
                        if path is None:
                            continue
                    source, _facts = _source_replay(path, history.raw_rows, clock, day)
                    source_metadata[source_day.isoformat()] = _metadata(path, source)

            missing = [
                d
                for d in needed
                if not (cache / d.isoformat() / "source.json").exists()
            ]
            if missing and fetcher is None:
                from horseracing_scrape.jrdb.request_gate import RequestGate
                from scripts.jrdb179_forward.capture import (
                    _credentials,
                    _fetcher,
                    _quiet_http_logs,
                )

                _policy(settings, day, clock, sending=True)
                startup, env = _credentials(Path(settings["policy_path"]), clock)
                gate = RequestGate(
                    ROOT / "artifacts/jrdb/control",
                    Path(settings["policy_path"]),
                    owner_root=ROOT,
                    clock=clock,
                    env=env,
                )
                with (
                    _quiet_http_logs(),
                    _fetcher(startup, gate, clock, lambda _url: None) as active,
                ):
                    collect(active)
            else:
                collect(fetcher)
            uncovered = [
                d.isoformat() for d in needed if d.isoformat() not in source_metadata
            ]
            if uncovered:
                retry = all(
                    state["sources"].get(d, {}).get("attempts", 0) < 4
                    for d in uncovered
                )
                return {
                    "status": "NOT_READY",
                    "retryable": retry,
                    "terminal_refusal": False,
                    "reasons": ["PAST_FORMAL_NOT_PUBLISHED"],
                    "missing_formal_days": uncovered,
                    "requests_sent": state.get("requests_sent", 0) - requests_before,
                }
            started = _now(clock, day, creating=True)
            frame, audit = _build_day(
                activation, history, entry, source_metadata, clock
            )
            store = ArtifactStore(out / "sealed")
            frame_path = store.write_parquet("p16.parquet", frame)
            require(
                pd.read_parquet(frame_path).equals(frame),
                "PAST_DAY_PERSISTENCE_CHANGED",
            )
            completed = _now(clock, day, creating=True)
            doc = {
                "status": "SEALED_NATIVE_P16",
                "day": day.isoformat(),
                "schema_sha": SCHEMA_SHA,
                "source_contract_sha": CONTRACT_SHA,
                "source_contract_version": VERSION,
                "started_at": started.isoformat(),
                "inputs_durable_at": completed.isoformat(),
                "frame_path": str(frame_path),
                "frame_file_sha": file_sha(frame_path),
                "frame_sha": native_frame_sha(frame),
                "code_hashes": _pins(),
                "audit": audit,
            }
            doc["receipt_sha"] = identity_sha(doc)
            manifest = store.write_json("past-input.json", doc)
            try:
                _now(clock, day, creating=True)
            except PastNotReady:
                C.write(
                    manifest.with_name("unusable.json"),
                    {"usable": False, "reason": "PAST_MANIFEST_DURABLE_AFTER_0900"},
                    immutable=True,
                )
                raise
            metadata = _register(
                config_path, manifest, activation, history, entry, clock
            )
            return {
                "status": "READY_B50_INPUTS",
                "metadata": metadata,
                "manifest_path": str(manifest),
                "actual_prediction": False,
                "retryable": False,
                "terminal_refusal": False,
                "reasons": [],
                "requests_sent": state.get("requests_sent", 0) - requests_before,
            }
        except Exception as error:
            reason = (
                str(error)
                if re.fullmatch(r"[A-Z][A-Z0-9_]{0,100}", str(error))
                else "PAST_PREPARATION_INVALID"
            )
            refusal = reason in {
                "PAST_SUPPLIER_REFUSED",
                "PAST_CAPTURE_UNCONFIRMED",
                "PAST_SEND_REQUIRES_RECONCILIATION",
            }
            return {
                "status": "NOT_READY",
                "retryable": reason == "PAST_OPERATION_BUSY",
                "terminal_refusal": refusal,
                "reasons": [reason],
                "requests_sent": state.get("requests_sent", 0) - requests_before,
            }


def preflight(settings, day, *, clock=lambda: dt.datetime.now(dt.UTC)):
    """Read-only future-day readiness without fake future native fetch clocks."""
    activation = sealed(read(settings["model_config_path"]), "activation_sha")
    _contract(activation)
    base, _ = _open_base(activation["past_base_bundle"], clock, horse_ids=set())
    history = _load_native_history(activation)
    needed = required_days(activation, day)
    cache = _source_cache(settings)
    available, missing = [], []
    for source_day in needed:
        path = cache / source_day.isoformat() / "source.json"
        if not path.exists():
            missing.append(source_day.isoformat())
            continue
        _source_replay(path, history.raw_rows, clock, day)
        available.append(source_day.isoformat())
    return {
        "status": "PAST_SOURCE_PREFLIGHT_READY"
        if not missing
        else "PAST_SOURCE_PREFLIGHT_NOT_READY",
        "target_day": day.isoformat(),
        "observed_at": _now(clock).isoformat(),
        "base_observed_at": base["observed_at"],
        "formal_cutoff": (day - dt.timedelta(days=7)).isoformat(),
        "required_formal_days": [d.isoformat() for d in needed],
        "available_formal_days": available,
        "missing_formal_days": missing,
        "entry_registered": day.isoformat() in activation.get("entry_receipts", {}),
        "actual_prediction": False,
        "HTTP": 0,
        "config_writes": 0,
        "new_fits": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build-base",))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    meta, path = build_base(args.out)
    print(
        json.dumps(
            {"status": "SEALED_FORMAL_PAST_BASE", "path": str(path), "metadata": meta}
        )
    )


if __name__ == "__main__":
    main()
