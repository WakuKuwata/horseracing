"""Rebuild native features from permitted history, without legacy IDs or vocabularies.

Canonical history already stores JRDB running-style/line codes. Person IDs are
discarded at the SQL boundary and reconstructed from selected JRDB SED/KYI
records. Source purity is independent of historical point-in-time availability.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.files import build_meta
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout import layout_for
from horseracing_scrape.jrdb.models import JrdbRaceKey
from sqlalchemy import text

from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES
from horseracing_training.jrdb_feature_cycle179.records import (
    canonical_json,
    identity_sha,
    sha256_bytes,
)
from horseracing_training.market_ev import build_features

from .contract import CONTRACT_SHA, VERSION, native_person_id

HISTORY_FROM = dt.date(2007, 1, 1)
HISTORICAL_THROUGH = dt.date(2026, 11, 8)
ALLOWED_SOURCES = frozenset({"jrdb", "jra_official", "jrdb_result", "jra_official_result"})
SOURCE_TABLES = (
    "horses",
    "race_field_provenance",
    "race_horse_field_provenance",
    "official_win_payouts",
)
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
SHA_RE = re.compile(r"[0-9a-f]{64}")
IDENTITY_COLUMNS = [
    *KEYS,
    "blood_reg_no",
    "kind",
    "jockey_code",
    "trainer_code",
    "source",
    "source_sha",
    "receipt_sha",
    "edition",
]

# NULLs are deliberate: even loading old canonical IDs would obscure their origin.
CANONICAL_ROWS_SQL = """
select rh.race_id, rh.horse_id, rh.horse_number, rh.frame, rh.sex, rh.age, rh.weight,
       rh.weight_diff, rh.jockey_weight, rh.odds, rh.popularity, rh.running_style,
       NULL::text as jockey_id, NULL::text as trainer_id,
       coalesce(r.win_odds_observed_at, rh.updated_at) as horse_row_updated_at,
       (r.win_odds_observed_at is null) as odds_observed_fallback,
       r.race_date, r.venue_code, r.race_number, r.distance, r.track_type, r.going, r.weather,
       r.race_class, r.grade, r.prize_money,
       rs.finish_order, rs.result_status, extract(epoch from rs.finish_time_diff) as margin_sec,
       rs.last_3f, h.sire_line, h.damsire_line
from race_horses rh
join races r using(race_id)
left join race_results rs on rs.race_id=rh.race_id and rs.horse_id=rh.horse_id
left join horses h on h.horse_id=rh.horse_id
where rh.entry_status='started' and r.race_date>=:since and r.race_date<=:through
  and r.track_type<>'障'
order by rh.race_id,rh.horse_number
"""


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def _date(value):
    return pd.Timestamp(value).date()


def native_frame_sha(frame):
    """Date-normalized canonical-frame SHA with bounded JSON serialization memory."""
    normalized = frame.copy()
    if "race_date" in normalized:
        normalized["race_date"] = normalized.race_date.map(lambda x: _date(x).isoformat())
    _require(
        all(isinstance(c, str) for c in normalized.columns)
        and not normalized.columns.duplicated().any(),
        "DUPLICATE_FRAME_COLUMNS",
    )
    keys = [k for k in ("race_id", "horse_number", "horse_id") if k in normalized]
    ordered = normalized.sort_values(keys, kind="stable") if keys else normalized
    columns = sorted(ordered.columns)

    def cell(value):
        if isinstance(value, dict):
            return {key: cell(v) for key, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cell(v) for v in value]
        if hasattr(value, "ndim") and hasattr(value, "tolist") and value.ndim > 0:
            return cell(value.tolist())
        missing = pd.isna(value)
        _require(
            isinstance(missing, bool) or getattr(missing, "ndim", 0) == 0, "UNSUPPORTED_FRAME_CELL"
        )
        return None if missing else value

    digest = hashlib.sha256()
    digest.update(b'{"columns":' + canonical_json(columns) + b',"rows":[')
    first = True
    for row in ordered[columns].itertuples(index=False, name=None):
        if not first:
            digest.update(b",")
        first = False
        digest.update(canonical_json([cell(value) for value in row]))
    digest.update(b"]}")
    return digest.hexdigest()


_frame_sha = native_frame_sha


def _missing(value):
    return value is None or bool(pd.isna(value))


def _code(value, kind):
    if _missing(value) or str(value).strip() in {"", "00000"}:
        return pd.NA
    _require(
        isinstance(value, str) and re.fullmatch(r"[0-9]{5}", value) is not None,
        "INVALID_NATIVE_PERSON_CODE",
    )
    return native_person_id(kind, value)


def _validate_provenance(provenance):
    _require(
        isinstance(provenance, Mapping)
        and provenance.get("read_only") is True
        and provenance.get("isolation_level") in {"repeatable read", "serializable"}
        and isinstance(provenance.get("export_database"), str)
        and provenance["export_database"] != "horseracing",
        "UNVERIFIED_CANONICAL_SNAPSHOT",
    )
    counts = provenance.get("source_counts", {})
    _require(set(SOURCE_TABLES).issubset(counts), "SOURCE_PROVENANCE_INCOMPLETE")
    for table in SOURCE_TABLES:
        _require(isinstance(counts[table], Mapping), "SOURCE_PROVENANCE_INCOMPLETE")
        for source, number in counts[table].items():
            _require(
                isinstance(number, int) and not isinstance(number, bool) and number >= 0,
                "INVALID_SOURCE_COUNTS",
            )
            _require(number == 0 or source in ALLOWED_SOURCES, "FORBIDDEN_SOURCE_IN_HISTORY")
    _require(all(sum(counts[t].values()) > 0 for t in SOURCE_TABLES[:3]), "EMPTY_SOURCE_PROVENANCE")


@dataclass(frozen=True)
class NativeDataset:
    raw_rows: pd.DataFrame
    features: pd.DataFrame
    identities: pd.DataFrame
    audit: dict


@dataclass(frozen=True)
class RawIdentityIndex:
    records: pd.DataFrame
    receipts: dict[str, dict]
    audit: dict


def load_canonical_rows(
    connection,
    *,
    through=HISTORICAL_THROUGH,
    history_from=HISTORY_FROM,
    expected_database="horseracing_jrdb",
):
    """Read an explicit canonical snapshot, excluding mapped IDs at the SQL boundary."""
    _require(connection.dialect.name == "postgresql", "POSTGRES_CANONICAL_SNAPSHOT_REQUIRED")
    database = connection.execute(text("SELECT current_database()")).scalar_one()
    read_only = connection.execute(text("SHOW transaction_read_only")).scalar_one() == "on"
    isolation = connection.execute(text("SHOW transaction_isolation")).scalar_one()
    _require(database == expected_database, "CANONICAL_DATABASE_IDENTITY_DIFFERS")
    counts = {}
    for table in SOURCE_TABLES:
        column = "data_source" if table == "horses" else "source"
        counts[table] = {
            str(source) if source is not None else "UNKNOWN": int(number)
            for source, number in connection.execute(
                text(f"SELECT {column},count(*) FROM {table} GROUP BY {column}")
            )
        }
    provenance = {
        "export_database": database,
        "read_only": read_only,
        "isolation_level": isolation,
        "source_counts": counts,
    }
    _validate_provenance(provenance)
    raw = pd.read_sql(
        text(CANONICAL_ROWS_SQL),
        connection,
        params={"since": _date(history_from), "through": _date(through)},
    )
    provenance.update(
        sql_sha=sha256_bytes(CANONICAL_ROWS_SQL.encode()),
        raw_rows_sha=_frame_sha(raw),
        rows=len(raw),
    )
    return raw, provenance


def select_identity_files(
    connection,
    archive_root,
    *,
    through=HISTORICAL_THROUGH,
    history_from=HISTORY_FROM,
    raw_rows=None,
):
    """Select the canonical DB's unique adopted SED/KYI versions, never guess a revision."""
    _require(
        connection.execute(text("SHOW transaction_read_only")).scalar_one() == "on",
        "READ_ONLY_REQUIRED",
    )
    rows = list(
        connection.execute(
            text("""
        SELECT kind,data_date,variant,sha256,status,fetched_at
        FROM jrdb_files WHERE kind IN ('SED','KYI')
          AND data_date>=:since AND data_date<=:through
          AND status IN ('applied','partially_applied')
        ORDER BY data_date,kind,variant,sha256
    """),
            {"since": _date(history_from), "through": _date(through)},
        ).mappings()
    )
    grouped = defaultdict(list)
    needed = None
    if raw_rows is not None:
        needed = {
            ("SED" if not _missing(r.result_status) else "KYI", _date(r.race_date))
            for r in raw_rows.itertuples()
        }
    for row in rows:
        if needed is not None and (row["kind"], row["data_date"]) not in needed:
            continue
        grouped[(row["kind"], row["data_date"])].append(dict(row))
    if needed is not None:
        _require(needed.issubset(grouped), "SELECTED_IDENTITY_DAYS_INCOMPLETE")
    selected = []
    for (kind, day), versions in sorted(grouped.items()):
        _require(len(versions) == 1, "AMBIGUOUS_SELECTED_IDENTITY_VERSION")
        row = versions[0]
        receipt = {
            "source": "jrdb",
            "kind": kind,
            "data_date": day.isoformat(),
            "variant": row["variant"],
            "sha256": row["sha256"],
            "status": row["status"],
            "fetched_at": row["fetched_at"].isoformat(),
            "selected": True,
            "edition": "formal" if kind == "SED" else None,
        }
        selected.append(
            {
                "path": str(
                    Path(archive_root)
                    / kind
                    / day.strftime("%Y%m%d")
                    / f"{kind}{day.strftime('%y%m%d')}.txt"
                ),
                "receipt": receipt,
                "receipt_sha": identity_sha(receipt),
            }
        )
    return selected


def index_selected_identity_files(files: Sequence[Mapping]) -> RawIdentityIndex:
    """Decode verified selected raw records. Member values remain in private dataframes."""
    result, receipts, editions = [], {}, set()
    counters = Counter()
    for item in files:
        receipt = dict(item["receipt"])
        receipt_sha = identity_sha(receipt)
        _require(item.get("receipt_sha") == receipt_sha, "IDENTITY_RECEIPT_CHANGED")
        kind, day = receipt.get("kind"), _date(receipt["data_date"])
        _require(
            receipt.get("source") == "jrdb"
            and kind in {"SED", "KYI"}
            and receipt.get("selected") is True
            and receipt.get("status") in {"applied", "partially_applied"},
            "UNSELECTED_IDENTITY_SOURCE",
        )
        _require((kind, day) not in editions, "AMBIGUOUS_SELECTED_IDENTITY_VERSION")
        editions.add((kind, day))
        path = Path(item["path"]).absolute()
        _require(
            not any(p.is_symlink() for p in (path, *path.parents)), "IDENTITY_RAW_SYMLINK_REFUSED"
        )
        raw = path.read_bytes()
        source_sha = sha256_bytes(raw)
        _require(receipt.get("sha256") == source_sha, "IDENTITY_RAW_BYTES_CHANGED")
        meta = build_meta(
            path.name,
            raw,
            variant=receipt["variant"],
            fetched_at=pd.Timestamp(receipt["fetched_at"]).to_pydatetime(),
            data_date=day,
        )
        _require(meta.kind == kind and meta.data_date == day, "IDENTITY_RAW_SCOPE_DIFFERS")
        _require(
            kind != "SED" or (receipt.get("edition") == meta.edition == "formal"),
            "FORMAL_SED_IDENTITY_REQUIRED",
        )
        layout = layout_for(kind, meta.version)
        records, rejected, _ = split_records(raw, layout.data_length)
        _require(records and not rejected, "IDENTITY_RAW_DECODE_REJECTED_ROWS")
        receipts[receipt_sha] = receipt
        names = [
            "venue",
            "yy",
            "kai",
            "day_hex",
            "r",
            "horse_number",
            "blood_reg_no",
            "jockey_code",
            "trainer_code",
        ]
        if kind == "SED":
            names.append("race_date")
        fields = [layout.field(name) for name in names]
        for line_no, _, record in records:
            values = {f.name: decode_field(record, f, line_no) for f in fields}
            for column in ("jockey_code", "trainer_code"):
                code = values[column]
                if code is None or code.strip() == "" or set(code) == {"0"}:
                    values[column] = None
                else:
                    _require(
                        re.fullmatch(r"[0-9]{1,5}", code) is not None, "INVALID_NATIVE_PERSON_CODE"
                    )
                    values[column] = code.zfill(5)
            _require(values["yy"] == day.year % 100, "IDENTITY_RAW_SCOPE_DIFFERS")
            key = JrdbRaceKey(
                venue=f"{values['venue']:02d}",
                yy=values["yy"],
                kai=values["kai"],
                day_hex=values["day_hex"],
                r=values["r"],
            )
            race_id = race_id_from_key(key, file_year=day.year)
            if race_id is None:
                counters["non_jra_records"] += 1
                continue
            _require(kind != "SED" or values["race_date"] == day, "IDENTITY_RAW_SCOPE_DIFFERS")
            horse_id = horse_id_from_blood_no(values["blood_reg_no"], race_year=day.year)
            _require(horse_id is not None, "IDENTITY_RAW_HORSE_UNRESOLVED")
            result.append(
                {
                    "race_id": race_id,
                    "horse_id": horse_id,
                    "horse_number": values["horse_number"],
                    "race_date": day.isoformat(),
                    "blood_reg_no": values["blood_reg_no"],
                    "kind": kind,
                    "jockey_code": values["jockey_code"],
                    "trainer_code": values["trainer_code"],
                    "source": "jrdb",
                    "source_sha": source_sha,
                    "receipt_sha": receipt_sha,
                    "edition": meta.edition,
                }
            )
        counters["files"] += 1
    frame = pd.DataFrame(result, columns=IDENTITY_COLUMNS)
    _require(not frame.duplicated([*KEYS, "kind"]).any(), "AMBIGUOUS_RAW_IDENTITY_RECORD")
    audit = {
        "files": counters["files"],
        "rows": len(frame),
        "non_jra_records": counters["non_jra_records"],
        "raw_source_shas": sorted({r["source_sha"] for r in result}),
        "receipts_sha": identity_sha(receipts),
        "records_sha": _frame_sha(frame),
        "decoder": "business_layout_selected_identity_fields",
        "point_in_time_verified": False,
        "mode": "historical_revised",
    }
    return RawIdentityIndex(frame, receipts, audit)


def build_native_dataset(
    raw_rows,
    identity_records,
    *,
    provenance,
    through=HISTORICAL_THROUGH,
    history_from=HISTORY_FROM,
    allow_unverified_identities=False,
) -> NativeDataset:
    """Build the same numerical recipe using native categories and raw person identities."""
    _validate_provenance(provenance)
    raw_index = identity_records if isinstance(identity_records, RawIdentityIndex) else None
    _require(
        raw_index is not None or allow_unverified_identities is True,
        "VERIFIED_RAW_IDENTITY_INDEX_REQUIRED",
    )
    if raw_index is not None:
        _require(
            _frame_sha(raw_index.records) == raw_index.audit["records_sha"]
            and identity_sha(raw_index.receipts) == raw_index.audit["receipts_sha"],
            "RAW_IDENTITY_INDEX_CHANGED",
        )
    records = raw_index.records if raw_index is not None else identity_records
    raw, identities = raw_rows.copy(deep=True), records.copy(deep=True)
    if "raw_rows_sha" in provenance:
        _require(_frame_sha(raw) == provenance["raw_rows_sha"], "CANONICAL_ROWS_CHANGED")
    _require(not raw.empty and set(KEYS).issubset(raw), "CANONICAL_ROWS_EMPTY_OR_UNKEYED")
    _require(set(IDENTITY_COLUMNS).issubset(identities), "RAW_IDENTITY_COLUMNS_MISSING")
    raw["race_date"] = pd.to_datetime(raw.race_date, errors="raise")
    identities["race_date"] = pd.to_datetime(identities.race_date, errors="raise")
    raw["race_id"], raw["horse_id"] = raw.race_id.astype(str), raw.horse_id.astype(str)
    _require(
        raw.race_id.str.fullmatch(r"\d{12}").all()
        and raw.horse_id.str.fullmatch(r"\d{10}").all()
        and raw.race_id.str[:4].eq(raw.race_date.dt.year.astype(str)).all()
        and not raw[KEYS].isna().any().any()
        and not raw.duplicated(["race_id", "horse_id"]).any()
        and not raw.duplicated(["race_id", "horse_number"]).any(),
        "CANONICAL_FIELD_KEYS_INVALID",
    )
    _require(
        raw.race_date.dt.date.between(_date(history_from), _date(through)).all()
        and _date(history_from) >= HISTORY_FROM
        and _date(through) <= HISTORICAL_THROUGH,
        "NATIVE_HISTORY_OUTSIDE_REGISTERED_RANGE",
    )
    _require(
        identities.source.eq("jrdb").all()
        and identities.kind.isin(["SED", "KYI"]).all()
        and not identities.duplicated([*KEYS, "kind"]).any()
        and identities.source_sha.astype(str).str.fullmatch(SHA_RE).all()
        and identities.receipt_sha.astype(str).str.fullmatch(SHA_RE).all(),
        "INVALID_RAW_IDENTITY_EVIDENCE",
    )
    for row in identities.itertuples():
        _require(
            horse_id_from_blood_no(row.blood_reg_no, race_year=row.race_date.year)
            == str(row.horse_id),
            "RAW_IDENTITY_BLOOD_KEY_DIFFERS",
        )
        _require(row.kind != "SED" or row.edition == "formal", "FORMAL_SED_IDENTITY_REQUIRED")
    lookup = {
        (str(r.race_id), str(r.horse_id), int(r.horse_number), r.race_date.date(), r.kind): r
        for r in identities.itertuples()
    }
    chosen, codes = [], {"jockey_id": [], "trainer_id": []}
    for row in raw.itertuples():
        kind = "SED" if not _missing(row.result_status) else "KYI"
        key = (
            str(row.race_id),
            str(row.horse_id),
            int(row.horse_number),
            row.race_date.date(),
            kind,
        )
        identity = lookup.get(key)
        _require(identity is not None, "RAW_IDENTITY_FIELD_INCOMPLETE")
        chosen.append(identity._asdict())
        codes["jockey_id"].append(_code(identity.jockey_code, "jockey"))
        codes["trainer_id"].append(_code(identity.trainer_code, "trainer"))
    # Overwrite without reading either old ID column; no table or translator access.
    for column, values in codes.items():
        raw[column] = pd.Series(values, index=raw.index, dtype="string")
    unknown = Counter()
    for column in ("running_style", "sire_line", "damsire_line"):
        _require(column in raw, "NATIVE_CATEGORY_COLUMN_MISSING")
        values = []
        for value in raw[column]:
            if _missing(value) or str(value).strip() == "":
                values.append(None)
                continue
            token = str(value)
            pattern = r"[0-9]" if column == "running_style" else r"[0-9]{4}"
            _require(re.fullmatch(pattern, token) is not None, "NON_NATIVE_CATEGORY_VALUE")
            if (column == "running_style" and token not in {"1", "2", "3", "4"}) or token == "0000":
                unknown[column] += 1
                values.append(None)
            else:
                values.append(token)
        raw[column] = values
    features = build_features(raw)
    # An unavailable person is not a shared fictitious person/combo. Keep all
    # affected derived statistics missing instead of grouping the '<NA>' token.
    for kind in ("jockey", "trainer"):
        columns = [
            c for c in BASELINE_FEATURES if c.startswith(kind + "_") and c != "jockey_weight"
        ]
        features.loc[features[kind + "_id"].isna(), columns] = float("nan")
    features.loc[
        features.jockey_id.isna() | features.trainer_id.isna(),
        [c for c in BASELINE_FEATURES if c.startswith("combo_")],
    ] = float("nan")
    _require(set(BASELINE_FEATURES).issubset(features), "NATIVE_BASELINE_FEATURES_MISSING")
    features["complete_results"] = features.finished.groupby(features.race_id).transform(
        "all"
    ) & features.won.groupby(features.race_id).transform("sum").eq(1)
    selected = pd.DataFrame(chosen).drop(columns=["Index"], errors="ignore")
    audit = {
        "schema_version": "source-exclusive180-v1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "status": "DATA_READY" if raw_index is not None else "UNVERIFIED_IDENTITY_INPUT",
        "mode": "historical_revised",
        "point_in_time_verified": False,
        "rows": len(raw),
        "races": int(raw.race_id.nunique()),
        "baseline_features": len(BASELINE_FEATURES),
        "history_from": _date(history_from).isoformat(),
        "through": _date(through).isoformat(),
        "raw_rows_sha": _frame_sha(raw),
        "feature_rows_sha": _frame_sha(features),
        "identity_records_sha": _frame_sha(selected),
        "identity_bytes_verified": raw_index is not None,
        "identity_index_audit": raw_index.audit if raw_index is not None else None,
        "source_provenance_sha": identity_sha(provenance),
        "used_raw_source_shas": sorted(set(selected.source_sha)),
        "used_receipt_shas": sorted(set(selected.receipt_sha)),
        "native_person_missing": {c: int(raw[c].isna().sum()) for c in codes},
        "unknown_native_categories_as_na": dict(unknown),
        "legacy_person_map_reads": 0,
        "legacy_vocabulary_reads": 0,
        "legacy_id_fallback": False,
        "new_fits": 0,
    }
    return NativeDataset(raw, features, selected, audit)
