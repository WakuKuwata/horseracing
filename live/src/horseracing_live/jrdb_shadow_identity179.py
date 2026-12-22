"""Read-only, race-scoped JRDB identity bridge for research sidecars.

No business row is re-keyed. The existing official alias rule runs against one
repeatable-read identity snapshot; a verified bridge proves identity only, never
original publication time or eligibility of historical inputs for a future race.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd
from horseracing_db.models import Horse, IdMapping, RaceHorse
from horseracing_scrape.jra import alias, identity
from horseracing_scrape.jrdb import decode, ids
from horseracing_scrape.jrdb.layout import layout_for
from horseracing_scrape.jrdb.models import JrdbFileMeta
from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha, sha256_bytes
from sqlalchemy import select, text


class IdentityRefused(ValueError):
    """Only fixed reason codes are exposed; never raw names or member bytes."""


def _require(value, reason):
    if not value:
        raise IdentityRefused(reason)


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), "INVALID_SHA")
    return value


@dataclass(frozen=True)
class KyiIdentity:
    race_id: str
    horse_id: str
    horse_number: int
    horse_name: str | None
    cancelled: bool
    record_number: int


@dataclass(frozen=True)
class SelectedKyiIdentity:
    member_sha: str
    receipt_sha: str
    member_receipt_id: str
    day: dt.date
    rows: tuple[KyiIdentity, ...]
    decoder_sha: str
    id_source_sha: str


def decode_selected_kyi(raw, member_receipt, *, selected_member_sha, expected_receipt_sha):
    """Decode identity/name only from the exact caller-selected, hash-pinned KYI."""
    _require(identity_sha(member_receipt) == _sha(expected_receipt_sha), "RECEIPT_CHANGED")
    member_id = member_receipt.get("member_receipt_id")
    _require(
        member_id
        == identity_sha({k: v for k, v in member_receipt.items() if k != "member_receipt_id"}),
        "RECEIPT_ID_CHANGED",
    )
    _require(
        sha256_bytes(raw) == _sha(selected_member_sha) == member_receipt.get("member_sha256"),
        "MEMBER_CHANGED",
    )
    _require(member_receipt.get("kind") == "KYI", "NOT_SELECTED_KYI")
    try:
        day = dt.date.fromisoformat(member_receipt["filename_date"])
        layout = layout_for("KYI")
        meta = JrdbFileMeta(
            "KYI", layout.version, day, "daily", selected_member_sha, len(raw), layout.record_length
        )
        decoded = decode.decode_file(raw, meta, profile="current")
        _require(not decoded.rejected_rows and decoded.rows, "KYI_PARTIAL_DECODE")
        values = []
        for number, row in enumerate(decoded.rows, 1):
            race_id = ids.race_id_from_key(row.key, file_year=day.year)
            _require(race_id is not None, "NON_JRA_KYI")
            values.append(
                KyiIdentity(
                    race_id,
                    ids.horse_id_from_blood_no(row.blood_reg_no, race_year=day.year),
                    int(row.horse_number),
                    row.horse_name,
                    row.cancelled,
                    number,
                )
            )
    except IdentityRefused:
        raise
    except (KeyError, TypeError, ValueError, decode.JrdbDecodeError, decode.JrdbLayoutMismatch):
        raise IdentityRefused("INVALID_KYI_IDENTITY") from None
    _require(
        len({(x.race_id, x.horse_number) for x in values}) == len(values)
        and len({(x.race_id, x.horse_id) for x in values}) == len(values),
        "AMBIGUOUS_KYI_IDENTITY",
    )
    return SelectedKyiIdentity(
        selected_member_sha,
        expected_receipt_sha,
        member_id,
        day,
        tuple(values),
        sha256_bytes(Path(decode.__file__).read_bytes()),
        sha256_bytes(Path(ids.__file__).read_bytes()),
    )


def _readonly_snapshot(session):
    _require(not session.new and not session.dirty and not session.deleted, "DIRTY_SESSION")
    connection = session.connection()
    if connection.dialect.name == "postgresql":
        _require(
            connection.execute(text("SHOW transaction_read_only")).scalar_one() == "on",
            "READ_ONLY_REQUIRED",
        )
        _require(
            connection.execute(text("SHOW transaction_isolation")).scalar_one()
            in {"repeatable read", "serializable"},
            "REPEATABLE_READ_REQUIRED",
        )
    elif connection.dialect.name == "sqlite":
        _require(
            connection.exec_driver_sql("PRAGMA query_only").scalar_one() == 1, "READ_ONLY_REQUIRED"
        )
        # SQLite's legacy driver does not BEGIN on SELECT. Make the read snapshot explicit.
        if not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN")
    else:
        raise IdentityRefused("UNSUPPORTED_READ_ONLY_DATABASE")


class _SnapshotLookup:
    """Minimal lookup adapter for the unchanged official alias resolution function."""

    def __init__(self, masters, mappings):
        self.masters, self.mappings = masters, mappings

    def get(self, model, key):
        _require(model is Horse, "UNREVIEWED_ALIAS_LOOKUP")
        return self.masters.get(key)

    def scalar(self, query):
        parameters = query.compile().params
        _require(
            set(parameters) == {"entity_type_1", "source_1", "source_id_1"}
            and parameters["entity_type_1"] == "horse"
            and parameters["source_1"] == "netkeiba",
            "UNREVIEWED_ALIAS_LOOKUP",
        )
        return self.mappings.get(parameters["source_id_1"])


def _pairs(frame):
    _require(
        len(frame) > 0 and {"horse_id", "horse_number"}.issubset(frame), "EMPTY_OR_UNKEYED_FIELD"
    )
    _require(
        not frame[["horse_id", "horse_number"]].isna().any().any()
        and not frame.duplicated("horse_id").any()
        and not frame.duplicated("horse_number").any(),
        "AMBIGUOUS_FIELD",
    )
    _require(frame.horse_id.map(lambda x: isinstance(x, str)).all(), "INVALID_HORSE_ID")
    _require(
        not pd.api.types.is_bool_dtype(frame.horse_number)
        and frame.horse_number.map(lambda x: not isinstance(x, bool)).all(),
        "INVALID_HORSE_NUMBER",
    )
    _require(
        pd.to_numeric(frame.horse_number, errors="coerce").isin(range(1, 19)).all(),
        "INVALID_HORSE_NUMBER",
    )
    return sorted(zip(frame.horse_id.astype(str), frame.horse_number.astype(int)))


def build_identity_bridge(
    session, *, source, morning_rows, race_id, quote=None, clock=lambda: dt.datetime.now(dt.UTC)
):
    """Prove a whole race's aliases using SELECTs in one read-only snapshot.

    Unlike a writer, this has no race lock and changes nothing. Snapshot identity
    and check time are recorded so a later replay cannot impersonate an old check.
    """
    _require(isinstance(source, SelectedKyiIdentity), "SELECTED_KYI_REQUIRED")
    _require(re.fullmatch(r"\d{12}", str(race_id)), "INVALID_RACE_ID")
    started = aware_utc(clock())
    _readonly_snapshot(session)
    base = morning_rows.loc[morning_rows.race_id.astype(str).eq(str(race_id))].copy()
    pairs = _pairs(base)
    _require(
        "race_date" in base and pd.to_datetime(base.race_date).dt.date.eq(source.day).all(),
        "MORNING_DATE_MISMATCH",
    )
    incoming = [x for x in source.rows if x.race_id == str(race_id)]
    _require(incoming, "NO_SELECTED_KYI_RACE")
    with session.no_autoflush:
        stored_rows = (
            session.execute(
                select(
                    RaceHorse.race_id,
                    RaceHorse.horse_id,
                    RaceHorse.horse_number,
                    RaceHorse.entry_status,
                )
                .where(RaceHorse.race_id == str(race_id))
                .order_by(RaceHorse.horse_number, RaceHorse.horse_id)
            )
            .mappings()
            .all()
        )
        _require(stored_rows, "NO_STORED_FIELD")
        stored_frame = pd.DataFrame(stored_rows)
        _pairs(stored_frame)
        stored = {r["horse_id"]: SimpleNamespace(**dict(r)) for r in stored_rows}
        stored_pairs = set(_pairs(stored_frame))
        _require(set(pairs).issubset(stored_pairs), "MORNING_FIELD_MISMATCH")
        started_pairs = {
            (r["horse_id"], r["horse_number"])
            for r in stored_rows
            if r["entry_status"] == "started"
        }
        _require(started_pairs.issubset(set(pairs)), "MORNING_FIELD_INCOMPLETE")
        _require(
            {x.horse_number for x in incoming} == set(stored_frame.horse_number.astype(int)),
            "KYI_FIELD_INCOMPLETE",
        )
        requested_ids = sorted(
            {x.horse_id for x in incoming} | {"nk:" + x.horse_id for x in incoming} | set(stored)
        )
        master_rows = (
            session.execute(
                select(Horse.horse_id, Horse.horse_name).where(Horse.horse_id.in_(requested_ids))
            )
            .mappings()
            .all()
        )
        masters = {r["horse_id"]: SimpleNamespace(**dict(r)) for r in master_rows}
        mapping_rows = (
            session.execute(
                select(IdMapping.source_id, IdMapping.mapping_status).where(
                    IdMapping.entity_type == "horse",
                    IdMapping.source == "netkeiba",
                    IdMapping.source_id.in_([x.horse_id for x in incoming]),
                )
            )
            .mappings()
            .all()
        )
    _require(len({r["source_id"] for r in mapping_rows}) == len(mapping_rows), "AMBIGUOUS_MAPPING")
    mappings = {r["source_id"]: r["mapping_status"] for r in mapping_rows}
    resolved = alias.resolve_horses(
        _SnapshotLookup(masters, mappings),
        stored,
        [alias.OfficialHorse(x.horse_id, x.horse_number, x.horse_name) for x in incoming],
        require_all=True,
    )
    if resolved.reason:
        raise IdentityRefused(resolved.reason)
    _require(
        len(resolved.rows) == len(incoming)
        and set(x.horse_id for x in resolved.rows.values()) == set(stored),
        "KYI_FIELD_INCOMPLETE",
    )
    rows = []
    for official in incoming:
        row = resolved.rows[official.horse_id]
        master = masters.get(row.horse_id)
        _require(
            master is not None
            and identity.jra_name_key(master.horse_name)
            and identity.jra_name_key(master.horse_name)
            == identity.jra_name_key(official.horse_name),
            alias.NAME_MISMATCH,
        )
        rows.append(
            {
                "canonical_horse_id": official.horse_id,
                "stored_horse_id": row.horse_id,
                "horse_number": official.horse_number,
                "entry_status": row.entry_status,
                "kyi_cancelled": official.cancelled,
                "name_key_sha": identity_sha(identity.jra_name_key(official.horse_name)),
                "kyi_record_number": official.record_number,
            }
        )
    rows.sort(key=lambda x: x["horse_number"])
    if quote is not None:
        _require(str(quote.get("race_id")) == str(race_id), "QUOTE_RACE_MISMATCH")
        _require(_pairs(pd.DataFrame(quote["field"])) == pairs, "QUOTE_FIELD_MISMATCH")
        by_id = {r["stored_horse_id"]: r for r in rows}
        _require(
            all(
                by_id[hid]["entry_status"] == "started" and not by_id[hid]["kyi_cancelled"]
                for hid, _ in pairs
            ),
            "NONSTARTER_IN_QUOTE",
        )
    snapshot = {
        "field": [dict(r) for r in stored_rows],
        "master_name_keys": sorted(
            (hid, identity_sha(identity.jra_name_key(m.horse_name))) for hid, m in masters.items()
        ),
        "mapping_status": sorted(mappings.items()),
    }
    checked = aware_utc(clock())
    _require(checked >= started, "INVALID_CHECK_CLOCK")
    receipt = {
        "schema_version": "179-identity-bridge-v1",
        "status": "VERIFIED_IDENTITY_ONLY",
        "verified": True,
        "race_id": str(race_id),
        "race_date": source.day.isoformat(),
        "checked_at": checked,
        "snapshot_read_started_at": started,
        "temporal_evidence": "CONTEMPORARY_IDENTITY_CHECK"
        if checked.astimezone(dt.timezone(dt.timedelta(hours=9))).date() == source.day
        else "RETROSPECTIVE_IDENTITY_CHECK",
        "source_availability_verified": False,
        "formal_display_eligibility": False,
        "selected_kyi_member_sha": source.member_sha,
        "member_receipt_sha": source.receipt_sha,
        "member_receipt_id": source.member_receipt_id,
        "identity_decoder_sha": source.decoder_sha,
        "canonical_id_source_sha": source.id_source_sha,
        "alias_rule_source_sha": sha256_bytes(Path(alias.__file__).read_bytes()),
        "name_rule_source_sha": sha256_bytes(Path(identity.__file__).read_bytes()),
        "bridge_source_sha": sha256_bytes(Path(__file__).read_bytes()),
        "read_only_repeatable_snapshot": True,
        "database_snapshot_sha": identity_sha(snapshot),
        "snapshot_identity": snapshot,
        "morning_field_sha": identity_sha(pairs),
        "quote_sha": identity_sha(quote) if quote is not None else None,
        "model_field": [{"horse_id": hid, "horse_number": number} for hid, number in pairs],
        "rows": rows,
        "aliased_rows": resolved.aliased,
        "cancelled_or_excluded_rows": sum(
            r["entry_status"] != "started" or r["kyi_cancelled"] for r in rows
        ),
        "new_business_rows": 0,
        "business_rows_rekeyed": 0,
    }
    receipt["bridge_sha"] = identity_sha(receipt)
    return receipt


def apply_identity_bridge(observations, bridge, *, expected_bridge_sha):
    """Attach approved stored IDs to bound KYI/CYB observations, returning a copy.

    The original canonical ID, selected-member lineage and evidence class remain
    visible. This operation does not make unavailable inputs point-in-time eligible.
    """
    _require(
        bridge.get("bridge_sha") == _sha(expected_bridge_sha)
        and identity_sha({k: v for k, v in bridge.items() if k != "bridge_sha"})
        == expected_bridge_sha
        and bridge.get("verified") is True,
        "BRIDGE_CHANGED",
    )
    required = {"race_id", "horse_id", "horse_number", "kind", "selected_kyi_member_sha"}
    _require(required.issubset(observations), "UNBOUND_OBSERVATION")
    _require(
        not {"canonical_horse_id", "identity_bridge_sha"}.intersection(observations),
        "ALREADY_BRIDGED",
    )
    result = observations.copy(deep=True)
    rows = {int(r["horse_number"]): r for r in bridge["rows"]}
    canonical, stored = [], []
    for row in result.to_dict("records"):
        _require(row["kind"] in {"KYI", "CYB"}, "UNREGISTERED_IDENTITY_KIND")
        _require(
            row["selected_kyi_member_sha"] == bridge["selected_kyi_member_sha"],
            "OBSERVATION_SOURCE_MISMATCH",
        )
        if row["kind"] == "KYI":
            _require(
                row.get("member_sha256") == bridge["selected_kyi_member_sha"],
                "OBSERVATION_KYI_MEMBER_MISMATCH",
            )
        _require(
            str(row["race_id"]) == bridge["race_id"]
            and not isinstance(row["horse_number"], bool)
            and row["horse_number"] in rows,
            "OBSERVATION_FIELD_MISMATCH",
        )
        mapped = rows[int(row["horse_number"])]
        _require(
            str(row["horse_id"]) == mapped["canonical_horse_id"], "OBSERVATION_IDENTITY_MISMATCH"
        )
        canonical.append(mapped["canonical_horse_id"])
        stored.append(mapped["stored_horse_id"])
    result["canonical_horse_id"] = canonical
    result["horse_id"] = stored
    result["identity_bridge_sha"] = expected_bridge_sha
    return result
