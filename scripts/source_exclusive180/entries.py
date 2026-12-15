"""Native JRDB entry staging, with no legacy identity or vocabulary resolution.

The caller owns the explicitly bound transaction and raw-file approval. Nothing here
opens a connection, downloads a file, rewrites an identity, or trains a model. UKC
attributes in the returned receipt are the model input: an existing Horse row is
only a canonical FK anchor and its historical attributes are never overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
from pathlib import Path
import re

from sqlalchemy import select

from horseracing_db.base import Base
from horseracing_db.models.core import Horse, Jockey, Race, RaceHorse, Trainer
from horseracing_db.models.provenance import (
    RaceFieldProvenance,
    RaceHorseFieldProvenance,
)
from horseracing_scrape.jrdb.decode import decode_file
from horseracing_scrape.jrdb.errors import JrdbError
from horseracing_scrape.jrdb.files import build_meta
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.normalize import (
    class_from_joken,
    grade_from_code,
    sex_from_code,
    track_from_code,
)
from horseracing_scrape.jrdb.profile import JRDB_CANONICAL
from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
    native_person_id,
)

from scripts.source_exclusive180.serving_policy import validate_serving_policy

JST = dt.timezone(dt.timedelta(hours=9))
KINDS = frozenset({"BAC", "KYI", "UKC"})
ALLOWED = frozenset({"jrdb", "jra_official"})
CLASS_LABELS = {
    "newcomer": "新馬",
    "unraced": "未出走",
    "maiden": "未勝利",
    "win1": "1勝",
    "win2": "2勝",
    "win3": "3勝",
    "open": "オープン",
}
GUARD_TABLES = (
    "race_results",
    "race_laps",
    "official_win_payouts",
    "exotic_odds",
    "decision_quotes",
    "market_ev_predictions",
    "prediction_runs",
    "recommendations",
    "purchase_records",
    "attention_picks",
    "attention_race_scans",
)


class EntryNotReady(ValueError):
    """A fixed reason code; never includes raw member data or a connection string."""


def require(condition, reason):
    if not condition:
        raise EntryNotReady(reason)


@dataclass(frozen=True)
class ApprovedRaw:
    kind: str
    name: str
    raw: bytes
    sha256: str


@dataclass(frozen=True)
class NativeEntryBundle:
    day: dt.date
    files: tuple[ApprovedRaw, ...]
    profile: str = JRDB_CANONICAL.name


def _decode(bundle):
    require(bundle.profile == JRDB_CANONICAL.name, "CANONICAL_DECODE_REQUIRED")
    require(
        len(bundle.files) == 3 and {f.kind for f in bundle.files} == KINDS,
        "EXACT_RAW_KIND_SET_REQUIRED",
    )
    decoded = {}
    for f in bundle.files:
        require(
            re.fullmatch(r"[a-f0-9]{64}", f.sha256) is not None, "APPROVED_SHA_INVALID"
        )
        require(hashlib.sha256(f.raw).hexdigest() == f.sha256, "APPROVED_SHA_MISMATCH")
        try:
            meta = build_meta(
                f.name,
                f.raw,
                variant="daily",
                fetched_at=dt.datetime.combine(bundle.day, dt.time(), JST),
            )
            require(
                meta.kind == f.kind and meta.data_date == bundle.day,
                "RAW_KIND_OR_DAY_MISMATCH",
            )
            value = decode_file(f.raw, meta, profile=JRDB_CANONICAL.name)
        except EntryNotReady:
            raise
        except (JrdbError, ValueError, TypeError, KeyError):
            raise EntryNotReady("CANONICAL_RAW_DECODE_FAILED") from None
        require(
            value.profile == JRDB_CANONICAL.name and not value.rejected_rows,
            "RAW_REJECTED_ROWS",
        )
        require(bool(value.rows), "EMPTY_RAW_KIND")
        decoded[f.kind] = value.rows
    return decoded


def decode_native_entries(*, files, approved_shas, day):
    """Load only explicitly approved BAC/KYI/UKC bytes; never discovers files."""
    require(
        set(files) == KINDS and set(approved_shas) == KINDS,
        "EXACT_RAW_KIND_SET_REQUIRED",
    )
    selected = []
    for kind in sorted(KINDS):
        path = Path(files[kind]).absolute()
        require(
            not any(p.is_symlink() for p in (path, *path.parents)),
            "RAW_SYMLINK_REFUSED",
        )
        require(path.is_file(), "APPROVED_RAW_MISSING")
        selected.append(
            ApprovedRaw(kind, path.name, path.read_bytes(), approved_shas[kind])
        )
    bundle = NativeEntryBundle(day, tuple(selected))
    _decode(bundle)
    return bundle


def _aware(value):
    return (
        isinstance(value, dt.datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None
    )


def _database_time(value):
    # PostgreSQL returns aware timestamps. SQLite's synthetic test dialect drops
    # offsets and stores their local wall clock; no production path uses SQLite.
    return value if value.tzinfo else value.replace(tzinfo=JST)


def _prepare(bundle, day):
    decoded = _decode(
        bundle
    )  # bind every row to the approved bytes again at write time
    horses = {}
    for h in decoded["UKC"]:
        require(h.blood_reg_no not in horses, "DUPLICATE_UKC_IDENTITY")
        require(
            h.birth_date is not None and h.birth_date <= day, "UKC_BIRTH_DATE_REQUIRED"
        )
        require(h.data_date is None or h.data_date <= day, "UKC_FUTURE_DATA_DATE")
        for code in (h.sire_line_code, h.damsire_line_code):
            require(
                code is None or re.fullmatch(r"[0-9]{4}", code),
                "NATIVE_LINE_CODE_INVALID",
            )
        horses[h.blood_reg_no] = h
    programs = {}
    for p in decoded["BAC"]:
        require(p.race_date == day, "PROGRAM_DAY_MISMATCH")
        rid = race_id_from_key(p.key, file_year=day.year)
        require(
            rid is not None and rid.startswith(str(day.year)), "CANONICAL_RACE_REQUIRED"
        )
        require(rid not in programs, "DUPLICATE_PROGRAM")
        require(p.post_time is not None, "PROGRAM_POST_TIME_REQUIRED")
        require(
            p.head_count is not None and 1 <= p.head_count <= 18, "FIELD_SIZE_REQUIRED"
        )
        programs[rid] = (p, [])
    seen = set()
    for entry in decoded["KYI"]:
        rid = race_id_from_key(entry.key, file_year=day.year)
        require(rid in programs, "ENTRY_PROGRAM_MISSING")
        require(1 <= entry.horse_number <= 18, "HORSE_NUMBER_INVALID")
        require(entry.blood_reg_no in horses, "ENTRY_UKC_MISSING")
        h = horses[entry.blood_reg_no]
        hid = horse_id_from_blood_no(
            h.blood_reg_no, race_year=day.year, birth_date=h.birth_date
        )
        require(
            (rid, hid) not in seen and (rid, entry.horse_number) not in seen,
            "DUPLICATE_FIELD_IDENTITY",
        )
        seen.update(((rid, hid), (rid, entry.horse_number)))
        try:
            jid = native_person_id("jockey", entry.jockey_code)
            tid = native_person_id("trainer", entry.trainer_code)
        except ValueError:
            raise EntryNotReady("NATIVE_PERSON_CODE_INVALID") from None
        programs[rid][1].append((entry, h, hid, jid, tid))
    require(
        programs and all(len(es) == p.head_count for p, es in programs.values()),
        "CANONICAL_WHOLE_FIELD_REQUIRED",
    )
    return programs


def _guard_existing(session, rid, program, entries, now, observed_at):
    for name in GUARD_TABLES:
        table = Base.metadata.tables.get(name)
        require(table is not None, "DEPENDENCY_SCHEMA_REQUIRED")
        require(
            session.scalar(
                select(table.c.race_id).where(table.c.race_id == rid).limit(1)
            )
            is None,
            "FIXED_DECISION_OR_RESULT_EXISTS",
        )
    race = session.get(Race, rid)
    old_entries = list(
        session.scalars(select(RaceHorse).where(RaceHorse.race_id == rid))
    )
    rps = list(
        session.scalars(
            select(RaceFieldProvenance).where(RaceFieldProvenance.race_id == rid)
        )
    )
    eps = list(
        session.scalars(
            select(RaceHorseFieldProvenance).where(
                RaceHorseFieldProvenance.race_id == rid
            )
        )
    )
    post = dt.datetime.combine(program.race_date, program.post_time, JST)
    if race:
        require(race.race_date == program.race_date, "EXISTING_RACE_DAY_CONFLICT")
        require(race.race_status in (None, "scheduled"), "EXISTING_RACE_STATUS_REFUSED")
        require(old_entries, "EXISTING_PARTIAL_RACE_REFUSED")
        require(
            {(e.horse_id, e.horse_number) for e in old_entries}
            == {(hid, e.horse_number) for e, _h, hid, _j, _t in entries},
            "EXISTING_WHOLE_FIELD_CONFLICT",
        )
        require(
            rps
            and any(p.field_group == "race_static" and p.source == "jrdb" for p in rps),
            "EXISTING_NATIVE_RACE_PROOF_REQUIRED",
        )
        require(
            all(p.source in ALLOWED for p in (*rps, *eps)),
            "EXISTING_SOURCE_NOT_EXCLUSIVE",
        )
        require(
            all(
                _database_time(p.observed_at) <= observed_at
                for p in (*rps, *eps)
                if p.source == "jrdb"
            ),
            "STALE_RAW_OBSERVATION_REFUSED",
        )
        provenance = {(p.horse_id, p.field_group): p.source for p in eps}
        for e in old_entries:
            require(
                provenance.get((e.horse_id, "entry_static")) == "jrdb",
                "EXISTING_NATIVE_FIELD_PROOF_REQUIRED",
            )
            require(
                e.running_style is None or re.fullmatch(r"[1-4]", e.running_style),
                "EXISTING_LEGACY_STYLE_REFUSED",
            )
            for kind, value in (("jockey", e.jockey_id), ("trainer", e.trainer_id)):
                require(
                    value is None or re.fullmatch(rf"jrdb:{kind}:[0-9]{{5}}", value),
                    "EXISTING_PERSON_CROSSWALK_REQUIRED",
                )
            for populated, group in (
                (e.odds is not None, "win_odds"),
                (
                    e.place_odds_low is not None or e.place_odds_high is not None,
                    "place_odds",
                ),
            ):
                require(
                    not populated
                    or any(p.field_group == group and p.source in ALLOWED for p in rps),
                    "EXISTING_QUOTE_SOURCE_UNKNOWN",
                )
        if race.post_time:
            require(_database_time(race.post_time) > now, "RACE_ALREADY_STARTED")
            if any(
                p.field_group == "post_time" and p.source == "jra_official" for p in rps
            ):
                post = _database_time(race.post_time)
    else:
        require(not old_entries and not rps and not eps, "ORPHAN_FIELD_REFUSED")
    require(post > now, "RACE_ALREADY_STARTED")
    return race, {e.horse_id: e for e in old_entries}, post


def _provenance(session, model, keys, observed_at):
    value = session.get(model, keys)
    if value is None:
        value = model(**keys)
        session.add(value)
    value.source, value.observed_at = "jrdb", observed_at
    value.ingestion_job_id = None


def write_native_entries(
    session, bundle, *, policy, day, write_profile, observed_at, now, commit=False
):
    """Stage all races atomically. ``commit=False`` leaves the caller's transaction open.

    This API has no environment/profile fallback; ``write_profile`` identifies the
    explicitly chosen target, while the input decoder is always canonical.
    """
    try:
        validate_serving_policy(policy)
    except ValueError:
        raise EntryNotReady("SOURCE_POLICY_NOT_EXCLUSIVE") from None
    require(
        write_profile in {"current", "jrdb_canonical"},
        "EXPLICIT_WRITE_PROFILE_REQUIRED",
    )
    require(bundle.day == day, "BUNDLE_DAY_MISMATCH")
    require(
        _aware(now) and _aware(observed_at) and observed_at <= now,
        "OBSERVATION_CLOCK_INVALID",
    )
    require(day >= now.astimezone(JST).date(), "PAST_DAY_REFUSED")
    require(
        not session.new and not session.dirty and not session.deleted,
        "CLEAN_SESSION_REQUIRED",
    )
    try:
        programs = _prepare(bundle, day)
    except EntryNotReady:
        raise
    except (JrdbError, ValueError, TypeError):
        raise EntryNotReady("NATIVE_IDENTITY_INVALID") from None
    # Validate the whole day before staging any mutation; a late rejected race
    # cannot leave an earlier race written. The caller owns transaction isolation.
    prepared = {
        rid: _guard_existing(session, rid, p, es, now, observed_at)
        for rid, (p, es) in programs.items()
    }
    native_rows = []
    with session.begin_nested():
        for rid, (p, entries) in programs.items():
            race, existing, post = prepared[rid]
            if race is None:
                race = Race(race_id=rid)
                session.add(race)
            for key, value in {
                "race_date": day,
                "race_number": p.key.r,
                "venue_code": p.key.venue,
                "distance": p.distance,
                "track_type": track_from_code(p.track_code),
                "race_class": CLASS_LABELS.get(class_from_joken(p.joken_code)),
                "grade": grade_from_code(p.grade_code),
                "race_name": p.race_name,
                "race_name_short": p.race_name_short,
                "post_time": post,
                "prize_money": p.prizes_man[0],
            }.items():
                setattr(race, key, value)
            _provenance(
                session,
                RaceFieldProvenance,
                {"race_id": rid, "field_group": "race_static"},
                observed_at,
            )
            pp = session.get(RaceFieldProvenance, (rid, "post_time"))
            if pp is None or pp.source != "jra_official":
                _provenance(
                    session,
                    RaceFieldProvenance,
                    {"race_id": rid, "field_group": "post_time"},
                    observed_at,
                )
            for e, h, hid, jid, tid in entries:
                if session.get(Horse, hid) is None:
                    session.add(
                        Horse(
                            horse_id=hid,
                            horse_name=h.horse_name,
                            sex=sex_from_code(h.sex_code),
                            birth_year=h.birth_date.year,
                            sire_name=h.sire_name,
                            dam_name=h.dam_name,
                            damsire_name=h.damsire_name,
                            owner_name=h.owner_name,
                            breeder_name=h.breeder_name,
                            sire_line=h.sire_line_code,
                            damsire_line=h.damsire_line_code,
                            data_source="jrdb",
                        )
                    )
                for model, ident, key, name in (
                    (Jockey, jid, "jockey_id", e.jockey_name),
                    (Trainer, tid, "trainer_id", e.trainer_name),
                ):
                    if ident and session.get(model, ident) is None:
                        session.add(
                            model(**{key: ident, key.replace("_id", "_name"): name})
                        )
                rh = existing.get(hid)
                if rh is None:
                    rh = RaceHorse(race_id=rid, horse_id=hid, entry_status="started")
                    session.add(rh)
                official_groups = {
                    p.field_group
                    for p in session.scalars(
                        select(RaceHorseFieldProvenance).where(
                            RaceHorseFieldProvenance.race_id == rid,
                            RaceHorseFieldProvenance.horse_id == hid,
                            RaceHorseFieldProvenance.source == "jra_official",
                        )
                    )
                }
                for key, value in {
                    "horse_number": e.horse_number,
                    "frame": e.frame,
                    "sex": sex_from_code(e.sex_code or h.sex_code),
                    "age": day.year - h.birth_date.year,
                    "jockey_id": jid,
                    "trainer_id": tid,
                    "jockey_weight": e.carried_weight,
                }.items():
                    if (
                        (key == "jockey_id" and "jockey" in official_groups)
                        or (key == "trainer_id" and "trainer" in official_groups)
                        or (key == "jockey_weight" and "jockey" in official_groups)
                    ):
                        continue
                    setattr(rh, key, value)
                if e.cancelled and "entry_status" not in official_groups:
                    rh.entry_status = "cancelled"
                for group in ("entry_static", "jockey", "trainer"):
                    if group in official_groups:
                        continue
                    _provenance(
                        session,
                        RaceHorseFieldProvenance,
                        {"race_id": rid, "horse_id": hid, "field_group": group},
                        observed_at,
                    )
                if e.weight is not None and "body_weight" not in official_groups:
                    rh.weight, rh.weight_diff = e.weight, e.weight_diff
                    _provenance(
                        session,
                        RaceHorseFieldProvenance,
                        {"race_id": rid, "horse_id": hid, "field_group": "body_weight"},
                        observed_at,
                    )
                if (
                    e.cancelled or hid not in existing
                ) and "entry_status" not in official_groups:
                    _provenance(
                        session,
                        RaceHorseFieldProvenance,
                        {
                            "race_id": rid,
                            "horse_id": hid,
                            "field_group": "entry_status",
                        },
                        observed_at,
                    )
                native_rows.append(
                    {
                        "race_id": rid,
                        "horse_id": hid,
                        "horse_number": e.horse_number,
                        "race_date": day.isoformat(),
                        "frame": e.frame,
                        "sex": sex_from_code(e.sex_code or h.sex_code),
                        "age": day.year - h.birth_date.year,
                        "weight": e.weight,
                        "weight_diff": e.weight_diff,
                        "jockey_weight": float(e.carried_weight)
                        if e.carried_weight is not None
                        else None,
                        "venue_code": p.key.venue,
                        "race_number": p.key.r,
                        "distance": p.distance,
                        "track_type": track_from_code(p.track_code),
                        "race_class": CLASS_LABELS.get(class_from_joken(p.joken_code)),
                        "grade": grade_from_code(p.grade_code),
                        "prize_money": p.prizes_man[0],
                        # These are the approved JRDB original values. Official
                        # overrides need their own receipt in the live projection.
                        "post_time": dt.datetime.combine(
                            day, p.post_time, JST
                        ).isoformat(),
                        "entry_status": "cancelled" if e.cancelled else "started",
                        "jockey_id": jid,
                        "trainer_id": tid,
                        "sire_name": h.sire_name,
                        "dam_name": h.dam_name,
                        "damsire_name": h.damsire_name,
                        "sire_line": h.sire_line_code,
                        "damsire_line": h.damsire_line_code,
                        "running_style": None,
                        "birth_date": h.birth_date.isoformat(),
                    }
                )
        session.flush()
    if commit:
        session.commit()
    return {
        "status": "COMMITTED" if commit else "STAGED",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "write_profile": write_profile,
        "decode_profile": JRDB_CANONICAL.name,
        "raw_sha256": {f.kind: f.sha256 for f in bundle.files},
        "observed_at": observed_at.isoformat(),
        "races": len(programs),
        "entries": len(native_rows),
        "native_rows": native_rows,
        "horse_master_used_as_identity_only": True,
        "legacy_mapping_dependency": False,
        "historical_point_in_time_proven": False,
        "requests_sent": 0,
    }
