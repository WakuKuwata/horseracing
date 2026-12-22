"""Export JRDB-only morning features and separately joined formal SED labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.files import sed_edition
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.jrdb.layout import kyi, sed
from horseracing_training.jrdb_feature_cycle179.availability import morning_cutoff
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.jrdb_feature_probe181.features import MIN_SED_LAG_DAYS
from scripts.source_exclusive180.entries import (
    KINDS,
    ApprovedRaw,
    NativeEntryBundle,
    _prepare,
)

from . import candidate_layout, candidate_sources

ROOT = Path(__file__).resolve().parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
FEATURES_BY_SOURCE = {
    "BAC": {
        "venue_code": "string",
        "track_code": "Int64",
        "distance": "Int64",
        "joken_code": "string",
        "grade_code": "Int64",
    },
    "KYI": {
        "frame": "Int64",
        "carried_weight": "Float64",
        "jockey_id": "string",
        "trainer_id": "string",
        "field_size": "Int64",
        "idm": "Float64",
        "jockey_index": "Float64",
        "info_index": "Float64",
        "sogo_index": "Float64",
        "chokyo_index": "Float64",
        "kyusha_index": "Float64",
        "kijun_odds": "Float64",
        "kijun_place_odds": "Float64",
    },
    "UKC": {
        "age": "Int64",
        "sex_code": "Int64",
        "sire_line": "string",
        "damsire_line": "string",
    },
    "CHA": {"cha_workout_days_ago": "Int64", "cha_workout_index": "Int64"},
    "CYB": {"cyb_workout_index": "Int64", "cyb_finish_index": "Int64"},
    "SED": {
        "previous_finish_order": "Int64",
        "previous_days_ago": "Int64",
        "previous_top3_rate_last3_observed": "Float64",
    },
}
FEATURE_DTYPES = {
    column: dtype
    for group in FEATURES_BY_SOURCE.values()
    for column, dtype in group.items()
}
KEY_DTYPES = dict(zip(KEYS, ("string", "string", "string", "Int64"), strict=True))
ROW_DTYPES = {**KEY_DTYPES, "entry_status": "string", **FEATURE_DTYPES}
LABEL_DTYPES = {
    **KEY_DTYPES,
    "result_status": "string",
    "finish_order": "Int64",
    "win": "boolean",
    "top2": "boolean",
    "top3": "boolean",
    "training_eligible": "boolean",
    "reason": "string",
}
KYI_INDICES = tuple(
    f
    for f in kyi.LAYOUT.fields
    if f.name in FEATURES_BY_SOURCE["KYI"] and f.name not in {"frame", "carried_weight"}
)
SED_FORMAL_DETAILS = tuple(
    f for f in sed.LAYOUT.fields if f.name in {"first_3f", "last_3f"}
)
STATUS = {
    0: "finished",
    1: "cancelled",
    2: "excluded",
    3: "stopped",
    4: "disqualified",
    5: "finished",
    6: "finished",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def available(member):
    return dt.datetime.fromisoformat(member.available_at)


def reference(member):
    return {
        "data_date": member.day.isoformat(),
        "kind": member.kind,
        "variant": member.variant,
        "source_id": member.source_id,
        "member_sha256": hashlib.sha256(member.raw).hexdigest(),
        "archive_sha256": member.raw_sha256,
        "acquired_at": member.acquired_at,
        "available_at": member.available_at,
    }


def latest_before(members, cutoff):
    eligible = [member for member in members if available(member) <= cutoff]
    if not eligible:
        return None
    newest = max(available(member) for member in eligible)
    members = [member for member in eligible if available(member) == newest]
    require(
        all(member.raw == members[0].raw for member in members),
        "AMBIGUOUS_JRDB_SOURCE_VERSION",
    )
    return min(members, key=lambda member: member.source_id)


def entry_indices(member):
    framed, rejected, _ = split_records(member.raw, kyi.LAYOUT.record_length - 2)
    require(not rejected, "INVALID_KYI_FRAMING")
    result = {}
    for line, _, raw in framed:
        race = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if race is None:
            continue
        key = race, int(raw[8:10])
        require(key not in result, "DUPLICATE_KYI_INDEX_KEY")
        values = {
            field.name: candidate_layout.sqlite_value(decode_field(raw, field, line))
            for field in KYI_INDICES
        }
        for name in ("kijun_odds", "kijun_place_odds"):
            if values[name] is not None and values[name] < 1:
                values[name] = None
        result[key] = values
    return result


def decoded_rows(member):
    rows, rejected, _, errors = candidate_layout.decode_member(
        member.kind, member.day, member.raw
    )
    require(not rejected and rows, f"INVALID_{member.kind}_ROWS")
    names = ["race_id", "horse_number", "horse_id", "line_number"]
    names += [field.name for field in candidate_layout.FIELDS[member.kind]]
    return (dict(zip(names, row, strict=True)) for row in rows), errors


def workout_fields(members, roster):
    result = defaultdict(dict)
    cha = members.get("CHA")
    if cha:
        rows, _ = decoded_rows(cha)
        for row in rows:
            key = row["race_id"], row["horse_number"]
            require(key in roster, "CHA_HORSE_NOT_IN_KYI")
            if row["workout_date"]:
                elapsed = (cha.day - dt.date.fromisoformat(row["workout_date"])).days
                if elapsed >= 0:
                    result[key].update(
                        cha_workout_days_ago=elapsed,
                        cha_workout_index=row["workout_index"],
                    )
    cyb = members.get("CYB")
    if cyb:
        rows, _ = decoded_rows(cyb)
        for row in rows:
            key = row["race_id"], row["horse_number"]
            require(key in roster, "CYB_HORSE_NOT_IN_KYI")
            result[key].update(
                cyb_workout_index=row["workout_index"],
                cyb_finish_index=row["finish_index"],
            )
    return result


def build_features(day, members, cutoff):
    """Use the same JRDB-only row definition for training and morning inference."""
    require(KINDS <= members.keys(), "MORNING_BAC_KYI_UKC_REQUIRED")
    require(
        cutoff.utcoffset() is not None and cutoff.astimezone(JST).date() == day,
        "MORNING_CUTOFF_DAY_DIFFERS",
    )
    for kind, member in members.items():
        require(
            member.day == day
            and member.kind == kind
            and member.variant == "morning"
            and available(member) <= cutoff,
            "MORNING_SOURCE_WRONG_DAY_OR_LATE",
        )
    files = tuple(
        ApprovedRaw(
            kind,
            f"{kind}{day:%y%m%d}.txt",
            members[kind].raw,
            hashlib.sha256(members[kind].raw).hexdigest(),
        )
        for kind in sorted(KINDS)
    )
    programs = _prepare(NativeEntryBundle(day, files), day)
    indices = entry_indices(members["KYI"])
    roster = {
        (rid, entry.horse_number)
        for rid, (_, entries) in programs.items()
        for entry, *_ in entries
    }
    require(roster == indices.keys(), "KYI_INDEX_ROSTER_DIFFERS")
    workouts = workout_fields(members, roster)
    rows = []
    for rid, (p, entries) in sorted(programs.items()):
        require(
            cutoff < dt.datetime.combine(day, p.post_time, JST),
            "MORNING_CUTOFF_NOT_BEFORE_POST",
        )
        active = sum(not entry.cancelled for entry, *_ in entries)
        for e, h, hid, jockey, trainer in sorted(
            entries, key=lambda row: row[0].horse_number
        ):
            key = rid, e.horse_number
            rows.append(
                {
                    "race_date": day.isoformat(),
                    "race_id": rid,
                    "horse_id": hid,
                    "horse_number": e.horse_number,
                    "entry_status": "cancelled" if e.cancelled else "started",
                    "field_size": active,
                    "venue_code": p.key.venue,
                    "track_code": p.track_code,
                    "distance": p.distance,
                    "joken_code": p.joken_code,
                    "grade_code": p.grade_code,
                    "frame": e.frame,
                    "carried_weight": candidate_layout.sqlite_value(e.carried_weight),
                    "jockey_id": jockey,
                    "trainer_id": trainer,
                    "age": day.year - h.birth_date.year,
                    "sex_code": h.sex_code,
                    "sire_line": h.sire_line_code,
                    "damsire_line": h.damsire_line_code,
                    **indices[key],
                    **workouts[key],
                }
            )
    return pd.DataFrame(rows, columns=list(ROW_DTYPES)).astype(ROW_DTYPES)


def result_rows(member, horse_ids=None):
    records, errors = decoded_rows(member)
    require(
        not {"abnormal_code", "finish_order"} & errors.keys(),
        "INVALID_SED_RESULT_FIELDS",
    )
    results = {}
    for row in records:
        if horse_ids is not None and row["horse_id"] not in horse_ids:
            continue
        status = STATUS.get(row["abnormal_code"], "unknown")
        rank = row["finish_order"] or None
        if row["abnormal_code"] is None and rank is not None:
            status = "finished"
        if status == "finished" and not (rank is not None and 1 <= rank <= 18):
            status = "unknown"
        key = row["race_id"], row["horse_id"], row["horse_number"]
        results[key] = (status, rank if status == "finished" else None)
    return results


def add_history(features, history, day):
    last = defaultdict(list)
    for source_day, results in history:
        require(source_day < day, "HISTORY_MUST_PRECEDE_TARGET_DAY")
        for (rid, horse, _), (status, rank) in results.items():
            if status in {"finished", "stopped", "disqualified"}:
                last[horse].append((source_day, rid, rank))
    summaries = {}
    for horse, previous in last.items():
        observed = sorted(previous, key=lambda run: run[:2], reverse=True)
        recent = observed[:3]
        summaries[horse] = (
            recent[0][2],
            (day - recent[0][0]).days,
            sum(rank is not None and rank <= 3 for _, _, rank in recent) / len(recent),
        )
    for index, (column, dtype) in enumerate(FEATURES_BY_SOURCE["SED"].items()):
        features[column] = pd.array(
            [summaries.get(horse, (None,) * 3)[index] for horse in features.horse_id],
            dtype=dtype,
        )
    return features


def build_labels(features, results):
    rows = []
    by_race = defaultdict(dict)
    for (race, horse, number), value in (results or {}).items():
        by_race[race][(horse, number)] = value
    for race, field in features.groupby("race_id", sort=False):
        keys = set(zip(field.horse_id, field.horse_number))
        active = set(
            zip(
                field.loc[field.entry_status.eq("started"), "horse_id"],
                field.loc[field.entry_status.eq("started"), "horse_number"],
            )
        )
        observed = by_race[race]
        still_active = {
            key
            for key, (status, _) in observed.items()
            if status not in {"cancelled", "excluded"}
        }
        ranks = Counter(rank for key, (_, rank) in observed.items() if key in active)
        if results is None:
            reason = "FORMAL_SED_PENDING"
        elif keys != observed.keys():
            reason = "RESULT_ROSTER_MISMATCH"
        elif active != still_active:
            reason = "FIELD_CHANGED_AFTER_MORNING"
        elif any(status == "unknown" for status, _ in observed.values()):
            reason = "UNRESOLVED_RESULT"
        elif len(active) < 3 or any(ranks[n] != 1 for n in (1, 2, 3)):
            reason = "TOP3_NOT_UNIQUE"
        else:
            reason = "ELIGIBLE"
        for row in field[KEYS].itertuples(index=False, name=None):
            key = row[2:]
            status, rank = observed.get(key, ("unknown", None))
            hit = None if status in {"unknown", "cancelled", "excluded"} else rank or 19
            rows.append(
                (
                    *row,
                    status,
                    rank,
                    *(hit <= n if hit is not None else None for n in (1, 2, 3)),
                    reason == "ELIGIBLE" and key in active,
                    reason,
                )
            )
    return pd.DataFrame(rows, columns=list(LABEL_DTYPES)).astype(LABEL_DTYPES)


def has_formal_details(member):
    """A capture after the formal release window may still contain the速報版."""
    records, bad, _ = split_records(member.raw, sed.LAYOUT.record_length - 2)
    require(not bad and records, "INVALID_SED_FRAMING")
    return all(
        any((decode_field(raw, field, line) or 0) > 0 for line, _, raw in records)
        for field in SED_FORMAL_DETAILS
    )


def collect_results(root, first, last, now):
    def include(record):
        if record["kind"] != "SED" or record["year"] < 2007:
            return False
        fetched = dt.datetime.fromisoformat(record["acquired_at"])
        if record["variant"] == "archive":
            return record["year"] <= last.year and (
                fetched <= morning_cutoff(last) or record["year"] >= first.year
            )
        if record["variant"] == "daily" and record["day"]:
            day = dt.date.fromisoformat(record["day"])
            return day <= last and sed_edition(day, fetched) == "formal"
        return False

    result = defaultdict(list)
    for _, members in candidate_sources.archive_members(
        root, {"SED"}, lambda _: False, include=include
    ):
        for member in members:
            if (
                member.day <= last
                and available(member) <= now
                and has_formal_details(member)
            ):
                result[member.day].append(member)
    return result


def verified_history(root, earliest_day, latest_day, cutoff):
    """Read archive SED whose actual fetch and original-byte audit both precede the cutoff."""
    from . import long_dataset

    root = root.resolve()
    inventory, proof = long_dataset._inventory(root, earliest_day, latest_day)
    qualification = root / proof["path"]
    qualification = qualification.with_name("qualification.final.json")
    require(file_sha(qualification) == proof["qualification_sha256"], "QUALIFICATION_CHANGED")
    adopted = json.loads(qualification.read_bytes())
    raw_proof = qualification.with_name(adopted["raw_column_proof_file"])
    require(file_sha(raw_proof) == adopted["raw_column_proof_file_sha"],
            "VERIFIED_HISTORY_PROOF_CHANGED")
    checked = json.loads(raw_proof.read_bytes())
    require(checked["status"] == "SUPPORTING_RAW_COLUMNS_VERIFIED"
            and checked["source_start_end_byte_equality_verified"] is True,
            "VERIFIED_HISTORY_PROOF_REQUIRED")
    verified_at = dt.datetime.fromisoformat(checked["completed_at"])
    require(verified_at.utcoffset() is not None, "VERIFIED_HISTORY_TIME_REQUIRED")
    result = defaultdict(list)
    for day, kinds in inventory.items():
        for ref in kinds.get("SED", ()):
            if ref["variant"] != "archive":
                continue
            fetched = dt.datetime.fromisoformat(ref["fetched_at"])
            require(fetched.utcoffset() is not None, "VERIFIED_HISTORY_TIME_REQUIRED")
            available_at = max(fetched, verified_at)
            if available_at <= cutoff:
                member = long_dataset._member(root, ref, day)
                if has_formal_details(member):
                    result[day].append(replace(
                        member, variant="verified_archive", available_at=available_at.isoformat(),
                    ))
    return result, {**proof, "verified_at": verified_at.isoformat(),
                    "raw_verification_sha256": adopted["raw_column_proof_file_sha"]}


def export(root, start, end, output, *, now=None, include_verified_history=False):
    now = now or dt.datetime.now(dt.UTC)
    require(start <= end and morning_cutoff(end) <= now, "INVALID_MORNING_DATE_RANGE")
    require(not output.exists() or output.is_dir(), "OUTPUT_DIRECTORY_REQUIRED")
    mornings = defaultdict(lambda: defaultdict(list))
    for member in candidate_sources.morning_members(
        root, set(KINDS) | {"CHA", "CYB"}, lambda _: False
    ):
        if start <= member.day <= end:
            mornings[member.day][member.kind].append(member)
    require(mornings, "NO_CAPTURED_JRDB_MORNINGS")
    prepared = {}
    for day, versions in sorted(mornings.items()):
        cutoff = morning_cutoff(day)
        sources = {
            kind: chosen
            for kind, members in versions.items()
            if (chosen := latest_before(members, cutoff))
        }
        prepared[day] = (cutoff, sources, build_features(day, sources, cutoff))

    results = collect_results(root, start, end, now)
    histories = {day: list(members) for day, members in results.items()}
    history_proof = None
    lag = dt.timedelta(days=MIN_SED_LAG_DAYS if include_verified_history else 1)
    horse_ids_all = set().union(*(set(f.horse_id) for _, _, f in prepared.values()))
    if include_verified_history:
        # The horse ID starts with the birth year. There can be no past runs before birth.
        earliest = dt.date(max(2007, min(int(h[:4]) for h in horse_ids_all)), 1, 1)
        additions, history_proof = verified_history(
            root, earliest, end - lag, morning_cutoff(end)
        )
        for day, members in additions.items():
            histories.setdefault(day, []).extend(members)
    histories = sorted(histories.items())
    decoded = {}
    features_by_day, labels_by_day, report = [], [], {}
    for day, (cutoff, sources, features) in prepared.items():
        horse_ids = set(features.horse_id)
        history, history_proofs = [], []
        for past_day, members in histories:
            if past_day > day - lag:
                break
            chosen = latest_before(members, cutoff)
            if chosen is None:
                continue
            key = chosen.day, chosen.source_id
            if key not in decoded:
                decoded[key] = result_rows(chosen, horse_ids_all)
            past = {k: v for k, v in decoded[key].items() if k[1] in horse_ids}
            if past:
                history.append((past_day, past))
                history_proofs.append(reference(chosen))
        add_history(features, history, day)
        label_member = latest_before(results.get(day, ()), now)
        labels = build_labels(
            features, result_rows(label_member) if label_member else None
        )
        require(features[KEYS].equals(labels[KEYS]), "FEATURE_LABEL_KEYS_DIFFER")
        features_by_day.append(features)
        labels_by_day.append(labels)
        report[day.isoformat()] = {
            "cutoff": cutoff.astimezone(JST).isoformat(),
            "races": int(features.race_id.nunique()),
            "rows": len(features),
            "races_by_label_status": labels.drop_duplicates("race_id")
            .reason.value_counts()
            .to_dict(),
            "rows_with_past_run": int(features.previous_days_ago.notna().sum()),
            "morning_sources": {
                kind: reference(member) for kind, member in sources.items()
            },
            "history_sources": history_proofs,
            "label_source": reference(label_member) if label_member else None,
        }
    features = pd.concat(features_by_day, ignore_index=True)
    labels = pd.concat(labels_by_day, ignore_index=True)
    store = ArtifactStore(output.absolute())
    files = {
        name: {"path": name, "sha256": file_sha(store.write_parquet(name, frame))}
        for name, frame in (("features.parquet", features), ("labels.parquet", labels))
    }
    manifest = seal(
        {
            "schema_version": "jrdb-morning-dataset-v1",
            "source": "jrdb",
            "builder_sha256": file_sha(Path(__file__)),
            "key_columns": KEYS,
            "features": list(FEATURE_DTYPES),
            "features_by_source": FEATURES_BY_SOURCE,
            "missing_value": "null",
            "excluded_from_predictors": [*KEYS, "entry_status"],
            "field_rule": "use only morning started rows in each intact race; train only when race labels are eligible",
            "historical_field_rule": "previous formal captured SED results only; last three observed starts per horse",
            "history_min_days": lag.days,
            "verified_archive_history": history_proof,
            "date_range": [start.isoformat(), end.isoformat()],
            "days": report,
            "files": files,
            "rows": len(features),
            "races": int(features.race_id.nunique()),
            "eligible_races": int(
                labels.loc[labels.training_eligible, "race_id"].nunique()
            ),
            "eligible_rows": int(labels.training_eligible.sum()),
        },
        "manifest_sha",
    )
    path = store.write_json("manifest.json", manifest)
    return {
        key: manifest[key]
        for key in ("rows", "races", "eligible_races", "eligible_rows")
    } | {"manifest": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from", dest="start", type=dt.date.fromisoformat, required=True
    )
    parser.add_argument(
        "--through", dest="end", type=dt.date.fromisoformat, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-verified-history", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            export(ROOT, args.start, args.end, args.output,
                   include_verified_history=args.include_verified_history),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
