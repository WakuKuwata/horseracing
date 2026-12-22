"""Build a retrospective JRDB training dataset from the verified original member files."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import pandas as pd
from horseracing_scrape.jrdb.decode import decode_file
from horseracing_scrape.jrdb.files import build_meta
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.profile import JRDB_CANONICAL
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id

from scripts.jrdb_feature_probe181.features import MIN_SED_LAG_DAYS
from scripts.jrdb_morning184.common import file_sha, seal

from . import morning_dataset as morning
from .candidate_sources import Member

_KINDS = ("BAC", "KYI", "UKC", "SED", "HJC")
_BASE_DTYPES = {
    key: dtype
    for key, dtype in morning.ROW_DTYPES.items()
    if key not in morning.FEATURES_BY_SOURCE["KYI"]
    or key
    in {
        "frame",
        "carried_weight",
        "jockey_id",
        "trainer_id",
        "field_size",
        "idm",
    }
}
_BASE_DTYPES = {
    key: dtype
    for key, dtype in _BASE_DTYPES.items()
    if key not in morning.FEATURES_BY_SOURCE["CHA"] | morning.FEATURES_BY_SOURCE["CYB"]
}
_COMPARISON_DTYPES = {
    **morning.KEY_DTYPES,
    **{
        key: dtype
        for key, dtype in morning.FEATURES_BY_SOURCE["KYI"].items()
        if key not in _BASE_DTYPES
    },
}
_LABEL_DTYPES = {
    **morning.LABEL_DTYPES,
    "place": "boolean",
    "place_label_status": "string",
    "place_training_eligible": "boolean",
}


def _inventory(root, start, end):
    base = root / "artifacts/source-exclusive180/dataset-base"
    table = base / "adopted-bundle-files.v2.json"
    qualification = base / "qualification.final.json"
    proof = json.loads(qualification.read_bytes())
    raw = table.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    morning.require(
        proof["adopted_bundle_files_file"] == table.name
        and proof["adopted_bundle_files_file_sha"] == digest
        and proof["raw_coverage"]["all_adopted_bundle_bytes_verified"] is True,
        "UNVERIFIED_JRDB_ORIGINAL_INVENTORY",
    )
    days = defaultdict(lambda: defaultdict(list))
    for ref in json.loads(raw):
        if ref["kind"] not in _KINDS:
            continue
        day = dt.date.fromisoformat(ref["data_date"])
        if start <= day <= end:
            morning.require(
                ref["bytes_verified"] is True
                and ref["source"] == "jrdb"
                and ref["fetched_at_basis"] == "http_fetch",
                "UNVERIFIED_JRDB_MEMBER",
            )
            days[day][ref["kind"]].append(ref)
    return days, {
        "path": str(table.relative_to(root)),
        "sha256": digest,
        "qualification_sha256": file_sha(qualification),
    }


def _member(root, ref, day):
    kind = ref["kind"]
    path = Path(ref["path"])
    expected = root / "artifacts/jrdb" / kind / day.strftime("%Y%m%d")
    morning.require(
        path.parent == expected and path.suffix == ".txt" and path.resolve() == path,
        "JRDB_ORIGINAL_PATH_INVALID",
    )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    morning.require(digest == ref["sha256"], "JRDB_ORIGINAL_BYTES_CHANGED")
    return Member(
        kind,
        day,
        raw,
        ref["jrdb_file_id"],
        "historical_reconstructed",
        ref["fetched_at"],
        None,
        digest,
    )


def _decode(member):
    meta = build_meta(
        f"{member.kind}{member.day:%y%m%d}.txt",
        member.raw,
        variant="archive",
        fetched_at=dt.datetime.fromisoformat(member.acquired_at),
    )
    morning.require(meta.data_date == member.day, "JRDB_MEMBER_DAY_DIFFERS")
    data = decode_file(member.raw, meta, profile=JRDB_CANONICAL.name)
    morning.require(not data.rejected_rows and data.rows, f"INVALID_{member.kind}_ROWS")
    return data.rows


def _single(members, kind):
    candidates = members.get(kind, [])
    morning.require(len(candidates) <= 1, f"AMBIGUOUS_{kind}_MEMBER")
    return candidates[0] if candidates else None


def _entries(day, members):
    kyi = _single(members, "KYI")
    if kyi is None or not members.get("BAC"):
        return [], [], set(), Counter({"BAC_OR_KYI_MISSING": 1})
    entries = defaultdict(list)
    for entry in _decode(kyi):
        race = race_id_from_key(entry.key, file_year=day.year)
        if race is not None:
            entries[race].append(entry)
    candidates = []
    for member in members["BAC"]:
        programs = {}
        for race in _decode(member):
            rid = race_id_from_key(race.key, file_year=day.year)
            if rid is None:
                continue
            morning.require(race.race_date == day, "BAC_PROGRAM_DAY_DIFFERS")
            values = (
                race.key.venue,
                race.distance,
                race.track_code,
                race.joken_code,
                race.grade_code,
                race.head_count,
            )
            morning.require(rid not in programs, "DUPLICATE_BAC_RACE")
            programs[rid] = values
        candidates.append(programs)
    if len(candidates) > 1:
        candidates = [
            programs for programs in candidates if programs.keys() == entries.keys()
        ]
    morning.require(len(candidates) == 1, "AMBIGUOUS_BAC_PROGRAM")
    programs = candidates[0]
    horses = defaultdict(set)
    ukc = _single(members, "UKC")
    if ukc is not None:
        for h in _decode(ukc):
            if (
                h.birth_date is not None
                and h.birth_date <= day
                and (h.data_date is None or h.data_date <= day)
            ):
                horses[h.blood_reg_no].add(
                    (h.birth_date, h.sire_line_code, h.damsire_line_code)
                )
    indices = morning.entry_indices(kyi)
    rows, comparison, rejected, headcount_differs = [], [], Counter(), set()
    for rid in sorted(set(programs) | set(entries)):
        field = entries.get(rid, ())
        if rid not in programs or not field:
            rejected["BAC_KYI_RACE_MISSING"] += 1
            continue
        venue, distance, track, joken, grade, declared = programs[rid]
        if len(field) != declared:
            headcount_differs.add(rid)
        identities = [
            horse_id_from_blood_no(e.blood_reg_no, race_year=day.year) for e in field
        ]
        numbers = {e.horse_number for e in field}
        if (
            None in identities
            or len(set(identities)) != len(field)
            or len(numbers) != len(field)
            or any(not 1 <= number <= 18 for number in numbers)
        ):
            rejected["KYI_FIELD_IDENTITIES_INVALID"] += 1
            continue
        started = sum(not entry.cancelled for entry in field)
        for hid, e in sorted(
            zip(identities, field, strict=True), key=lambda pair: pair[1].horse_number
        ):
            traits = horses.get(e.blood_reg_no, ())
            _, sire, damsire = (
                next(iter(traits)) if len(traits) == 1 else (None, None, None)
            )
            keys = dict(
                zip(
                    morning.KEYS,
                    (day.isoformat(), rid, hid, e.horse_number),
                    strict=True,
                )
            )
            idx = indices[rid, e.horse_number]
            rows.append(
                {
                    **keys,
                    "venue_code": venue,
                    "distance": distance,
                    "track_code": track,
                    "joken_code": joken,
                    "grade_code": grade,
                    "field_size": started,
                    "entry_status": "cancelled" if e.cancelled else "started",
                    "frame": e.frame,
                    "carried_weight": e.carried_weight,
                    "jockey_id": native_person_id("jockey", e.jockey_code),
                    "trainer_id": native_person_id("trainer", e.trainer_code),
                    "age": day.year - int(hid[:4]),
                    "sex_code": e.sex_code,
                    "sire_line": sire,
                    "damsire_line": damsire,
                    "idm": idx["idm"],
                }
            )
            comparison.append(
                {
                    **keys,
                    **{
                        key: idx[key]
                        for key in _COMPARISON_DTYPES
                        if key not in morning.KEYS
                    },
                }
            )
    return rows, comparison, headcount_differs, rejected


def _payouts(day, member):
    if member is None:
        return {}
    payouts = {}
    for row in _decode(member):
        rid = race_id_from_key(row.key, file_year=day.year)
        if rid is not None:
            morning.require(rid not in payouts, "AMBIGUOUS_HJC_RACE")
            payouts[rid] = row.place
    return payouts


def _label_place(field, paid):
    results = list(
        field[["horse_number", "result_status", "finish_order"]].itertuples(
            index=False, name=None
        )
    )
    actual = {n for n, status, _ in results if status not in {"cancelled", "excluded"}}
    ranks = {n: rank for n, status, rank in results if status == "finished"}
    if not paid:
        return {}, "NO_PLACE_PAYOUT_CONFIRMED"
    if len({n for n, _ in paid}) != len(paid) or any(
        yen < 100 or n not in ranks for n, yen in paid
    ):
        return {}, "HJC_PLACE_RESULT_MISMATCH"
    eligible_depth = [
        k
        for k in (2, 3)
        if (k == 3 and len(field) >= 8)
        or (k == 2 and len(actual) <= 7 and len(field) >= 5)
    ]
    numbers = {n for n, _ in paid}
    if not any(
        numbers == {n for n, rank in ranks.items() if rank <= k} for k in eligible_depth
    ):
        return {}, "HJC_PLACE_RESULT_MISMATCH"
    return {n: n in numbers for n in actual}, "HJC_PLACE_CONFIRMED"


def _labels(features, results, payouts, headcount_differs):
    labels = morning.build_labels(features, results)
    place, place_reason = [], []
    for rid, field in labels.groupby("race_id", sort=False):
        if field.reason.iloc[0] in {
            "FORMAL_SED_PENDING",
            "RESULT_ROSTER_MISMATCH",
            "UNRESOLVED_RESULT",
        }:
            outcomes, reason = {}, "SED_RESULTS_UNVERIFIED"
        else:
            outcomes, reason = _label_place(field, payouts.get(rid))
        place.extend(outcomes.get(n) for n in field.horse_number)
        place_reason.extend([reason] * len(field))
    labels["place"] = pd.array(place, dtype="boolean")
    labels["place_label_status"] = pd.array(place_reason, dtype="string")
    stable = features.track_code.isin([1, 2]) & ~features.entry_status.eq(
        "cancelled"
    ).groupby(features.race_id).transform("any")
    labels["training_eligible"] &= stable
    labels.loc[labels.race_id.isin(headcount_differs), "training_eligible"] = False
    labels["place_training_eligible"] = labels.training_eligible & labels.place.notna()
    return labels.astype(_LABEL_DTYPES)


def export(root, start, end, output):
    morning.require(dt.date(2007, 1, 1) <= start <= end, "INVALID_HISTORICAL_DATES")
    root = root.resolve()
    inventory, source = _inventory(root, start, end)
    morning.require(inventory, "NO_VERIFIED_JRDB_DAYS")
    store = ArtifactStore(output.absolute())
    history, pending = defaultdict(lambda: deque(maxlen=3)), deque()
    days, years = {}, {}
    batches = ([], [], [])

    def flush(year):
        frames = [pd.concat(batch, ignore_index=True) for batch in batches]
        features, labels, _ = frames
        paths = {}
        for name, frame in zip(
            ("features", "labels", "comparison"), frames, strict=True
        ):
            relative = f"year={year}/{name}.parquet"
            paths[name] = {
                "path": relative,
                "sha256": file_sha(store.write_parquet(relative, frame)),
            }
        years[str(year)] = {
            "rows": len(features),
            "races": int(features.race_id.nunique()),
            "eligible_rows": int(labels.training_eligible.sum()),
            "eligible_races": int(
                labels.loc[labels.training_eligible, "race_id"].nunique()
            ),
            "place_eligible_rows": int(labels.place_training_eligible.sum()),
            "place_eligible_races": int(
                labels.loc[labels.place_training_eligible, "race_id"].nunique()
            ),
            "files": paths,
        }
        for batch in batches:
            batch.clear()

    year = min(inventory).year
    for day, refs in sorted(inventory.items()):
        if day.year != year and batches[0]:
            flush(year)
        year = day.year
        while pending and (day - pending[0][0]).days >= MIN_SED_LAG_DAYS:
            recorded_day, results = pending.popleft()
            for (_, hid, _), (status, rank) in results.items():
                if status in {"finished", "stopped", "disqualified"}:
                    history[hid].appendleft((recorded_day, rank))
        members = {
            kind: [_member(root, ref, day) for ref in versions]
            for kind, versions in refs.items()
        }
        sed = _single(members, "SED")
        results = (
            morning.result_rows(sed)
            if sed is not None and morning.has_formal_details(sed)
            else None
        )
        if results is not None:
            pending.append((day, results))
        rows, comparison, headcount_differs, rejected = _entries(day, members)
        days[day.isoformat()] = stats = {"rows": len(rows), "omissions": dict(rejected)}
        if not rows:
            continue
        if headcount_differs:
            stats["bac_kyi_headcount_differs"] = sorted(headcount_differs)
        for row in rows:
            runs = history.get(row["horse_id"])
            if runs:
                recent, rank = runs[0]
                row["previous_finish_order"] = rank
                row["previous_days_ago"] = (day - recent).days
                row["previous_top3_rate_last3_observed"] = sum(
                    past is not None and past <= 3 for _, past in runs
                ) / len(runs)
        features = pd.DataFrame(rows, columns=list(_BASE_DTYPES)).astype(_BASE_DTYPES)
        labels = _labels(
            features, results, _payouts(day, _single(members, "HJC")), headcount_differs
        )
        extra = pd.DataFrame(comparison, columns=list(_COMPARISON_DTYPES)).astype(
            _COMPARISON_DTYPES
        )
        morning.require(
            features[morning.KEYS].equals(labels[morning.KEYS])
            and features[morning.KEYS].equals(extra[morning.KEYS]),
            "HISTORICAL_FEATURE_LABEL_KEYS_DIFFER",
        )
        for batch, frame in zip(batches, (features, labels, extra), strict=True):
            batch.append(frame)
        stats["labels"] = (
            labels.drop_duplicates("race_id").reason.value_counts().to_dict()
        )
    if batches[0]:
        flush(year)
    morning.require(years, "NO_HISTORICAL_DATASET_ROWS")
    manifest = seal(
        {
            "schema_version": "jrdb-long-dataset-v1",
            "source": "jrdb",
            "availability": "historical_reconstructed",
            "historical_point_in_time_proven": False,
            "date_range_requested": [start.isoformat(), end.isoformat()],
            "source_inventory": source,
            "builder_sha256": file_sha(Path(__file__)),
            "keys": morning.KEYS,
            "features": list(_BASE_DTYPES),
            "excluded_from_predictors": [*morning.KEYS, "entry_status"],
            "comparison_only": [
                key for key in _COMPARISON_DTYPES if key not in morning.KEYS
            ],
            "history_rule": f"formal SED from {MIN_SED_LAG_DAYS}+ days before target; reconstructed",
            "training_rule": "flat race with intact entries and no known cancellation; complete unambiguous top 3",
            "place_rule": "HJC settlement checked against SED; unknown without matching payout; no sale-headcount inference",
            "days": days,
            "years": years,
        },
        "manifest_sha",
    )
    return store.write_json("manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from", dest="start", type=dt.date.fromisoformat, required=True
    )
    parser.add_argument(
        "--through", dest="end", type=dt.date.fromisoformat, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(morning.ROOT, args.start, args.end, args.output))


if __name__ == "__main__":
    main()
