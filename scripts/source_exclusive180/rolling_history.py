"""Explicit, create-once rolling native history; no collection, old DB, or training.

The numerical row recipe is preserved from the archived history.py source; only
the required-day boundary is made explicit. Calendar and source receipts fail closed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re

import pandas as pd

from scripts.source_exclusive180.export import ROOT, file_sha, require, safe_progress
from scripts.source_exclusive180.history import (
    _clock_seconds,
    verify_official_file,
    inventory_saved_results,
    load_entry_bundle,
)

ORIGINAL_HISTORY_SOURCE_SHA = (
    "01b4417ad5c0fd1456d503603dc96653f49e96470d43a8fae9d0a8053bea5566"
)


def _extend_required_history(
    base_raw,
    bundles,
    official_pages,
    *,
    required_days,
    through,
    build_features=True,
):
    from horseracing_scrape.jra.fetch import _decode
    from horseracing_scrape.jra.parse.results import parse_results_day
    from horseracing_scrape.jrdb.upsert_jrdb import race_values_of
    from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.market_ev import build_features as features77
    from horseracing_training.source_exclusive180.contract import CONTRACT_SHA
    from horseracing_training.source_exclusive180.dataset import (
        NativeDataset,
        native_frame_sha,
    )
    from scripts.source_exclusive180.entries import _prepare

    require(len({b.day for b in bundles}) == len(bundles), "DUPLICATE_HISTORY_DAY")
    require(
        {b.day for b in bundles} == {day for day in required_days if day <= through},
        "HISTORY_REQUESTED_DAY_BUNDLE_MISSING",
    )
    require(
        base_raw.race_date.map(lambda v: pd.Timestamp(v).date()).max()
        < min(b.day for b in bundles),
        "HISTORY_DAYS_OVERLAP_BASE",
    )
    results = {}
    for page in official_pages:
        require(file_sha(page.path) == page.sha256, "HISTORY_OFFICIAL_BYTES_CHANGED")
        require(
            verify_official_file(page.path, page.day) == page,
            "HISTORY_OFFICIAL_PROVENANCE_CHANGED",
        )
        parsed = parse_results_day(
            _decode(page.path.read_bytes(), None), expected_date=page.day
        )
        for block in parsed.races:
            require(
                block.race_id is not None and block.state in {"published", "cancelled"},
                "HISTORY_OFFICIAL_RACE_UNRESOLVED",
            )
            require(block.race_id not in results, "HISTORY_DUPLICATE_RESULT_RACE")
            results[block.race_id] = (block, page)
    rows, observations, race_audit, unresolved = [], [], [], []
    expected_races = set()
    for bundle in sorted(bundles, key=lambda b: b.day):
        require(bundle.day <= through, "HISTORY_BUNDLE_AFTER_WATERMARK")
        programs = _prepare(bundle, bundle.day)
        for rid, (program, entries) in sorted(programs.items()):
            expected_races.add(rid)
            evidence = {
                "race_id": rid,
                "day": str(bundle.day),
                "expected_entries": len(entries),
                "raw_entry_shas": {f.kind: f.sha256 for f in bundle.files},
            }
            if rid not in results:
                unresolved.append({**evidence, "reason": "OFFICIAL_RESULT_RAW_MISSING"})
                continue
            block, page = results[rid]
            if block.state == "cancelled":
                race_audit.append(
                    {**evidence, "state": "cancelled", "result_raw_sha": page.sha256}
                )
                continue
            result = block.payload
            require(
                result.race.race_date == bundle.day
                and result.race.distance == program.distance,
                "HISTORY_PROGRAM_RESULT_SCOPE_DIFFERS",
            )
            official = {r.horse_number: r for r in result.rows}
            require(
                len(official) == len(result.rows) == len(entries),
                "HISTORY_WHOLE_FIELD_DIFFERS",
            )
            for entry, master, hid, _, _ in entries:
                actual = official.get(entry.horse_number)
                require(
                    actual is not None and actual.horse_id == hid,
                    "HISTORY_OFFICIAL_FULL_KEY_DIFFERS",
                )
                require(
                    actual.age == bundle.day.year - master.birth_date.year,
                    "HISTORY_OFFICIAL_AGE_DIFFERS",
                )
            is_jump = program.track_code == 3
            race_audit.append(
                {
                    **evidence,
                    "state": "excluded_obstacle_scope" if is_jump else "published",
                    "result_raw_sha": page.sha256,
                    "observed_entries": len(result.rows),
                }
            )
            if is_jump:
                continue
            winners = [
                _clock_seconds(r.finish_time)
                for r in result.rows
                if r.result_status == "finished" and r.finish_order == 1
            ]
            require(
                winners and all(v is not None for v in winners),
                "HISTORY_RACE_WINNER_CLOCK_MISSING",
            )
            winner = min(winners)
            static = race_values_of(program, rid)
            for entry, master, hid, _, _ in entries:
                actual = official[entry.horse_number]
                if actual.result_status in {"cancelled", "excluded"}:
                    continue
                require(
                    actual.result_status in {"finished", "stopped", "disqualified"},
                    "HISTORY_RESULT_STATUS_UNKNOWN",
                )
                own = _clock_seconds(actual.finish_time)
                record = {column: None for column in base_raw.columns}
                record.update(
                    {
                        k: static[k]
                        for k in [
                            "race_date",
                            "venue_code",
                            "race_number",
                            "distance",
                            "track_type",
                            "race_class",
                            "grade",
                            "prize_money",
                        ]
                    }
                )
                record.update(
                    race_id=rid,
                    horse_id=hid,
                    horse_number=entry.horse_number,
                    frame=actual.frame,
                    sex=actual.sex,
                    age=actual.age,
                    weight=actual.weight,
                    weight_diff=actual.weight_diff,
                    jockey_weight=actual.jockey_weight,
                    odds=None,
                    popularity=actual.popularity,
                    running_style=None,
                    jockey_id=None,
                    trainer_id=None,
                    going=result.race.going,
                    weather=result.race.weather,
                    finish_order=actual.finish_order,
                    result_status=actual.result_status,
                    margin_sec=round(own - winner, 6) if own is not None else None,
                    last_3f=actual.last_3f,
                    sire_line=master.sire_line_code
                    if master.sire_line_code != "0000"
                    else None,
                    damsire_line=master.damsire_line_code
                    if master.damsire_line_code != "0000"
                    else None,
                    horse_row_updated_at=page.fetched_at,
                    odds_observed_fallback=True,
                )
                rows.append(record)
                observations.append(
                    {
                        "race_id": rid,
                        "horse_id": hid,
                        "horse_number": entry.horse_number,
                        "race_date": bundle.day,
                        "source": "jra_official",
                        "kind": "JRA_RESULT",
                        "source_sha": page.sha256,
                        "source_anchor_sha": page.source_anchor_sha,
                        "jra_actual_jockey_id": actual.jockey_id,
                        "jra_actual_trainer_id": actual.trainer_id,
                        "native_actual_person_status": "UNRESOLVED_AS_NA",
                        "planned_codes_not_used_as_actual": True,
                        "finish_time": actual.finish_time,
                    }
                )
    require(set(results) <= expected_races, "HISTORY_RESULT_WITHOUT_PROGRAM")
    extension = pd.DataFrame(rows, columns=base_raw.columns)
    combined = pd.concat([base_raw, extension], ignore_index=True)
    combined["race_date"] = pd.to_datetime(combined.race_date)
    require(
        not combined.duplicated(["race_id", "horse_id"]).any()
        and not combined.duplicated(["race_id", "horse_number"]).any(),
        "HISTORY_DUPLICATE_FULL_KEYS",
    )
    features = features77(combined) if build_features else pd.DataFrame()
    if build_features:
        for kind in ("jockey", "trainer"):
            columns = [
                c
                for c in BASELINE_FEATURES
                if c.startswith(kind + "_") and c != "jockey_weight"
            ]
            features.loc[features[kind + "_id"].isna(), columns] = float("nan")
        unknown = features.jockey_id.isna() | features.trainer_id.isna()
        features.loc[
            unknown, [c for c in BASELINE_FEATURES if c.startswith("combo_")]
        ] = float("nan")
        features.loc[features.jockey_id.isna(), "jockey_change"] = float("nan")
        features.loc[unknown, "combo_id"] = None
        # No final quotes exist in results HTML. Do not manufacture rank/counts
        # by sorting missing prices or interpreting missing q as zero entropy.
        unavailable = features.race_id.isin(extension.race_id) & ~features.race_ok
        market = [
            "odds_rank",
            "is_fav",
            "q_entropy_norm",
            "n_fav_under_2",
            "n_odds_under_10",
        ]
        features["is_fav"] = features.is_fav.astype("boolean")
        features.loc[unavailable, market] = float("nan")
        features["complete_results"] = features.finished.groupby(
            features.race_id
        ).transform("all") & features.won.groupby(features.race_id).transform("sum").eq(
            1
        )
    receipt = {
        "status": "NATIVE_HISTORY_COMPLETE"
        if not unresolved
        else "NATIVE_HISTORY_INCOMPLETE",
        "source_contract_sha": CONTRACT_SHA,
        "through": str(through),
        "base_through": str(pd.to_datetime(base_raw.race_date).max().date()),
        "history_days": [str(b.day) for b in sorted(bundles, key=lambda b: b.day)],
        "expected_races": len(expected_races),
        "explained_races": len(race_audit),
        "unresolved_count": len(unresolved),
        "unexplained_races": len(unresolved),
        "unresolved": unresolved,
        "race_coverage": race_audit,
        "rows_added": len(extension),
        "rows": len(combined),
        "raw_rows_sha": native_frame_sha(combined),
        "feature_rows_sha": native_frame_sha(features) if build_features else None,
        "history_observation_sha": native_frame_sha(pd.DataFrame(observations)),
        "official_raw_files": [
            {
                "path": str(p.path),
                "sha256": p.sha256,
                "source": "jra_official",
                "day": str(p.day),
                "source_anchor_sha": p.source_anchor_sha,
            }
            for p in official_pages
        ],
        "explicitly_unavailable": {
            "native_actual_jockey_ids": len(extension),
            "native_actual_trainer_ids": len(extension),
            "final_win_odds": len(extension),
            "jrdb_running_style": len(extension),
        },
        "unknown_native_persons_are_not_planned_persons": True,
        "horse_id_join": "exact JRA blood-registration ID + JRDB blood-registration ID + race + horse number; no name or alias",
        "raw_entry_manifest_sha": identity_sha(
            [{f.kind: f.sha256 for f in b.files} for b in bundles]
        ),
        "historical_revised": True,
        "point_in_time_verified": False,
        "old_database_reads": 0,
        "legacy_mapping_reads": 0,
        "new_fits": 0,
    }
    return NativeDataset(combined, features, pd.DataFrame(observations), receipt)


def _date(value):
    return dt.date.fromisoformat(str(value))


def _read_pinned_json(path, expected_sha):
    path = Path(path)
    require(
        path.is_absolute()
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "ROLLING_PINNED_FILE_REQUIRED",
    )
    require(
        isinstance(expected_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", expected_sha)
        and file_sha(path) == expected_sha,
        "ROLLING_PINNED_FILE_SHA_DIFFERS",
    )

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "ROLLING_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    value = json.loads(
        path.read_bytes(),
        object_pairs_hook=pairs,
        parse_constant=lambda _: require(False, "ROLLING_NONFINITE_JSON_VALUE"),
    )
    require(isinstance(value, dict), "ROLLING_RECEIPT_NOT_OBJECT")
    return value


def load_calendar(path, *, expected_sha):
    from scripts.source_exclusive180.calendar import validate_official_calendar_receipt

    calendar = _read_pinned_json(path, expected_sha)
    require(
        calendar.get("status") == "OFFICIAL_CALENDAR_VERIFIED"
        and calendar.get("source") == "jra_official",
        "OFFICIAL_CALENDAR_NOT_VERIFIED",
    )
    start, end = _date(calendar["coverage_from"]), _date(calendar["coverage_through"])
    require(start <= end, "OFFICIAL_CALENDAR_COVERAGE_INVALID")
    require(
        isinstance(calendar.get("venues_by_day"), dict),
        "OFFICIAL_CALENDAR_DAYS_REQUIRED",
    )
    for value, venues in calendar["venues_by_day"].items():
        day = _date(value)
        require(
            start <= day <= end
            and day.isoformat() == value
            and isinstance(venues, list)
            and venues
            and len(set(venues)) == len(venues)
            and all(
                isinstance(venue, str) and re.fullmatch(r"0[1-9]|10", venue)
                for venue in venues
            ),
            "OFFICIAL_CALENDAR_VENUES_INVALID",
        )
    files = calendar.get("raw_files")
    require(isinstance(files, list) and files, "OFFICIAL_CALENDAR_RAW_REQUIRED")
    for record in files:
        require(
            isinstance(record, dict) and record.get("source") == "jra_official",
            "OFFICIAL_CALENDAR_RAW_SOURCE_INVALID",
        )
        raw_path = Path(record.get("path", ""))
        require(
            raw_path.is_absolute()
            and raw_path.is_file()
            and not any(p.is_symlink() for p in (raw_path, *raw_path.parents)),
            "OFFICIAL_CALENDAR_RAW_MISSING",
        )
        require(
            file_sha(raw_path) == record.get("sha256"),
            "OFFICIAL_CALENDAR_RAW_SHA_DIFFERS",
        )
    validate_official_calendar_receipt(
        calendar,
        expected_receipt_sha=calendar.get("receipt_sha"),
        raw_verify=lambda record: file_sha(record["path"]) == record["sha256"],
    )
    return calendar


def extend_rolling_history(
    base_raw,
    bundles,
    official_pages,
    *,
    required_days,
    through,
    calendar,
    base_through=None,
    build_features=False,
):
    from horseracing_training.source_exclusive180.contract import CONTRACT_SHA
    from horseracing_training.source_exclusive180.dataset import (
        NativeDataset,
        native_frame_sha,
    )
    from scripts.source_exclusive180.entries import _prepare
    from scripts.source_exclusive180.calendar import required_history_days

    through = _date(through)
    base_through = _date(
        base_through or pd.to_datetime(base_raw.race_date).max().date()
    )
    days = tuple(_date(day) for day in required_days)
    require(
        len(set(days)) == len(days) and list(days) == sorted(days),
        "ROLLING_REQUIRED_DAYS_NOT_UNIQUE_SORTED",
    )
    require(
        calendar.get("status") == "OFFICIAL_CALENDAR_VERIFIED"
        and calendar.get("source") == "jra_official",
        "OFFICIAL_CALENDAR_NOT_VERIFIED",
    )
    require(
        _date(calendar["coverage_from"]) <= base_through + dt.timedelta(days=1)
        and _date(calendar["coverage_through"]) >= through
        and base_through <= through,
        "OFFICIAL_CALENDAR_COVERAGE_INCOMPLETE",
    )
    expected = list(required_history_days(base_through, through, calendar))
    require(list(days) == expected, "ROLLING_CALENDAR_REQUIRED_DAYS_DIFFER")
    require(
        through == (days[-1] if days else base_through),
        "ROLLING_THROUGH_NOT_RESULT_WATERMARK",
    )
    require(
        {b.day for b in bundles} == set(days) and len(bundles) == len(days),
        "ROLLING_REQUIRED_DAY_RAW_MISSING",
    )
    require(
        all(base_through < b.day <= through for b in bundles),
        "ROLLING_DAY_OVERLAPS_BASE",
    )
    for bundle in bundles:
        programs = _prepare(bundle, bundle.day)
        venues = {}
        for program, _ in programs.values():
            venues.setdefault(program.key.venue, set()).add(program.key.r)
        require(
            set(venues) == set(calendar["venues_by_day"][str(bundle.day)])
            and all(numbers == set(range(1, 13)) for numbers in venues.values()),
            "ROLLING_CALENDAR_WHOLE_VENUE_SCOPE_MISSING",
        )
    if days:
        result = _extend_required_history(
            base_raw,
            bundles,
            official_pages,
            required_days=days,
            through=through,
            build_features=build_features,
        )
        require(
            result.audit["unresolved_count"] == 0, "ROLLING_OFFICIAL_RESULTS_NOT_READY"
        )
        result.audit["base_through"] = str(base_through)
        return result
    require(not official_pages, "ROLLING_UNREQUESTED_OFFICIAL_PAGES")
    receipt = {
        "status": "NATIVE_HISTORY_COMPLETE",
        "source_contract_sha": CONTRACT_SHA,
        "through": str(through),
        "base_through": str(base_through),
        "history_days": [],
        "expected_races": 0,
        "explained_races": 0,
        "unexplained_races": 0,
        "unresolved_count": 0,
        "unresolved": [],
        "race_coverage": [],
        "rows_added": 0,
        "rows": len(base_raw),
        "raw_rows_sha": native_frame_sha(base_raw),
        "feature_rows_sha": None,
        "explicitly_unavailable": {},
        "old_database_reads": 0,
        "legacy_mapping_reads": 0,
        "new_fits": 0,
        "historical_revised": True,
        "point_in_time_verified": False,
    }
    return NativeDataset(base_raw.copy(), pd.DataFrame(), pd.DataFrame(), receipt)


def _load_base(root, receipt_path, expected_sha):
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
    from horseracing_training.source_exclusive180.dataset import native_frame_sha

    store = ArtifactStore(root, owner_root=ROOT)
    receipt = _read_pinned_json(receipt_path, expected_sha)
    require(
        Path(receipt_path).parent == Path(root), "ROLLING_BASE_RECEIPT_SCOPE_DIFFERS"
    )
    require(
        receipt.get("source_contract_sha") == CONTRACT_SHA
        and receipt.get("identity_bytes_verified") is True,
        "ROLLING_BASE_SOURCE_NOT_QUALIFIED",
    )
    if receipt.get("status") == "DATA_READY":
        require(
            receipt.get("source_contract_version") == VERSION
            and receipt.get("legacy_id_fallback") is False
            and receipt.get("raw_file_sha") == file_sha(store.path("raw.parquet")),
            "ROLLING_BASE_HISTORY_BYTES_CHANGED",
        )
        watermark = receipt.get("history_watermark", {})
        require(
            watermark.get("status") == "NATIVE_HISTORY_COMPLETE"
            and watermark.get("unexplained_races") == 0,
            "ROLLING_BASE_WATERMARK_NOT_COMPLETE",
        )
        expected_rows_sha, through = (
            receipt["raw_rows_sha"],
            _date(watermark["through"]),
        )
    else:
        require(
            receipt.get("status") == "SOURCE_QUALIFIED"
            and receipt.get("legacy_mapping_reads") == 0
            and receipt.get("raw_coverage_complete") is True,
            "ROLLING_BASE_SOURCE_NOT_QUALIFIED",
        )
        require(
            file_sha(store.path("export-receipt.json"))
            == receipt["export_receipt_file_sha"],
            "ROLLING_BASE_EXPORT_RECEIPT_CHANGED",
        )
        export = store.read_json("export-receipt.json")
        require(
            file_sha(store.path("raw.parquet")) == export["files"]["raw.parquet"]
            and file_sha(store.path("audit.json")) == export["files"]["audit.json"],
            "ROLLING_BASE_EXPORT_BYTES_CHANGED",
        )
        audit = store.read_json("audit.json")
        require(
            audit["source_contract_version"] == VERSION
            and audit["source_contract_sha"] == CONTRACT_SHA,
            "ROLLING_BASE_CONTRACT_DIFFERS",
        )
        expected_rows_sha, through = audit["raw_rows_sha"], _date(audit["through"])
    raw = store.read_parquet("raw.parquet")
    require(
        native_frame_sha(raw) == expected_rows_sha
        and pd.to_datetime(raw.race_date).max().date() <= through,
        "ROLLING_BASE_SEMANTIC_SHA_DIFFERS",
    )
    return raw, through


def export_rolling_history(
    *,
    out,
    base_root,
    base_receipt,
    expected_base_receipt_sha,
    calendar_receipt,
    expected_calendar_receipt_sha,
    required_days,
    through,
    entry_raw_root,
    official_roots,
    policy_path,
    build_features=False,
):
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from horseracing_training.source_exclusive180.contract import VERSION
    from scripts.source_exclusive180.export import deny_legacy_and_external_access
    from scripts.source_exclusive180.manual import strict_policy
    from scripts.source_exclusive180 import history
    from scripts.source_exclusive180 import calendar as calendar_checks, entries
    from horseracing_eval import source_calendar180 as calendar_core
    from horseracing_training.source_exclusive180 import dataset, contract
    from horseracing_training import market_ev
    from horseracing_scrape.jrdb import decode, files as raw_files, ids
    from horseracing_scrape.jra.parse import results as official_results

    output = ArtifactStore(out, owner_root=ROOT)
    require(not output.path("manifest.json").exists(), "ROLLING_OUTPUT_ALREADY_EXISTS")
    days = tuple(_date(day) for day in required_days)
    plan = {
        "kind": "NATIVE_ROLLING_HISTORY_V1",
        "required_days": [str(day) for day in days],
        "through": str(through),
        "base_receipt_file_sha": expected_base_receipt_sha,
        "calendar_receipt_file_sha": expected_calendar_receipt_sha,
        "entry_raw_root": str(entry_raw_root),
        "official_roots": [str(root) for root in official_roots],
        "database_business_writes": 0,
        "http_requests": 0,
        "new_fits": 0,
    }
    output.write_json("plan.json", plan)
    modules = (
        history,
        calendar_checks,
        calendar_core,
        entries,
        dataset,
        contract,
        market_ev,
        decode,
        raw_files,
        ids,
        official_results,
    )
    paths = [Path(__file__), *[Path(module.__file__) for module in modules]]
    before = {str(path.relative_to(ROOT)): file_sha(path) for path in paths}
    try:
        policy_sha = strict_policy(policy_path)[1]
        with deny_legacy_and_external_access() as spies:
            calendar = load_calendar(
                calendar_receipt, expected_sha=expected_calendar_receipt_sha
            )
            raw, base_through = _load_base(
                base_root, base_receipt, expected_base_receipt_sha
            )
            safe_progress(
                "ROLLING_BASE_VERIFIED", rows=len(raw), required_days=len(days)
            )
            bundles, files = [], []
            for day in days:
                bundle, manifest = load_entry_bundle(day, archive_root=entry_raw_root)
                bundles.append(bundle)
                files.extend(manifest)
            pages, inventory = inventory_saved_results(official_roots, days=days)
            safe_progress(
                "ROLLING_RAW_INVENTORY_VERIFIED",
                days=len(days),
                result_pages=len(pages),
                entry_files=len(files),
            )
            result = extend_rolling_history(
                raw,
                bundles,
                pages,
                required_days=days,
                through=through,
                calendar=calendar,
                base_through=base_through,
                build_features=build_features,
            )
            after = {path: file_sha(ROOT / path) for path in before}
            require(
                before == after and strict_policy(policy_path)[1] == policy_sha,
                "ROLLING_EXECUTION_SOURCE_OR_POLICY_CHANGED",
            )
            result.audit.update(
                calendar_receipt_file_sha=expected_calendar_receipt_sha,
                base_receipt_file_sha=expected_base_receipt_sha,
                source_code_sha_at_start=before,
                source_code_sha_at_end=after,
                legacy_source_guards=spies,
                official_inventory_counts=inventory,
            )
            output.write_parquet("raw.parquet", result.raw_rows)
            output.write_parquet("history-observations.parquet", result.identities)
            if build_features:
                output.write_parquet("features77.parquet", result.features)
            output.write_json("entry-files.json", files)
            output.write_json("history-watermark-receipt.json", result.audit)
            manifest = {
                "status": "DATA_READY",
                "source_contract_version": VERSION,
                "source_contract_sha": result.audit["source_contract_sha"],
                "identity_bytes_verified": True,
                "legacy_id_fallback": False,
                "raw_rows_sha": result.audit["raw_rows_sha"],
                "raw_file_sha": file_sha(output.path("raw.parquet")),
                "history_watermark": result.audit,
                "history_watermark_receipt_file_sha": file_sha(
                    output.path("history-watermark-receipt.json")
                ),
                "source_code_hashes": after,
                "calendar_receipt_file_sha": expected_calendar_receipt_sha,
                "base_receipt_file_sha": expected_base_receipt_sha,
                "historical_revised": True,
                "point_in_time_verified": False,
            }
            output.write_json("manifest.json", manifest)
            safe_progress(
                "NATIVE_ROLLING_HISTORY_EXPORTED",
                added_rows=result.audit["rows_added"],
                explained_races=result.audit["explained_races"],
                unresolved=0,
            )
            return manifest
    except Exception as error:
        reason = str(error)
        reason = (
            reason
            if re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", reason)
            else type(error).__name__
        )
        failure = {
            "status": "NOT_READY",
            "reasons": [reason],
            "plan": plan,
            "http_requests": 0,
            "database_business_writes": 0,
            "old_database_reads": 0,
            "legacy_mapping_reads": 0,
            "new_fits": 0,
            "source_code_hashes": before,
        }
        output.write_json("manifest.json", failure)
        return failure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--base-receipt", type=Path, required=True)
    parser.add_argument("--base-receipt-file-sha", required=True)
    parser.add_argument("--calendar-receipt", type=Path, required=True)
    parser.add_argument("--calendar-receipt-file-sha", required=True)
    parser.add_argument("--days", nargs="*", type=_date, required=True)
    parser.add_argument("--through", type=_date, required=True)
    parser.add_argument("--entry-raw-root", type=Path, required=True)
    parser.add_argument("--official-root", action="append", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features77", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = export_rolling_history(
            out=args.out,
            base_root=args.base_root,
            base_receipt=args.base_receipt,
            expected_base_receipt_sha=args.base_receipt_file_sha,
            calendar_receipt=args.calendar_receipt,
            expected_calendar_receipt_sha=args.calendar_receipt_file_sha,
            required_days=args.days,
            through=args.through,
            entry_raw_root=args.entry_raw_root,
            official_roots=args.official_root,
            policy_path=args.policy,
            build_features=args.features77,
        )
    except Exception as error:
        reason = str(error)
        result = {
            "status": "NOT_READY",
            "reasons": [
                reason
                if re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", reason)
                else type(error).__name__
            ],
        }
    print(
        json.dumps(
            {
                "status": result["status"],
                "reasons": result.get("reasons", []),
                "http_requests": 0,
                "database_business_writes": 0,
                "new_fits": 0,
            }
        ),
        flush=True,
    )
    return 0 if result["status"] == "DATA_READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
