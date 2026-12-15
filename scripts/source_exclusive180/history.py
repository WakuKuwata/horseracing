"""Extend native history using JRDB entry bytes and official result bytes only."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import datetime as dt
from pathlib import Path
import re
from urllib.parse import urlsplit

import pandas as pd

from scripts.source_exclusive180.export import ROOT, file_sha, require, safe_progress

JST = dt.timezone(dt.timedelta(hours=9))
HISTORY_DAYS = (dt.date(2026, 11, 14), dt.date(2026, 11, 15))


@dataclass(frozen=True)
class VerifiedOfficialPage:
    path: Path
    sha256: str
    day: dt.date
    fetched_at: dt.datetime
    source_anchor_sha: str


def verify_official_file(path, day):
    """The archive's official origin marker or bounded capture receipt is mandatory."""
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha

    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "HISTORY_RAW_SYMLINK_REFUSED",
    )
    digest = file_sha(path)
    marker = path.parent / "url.txt"
    if marker.is_file():
        parsed = urlsplit(marker.read_text().splitlines()[0])
        require(
            parsed.scheme == "https"
            and parsed.hostname in {"www.jra.go.jp", "jra.go.jp"},
            "HISTORY_ORIGIN_NOT_OFFICIAL",
        )
        stamp = path.stem.split("-")[0]
        observed = dt.datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(
            tzinfo=dt.UTC
        )
        anchor = file_sha(marker)
    else:
        from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
        from scripts.source_exclusive180 import history_collect

        store = ArtifactStore(path.parent, owner_root=ROOT)
        receipt = store.read_json("capture-receipt.json")
        require(
            receipt["status"] == "OFFICIAL_HISTORY_RAW_CAPTURED"
            and receipt["business_database_access_attempts"] == 0
            and receipt["business_database_writes"] == 0,
            "HISTORY_CAPTURE_NOT_APPROVED",
        )
        require(
            receipt["source_code_sha256"] == file_sha(history_collect.__file__),
            "HISTORY_CAPTURE_SOURCE_CHANGED",
        )
        records = [
            r
            for r in receipt["raw_files"]
            if r["path"] == str(path)
            and r["sha256"] == digest
            and r["source"] == "jra_official"
            and r["day"] == day.isoformat()
        ]
        require(len(records) == 1, "HISTORY_CAPTURE_RAW_UNBOUND")
        observed = dt.datetime.fromisoformat(records[0]["fetched_at"])
        anchor = identity_sha(receipt)
    return VerifiedOfficialPage(path, digest, day, observed, anchor)


def inventory_saved_results(roots, days=HISTORY_DAYS):
    from horseracing_scrape.jra.fetch import _decode
    from horseracing_scrape.jra.parse.results import parse_results_day

    result, counts = [], Counter()
    for root in roots:
        for path in sorted(Path(root).rglob("*.html")):
            counts["html_files"] += 1
            data = path.read_bytes()
            if b"race_result_unit" not in data:
                continue
            counts["result_shape_files"] += 1
            for day in days:
                try:
                    page = parse_results_day(_decode(data, None), expected_date=day)
                except Exception:
                    continue
                if not page.published():
                    continue
                verified = verify_official_file(path, day)
                result.append((verified, page))
    # A newer complete raw page replaces an earlier snapshot; the bytes remain pinned.
    chosen = {}
    for verified, page in result:
        key = (verified.day, page.venue_code)
        if all(block.state in {"published", "cancelled"} for block in page.races):
            if key not in chosen or verified.fetched_at > chosen[key][0].fetched_at:
                chosen[key] = (verified, page)
    return [value[0] for _, value in sorted(chosen.items())], dict(counts)


def load_entry_bundle(day, archive_root=ROOT / "artifacts/jrdb"):
    from scripts.source_exclusive180.entries import decode_native_entries

    paths, hashes = {}, {}
    for kind in ("BAC", "KYI", "UKC"):
        folder = Path(archive_root) / kind / day.strftime("%Y%m%d")
        candidates = list(sorted(folder.glob("*.txt")))
        versions = {}
        for path in candidates:
            require(
                not any(p.is_symlink() for p in (path, *path.parents)),
                "HISTORY_RAW_SYMLINK_REFUSED",
            )
            versions.setdefault(file_sha(path), path)
        require(len(versions) == 1, "HISTORY_ENTRY_RAW_MISSING_OR_AMBIGUOUS")
        digest, path = next(iter(versions.items()))
        paths[kind], hashes[kind] = path, digest
    bundle = decode_native_entries(files=paths, approved_shas=hashes, day=day)
    return bundle, [
        {
            "kind": k,
            "source": "jrdb",
            "day": str(day),
            "sha256": hashes[k],
            "path": str(paths[k]),
        }
        for k in sorted(paths)
    ]


def _clock_seconds(value):
    if value is None:
        return None
    match = re.fullmatch(r"(\d+):(\d{2}(?:\.\d+)?)", value.strip())
    require(match is not None, "HISTORY_FINISH_CLOCK_INVALID")
    return int(match[1]) * 60 + float(match[2])


def extend_history(
    base_raw,
    bundles,
    official_pages,
    *,
    through=dt.date(2026, 11, 15),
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
        {b.day for b in bundles} == {day for day in HISTORY_DAYS if day <= through},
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


def export_history(
    *,
    out,
    base=ROOT / "artifacts/source-exclusive180/dataset-base",
    through=dt.date(2026, 11, 15),
    official_roots=None,
):
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from scripts.source_exclusive180.export import deny_legacy_and_external_access
    from horseracing_training.source_exclusive180 import dataset
    from horseracing_scrape.jra.parse import results as official_results
    from scripts.source_exclusive180 import entries, history_collect
    from horseracing_training.source_exclusive180.contract import VERSION

    output = ArtifactStore(out, owner_root=ROOT)
    require(
        not output.path("history-watermark-receipt.json").exists(),
        "HISTORY_EXPORT_ALREADY_EXISTS",
    )
    original = ArtifactStore(base, owner_root=ROOT)
    qualification = original.read_json("qualification.final.json")
    require(qualification["status"] == "SOURCE_QUALIFIED", "HISTORY_BASE_NOT_QUALIFIED")
    require(
        file_sha(original.path("features77.parquet"))
        == qualification["base_features_file_sha"],
        "HISTORY_BASE_BYTES_CHANGED",
    )
    export_receipt = original.read_json("export-receipt.json")
    require(
        file_sha(original.path("export-receipt.json"))
        == qualification["export_receipt_file_sha"]
        and file_sha(original.path("raw.parquet"))
        == export_receipt["files"]["raw.parquet"],
        "HISTORY_BASE_RAW_BYTES_CHANGED",
    )
    require(
        all(
            file_sha(ROOT / path) == sha
            for path, sha in qualification["code_hashes"].items()
        ),
        "HISTORY_BASE_SOURCE_BYTES_CHANGED",
    )
    pinned = list(
        dict.fromkeys(
            [ROOT / path for path in qualification["code_hashes"]]
            + [
                Path(__file__),
                Path(dataset.__file__),
                Path(entries.__file__),
                Path(history_collect.__file__),
                Path(official_results.__file__),
            ]
        )
    )
    source_before = {str(p.relative_to(ROOT)): file_sha(p) for p in pinned}
    with deny_legacy_and_external_access() as spies:
        roots = official_roots or [
            ROOT / "artifacts/jra_archive",
            ROOT / "artifacts/jra_raw",
            ROOT / "artifacts/scrape_archive/www.jra.go.jp",
            ROOT / "artifacts/source-exclusive180/history/capture-20261115-retry01",
        ]
        pages, inventory = inventory_saved_results(roots)
        pages = [page for page in pages if page.day <= through]
        safe_progress(
            "NATIVE_HISTORY_RAW_INVENTORY",
            official_pages=len(pages),
            days=len(HISTORY_DAYS),
        )
        bundles, manifests = [], []
        for day in HISTORY_DAYS:
            if day <= through:
                bundle, manifest = load_entry_bundle(day)
                bundles.append(bundle)
                manifests.extend(manifest)
        raw = original.read_parquet("raw.parquet")
        result = extend_history(raw, bundles, pages, through=through)
        source_after = {str(p.relative_to(ROOT)): file_sha(p) for p in pinned}
        require(source_before == source_after, "HISTORY_SOURCE_BYTES_CHANGED")
        result.audit.update(
            source_code_sha_at_start=source_before,
            source_code_sha_at_end=source_after,
            legacy_source_guards=spies,
            original_base_qualification_sha256=file_sha(
                original.path("qualification.final.json")
            ),
            official_inventory_counts=inventory,
        )
        output.write_parquet("raw.parquet", result.raw_rows)
        output.write_parquet("features77.parquet", result.features)
        output.write_parquet("history-observations.parquet", result.identities)
        output.write_json("entry-files.json", manifests)
        output.write_json("history-watermark-receipt.json", result.audit)
        manifest = {
            "status": "DATA_READY"
            if result.audit["status"] == "NATIVE_HISTORY_COMPLETE"
            else "NOT_READY",
            "source_contract_version": VERSION,
            "source_contract_sha": result.audit["source_contract_sha"],
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": result.audit["raw_rows_sha"],
            "raw_file_sha": file_sha(output.path("raw.parquet")),
            "features_file_sha": file_sha(output.path("features77.parquet")),
            "history_watermark_receipt_file_sha": file_sha(
                output.path("history-watermark-receipt.json")
            ),
            "history_watermark": result.audit,
            "source_code_hashes": source_after,
            "historical_revised": True,
            "point_in_time_verified": False,
        }
        output.write_json("manifest.json", manifest)
        safe_progress(
            result.audit["status"],
            added_rows=result.audit["rows_added"],
            explained_races=result.audit["explained_races"],
            unresolved=result.audit["unresolved_count"],
        )
        return result.audit
