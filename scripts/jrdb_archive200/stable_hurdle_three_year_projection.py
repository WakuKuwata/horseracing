"""Project archived and authenticated late obstacle cards for official starter rosters."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date

import pandas as pd
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key

from . import stable_hurdle_ten_rounds as prior

c, base, finalist, training = prior.c, prior.base, prior.finalist, prior.training
src = base.native
KEYS = prior.KEYS
KINDS = {"BAC", "KYI", "UKC", "SED"}
END = date(2026, 12, 3)


def _official(official):
    for path in (official / "report.json", official / "manifest.json"):
        if path.exists():
            signed = c.read(path)
            seal = next(k for k in ("report_sha", "manifest_sha") if k in signed)
            signed = c.sealed(signed, seal)
            break
    else:
        raise ValueError("HURDLE_THREE_YEARS_OFFICIAL_LIST_REQUIRED")
    outputs = signed.get("files") or signed.get("outputs")
    pins = {str(path): c.file_sha(path)}
    tables = []
    for filename in ("races.parquet", "runners.parquet"):
        value = outputs[filename]
        if isinstance(value, dict):
            value = value["sha256"]
        tape = official / filename
        c.require(c.file_sha(tape) == value, "HURDLE_THREE_YEARS_SCOPE_HASH")
        pins[str(tape)] = value
        tables.append(pd.read_parquet(tape))
    races, runners = (f.loc[f.track_code.eq(3)].copy() for f in tables)
    c.require(
        races.race_date.between("2023-12-04", END.isoformat()).all()
        and not races.duplicated(KEYS[:2]).any(),
        "HURDLE_THREE_YEARS_EXPECTED_RACE_KEYS",
    )
    c.require(
        not runners.duplicated(KEYS).any(), "HURDLE_THREE_YEARS_EXPECTED_RUNNER_KEYS"
    )
    runners = (
        runners.loc[runners.result_status.isin(src.STARTED)]
        .sort_values([*KEYS[:2], "horse_number"])
        .reset_index(drop=True)
    )
    return races, runners, {"scope_proof": signed[seal], "paths": pins}


def _late_members():
    tables = defaultdict(lambda: defaultdict(list))
    catalog = src.candidate_sources

    def include(row):
        day = row.get("day")
        return (
            row["kind"] in KINDS
            and row["year"] == END.year
            and (day is None or src.ARCHIVE_END.isoformat() < day <= END.isoformat())
        )

    for _, members in catalog.archive_members(
        src.ROOT, KINDS, lambda _: False, include=include
    ):
        for member in members:
            if src.ARCHIVE_END < member.day <= END:
                tables[member.day][member.kind].append(member)
    return tables


def _archive_members(first, last, use):
    inventory, proof = src.long_dataset._inventory(src.ROOT, first, last)
    collected = {}
    for day in use:
        collected[day] = {
            k: [
                src.long_dataset._member(src.ROOT, rec, day)
                for rec in inventory.get(day, {}).get(k, ())
            ]
            for k in KINDS - {"SED"}
        }
    return collected, proof


def _read_card(day, members, expected):
    result, comparisons, proofs, blockers = [], [], {}, {}
    programs, starts = defaultdict(list), defaultdict(list)
    for kind, sink in (("BAC", programs), ("KYI", starts)):
        for member in members.get(kind, ()):
            by_race = defaultdict(list)
            for item in src.long_dataset._decode(member):
                rid = race_id_from_key(item.key, file_year=day.year)
                if rid in expected:
                    by_race[rid].append(item)
            for rid, records in by_race.items():
                sink[rid].append((member, records))
    for rid, actual in expected.items():
        keys = {(r.horse_id, r.horse_number) for r in actual.itertuples(index=False)}
        if not programs.get(rid) or not starts.get(rid):
            blockers[rid] = "JRDB_PREDICTION_BAC_OR_KYI_MISSING"
            continue
        # Compare static race shape across original revisions; differing headcounts can be scratches.
        shape = {
            (r.key.venue, r.distance, r.track_code, r.joken_code, r.grade_code)
            for m, rs in programs[rid]
            for r in rs
        }
        if len(shape) != 1:
            blockers[rid] = "JRDB_BAC_CONDITIONS_DISAGREE"
            continue
        venue, distance, track, joken, grade = next(iter(shape))
        matching = []
        for member, rows in starts[rid]:
            lookup = {
                (
                    horse_id_from_blood_no(row.blood_reg_no, race_year=day.year),
                    row.horse_number,
                ): row
                for row in rows
            }
            if len(lookup) == len(rows) and keys.issubset(lookup):
                matching.append((member, lookup))
        if not matching:
            blockers[rid] = "OFFICIAL_STARTERS_DIFFER_FROM_ORIGINAL_JRDB_CARD"
            continue
        kyi, lookup = min(
            matching, key=lambda x: (x[0].acquired_at or "", x[0].source_id)
        )
        raw_indices = src.morning.entry_indices(kyi)
        for horse, number in sorted(keys, key=lambda x: x[1]):
            row = lookup[horse, number]
            key = dict(zip(KEYS, (day.isoformat(), rid, horse, number), strict=True))
            result.append(
                key
                | {
                    "track_code": track,
                    "venue_code": venue,
                    "distance": distance,
                    "joken_code": joken,
                    "grade_code": grade,
                    "field_size": len(keys),
                    "entry_status": "started",
                    "frame": row.frame,
                    "carried_weight": row.carried_weight,
                    "jockey_id": src.native_person_id("jockey", row.jockey_code),
                    "trainer_id": src.native_person_id("trainer", row.trainer_code),
                    "age": day.year - int(horse[:4]),
                    "sex_code": row.sex_code,
                }
            )
            indices = raw_indices[rid, number]
            comparisons.append(
                key
                | {name: indices.get(name) for name in ("idm", *finalist.indices.KYI)}
            )
        bac = min(
            (m for m, rs in programs[rid]),
            key=lambda x: (x.acquired_at or "", x.source_id),
        )
        proofs[rid] = {
            "bac": src.morning.reference(bac),
            "kyi": src.morning.reference(kyi),
            "mode": "retrospective_actual_starter_roster",
        }
    return result, comparisons, proofs, blockers


def _extras(runners, previous, pins):
    target = {str(race): part for race, part in runners.groupby("race_id", sort=False)}
    legacy_days = {
        date.fromisoformat(d)
        for d in runners.race_date.unique()
        if d <= src.ARCHIVE_END.isoformat()
    }
    inventory, proof = _archive_members(date(2023, 12, 4), src.ARCHIVE_END, legacy_days)
    late = _late_members()
    results, indices, receipts, blockers = [], [], {}, {}
    for stamp, day_rows in runners.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        expected = {str(rid): target[str(rid)] for rid in day_rows.race_id.unique()}
        entries, marks, evidence, rejected = _read_card(
            day, inventory.get(day, late.get(day, {})), expected
        )
        results.extend(entries)
        indices.extend(marks)
        receipts.update(evidence)
        blockers.update(rejected)
    if not results:
        return previous.iloc[:0], receipts, blockers, proof
    dataset = prior.baseline.ref.DATA
    source = prior.baseline.risk.reference._read(
        dataset / "manifest.json", "manifest_sha", pins
    )
    raw_file = training._manifest_file(dataset, source, "history.parquet")
    pins[str(raw_file)] = c.file_sha(raw_file)
    archive = pd.read_parquet(raw_file, columns=src.HISTORY)
    vocab = []
    clocks = finalist.clock_release.clock
    clock_path = prior.baseline.serving.obstacle_clock_release_path(src.ROOT)
    clock_release = prior.baseline.risk.reference._read(clock_path, "release_sha", pins)
    _, _, old_clock = finalist.clock_release.verify_release(src.ROOT, clock_release)
    clock_file = training._manifest_file(
        clock_path.parent, clock_release, "clock-history.parquet"
    )
    pins[str(clock_file)] = c.file_sha(clock_file)
    clock_rows = []
    for day, gets in sorted(late.items()):
        # A retrospective projection treats the formal record as known starting at its intrinsic lag.
        # All heads are still built without target-day data or prices.
        valid = [m for m in gets.get("SED", ()) if src.morning.has_formal_details(m)]
        if valid:
            member = min(valid, key=lambda m: (m.acquired_at or "", m.source_id))
            history = src._history_frame(src.sed_history(member))
            hurdle = history.loc[
                history.track_code.eq(3) & history.result_status.eq("finished")
            ]
            vocab.append(history)
            clock_rows.extend(clocks.decode_finishers(member, clocks.keys(hurdle)))
    history = pd.concat([archive, *vocab], ignore_index=True)
    clock_history = (
        pd.concat([old_clock, clocks.enrich(clock_rows)], ignore_index=True)
        if clock_rows
        else old_clock
    )
    entries = pd.DataFrame(results).sort_values(
        [*KEYS[:2], "horse_number"], kind="stable"
    )
    entries["carried_weight"] = pd.to_numeric(entries.carried_weight, errors="raise")
    projection = src.project(entries, history)
    projection = base.RouteHistory(history).project(projection)
    mark = pd.DataFrame(indices)
    for name in ("idm", *finalist.indices.KYI):
        mark[name] = pd.to_numeric(mark[name], errors="coerce")
    projection = finalist._kyi(projection, mark)
    projected = clocks.project(projection, clock_history)[
        :, finalist.clock_release.RECIPE["clock_version"]
    ]
    projection = projection.assign(
        **dict(zip(finalist.CLOCK, projected.T, strict=True))
    )
    projection = pd.concat(
        [projection, finalist._collateral(projection, history)], axis=1
    )
    return projection, receipts, blockers, proof


def project_official_roster(official, archive, morning, design, store):
    races, labels, proof = _official(official)
    pins = dict(proof["paths"])
    pins[__file__] = c.file_sha(__file__)
    numeric = design["numeric"]
    projected = {str(r): t for r, t in archive.groupby("race_id", sort=False)}
    captured = {str(r): t for r, t in morning.groupby("race_id", sort=False)}
    official_keys = {str(r): t[KEYS] for r, t in labels.groupby("race_id", sort=False)}
    used, extra, modes, blockers = [], [], {}, {}
    for rid in sorted(races.race_id.astype(str)):
        known = official_keys.get(rid)
        if known is None:
            blockers[rid] = "OFFICIAL_FINAL_STARTER_ROSTER_UNAVAILABLE"
            continue
        options = (
            ("saved_morning", captured.get(rid)),
            ("existing_revised_archive", projected.get(rid)),
        )
        expected = set(known.itertuples(index=False, name=None))
        for mode, existing in options:
            if (
                existing is not None
                and set(existing[KEYS].itertuples(index=False, name=None)) == expected
            ):
                used.append(existing[[*KEYS, *numeric]])
                modes[rid] = mode
                break
        else:
            extra.append(known)
    evidence = {}
    if extra:
        reconstructed, evidence, rejected, historic_receipt = _extras(
            pd.concat(extra), archive, pins
        )
        blockers.update(rejected)
        if not reconstructed.empty:
            used.append(reconstructed[[*KEYS, *numeric]])
        modes.update({rid: record["mode"] for rid, record in evidence.items()})
        proof["historic_inventory"] = historic_receipt
    joined = pd.concat(used, ignore_index=True).merge(
        labels[[*KEYS, *prior.LABELS]], on=KEYS, validate="one_to_one"
    )
    projected_ids = set(joined.race_id.astype(str))
    c.require(
        projected_ids.isdisjoint(blockers)
        and len(projected_ids) + len(blockers) == len(races),
        "HURDLE_THREE_YEARS_ALL_RACE_ACCOUNTING",
    )
    c.require(
        len(joined) == sum(len(official_keys[r]) for r in projected_ids),
        "HURDLE_THREE_YEARS_WHOLE_FIELD",
    )
    sort = joined.sort_values([*KEYS[:2], "horse_number"], kind="stable").reset_index(
        drop=True
    )
    signed = store.write_parquet("official-obstacle-projections.parquet", sort)
    receipt = store.write_json(
        "official-obstacle-projections.json",
        c.seal(
            {
                "official": proof,
                "inputs": pins,
                "cache_sha": design["cache_sha"],
                "projection_sha": c.file_sha(signed),
                "previously_unscored": evidence,
                "remaining": blockers,
                "projection_modes": modes,
                "coverage_counts": dict(Counter(modes.values())),
            },
            "report_sha",
        ),
    )
    return (
        sort,
        len(races),
        blockers,
        {**proof, "expanded_projections_sha": c.file_sha(receipt)},
    )
