"""Build the JRDB-only, seven-day-lagged inputs for obstacle race forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.sed import LAYOUT
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id

from scripts.jrdb_morning184 import common

from . import ability_ablation as ability
from . import candidate_sources, long_dataset
from . import morning_dataset as morning

KEYS = morning.KEYS
ROOT = morning.ROOT
LAG_DAYS = ability.LAG
ARCHIVE_START = dt.date(2007, 1, 1)
ARCHIVE_END = dt.date(2026, 11, 8)
LONG = ROOT / "artifacts/jrdb-morning-dataset/long-2007-20261108-v1"
MORNING = ROOT / "artifacts/jrdb-morning-dataset/20261121-20261130-verified"
STARTED = ("finished", "stopped", "disqualified")
ENTRY = [
    *KEYS,
    "entry_status",
    "track_code",
    "venue_code",
    "distance",
    "joken_code",
    "grade_code",
    "field_size",
    "frame",
    "carried_weight",
    "age",
    "sex_code",
    "jockey_id",
    "trainer_id",
]
HISTORY = [
    *KEYS,
    "track_code",
    "venue_code",
    "distance",
    "field_size",
    "jockey_id",
    "trainer_id",
    "result_status",
    "finish_order",
]
SED_FIELDS = {
    field.name: field
    for field in LAYOUT.fields
    if field.name in {"finish_order", "abnormal_code", "jockey_code", "trainer_code"}
}
CARD = [
    "venue",
    "distance",
    "open_race",
    "grade_code",
    "field_size",
    "age",
    "sex_code",
    "frame",
    "carried_weight",
    "post_fraction",
    "relative_age",
    "relative_weight",
]
HORSE_FORM = [
    "days",
    "starts",
    "last_finish",
    "finish_rate3",
    "rank_score3",
    "top2_rate3",
    "top3_rate3",
    "last_distance",
]
PEOPLE_FORM = [
    ("jockey_jump", ["jockey_id"], 50),
    ("trainer_jump", ["trainer_id"], 50),
    ("jockey_venue_jump", ["jockey_id", "venue_code"], 20),
    ("trainer_venue_jump", ["trainer_id", "venue_code"], 20),
    ("horse_venue_jump", ["horse_id", "venue_code"], 5),
]
FEATURES = [
    *CARD,
    *(f"{side}_{name}" for side in ("jump", "flat") for name in HORSE_FORM),
    "last_start_was_jump",
    "jump_last_distance_delta",
    *(
        f"{name}_{key}"
        for name, _, count in PEOPLE_FORM
        for key in (
            "starts",
            f"finish_rate{count}",
            f"rank_score{count}",
            f"top3_rate{count}",
        )
    ),
    "relative_jump_rank_score3",
    "relative_jump_top3_rate3",
    "relative_jockey_jump_top3_rate50",
]


def _read(path, req):
    full = path / req["path"]
    morning.require(
        common.file_sha(full) == req["sha256"], "OBSTACLE_SOURCE_HASH_CHANGED"
    )
    return pd.read_parquet(full)


def _history_frame(items):
    frame = pd.DataFrame(items, columns=HISTORY)
    for key in (*KEYS[:3], "venue_code", "jockey_id", "trainer_id", "result_status"):
        frame[key] = frame[key].astype("string")
    for key in ("horse_number", "track_code", "distance", "field_size"):
        frame[key] = pd.to_numeric(frame[key]).astype("int64")
    frame["finish_order"] = pd.to_numeric(frame.finish_order).astype("float64")
    return frame


def sed_history(member):
    """Return complete formal SED starting fields using the same projection in live and archive."""
    day = member.day.isoformat()
    records, rejected, _ = split_records(member.raw, LAYOUT.data_length)
    morning.require(not rejected, "OBSTACLE_SED_FRAMING")
    fields = {}
    for line, _, raw in records:
        rid = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is None:
            continue
        morning.require(
            raw[18:26] == member.day.strftime("%Y%m%d").encode(),
            "OBSTACLE_SED_RACE_DAY_CHANGED",
        )
        horse = horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=member.day.year
        )
        number = int(raw[8:10])
        venue = raw[:2].decode("ascii")
        track = int(raw[66:67].strip() or 0)
        distance = int(raw[62:66].strip() or 0)
        headcount = int(raw[130:132].strip() or 0)
        code = decode_field(raw, SED_FIELDS["abnormal_code"], line)
        rank = decode_field(raw, SED_FIELDS["finish_order"], line)
        status = morning.STATUS.get(code, "unknown")
        if code is None and rank:
            status = "finished"
        if status == "finished" and not (rank and 1 <= rank <= 18):
            status = "unknown"
        if status != "finished":
            rank = None
        jockey, trainer = (
            tuple(
                native_person_id(
                    role, decode_field(raw, SED_FIELDS[f"{role}_code"], line)
                )
                for role in ("jockey", "trainer")
            )
            if track == 3
            else (None, None)
        )
        fields.setdefault(rid, []).append(
            (
                number,
                horse,
                venue,
                track,
                distance,
                headcount,
                jockey,
                trainer,
                status,
                rank,
            )
        )
    for rid, values in fields.items():
        any_missing_identity = any(
            row[1] is None or not 1 <= row[0] <= 18 for row in values
        )
        horse_ids = {row[1] for row in values}
        numbers = {row[0] for row in values}
        layout = {(row[2], row[3], row[4], row[5]) for row in values}
        if (
            any_missing_identity
            or len(horse_ids) != len(values)
            or len(numbers) != len(values)
            or len(layout) != 1
            or any(row[-2] == "unknown" for row in values)
        ):
            continue
        venue, track, distance, headcount = next(iter(layout))
        starters = [row for row in values if row[-2] in STARTED]
        if (
            track not in (1, 2, 3)
            or distance <= 0
            or not 2 <= len(starters) <= headcount <= len(values)
            or not any(row[-1] == 1 for row in starters)
            or any(row[-1] is not None and row[-1] > len(starters) for row in starters)
        ):
            continue
        for number, horse, _, _, _, _, jockey, trainer, status, rank in starters:
            yield (
                day,
                rid,
                horse,
                number,
                track,
                venue,
                distance,
                len(starters),
                jockey,
                trainer,
                status,
                rank,
            )


def _raw_proof(root):
    inventory = root / "artifacts/source-exclusive180/dataset-base"
    qualification = common.read(inventory / "qualification.final.json")
    path = inventory / qualification["raw_column_proof_file"]
    morning.require(
        common.file_sha(path) == qualification["raw_column_proof_file_sha"],
        "OBSTACLE_RAW_PROOF_CHANGED",
    )
    proof = common.read(path)
    morning.require(
        proof["status"] == "SUPPORTING_RAW_COLUMNS_VERIFIED"
        and proof["source_start_end_byte_equality_verified"] is True,
        "OBSTACLE_ARCHIVE_UNVERIFIED",
    )
    return path, dt.datetime.fromisoformat(proof["completed_at"])


def _recent_members(root, upper, cutoff):
    def include(record):
        if (
            record["kind"] != "SED"
            or not ARCHIVE_END.year <= record["year"] <= upper.year
        ):
            return False
        fetched = dt.datetime.fromisoformat(record["acquired_at"])
        if fetched > cutoff:
            return False
        if record["variant"] == "archive":
            return True
        date = record.get("day")
        if date is None:
            return False
        day = dt.date.fromisoformat(date)
        return (
            ARCHIVE_END < day <= upper and morning.sed_edition(day, fetched) == "formal"
        )

    versions = {}
    for _, members in candidate_sources.archive_members(
        root, {"SED"}, lambda _: False, include=include
    ):
        for member in members:
            if (
                ARCHIVE_END < member.day <= upper
                and morning.available(member) <= cutoff
                and morning.has_formal_details(member)
            ):
                versions.setdefault(member.day, []).append(member)
    return [
        morning.latest_before(members, cutoff)
        for _, members in sorted(versions.items())
    ]


def production_history(root, day, cutoff, frozen_history, *, archive_ready_at=None):
    """Supply the archived and actually received formal SED history available by cutoff."""
    root = Path(root).resolve()
    if archive_ready_at is None:
        _, archive_ready_at = _raw_proof(root)
    morning.require(
        cutoff.utcoffset() is not None
        and archive_ready_at.utcoffset() is not None
        and archive_ready_at <= cutoff
        and cutoff.astimezone(morning.JST).date() == day
        and frozen_history.race_date.max() <= ARCHIVE_END.isoformat(),
        "OBSTACLE_ARCHIVE_NOT_AVAILABLE_AT_CUTOFF",
    )
    end = day - dt.timedelta(days=LAG_DAYS)
    members = _recent_members(root, end, cutoff)
    parts = [_history_frame(sed_history(member)) for member in members]
    archive = frozen_history.loc[frozen_history.race_date.le(end.isoformat()), HISTORY]
    history = pd.concat([archive, *parts], ignore_index=True) if parts else archive
    return history, [morning.reference(member) for member in members]


def _rolling(history, keys, horizon, *, horse=False):
    fields = ["finish_rate", "rank_score", "top3_rate"]
    if horse:
        fields.append("top2_rate")
    frame = history.dropna(subset=keys).copy()
    if horse:
        morning.require(
            not frame.duplicated([*keys, "race_date"]).any(),
            "OBSTACLE_AMBIGUOUS_HORSE_RESULT",
        )
    grouped = frame.groupby(keys, sort=False)
    rolling = grouped[fields].rolling(horizon, min_periods=1).mean()
    for name in fields:
        frame[f"{name}{horizon}"] = (
            rolling[name].droplevel(list(range(len(keys)))).reindex(frame.index)
        )
    frame["starts"] = grouped.cumcount() + 1
    metrics = ["starts", *(f"{name}{horizon}" for name in fields)]
    if horse:
        frame["last_finish"] = frame.finish_order
        frame["last_distance"] = frame.distance
        frame["last_day"] = pd.to_datetime(frame.race_date).astype("datetime64[us]")
        metrics.extend(("last_day", "last_finish", "last_distance"))
    frame["effective_on"] = pd.to_datetime(frame.race_date).astype(
        "datetime64[us]"
    ) + pd.Timedelta(days=LAG_DAYS)
    return frame.drop_duplicates([*keys, "effective_on"], keep="last")[
        [*keys, "effective_on", *metrics]
    ]


def project(entries, history):
    """Return ordered KEYS + FEATURES for fully available obstacle starter rosters."""
    rows = entries[ENTRY].copy().reset_index(drop=True)
    morning.require(
        len(rows) > 0
        and rows.track_code.eq(3).fillna(False).all()
        and rows.entry_status.eq("started").fillna(False).all()
        and rows[KEYS].notna().all(axis=None)
        and rows.horse_number.between(1, 18).all()
        and not rows.duplicated(KEYS).any()
        and not rows.duplicated([*KEYS[:2], "horse_number"]).any()
        and not rows.duplicated([*KEYS[:2], "horse_id"]).any()
        and rows.field_size.eq(rows.groupby(KEYS[:2]).horse_number.transform("size"))
        .fillna(False)
        .all(),
        "OBSTACLE_PREDICTION_FIELD_INVALID",
    )
    dates = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    limit = (dates.max() - pd.Timedelta(days=LAG_DAYS)).date().isoformat()
    horses = set(rows.horse_id)
    results = history.loc[
        history.race_date.le(limit)
        & (history.track_code.eq(3) | history.horse_id.isin(horses)),
        HISTORY,
    ].sort_values(["race_date", "race_id", "horse_number"])
    morning.require(
        not results.duplicated(KEYS).any(), "OBSTACLE_DUPLICATE_PAST_RESULT"
    )
    results["finish_rate"] = results.result_status.eq("finished").astype(float)
    results["top2_rate"] = results.finish_order.le(2).astype(float)
    results["top3_rate"] = results.finish_order.le(3).astype(float)
    results["rank_score"] = (
        1 - (results.finish_order - 1) / (results.field_size - 1).clip(lower=1)
    ).fillna(0)
    prior_jumps = results.loc[results.track_code.eq(3)]
    ledgers = {
        "jump": prior_jumps.loc[prior_jumps.horse_id.isin(horses)],
        "flat": results.loc[results.track_code.isin((1, 2))],
    }
    fields = rows.groupby(KEYS[:2], sort=False)
    numeric = {
        name: rows[name]
        for name in (
            "distance",
            "grade_code",
            "field_size",
            "age",
            "sex_code",
            "frame",
            "carried_weight",
        )
    }
    numeric.update(
        venue=pd.to_numeric(rows.venue_code, errors="coerce"),
        open_race=rows.joken_code.map({"A3": 0.0, "OP": 1.0}),
        post_fraction=(rows.horse_number - 1) / (rows.field_size - 1).clip(lower=1),
        relative_age=rows.age - fields.age.transform("median"),
        relative_weight=rows.carried_weight - fields.carried_weight.transform("median"),
    )
    for name, previous in ledgers.items():
        lookup = ability._asof(
            rows, _rolling(previous, ["horse_id"], 3, horse=True), ["horse_id"], dates
        )
        lookup["days"] = (dates - lookup.pop("last_day")).dt.days
        lookup["starts"] = lookup.starts.fillna(0)
        morning.require(
            lookup.days.dropna().ge(LAG_DAYS).all(), "OBSTACLE_PAST_RESULT_LEAK"
        )
        numeric.update({f"{name}_{key}": value for key, value in lookup.items()})
    for name, grouping, count in PEOPLE_FORM:
        lookup = ability._asof(
            rows, _rolling(prior_jumps, grouping, count), grouping, dates
        )
        lookup["starts"] = lookup.starts.fillna(0).where(
            rows[grouping].notna().all(axis=1)
        )
        numeric.update({f"{name}_{key}": value for key, value in lookup.items()})
    jump_days, flat_days = numeric["jump_days"], numeric["flat_days"]
    numeric["last_start_was_jump"] = (
        jump_days.fillna(np.inf)
        .lt(flat_days.fillna(np.inf))
        .astype(float)
        .where(jump_days.notna() | flat_days.notna())
    )
    numeric["jump_last_distance_delta"] = rows.distance - numeric["jump_last_distance"]
    for name in ("jump_rank_score3", "jump_top3_rate3", "jockey_jump_top3_rate50"):
        values = numeric[name]
        numeric[f"relative_{name}"] = values - values.groupby(
            [rows.race_date, rows.race_id], sort=False
        ).transform("median")
    actual = pd.DataFrame(numeric, index=rows.index).loc[:, FEATURES].astype("float64")
    return pd.concat([rows[KEYS], actual], axis=1)


def _labels(entries, labels, headcount_differs):
    frame = entries.merge(labels, on=KEYS, validate="one_to_one", sort=False)
    morning.require(len(frame) == len(entries), "OBSTACLE_RESULT_KEYS_CHANGED")
    frame = frame.loc[frame.entry_status.eq("started")].copy()
    groups = frame.groupby(KEYS[:2], sort=False)
    compatible = (
        frame.result_status.isin(STARTED)
        .groupby([frame.race_date, frame.race_id], sort=False)
        .transform("all")
    )
    frame["training_eligible"] = (
        frame.reason.eq("ELIGIBLE")
        & compatible
        & ~frame.race_id.isin(headcount_differs)
        & groups.horse_number.transform("size").ge(3)
        & groups.win.transform("sum").eq(1)
        & groups.top2.transform("sum").eq(2)
        & groups.top3.transform("sum").eq(3)
    )
    complete_place = (
        frame.place.notna()
        .groupby([frame.race_date, frame.race_id], sort=False)
        .transform("all")
    )
    slot = groups.place.transform("sum")
    place_ranks = (
        frame.place.astype("boolean")
        .fillna(False)
        .eq(frame.finish_order.le(slot).fillna(False))
        .groupby([frame.race_date, frame.race_id], sort=False)
        .transform("all")
    )
    frame["place_training_eligible"] = (
        frame.training_eligible & complete_place & slot.isin((2, 3)) & place_ranks
    )
    frame["place_slots"] = slot.where(frame.place_training_eligible).astype("Int64")
    return frame[
        [
            *KEYS,
            "result_status",
            "finish_order",
            "win",
            "top2",
            "top3",
            "place",
            "place_slots",
            "reason",
            "place_label_status",
            "training_eligible",
            "place_training_eligible",
        ]
    ].reset_index(drop=True)


def _morning_labels(fields, old_labels):
    from . import stable_slot_roi as roi

    labels, proofs = [], {}
    now = dt.datetime.now(dt.UTC)
    for (day, rid), field in fields.groupby(KEYS[:2], sort=False):
        outcome = roi._outcome(day, rid, now)
        fallback = old_labels.loc[old_labels.race_id.eq(rid)]
        if outcome is None:
            labels.append(
                fallback.assign(place=pd.NA, place_label_status="PAYOUT_PENDING")
            )
            continue
        proof, refs = outcome
        official = {
            (row["horse_id"], row["horse_number"]): (
                row["result_status"],
                row["finish_order"],
            )
            for row in proof["labels"]
        }
        normalized = morning.build_labels(
            field, {(rid, *key): value for key, value in official.items()}
        ).assign(place=pd.NA, place_label_status="OFFICIAL_PAYOUT_UNCERTIFIED")
        original = fallback.set_index(KEYS).sort_index()
        revised = normalized.set_index(KEYS).sort_index().reindex(original.index)
        ref = original.result_status.ne("unknown")
        morning.require(
            original.loc[ref, "result_status"].equals(revised.loc[ref, "result_status"])
            and original.loc[ref, "finish_order"].equals(
                revised.loc[ref, "finish_order"]
            ),
            "OBSTACLE_FORMAL_SED_OFFICIAL_RESULT_DIFFERS",
        )
        keys = set(zip(field.horse_id, field.horse_number))
        for depth in (2, 3):
            settled = roi._market_payout(proof, keys, "place", depth)
            if settled is not None:
                normalized["place"] = [
                    pd.NA if settled[number][1] else settled[number][0] > 0
                    for number in normalized.horse_number
                ]
                normalized["place_label_status"] = "OFFICIAL_PLACE_CONFIRMED"
                break
        labels.append(normalized)
        proofs[rid] = refs
    frame = pd.concat(labels, ignore_index=True)
    frame["place"] = pd.array(frame.place, dtype="boolean")
    return frame, proofs


def _coverage(labels):
    by_race = labels.drop_duplicates(KEYS[:2])
    return {
        "races": len(by_race),
        "rows": len(labels),
        "train_races": int(by_race.training_eligible.sum()),
        "place_races": int(by_race.place_training_eligible.sum()),
        "stopped_rows": int(labels.result_status.eq("stopped").sum()),
        "reasons": dict(Counter(by_race.reason)),
    }


def build(output):
    store = ArtifactStore(Path(output).resolve())
    long = common.sealed(common.read(LONG / "manifest.json"), "manifest_sha")
    saved = common.sealed(common.read(MORNING / "manifest.json"), "manifest_sha")
    inventory, checked = long_dataset._inventory(ROOT, ARCHIVE_START, ARCHIVE_END)
    morning.require(
        long["source_inventory"] == checked
        and long["date_range_requested"]
        == [ARCHIVE_START.isoformat(), ARCHIVE_END.isoformat()],
        "OBSTACLE_ARCHIVE_DATASET_SOURCE_CHANGED",
    )
    raw_path, raw_ready = _raw_proof(ROOT)
    refs, parts = [], []
    field_parts, label_parts = [], []
    for year, ledger in long["years"].items():
        features = _read(LONG, ledger["files"]["features"])
        outcomes = _read(LONG, ledger["files"]["labels"])
        jumps = features.track_code.eq(3).fillna(False)
        fields = features.loc[jumps, ENTRY]
        changed = {
            rid
            for day, row in long["days"].items()
            if day.startswith(year)
            for rid in row.get("bac_kyi_headcount_differs", ())
        }
        field_parts.append(fields.loc[fields.entry_status.eq("started")])
        label_parts.append(_labels(fields, outcomes.loc[jumps], changed))
        yearly = []
        for day, kinds in sorted(inventory.items()):
            if str(day.year) != year or "SED" not in kinds:
                continue
            (reference,) = kinds["SED"]
            morning.require(
                reference["variant"] == "archive", "OBSTACLE_SED_ARCHIVE_REQUIRED"
            )
            member = long_dataset._member(ROOT, reference, day)
            if not morning.has_formal_details(member):
                continue
            yearly.extend(sed_history(member))
            refs.append(
                {
                    "day": day.isoformat(),
                    "sha256": reference["sha256"],
                    "fetched_at": reference["fetched_at"],
                }
            )
        parts.append(_history_frame(yearly))
        print(
            year,
            "obstacle fields",
            fields.race_id.nunique(),
            "prior results",
            len(parts[-1]),
            flush=True,
        )
    history = pd.concat(parts, ignore_index=True)
    morning.require(
        not history.duplicated(KEYS).any(), "OBSTACLE_DUPLICATE_ARCHIVE_RESULTS"
    )
    archive_ready_at = max(
        [raw_ready, *(dt.datetime.fromisoformat(ref["fetched_at"]) for ref in refs)]
    )
    historical = project(pd.concat(field_parts, ignore_index=True), history)
    historical_labels = pd.concat(label_parts, ignore_index=True)
    morning.require(
        historical[KEYS].equals(historical_labels[KEYS]), "OBSTACLE_LABEL_ALIGNMENT"
    )

    morning_rows = _read(MORNING, saved["files"]["features.parquet"])
    morning_rows = morning_rows.loc[morning_rows.track_code.eq(3), ENTRY].reset_index(
        drop=True
    )
    old = _read(MORNING, saved["files"]["labels.parquet"])
    morning_labels, official_proofs = _morning_labels(morning_rows, old)
    observed, observed_history = [], {}
    for stamp, field in morning_rows.groupby("race_date", sort=True):
        cutoff = dt.datetime.fromisoformat(saved["days"][stamp]["cutoff"])
        available, recent = production_history(
            ROOT,
            dt.date.fromisoformat(stamp),
            cutoff,
            history,
            archive_ready_at=archive_ready_at,
        )
        observed.append(project(field.loc[field.entry_status.eq("started")], available))
        observed_history[stamp] = {"cutoff": cutoff.isoformat(), "formal_sed": recent}
    morning_features = pd.concat(observed, ignore_index=True)
    morning_labels = _labels(morning_rows, morning_labels, set())
    morning.require(
        morning_features[KEYS].equals(morning_labels[KEYS]),
        "OBSTACLE_MORNING_ALIGNMENT",
    )
    files = {}
    for name, data in {
        "features": historical,
        "labels": historical_labels,
        "history": history,
        "morning-features": morning_features,
        "morning-labels": morning_labels,
    }.items():
        name += ".parquet"
        path = store.write_parquet(name, data)
        files[name] = {"path": name, "sha256": common.file_sha(path)}
    raw = store.write_json("formal-sed-sources.json", refs)
    files[raw.name] = {"path": raw.name, "sha256": common.file_sha(raw)}
    return store.write_json(
        "manifest.json",
        common.seal(
            {
                "schema_version": "jrdb-obstacle-dataset-v1",
                "keys": KEYS,
                "features": FEATURES,
                "code_sha": common.file_sha(Path(__file__)),
                "archive_ready_at": archive_ready_at.isoformat(),
                "date_range_requested": long["date_range_requested"],
                "training_input_as_of_proven": False,
                "original_long_manifest": {
                    "path": str(LONG / "manifest.json"),
                    "sha256": common.file_sha(LONG / "manifest.json"),
                },
                "original_morning_manifest": {
                    "path": str(MORNING / "manifest.json"),
                    "sha256": common.file_sha(MORNING / "manifest.json"),
                },
                "archive_verification": {
                    "path": str(raw_path),
                    "sha256": common.file_sha(raw_path),
                },
                "archived_labels": "Intact forecast starters, formal SED with unique 1/2/3. Stopped/disqualified all false. HJC place certification independent.",
                "observed_labels": "Existing formal SED and saved JRA official result/payout receipts after cutoff. Missing outcomes remain unknown.",
                "feature_history_lag_days": LAG_DAYS,
                "same_day_odds_in_features": False,
                "morning_form": observed_history,
                "morning_official_outcomes": official_proofs,
                "coverage": {
                    str(year): _coverage(group)
                    for year, group in historical_labels.groupby(
                        historical_labels.race_date.str[:4]
                    )
                },
                "morning": _coverage(morning_labels),
                "history_rows": len(history),
                "files": files,
            },
            "manifest_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(build(parser.parse_args().output), flush=True)
