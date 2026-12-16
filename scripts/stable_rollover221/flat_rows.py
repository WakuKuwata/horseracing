"""221 J1c: 安定予測の平地の学習行を、決めた日付まで作る(本番には触らない)。

今の学習(`stable_production_training._bootstrap`)が読む平地の行は、研究用の表
`stable-refinement300-20261130-v1/features.parquet` から来ていて 2026-11-01 で終わる。
2027-01-01 起点の学び直しには、結果が 2026-12-24 までの行が要る。

ここでは、1 日分の行を次の手順で作る。どれも既存の関数をそのまま呼び、元のファイルは書き換えない。

1. 番組・出走表・確定版 SED・払戻を選ぶ: `stable_recent_card_backfill.Archive` と同じ選び方
   (11-08 までは固定のファイル一覧、それ以降は archive200 の日次の取得)。終わりの日付だけ引数にする。
2. 学習対象の判定とラベル: `long_dataset._entries` と `long_dataset._labels`(学習行と同じ決まり)。
3. 特徴: 振り返りの出走表(`Archive._retrospective_cards`)に、調教を jrdb-candidates DB から
   学習と同じ決まり(出走表の版に結びつく、版が 1 つだけの CHA・CYB)で付け、
   `Archive._enrich_revised` → `refine_stable_features._field_context` → 時計 2 列。

照合(`verify`): 2026 年の 11-01 までの開催日を作り直し、今の学習行と全列がビット一致すること。
2026-12-16 に 93 開催日で一致を確認済み(研究用のスクリプトで)。

    live/.venv/bin/python -m scripts.stable_rollover221.flat_rows build --start 2026-11-07 --end 2026-12-24 --output <dir>
    live/.venv/bin/python -m scripts.stable_rollover221.flat_rows verify --year 2026 --output <dir>
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import candidate_sources, long_dataset
from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import refine_stable_features as scoring
from scripts.jrdb_archive200 import stable_flat_walkforward_retrain as flat
from scripts.jrdb_archive200 import stable_recent_card_backfill as backfill
from scripts.jrdb_archive200 import stable_three_year_race_ledger as ledger_base
from scripts.jrdb_morning184.common import file_sha, seal

c = flat.c
KEYS = flat.KEYS
ROOT = c.ROOT
REFERENCE = ROOT / "artifacts/jrdb-morning-dataset/stable-refinement300-20261130-v1/features.parquet"
DATABASE = ROOT / "artifacts/jrdb-candidates/inputs.sqlite3"
WORKOUT = ("cha_workout_days_ago", "cyb_workout_index", "cyb_finish_index")
LABELS = ("finish_order", "win", "top2", "top3", "place", "place_training_eligible")
KINDS = backfill.KINDS | {"HJC"}
RECENT_FROM = date(2026, 11, 7)
CALENDAR = (
    ROOT / "artifacts/source-exclusive180/calendar/verified-20261116/calendar-receipt.json",
    "f94f08201a349c6a7e4c954f8e691ac059231d9a548aa468ca5e65557f352309",
)
# 2026-11-07/08: the fixed file list holds the preliminary SED (no formal details).
# The formal edition exists only as these older files without a recorded download time
# (file mtime 2026-11-15 10:19 JST). Decided by the user on 2026-12-16: use them.
# Training reads results after the fact, so the missing time does not leak decision-time data.
LEGACY_FORMAL_SED = {
    date(2026, 11, 7): ("artifacts/jrdb/SED/20261107/SED261107.442fcd9620fb.txt",
                        "442fcd9620fbf6b0818050627f281849689c7a50b822260fdbfd74255a33c87f"),
    date(2026, 11, 8): ("artifacts/jrdb/SED/20261108/SED261108.d7b33079c83d.txt",
                        "d7b33079c83d91208b47139d15662371b7b33ff4385e684b3b0de3cdfbfbdf7b"),
}

LEGACY_POLICY = "formal SED only; 2026-11-07/08 from the legacy formal files (user decision 2026-12-16)"


def _dates(start, lower, upper):
    """`stable_recent_card_backfill._dates` with the window as arguments."""
    inventory, origin = long_dataset._inventory(ROOT, start, upper)
    captures = defaultdict(list)

    def include(record):
        stamp = record.get("day")
        return (
            stamp is not None
            and lower.isoformat() <= stamp <= upper.isoformat()
            and record["kind"] in KINDS
            and record["variant"] == "daily"
        )

    for receipt, block in candidate_sources.archive_members(ROOT, KINDS, lambda _: False, include=include):
        for member in block:
            captures[member.day, member.kind].append((member, receipt))
    return inventory, origin, captures


class Archive(backfill.Archive):
    """The backfill archive with a chosen end date. Its methods are reused unchanged."""

    def __init__(self, pins, *, start, upper, lower=RECENT_FROM):
        self.pins = pins
        self.inventory, origin, self.later = _dates(start, lower, upper)
        pins[str(ROOT / origin["path"])] = origin["sha256"]
        base = ROOT / "artifacts/source-exclusive180/dataset-base/qualification.final.json"
        pins[str(base)] = origin["qualification_sha256"]
        self.origin = origin
        self.release = flat.production._doc(backfill.RELEASE, "release_sha", pins)
        self.traces = {}
        self.base_form, self.base_prices = [
            pd.read_parquet(flat._checked_file(backfill.RELEASE.with_name(n), self.release["files"][n], pins))
            for n in ("form.parquet", "prices.parquet")
        ]
        prior_path = backfill.RELEASE.with_name("previous-runs.json")
        former = flat.production._doc(prior_path, "previous_sha", pins)
        c.require(former["release_sha"] == self.release["release_sha"], "BACKFILL_PRIOR_FORM_CERTIFICATE")
        prior = former["file"]
        self.previous = pd.read_parquet(flat._checked_file(prior_path.with_name(prior["path"]), prior["sha256"], pins))
        # Saved morning snapshots are never used here: every day is a retrospective card,
        # the same meaning as the training rows up to 2026-11-01.
        self.saved = {}
        self.morning_bac = defaultdict(list)
        for member in candidate_sources.morning_members(ROOT, {"BAC"}, lambda _: False):
            if lower <= member.day <= upper and member.variant == "morning":
                self.morning_bac[member.day].append(member)

    def _archived(self, day, kind, *, optional=False):
        """BAC after the fixed file list: the newest daily or race-morning capture covering every race.

        Daily BAC captured early in the week lists only the races registered so far;
        the complete program is in the race-morning capture (the ledger reads it too).
        Every other kind, and every day of the fixed file list, is chosen as before.
        """
        if kind == "SED" and day in LEGACY_FORMAL_SED:
            return self._legacy_formal(day)
        if kind != "BAC" or self.inventory.get(day, {}).get("BAC"):
            return super()._archived(day, kind, optional=optional)
        candidates = [m for m, _ in self.later.get((day, "BAC"), [])] + self.morning_bac.get(day, [])
        if not candidates:
            c.require(optional, "BACKFILL_BAC_UNAVAILABLE")
            return None
        races = set()
        for name in ("KYI", "SED"):
            member = super()._archived(day, name, optional=True)
            if member is not None:
                races |= set(ledger_base._by_race(member))
        newest = max(candidates, key=lambda m: m.acquired_at or "")
        c.require(races <= set(ledger_base._by_race(newest)), "FLAT221_NEWEST_BAC_INCOMPLETE")
        self.traces[f"{day}/BAC"] = {**morning.reference(newest), "receipt": f"newest of {len(candidates)} daily/morning BAC"}
        return newest

    def _legacy_formal(self, day):
        relative, sha = LEGACY_FORMAL_SED[day]
        (record,) = self.inventory[day]["SED"]
        path = (ROOT / relative).resolve()
        ref = {**record, "path": str(path), "sha256": sha}
        member = long_dataset._member(ROOT, ref, day)
        c.require(morning.has_formal_details(member), "FLAT221_LEGACY_SED_NOT_FORMAL")
        self.pins[str(path)] = sha
        self.traces[f"{day}/SED"] = {
            **morning.reference(member),
            # The member inherits the preliminary record's times; the formal file's are unknown.
            "acquired_at": None,
            "available_at": None,
            "receipt": "legacy formal file without download time (user decision 2026-12-16)",
            "replaces_inventory_sha256": record["sha256"],
        }
        return member

    def _retrospective_cards(self, day):
        """`Archive._retrospective_cards` without CHA/CYB files.

        Workouts are attached afterwards from the jrdb-candidates DB (the training rule).
        Up to 2026-11-08 the fixed file list holds no CHA/CYB, so the verified days are
        built exactly as before.
        """
        picks = {k: self._archived(day, k, optional=k not in morning.KINDS) for k in morning.KINDS}
        roster, comparisons, _, _ = long_dataset._entries(
            day, {name: [value] for name, value in picks.items() if value is not None}
        )
        c.require(bool(roster), "BACKFILL_EMPTY_ENTRY_FILE")
        cards = pd.DataFrame(roster).merge(
            pd.DataFrame(comparisons), how="left", on=KEYS, validate="one_to_one"
        )
        return cards.reindex(columns=list(morning.ROW_DTYPES)).astype(morning.ROW_DTYPES)


def official_days(pins):
    """JRA official race days and venues (verified calendar 2026-11-01..12-31)."""
    from scripts.source_exclusive180 import rolling_history

    path, sha = CALENDAR
    calendar = rolling_history.load_calendar(path, expected_sha=sha)
    pins[str(path)] = sha
    days = {date.fromisoformat(d): set(v) for d, v in calendar["venues_by_day"].items()}
    return days, date.fromisoformat(calendar["coverage_through"])


def race_days(archive, start, end, official=None):
    """Archived days plus every official race day, so a day missing from the archive is seen (and stops coverage)."""
    days = {d for d in archive.inventory if start <= d <= end}
    days.update(d for d, kind in archive.later if kind == "KYI" and start <= d <= end)
    days.update(d for d in (official or {}) if start <= d <= end)
    return sorted(days)


def venue_check(features, day, official):
    """None when the day's entries hold exactly the official venues (or the day is outside the calendar)."""
    if official is None or day not in official:
        return None
    venues = set(features.venue_code.astype(str))
    return None if venues == official[day] else {"official": sorted(official[day]), "entries": sorted(venues)}


def long_rows(archive, day):
    """One day of the long dataset: entries, comparison-only columns and labels (same rules as `long_dataset.export`).

    `previous_*` columns are left empty: they are not read by the stable forecast rows.
    None when the day has no entries.
    """
    picks = {k: archive._archived(day, k, optional=True) for k in (morning.KINDS | {"SED", "HJC"})}
    members = {k: [m] for k, m in picks.items() if m is not None}
    sed = picks.get("SED")
    formal = sed is not None and morning.has_formal_details(sed)
    results = morning.result_rows(sed) if formal else None
    rows, comparison, headcount_differs, omissions = long_dataset._entries(day, members)
    if not rows:
        return None
    features = pd.DataFrame(rows, columns=list(long_dataset._BASE_DTYPES)).astype(long_dataset._BASE_DTYPES)
    labels = long_dataset._labels(
        features, results, long_dataset._payouts(day, picks.get("HJC")), headcount_differs
    )
    extra = pd.DataFrame(comparison, columns=list(long_dataset._COMPARISON_DTYPES)).astype(
        long_dataset._COMPARISON_DTYPES
    )
    c.require(
        features[KEYS].equals(labels[KEYS]) and features[KEYS].equals(extra[KEYS]),
        "FLAT221_LONG_KEYS_DIFFER",
    )
    return {
        "features": features,
        "comparison": extra,
        "labels": labels,
        "headcount_differs": set(headcount_differs),
        "sed": sed if formal else None,
        "status": "FORMAL" if formal else "FORMAL_SED_PENDING",
        "omissions": dict(omissions),
    }


SETTLED = ("FORMAL", "NO_ELIGIBLE_RACES", "NO_OBSTACLE_RACES")


def covered_through(days, end, calendar_through):
    """Last calendar day through which every official race day is settled (formal, or no eligible race).

    The day before the first unsettled race day; when all are settled, the requested end
    (bounded by the calendar), so the closed days after the last race day count as covered.
    A pending day stops the coverage even if a later day is formal.
    """
    for stamp in sorted(days):
        if days[stamp]["status"] not in SETTLED:
            through = date.fromisoformat(stamp) - timedelta(days=1)
            c.require(through.isoformat() >= min(days), "FLAT221_NOTHING_COVERED")
            return through.isoformat()
    return min(end, calendar_through).isoformat()


def db_workouts(rows, kyi_pins, database=DATABASE):
    """`no_current_odds_search._workouts` with the KYI member pins given directly.

    kyi_pins: [(day, KYI member sha)] of the cards the rows were built from.
    """
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        db.execute("CREATE TEMP TABLE pins (day TEXT PRIMARY KEY, sha TEXT) WITHOUT ROWID")
        db.executemany("INSERT INTO pins VALUES (?, ?)", kyi_pins)
        chosen = pd.read_sql_query(
            """
            SELECT v.kind, v.day, MIN(v.member_sha) AS sha
            FROM versions v
            JOIN pins p ON v.day = p.day
            WHERE v.kind IN ('CHA', 'CYB') AND v.rejected = 0
              AND EXISTS (SELECT 1 FROM sources s WHERE s.kind = v.kind
                          AND s.day = v.day AND s.member_sha = v.member_sha)
            GROUP BY v.kind, v.day HAVING COUNT(*) = 1
            ORDER BY v.kind, v.day
            """, db,
        )
        # Several versions of one day (2026-11-23: an early capture of the first-registered race
        # and the full capture): use the version that covers every row of the pinned card, if exactly
        # one does (user decision 2026-12-16). Days with one version are chosen as before.
        covering = pd.read_sql_query(
            """
            WITH multi AS (
                SELECT v.kind, v.day, v.member_sha AS sha
                FROM versions v JOIN pins p ON v.day = p.day
                WHERE v.kind IN ('CHA', 'CYB') AND v.rejected = 0
                  AND EXISTS (SELECT 1 FROM sources s WHERE s.kind = v.kind
                              AND s.day = v.day AND s.member_sha = v.member_sha)
                  AND (SELECT COUNT(*) FROM versions w WHERE w.kind = v.kind AND w.day = v.day
                       AND w.rejected = 0
                       AND EXISTS (SELECT 1 FROM sources s WHERE s.kind = w.kind
                                   AND s.day = w.day AND s.member_sha = w.member_sha)) > 1
            ),
            card AS (
                SELECT k.day, k.race_id, k.horse_number FROM pins p
                JOIN rows_KYI k ON k.day = p.day AND k.member_sha = p.sha
            ),
            cover AS (
                SELECT m.kind, m.day, m.sha,
                       (SELECT COUNT(*) FROM card WHERE card.day = m.day) AS card_rows,
                       (SELECT COUNT(*) FROM card WHERE card.day = m.day AND EXISTS (
                            SELECT 1 FROM rows_CHA a WHERE m.kind = 'CHA' AND a.day = m.day
                              AND a.member_sha = m.sha AND a.race_id = card.race_id
                              AND a.horse_number = card.horse_number
                            UNION ALL
                            SELECT 1 FROM rows_CYB b WHERE m.kind = 'CYB' AND b.day = m.day
                              AND b.member_sha = m.sha AND b.race_id = card.race_id
                              AND b.horse_number = card.horse_number)) AS covered
                FROM multi m
            )
            SELECT kind, day, MIN(sha) AS sha FROM cover
            WHERE card_rows > 0 AND covered = card_rows
            GROUP BY kind, day HAVING COUNT(*) = 1
            ORDER BY kind, day
            """, db,
        )
        chosen = pd.concat([chosen, covering], ignore_index=True)
        c.require(not chosen.duplicated(["kind", "day"]).any(), "WORKOUT_VERSION_CHOSEN_TWICE")
        db.execute("CREATE TEMP TABLE chosen (kind TEXT, day TEXT, sha TEXT, PRIMARY KEY(kind, day)) WITHOUT ROWID")
        db.executemany("INSERT INTO chosen VALUES (?, ?, ?)", chosen.itertuples(index=False, name=None))
        features = pd.read_sql_query(
            """
            SELECT p.day AS race_date, k.race_id, k.horse_id, k.horse_number,
                   a.workout_date, b.workout_index AS cyb_workout_index,
                   b.finish_index AS cyb_finish_index
            FROM pins p
            JOIN rows_KYI k ON k.day = p.day AND k.member_sha = p.sha
            LEFT JOIN chosen c ON c.kind = 'CHA' AND c.day = k.day
            LEFT JOIN chosen d ON d.kind = 'CYB' AND d.day = k.day
            LEFT JOIN rows_CHA a ON a.day = k.day AND a.member_sha = c.sha
              AND a.race_id = k.race_id AND a.horse_number = k.horse_number
            LEFT JOIN rows_CYB b ON b.day = k.day AND b.member_sha = d.sha
              AND b.race_id = k.race_id AND b.horse_number = k.horse_number
            """, db,
        )
    elapsed = (
        pd.to_datetime(features.race_date, format="%Y-%m-%d")
        - pd.to_datetime(features.pop("workout_date"), format="%Y-%m-%d")
    ).dt.days
    c.require(not elapsed.lt(0).any(), "FUTURE_WORKOUT_DATE")
    features["cha_workout_days_ago"] = elapsed
    features = features.astype(rows[KEYS].dtypes.to_dict())
    merged = rows.drop(columns=[w for w in WORKOUT if w in rows.columns]).merge(
        features, on=KEYS, how="left", sort=False, validate="one_to_one", indicator=True
    )
    c.require(merged[KEYS].equals(rows[KEYS]) and merged["_merge"].eq("both").all(), "WORKOUT_KYI_FIELD_DIFFERS")
    return merged.drop(columns="_merge"), [list(r) for r in chosen.itertuples(index=False, name=None)]


def day_rows(archive, day, roster):
    """Feature rows of one day for the given roster keys (KEYS), in training order."""
    card = archive._retrospective_cards(day)
    kyi = archive.traces[f"{day}/KYI"]["member_sha256"]
    selected = flat._join(roster[KEYS], card, card.columns.difference(KEYS))
    c.require(len(selected) == len(roster), "FLAT221_ROSTER_NOT_ON_CARD")
    selected = flat._order(
        selected.assign(field_size=selected.groupby("race_id", sort=False).horse_id.transform("size"))
    )
    selected, chosen = db_workouts(selected, [(day.isoformat(), kyi)])
    enriched, form = archive._enrich_revised(selected, day)
    rows = scoring._field_context(enriched)
    rows = rows.assign(**dict(zip(flat.CLOCK, flat._clock_history(rows, form).T, strict=True)))
    return flat._order(rows), {"kyi": kyi, "workouts": chosen}


def reference_dtypes():
    """Column dtypes of the current training rows (schema only)."""
    import pyarrow.parquet as pq

    return pq.read_schema(REFERENCE).empty_table().to_pandas().dtypes.to_dict()


def align_dtypes(rows, dtypes):
    """Cast to the training dtypes. An integer column with missing values becomes float64."""
    changed = {}
    for col, dtype in dtypes.items():
        if col not in rows.columns or rows[col].dtype == dtype:
            continue
        if pd.api.types.is_integer_dtype(dtype) and rows[col].isna().any():
            rows[col] = rows[col].astype("float64")
            changed[col] = "float64 (missing values)"
        else:
            rows[col] = rows[col].astype(dtype)
    return rows, changed


def build_day(archive, day, official=None):
    long = long_rows(archive, day)
    if long is None:
        return None, {"status": "NO_ENTRIES"}
    mismatch = venue_check(long["features"], day, official)
    if mismatch is not None:
        return None, {"status": "VENUES_INCOMPLETE", "venues": mismatch}
    if long["status"] != "FORMAL":
        return None, {"status": long["status"]}
    labels = long["labels"].merge(long["features"][[*KEYS, "track_code"]], on=KEYS, validate="one_to_one")
    flat_races = labels.loc[labels.track_code.isin((1, 2))].drop_duplicates("race_id")
    ledger = {
        # Races dropped before labelling (`long_dataset._entries`) and the label reasons of flat races.
        "omissions": long["omissions"],
        "flat_race_reasons": {str(k): int(v) for k, v in flat_races.reason.value_counts().items()},
    }
    eligible = labels.loc[labels.training_eligible & labels.track_code.isin((1, 2))]
    if eligible.empty:
        return None, {"status": "NO_ELIGIBLE_RACES", **ledger}
    rows, receipt = day_rows(archive, day, eligible[KEYS])
    rows = rows.merge(eligible[[*KEYS, *LABELS]], on=KEYS, how="left", validate="one_to_one")
    rows, widened = align_dtypes(rows, reference_dtypes())
    return rows, {
        **ledger,
        "widened_dtypes": widened,
        "status": "FORMAL",
        "races": int(rows.race_id.nunique()),
        "rows": len(rows),
        "excluded_races": int(labels.race_id.nunique() - rows.race_id.nunique()),
        **receipt,
    }


def _bits(frame):
    out = {}
    for col in frame.columns:
        values = frame[col]
        if pd.api.types.is_float_dtype(values):
            out[col] = np.asarray(values, dtype=float).view(np.int64)
        else:
            out[col] = values.astype("string").fillna("<NA>").to_numpy()
    return out


def compare(reference, rebuilt, columns):
    """Columns whose values are not bit-identical (NaN equals NaN)."""
    m = reference.merge(rebuilt, on=KEYS, how="outer", suffixes=("_ref", "_new"), indicator=True)
    keys_ok = bool(m["_merge"].eq("both").all())
    both = m.loc[m["_merge"].eq("both")]
    bad = {}
    for col in columns:
        x, y = both[f"{col}_ref"], both[f"{col}_new"]
        if x.dtype != y.dtype and all(
            pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) for s in (x, y)
        ):
            # Integer vs float storage of the same numbers: compare as float64 bits.
            x, y = (s.astype("float64") for s in (x, y))
        a = _bits(x.to_frame())[x.name]
        b = _bits(y.to_frame())[y.name]
        if a.dtype != b.dtype:
            a, b = a.astype(str), b.astype(str)
        n = int((a != b).sum())
        if n:
            bad[col] = n
    return keys_ok, int(len(both)), bad


def _unchanged(before):
    """The workout database must not change while the rows are built (one consistent snapshot)."""
    after = file_sha(DATABASE)
    c.require(after == before, "FLAT221_DATABASE_CHANGED_DURING_BUILD")
    return after


@threadpool_limits.wrap(limits=1)
def build(start, end, output):
    pins = {}
    archive = Archive(pins, start=start, upper=end)
    official, calendar_through = official_days(pins)
    database_before = file_sha(DATABASE)
    store = ArtifactStore(Path(output).resolve())
    frames, days = [], {}
    for day in race_days(archive, start, end, official):
        rows, receipt = build_day(archive, day, official)
        days[day.isoformat()] = receipt
        if rows is not None:
            frames.append(rows)
        print(day, receipt.get("status"), receipt.get("rows"), flush=True)
    through = covered_through(days, end, calendar_through)
    table = flat._order(pd.concat(frames, ignore_index=True))
    # Rows after a pending day are not part of the covered period.
    table = table.loc[table.race_date.le(through)].reset_index(drop=True)
    c.require(not table.duplicated(KEYS).any(), "FLAT221_DUPLICATE_ROWS")
    path = store.write_parquet("flat-rows.parquet", table)
    report = {
        "schema": "stable-rollover221-flat-rows-v1",
        "period": {"start": start.isoformat(), "end": end.isoformat()},
        "covered_through": through,
        "days": days,
        "sed_policy": LEGACY_POLICY,
        "legacy_formal_sed": {d.isoformat(): {"path": p, "sha256": h} for d, (p, h) in LEGACY_FORMAL_SED.items()},
        "workout_policy": "jrdb-candidates DB, CHA/CYB with exactly one non-rejected version per day (training rule); a day with several versions uses the one version covering every row of the pinned KYI card (user decision 2026-12-16)",
        "card_policy": "retrospective cards for every day (no saved morning snapshots)",
        "bac_policy": "after the fixed file list: newest daily or race-morning BAC that covers every KYI/SED race",
        "coverage_policy": "covered_through = last day with every earlier official race day formal and all official venues present",
        "database_sha256": _unchanged(database_before),
        "inputs": pins,
        "code": {str(Path(__file__).relative_to(ROOT)): file_sha(Path(__file__))},
        "same_day_jra_odds_in_predictors": False,
        "files": {path.name: file_sha(path)},
    }
    return store.write_json("report.json", seal(report, "report_sha"))


@threadpool_limits.wrap(limits=1)
def verify(year, output, days=None):
    """Rebuild training days and compare with the current training rows."""
    reference = flat._order(pd.read_parquet(REFERENCE))
    reference = reference.loc[reference.race_date.str[:4].eq(str(year))]
    wanted = sorted(date.fromisoformat(d) for d in reference.race_date.unique())
    if days:
        wanted = [d for d in wanted if d.isoformat() in days]
    pins = {}
    archive = Archive(pins, start=wanted[0], upper=max(wanted[-1], RECENT_FROM))
    foundation = flat.production._doc(flat.FOUNDATION / "manifest.json", "release_sha", pins)
    _, form_path = flat.production.engine._archive(ROOT, foundation["history_release_sha"])
    boot_form = pd.read_parquet(form_path, columns=flat.production.engine.HISTORY_COLUMNS)
    result = {}
    for day in wanted:
        want = reference.loc[reference.race_date.eq(day.isoformat())]
        rebuilt, _ = build_day(archive, day)
        c.require(rebuilt is not None, f"FLAT221_VERIFY_DAY_NOT_BUILT: {day}")
        want = want.assign(**dict(zip(flat.CLOCK, flat._clock_history(want, boot_form).T, strict=True)))
        columns = [col for col in want.columns if col in rebuilt.columns and col not in KEYS]
        keys_ok, matched, bad = compare(want, rebuilt, columns)
        result[day.isoformat()] = {
            "rows": len(want), "matched": matched, "same_keys": keys_ok,
            "columns": len(columns), "differing": bad,
            "missing_in_rebuild": [col for col in want.columns if col not in rebuilt.columns],
        }
        print(day, "keys", keys_ok, "rows", len(want), "cols", len(columns), "diff", bad, flush=True)
    store = ArtifactStore(Path(output).resolve())
    return store.write_json(
        "verify.json",
        seal({"year": year, "reference": str(REFERENCE.relative_to(ROOT)),
              "reference_sha256": file_sha(REFERENCE), "days": result,
              "all_identical": all(r["same_keys"] and not r["differing"] for r in result.values())},
             "verify_sha"),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("--start", type=date.fromisoformat, required=True)
    b.add_argument("--end", type=date.fromisoformat, required=True)
    b.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--year", type=int, required=True)
    v.add_argument("--days", nargs="*")
    v.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "build":
        print(build(a.start, a.end, a.output))
    else:
        print(verify(a.year, a.output, a.days))


if __name__ == "__main__":
    main()
