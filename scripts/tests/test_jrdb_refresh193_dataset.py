"""Source isolation, raw quote semantics and immutable append checks; no I/O fits."""

import datetime as dt
from decimal import Decimal
import hashlib

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_refresh193 import dataset as D
from scripts.jrdb_clr_probe192 import features as F
from horseracing_scrape.jrdb.research179.layouts import research_layout


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (None, np.nan, True),
        (np.nan, None, True),
        (None, 0, False),
        (0, None, False),
        (Decimal("35.1"), 35.1, True),
        (Decimal("35.1"), 35.2, False),
        (float("inf"), float("inf"), False),
    ],
)
def test_optional_numeric_comparison_preserves_missing_vs_zero(a, b, expected):
    assert bool(D.same_optional_number(a, b)) is expected


def raw(day, race):
    return pd.DataFrame(
        [
            dict(
                race_id=f"2026050503{race:02d}",
                horse_id=f"202300000{n}",
                horse_number=n,
                race_date=pd.Timestamp(day),
                frame=n,
                sex="牡",
                age=3,
                weight=450.0,
                weight_diff=0.0,
                jockey_weight=55.0,
                odds=float(n + 1),
                popularity=float(n),
                running_style="1",
                jockey_id="jrdb:jockey:30001",
                trainer_id="jrdb:trainer:60001",
                going="良",
                weather="晴",
                distance=1600.0,
                venue_code="05",
                race_number=float(race),
                track_type="芝",
                race_class="1勝",
                grade=None,
                prize_money=500.0,
                finish_order=float(n),
                result_status="finished",
                margin_sec=float(n - 1),
                last_3f=35.0 + n / 10,
                sire_line="1001",
                damsire_line="2001",
                horse_row_updated_at=pd.Timestamp(day, tz="UTC"),
                odds_observed_fallback=False,
            )
            for n in (1, 2)
        ]
    )


def workout(
    day, value=20.0, horse="2020000001", trainer="jrdb:trainer:10001", course="1"
):
    return dict(
        race_id=f"2026050101{day + 1:02d}",
        horse_id=horse,
        horse_number=1,
        race_date=pd.Timestamp("2020-01-01") + pd.Timedelta(days=day),
        trainer_id=trainer,
        jrdb179_course_type=course,
        jrdb179_workout_index=value,
        jrdb179_finish_index=0.0,
    )


def source_frame(days=(0, 7, 14)):
    rows = []
    for i, day in enumerate(days):
        for n in (1, 2):
            rows.append(
                {
                    **workout(day, 10.0 + day, horse=f"202000000{n}"),
                    "race_id": f"2026050101{i + 1:02d}",
                    "horse_number": n,
                    "finish_order": float(n),
                    "won": n == 1,
                    "result_status": "finished",
                    "field_size": 2.0,
                    "race_ok": True,
                    "complete_results": True,
                }
            )
    return pd.DataFrame(rows)


def test_all77_other_target_outcomes_and_quotes_never_feed_later_target():
    source = raw("2026-11-08", 1)
    targets = pd.concat([raw("2026-11-14", 2), raw("2026-11-15", 3)], ignore_index=True)
    first, _ = D.query_native77(source, targets)
    changed = targets.copy()
    mask = changed.race_date.eq(pd.Timestamp("2026-11-14"))
    changed.loc[mask, "finish_order"] = [2.0, 1.0]
    changed.loc[mask, "odds"] = [200.0, 1.1]
    changed.loc[mask, "last_3f"] = [90.0, 20.0]
    changed.loc[mask, "running_style"] = "4"
    second, _ = D.query_native77(source, changed)
    later = first.race_date.eq("2026-11-15")
    assert first.loc[later, list(D.BASELINE_FEATURES)].equals(
        second.loc[later, list(D.BASELINE_FEATURES)]
    )
    assert first.loc[later, "career_starts"].eq(1).all()
    assert first.loc[later, "jockey_starts_all"].eq(2).all()


def test_base77_source_target_overlap_rejected():
    with pytest.raises(ValueError, match="SOURCE_TARGET_OVERLAP"):
        D.query_native77(raw("2026-11-08", 1), raw("2026-11-08", 2))


def test_unknown_native_person_has_no_fake_shared_person_statistics():
    b = raw("2026-11-08", 1)
    b["jockey_id"] = None
    b["trainer_id"] = None
    f = D.native77(b)
    assert (
        f[["jockey_starts_all", "trainer_starts_all", "combo_starts_all"]]
        .isna()
        .all()
        .all()
    )


def test_final_current_popularity_is_price_rank_but_raw_prior_popularity_unchanged():
    source = raw("2026-11-08", 1)
    source["odds"] = 2.0
    source["popularity"] = [2.0, 1.0]
    target = raw("2026-11-14", 2)
    target["odds"] = 2.0
    target["popularity"] = [2.0, 1.0]
    rows, _ = D.query_native77(source, target)
    assert rows.popularity.tolist() == [1.0, 2.0]
    assert rows.prev_popularity.tolist() == [2.0, 1.0]
    assert rows.prev_beat_market.tolist() == [1.0, -1.0]


def test_full_raw_kyi_cyb_cha_components_use_clean_independent_binding_projection():
    blobs = {}

    def member(kind, records):
        layout = research_layout(kind)
        raw = b""
        for values in records:
            row = bytearray(b" " * (layout.record_length - 2))
            for field in layout.fields:
                if field.name in values:
                    row[field.slice] = (
                        str(values[field.name]).encode("cp932").ljust(field.length)
                    )
            raw += bytes(row) + b"\r\n"
        digest = hashlib.sha256(raw).hexdigest()
        blobs[digest] = raw
        archive = {
            "receipt_id": "a" * 64,
            "archive_sha256": "b" * 64,
            "requested_variant": "daily",
            "source_stage": "SINGLE_FILE",
            "requested_kind": kind,
            "requested_date": "2026-11-14",
            "fetched_at": "2026-11-18T00:00:00+00:00",
            "processing_completed_at": "2026-11-18T00:00:00+00:00",
        }
        return D.receipts.make_member_receipt(
            archive, kind + "261114.txt", raw, kind=kind, data_date="2026-11-14"
        )

    base = pd.DataFrame(
        [
            dict(
                race_id="202605050301",
                horse_id=f"202000000{n}",
                horse_number=float(n),
                race_date="2026-11-14",
                days_since_last=70.0,
                unrelated="unchanged",
            )
            for n in (1, 2)
        ]
    )
    kyi = member(
        "KYI",
        [
            {
                "race_key": "05265301",
                "horse_number": n,
                "blood_reg_no": f"2000000{n}",
                "starts_since_entry": "02",
                "entry_date": "20261031",
                "provided_stable_days": "014",
                "rest_reason": "01",
            }
            for n in (1, 2)
        ],
    )
    cyb = member(
        "CYB",
        [
            {
                "race_key": "05265301",
                "horse_number": n,
                "workout_index": "060",
                "finish_index": "000",
                "week_before_index": "050",
                "course_type": "1",
            }
            for n in (1, 2)
        ],
    )
    cha = member(
        "CHA",
        [
            {
                "race_key": "05265301",
                "horse_number": 1,
                "weekday": "水",
                "workout_date": "20261111",
                "reps": 1,
                "furlongs": 5,
                "work_kind": "3",
            }
        ],
    )
    result, _, _ = D.current_additions(base, [kyi], [cyb], [cha], D.MemoryBlobs(blobs))
    assert result[list(base)].equals(base)
    assert result.jrdb179_workout_index.tolist() == [60.0, 60.0]
    assert result.jrdb179_finish_index.tolist() == [0.0, 0.0]
    assert result.jrdb179_workout_days.iloc[0] == 3
    assert pd.isna(result.jrdb179_workout_days.iloc[1])


def test_entire_tiny_raw_pipeline_reaches210_and_preserves_old_prefix_with_nonnative_peer():
    blobs = {}

    def members(base, include_nonstarter=False):
        grouped = {"KYI": [], "CYB": [], "CHA": []}
        for day, block in base.groupby("race_date", sort=True):
            date = pd.Timestamp(day).date()
            records = {k: [] for k in grouped}
            declarations = block[D.KEYS].to_dict("records")
            if include_nonstarter:
                declarations.append(
                    {**declarations[-1], "horse_number": 3, "horse_id": "2023999999"}
                )
            for row in declarations:
                rid = row["race_id"]
                key = (
                    rid[4:6]
                    + rid[2:4]
                    + rid[7]
                    + format(int(rid[8:10]), "x")
                    + rid[10:12]
                )
                common = {"race_key": key, "horse_number": int(row["horse_number"])}
                records["KYI"].append(
                    {
                        **common,
                        "blood_reg_no": row["horse_id"][2:],
                        "starts_since_entry": "02",
                        "entry_date": "20261001",
                        "provided_stable_days": "014",
                        "rest_reason": "01",
                    }
                )
                records["CYB"].append(
                    {
                        **common,
                        "workout_index": "060",
                        "finish_index": "000",
                        "week_before_index": "050",
                        "course_type": "1",
                    }
                )
                records["CHA"].append(
                    {
                        **common,
                        "weekday": "水",
                        "workout_date": (date - dt.timedelta(days=3)).strftime(
                            "%Y%m%d"
                        ),
                        "reps": 1,
                        "furlongs": 5,
                        "work_kind": "3",
                    }
                )
            for kind, rows in records.items():
                layout = research_layout(kind)
                rawdata = b""
                for values in rows:
                    record = bytearray(b" " * (layout.record_length - 2))
                    for field in layout.fields:
                        if field.name in values:
                            record[field.slice] = (
                                str(values[field.name])
                                .encode("cp932")
                                .ljust(field.length)
                            )
                    rawdata += bytes(record) + b"\r\n"
                digest = hashlib.sha256(rawdata).hexdigest()
                blobs[digest] = rawdata
                archive = {
                    "receipt_id": "a" * 64,
                    "archive_sha256": "b" * 64,
                    "requested_variant": "daily",
                    "source_stage": "SINGLE_FILE",
                    "requested_kind": kind,
                    "requested_date": str(date),
                    "fetched_at": "2026-11-18T00:00:00+00:00",
                    "processing_completed_at": "2026-11-18T00:00:00+00:00",
                }
                grouped[kind].append(
                    D.receipts.make_member_receipt(
                        archive,
                        f"{kind}{date:%y%m%d}.txt",
                        rawdata,
                        kind=kind,
                        data_date=date,
                    )
                )
        return grouped

    source_raw = raw("2026-11-01", 1)
    source_base = D.native77(source_raw)
    source_members = members(source_base)
    source172, _, _ = D.current_additions(
        source_base,
        source_members["KYI"],
        source_members["CYB"],
        source_members["CHA"],
        D.MemoryBlobs(blobs),
    )
    facts = source_base[D.KEYS].copy()
    for metric in D.past.METRICS:
        facts[metric] = [0.5, 1.0]
    facts["source_exists"] = True
    p = D.past.p_features(source172[D.KEYS], facts)
    for c in D.P_NUM:
        source172[c] = p[c].to_numpy(float)
    source_peers = source172[D.KEYS + list(D.R.SIGNALS.values())].copy()
    source190, _, _ = D.R.build_rows(source172, source_peers)
    old, _, events = F.build_rows(source190, return_events=True)
    assert old.shape == (2, 210)
    latest_raw = pd.concat(
        [raw("2026-11-14", 2), raw("2026-11-15", 3)], ignore_index=True
    )
    base, _ = D.query_native77(source_raw, latest_raw)
    current_members = members(base, include_nonstarter=True)
    roster = base[D.KEYS].copy()
    extra = roster.iloc[[1, 3]].copy()
    extra["horse_id"] = "2023999999"
    extra["horse_number"] = 3.0
    roster = (
        pd.concat([roster, extra], ignore_index=True)
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    projected, peers, _, _, audit = D.project_latest_components(
        base,
        roster,
        current_members["KYI"],
        current_members["CYB"],
        current_members["CHA"],
        D.MemoryBlobs(blobs),
        facts,
        source190,
        events,
    )
    assert projected.shape == (4, 210) and len(peers) == 6
    assert projected.jrdb190_r_declared_count.eq(3).all()
    assert audit["declared_peers_absent_target_population"] == 2
    assert projected.jrdb181_p_days_since_source_race.tolist() == [
        13.0,
        13.0,
        14.0,
        14.0,
    ]
    assert projected.jrdb192_o_log1p_valid_updates.eq(np.log(2)).all()
    appended = D.append_preserving(old, projected[list(old)])
    assert (
        appended.shape == (6, 210)
        and appended.iloc[:2].equals(old)
        and appended.dtypes.equals(old.dtypes)
    )
    assert len(events) == 2 and len(D._eligible(projected)) == 4


def test_w_query_matches_frozen192_formula_but_target_rows_never_join_sources():
    source = pd.DataFrame(
        [workout(0, 10.0), workout(7, np.nan), workout(14, 30.0), workout(21, 50.0)]
    )
    targets = pd.DataFrame([workout(28, 70.0), workout(29, 90.0)])
    expected = (
        F.build_workout(pd.concat([source, targets], ignore_index=True))
        .iloc[-2:]
        .reset_index(drop=True)
    )
    actual = D.query_workout(source, targets)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.iloc[0, 1] == 2 and actual.iloc[0, 2] == pytest.approx(2 / 3)
    assert actual.iloc[0, 0] == 30


@pytest.mark.parametrize(
    "column,value",
    [
        ("trainer_id", None),
        ("trainer_id", "jrdb:trainer:00000"),
        ("jrdb179_course_type", None),
    ],
)
def test_w_query_unknown_group_preserves_hierarchy_na(column, value):
    source = pd.DataFrame([workout(0, 0.0)])
    target = pd.DataFrame([workout(7, 3.0)])
    target[column] = value
    result = D.query_workout(source, target)
    assert result.iloc[0, 0] == 3 and result.iloc[0, 1] == 1
    assert result.iloc[0, list(range(3, 7)) + list(range(10, 14))].isna().all()


def test_w_query_missing_source_occupies_latest_slot_and_window_boundary():
    source = pd.DataFrame(
        [workout(0, 100.0), workout(1, 10.0), workout(730, 30.0), workout(731, np.nan)]
    )
    source["race_id"] = [f"2026050506{n:02d}" for n in range(1, 5)]
    target = pd.DataFrame([workout(737, 50.0)])
    target.loc[0, "race_id"] = "202605050701"
    result = D.query_workout(source, target)
    # cutoff730 excludes731;730-day window[1,730] excludes0, ownlatest3 retains0.
    assert result.iloc[0, 0] == 20 and result.iloc[0, 1] == 3
    assert result.iloc[0, 3] == 30


def test_w_target_labels_and_other_target_measurements_do_not_change_query():
    source = pd.DataFrame([workout(0, 10.0)])
    targets = pd.DataFrame([workout(7, 30.0), workout(8, 40.0)])
    a = D.query_workout(source, targets)
    targets.loc[0, "jrdb179_workout_index"] = 10000
    targets["finish_order"] = 18
    targets["result_status"] = "stopped"
    b = D.query_workout(source, targets)
    assert a.iloc[1].equals(b.iloc[1])


def test_opponent_sealed_event_query_reproduces192_without_scheduling_targets():
    sources = source_frame()
    _, _, events = F.build_opponent(sources, return_events=True)
    targets = source_frame((21,)).copy()
    targets["race_id"] = "202605010104"
    expected = (
        F.build_opponent(pd.concat([sources, targets], ignore_index=True))[0]
        .iloc[-2:]
        .reset_index(drop=True)
    )
    actual = D.query_opponent(events, targets[D.KEYS])
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.iloc[0, 1] == pytest.approx(np.log(4))
    assert len(events) == 6 and int(events.source_day.max()) == int(
        np.datetime64("2020-01-15", "D").astype(int)
    )


def test_opponent_day7_inclusive_unknown_zero_counts_and_na():
    sources = source_frame((0,))
    _, _, events = F.build_opponent(sources, return_events=True)
    targets = source_frame((6, 7))
    targets["race_id"] = ["202605010102"] * 2 + ["202605010103"] * 2
    result = D.query_opponent(events, targets[D.KEYS])
    assert result.iloc[:2, 0].isna().all() and result.iloc[:2, 1].eq(0).all()
    assert result.iloc[2, 0] == 16 and result.iloc[3, 0] == -16
    assert result.iloc[2, 4] == 0 and result.iloc[2, 5] == 0


def test_invalid_recent_opponent_slot_never_falls_back_to_older_valid():
    sources = source_frame((0, 7, 14, 21))
    sources.loc[sources.race_date.ne(pd.Timestamp("2020-01-01")), "result_status"] = (
        "stopped"
    )
    sources.loc[sources.result_status.eq("stopped"), "complete_results"] = False
    _, _, events = F.build_opponent(sources, return_events=True)
    target = source_frame((28,))
    target["race_id"] = "202605010105"
    result = D.query_opponent(events, target[D.KEYS])
    assert result.iloc[:, 2:5].isna().all().all() and result.iloc[:, 5].eq(0).all()
    assert result.iloc[:, 1].eq(np.log(2)).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_day", int(np.datetime64("2026-11-14", "D").astype(int))),
        ("available_day", -1),
    ],
)
def test_opponent_refuses_latest_or_tampered_source_events(field, value):
    source = source_frame((0,))
    _, _, events = F.build_opponent(source, return_events=True)
    events[field] = value
    if field == "source_day":
        events["available_day"] = events.source_day + 7
    with pytest.raises(ValueError, match="193_OPP"):
        D.query_opponent(events, source[D.KEYS])


def test_append_preserves_nullable_schema_dtypes_order_and_old_values():
    old = pd.DataFrame(
        {
            "race_id": pd.Series(["a"], dtype="string"),
            "horse_id": pd.Series(["h"], dtype="string"),
            "horse_number": [1.0],
            "race_date": pd.Series(["2026-11-08"], dtype="string"),
            "unknown": [None],
            "v": [0.0],
        }
    )
    new = old.copy()
    new.loc[0, "race_id"] = "b"
    new.loc[0, "race_date"] = "2026-11-14"
    new.loc[0, "v"] = np.nan
    out = D.append_preserving(old, new)
    assert (
        out.iloc[:1].equals(old)
        and out.dtypes.equals(old.dtypes)
        and pd.isna(out.iloc[1].v)
    )


def test_append_refuses_old_key_overlap_and_column_reorder():
    old = pd.DataFrame(
        {
            "race_id": ["a"],
            "horse_id": ["h"],
            "horse_number": [1.0],
            "race_date": ["2026-11-08"],
        }
    )
    with pytest.raises(ValueError, match="OLD_KEY_OVERLAP"):
        D.append_preserving(old, old)
    with pytest.raises(ValueError, match="SCHEMA_DIFFERS"):
        D.append_preserving(old, old[list(reversed(list(old)))])


def sed_raw(quote="  12.3", date="20261114"):
    row = bytearray(b" " * 374)
    row[:8] = b"05265301"
    values = {
        "horse_number": "01",
        "blood_reg_no": "23000001",
        "race_date": date,
        "final_win_odds": quote,
    }
    for f in D.SED.fields:
        if f.name in values:
            row[f.slice] = values[f.name].encode().rjust(f.length, b" ")
    return bytes(row) + b"\r\n"


def test_sokuho_quote_has_explicit_provisional_column_not_business_final_alias():
    result = D.sed_target(sed_raw(), dt.date(2026, 11, 14))
    assert float(result.provisional_win_quote.iloc[0]) == 12.3
    assert (
        "final_win_odds" not in result
        and result.first_3f.isna().all()
        and result.running_style_code.isna().all()
    )
    assert D.QUOTE_LABEL == "速報SED記載単勝オッズ（確定未証明）"


@pytest.mark.parametrize("quote", ["      ", "   0.0"])
def test_raw_missing_or_zero_quote_is_not_filled(quote):
    result = D.sed_target(sed_raw(quote), dt.date(2026, 11, 14))
    assert (
        pd.isna(result.provisional_win_quote.iloc[0])
        or float(result.provisional_win_quote.iloc[0]) == 0
    )


def test_sed_wrong_date_framing_and_duplicate_native_key_refused():
    with pytest.raises(ValueError, match="KEY_INVALID"):
        D.sed_target(sed_raw(date="20261115"), dt.date(2026, 11, 14))
    with pytest.raises(ValueError, match="FRAMING_INVALID"):
        D.sed_target(b"bad", dt.date(2026, 11, 14))
    with pytest.raises(ValueError, match="DUPLICATE"):
        D.sed_target(sed_raw() * 2, dt.date(2026, 11, 14))


def test_output_scope_cannot_overwrite_old_dataset(tmp_path):
    with pytest.raises(ValueError, match="OUTPUT_NOT_NEW_DATASET"):
        D.prepare(tmp_path)
