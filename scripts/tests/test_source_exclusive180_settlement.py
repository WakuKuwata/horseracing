"""Invented official facts and in-memory SQLite; no user database/network/model IO."""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect

import pytest
from sqlalchemy import JSON, event, select

from horseracing_db.models.core import Horse, RaceHorse, RaceResult
from horseracing_db.models.market import OfficialWinPayout, RaceLaps
from horseracing_db.models.provenance import RaceHorseFieldProvenance
from scripts.source_exclusive180 import entries as E
from scripts.source_exclusive180 import settlement as S
from scripts.tests.test_source_exclusive180_entries import DAY, NOW, POLICY
from scripts.tests.test_source_exclusive180_entries import bundle as bundle
from scripts.tests.test_source_exclusive180_entries import session as original_session

AFTER = dt.datetime.combine(DAY, dt.time(11), S.JST)


@pytest.fixture
def env(bundle, monkeypatch):
    import psycopg
    import socket
    import lightgbm
    from horseracing_scrape.jra import alias, upsert_jra
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    def forbidden(*a, **k):
        pytest.fail("external IO or legacy path")

    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(lightgbm, "train", forbidden)
    monkeypatch.setattr(alias, "resolve_horses", forbidden)
    monkeypatch.setattr(alias, "resolve_person", forbidden)
    monkeypatch.setattr(upsert_jra, "upsert_jra_results", forbidden)
    monkeypatch.setattr(upsert_jrdb, "bloodline_for", forbidden)
    monkeypatch.setattr(vocab, "translator_or_none", forbidden)
    monkeypatch.setattr(RaceResult.__table__.c.corner_orders, "type", JSON())
    monkeypatch.setattr(RaceLaps.__table__.c.lap_times, "type", JSON())
    gen = original_session.__wrapped__()
    session = next(gen)
    for model in (RaceResult, OfficialWinPayout, RaceLaps):
        session.connection().exec_driver_sql("DROP TABLE " + model.__tablename__)
        model.__table__.create(session.connection())
    entry = E.write_native_entries(
        session,
        bundle,
        policy=POLICY,
        day=DAY,
        write_profile="current",
        observed_at=NOW,
        now=NOW,
        commit=False,
    )
    session.commit()
    yield session, entry
    try:
        next(gen)
    except StopIteration:
        pass


def receipts(entry, *, statuses=("finished", "finished"), ranks=(1, 2)):
    rid = entry["native_rows"][0]["race_id"]
    meta = dict(
        source_contract_version=S.VERSION,
        source_contract_sha=S.CONTRACT_SHA,
        source="jra_official",
        race_id=rid,
        race_date=DAY.isoformat(),
        source_url="https://www.jra.go.jp/JRADB/accessS.html",
        source_policy_sha256="a" * 64,
        observed_at=AFTER.isoformat(),
        block_state="published",
    )
    result = {
        **meta,
        "kind": "results",
        "body_sha256": "b" * 64,
        "parser_source_sha256": {
            "results": hashlib.sha256(
                open(inspect.getsourcefile(S.parse_results_day), "rb").read()
            ).hexdigest()
        },
        "race_header": {
            "race_id": rid,
            "race_date": DAY.isoformat(),
            "post_time": dt.datetime.combine(DAY, dt.time(10), S.JST).isoformat(),
            "distance": 1600,
        },
        "rows": [],
        "lap_times": [12.3] * 8,
        "pace_last_3f": 36.9,
    }
    for row, status, rank in zip(entry["native_rows"], statuses, ranks, strict=True):
        n = row["horse_number"]
        result["rows"].append(
            {
                "horse_id": row["horse_id"],
                "horse_number": n,
                "values": {
                    "horse_id": row["horse_id"],
                    "horse_number": n,
                    "result_status": status,
                    "finish_order": rank,
                    "finish_time": f"1:38.{n - 1}" if status == "finished" else None,
                    "corner_orders": ["1", "2"] if status == "finished" else None,
                    "last_3f": 36.9 if status == "finished" else None,
                    "jockey_id": "official-unmapped",
                    "trainer_id": "official-unmapped",
                },
            }
        )
    lines = [
        {
            "numbers": [r["horse_number"]],
            "payout_yen": 250 + r["horse_number"] * 10,
            "popularity": None,
        }
        for r in result["rows"]
        if r["values"]["finish_order"] == 1
    ]
    payout = {
        **meta,
        "kind": "payouts",
        "body_sha256": "c" * 64,
        "parser_source_sha256": {
            "payouts": hashlib.sha256(
                open(inspect.getsourcefile(S.parse_payouts_day), "rb").read()
            ).hexdigest()
        },
        "payouts": {
            "by_bet_type": {
                "win": {
                    "bet_type": "win",
                    "state": "complete",
                    "lines": lines,
                    "refunds": [],
                    "error": None,
                }
            }
        },
    }
    return [result, payout]


def write(env, rs=None, **kwargs):
    session, entry = env
    rs = rs or receipts(entry)
    args = dict(
        settlement_receipts=rs,
        expected_receipt_shas=[S.identity_sha(r) for r in rs],
        entry_receipt=entry,
        expected_entry_receipt_sha=S.identity_sha(entry),
        policy=POLICY,
        expected_policy_sha="a" * 64,
        clock=lambda: AFTER,
    )
    args.update(kwargs)
    return S.write_native_settlement(session, **args)


def test_official_results_insert_native_facts_and_reuse_without_changes(env):
    session, entry = env
    horse = session.get(Horse, entry["native_rows"][0]["horse_id"])
    name = horse.horse_name
    report = write(env)
    session.commit()
    assert (
        report["fact_rows_inserted"] == 4 and report["payout_unit"] == "JPY_PER_100_YEN"
    )
    assert len(list(session.scalars(select(RaceResult)))) == 2
    for row in session.scalars(select(RaceHorse)):
        assert row.jockey_id is None and row.trainer_id is None
    assert entry["native_rows"][0]["jockey_id"].startswith("jrdb:jockey:")
    assert horse.horse_name == name and report["horse_rows_written"] == 0
    first = [(r.horse_id, r.updated_at) for r in session.scalars(select(RaceResult))]
    again = write(env)
    session.commit()
    assert again["fact_rows_inserted"] == 0 and len(again["reused_races"]) == 1
    assert first == [
        (r.horse_id, r.updated_at) for r in session.scalars(select(RaceResult))
    ]


@pytest.mark.parametrize("status", ["cancelled", "excluded", "stopped", "disqualified"])
def test_nonfinisher_and_nonstarter_semantics(env, status):
    session, entry = env
    rs = receipts(entry, statuses=("finished", status), ranks=(1, None))
    report = write(env, rs)
    session.commit()
    second = session.get(
        RaceHorse,
        (entry["native_rows"][1]["race_id"], entry["native_rows"][1]["horse_id"]),
    )
    rr = session.get(RaceResult, (second.race_id, second.horse_id))
    if status in S.NONSTART:
        assert rr is None and second.entry_status == status
    else:
        assert (
            rr.result_status == status
            and rr.finish_order is None
            and second.entry_status == "started"
        )
    assert len(report["field"]) == 2


def test_dead_heat_pays_each_winner_without_probability_or_currency_rescaling(env):
    session, entry = env
    rs = receipts(entry, ranks=(1, 1))
    rs[0]["rows"][1]["values"]["finish_time"] = "1:38.0"
    report = write(env, rs)
    session.commit()
    assert {
        p.horse_number: p.payout_yen for p in session.scalars(select(OfficialWinPayout))
    } == {1: 260, 2: 270}
    assert report["payout_unit"] == "JPY_PER_100_YEN"


@pytest.mark.parametrize(
    "bad",
    [
        "missing_horse",
        "horse_id",
        "horse_number",
        "winner_payout",
        "money",
        "not_published",
        "before_post",
        "rank",
        "parser",
        "receipt_pin",
    ],
)
def test_invalid_facts_refuse_all_writes(env, bad):
    session, entry = env
    rs = receipts(entry)
    kwargs = {}
    if bad == "missing_horse":
        rs[0]["rows"].pop()
    elif bad == "horse_id":
        rs[0]["rows"][0]["horse_id"] = "2023999999"
    elif bad == "horse_number":
        rs[0]["rows"][0]["horse_number"] = 18
    elif bad == "winner_payout":
        rs[1]["payouts"]["by_bet_type"]["win"]["lines"][0]["numbers"] = [2]
    elif bad == "money":
        rs[1]["payouts"]["by_bet_type"]["win"]["lines"][0]["payout_yen"] = 2.6
    elif bad == "not_published":
        rs[0]["block_state"] = "not_yet"
    elif bad == "before_post":
        kwargs["clock"] = lambda: dt.datetime.combine(DAY, dt.time(9), S.JST)
    elif bad == "rank":
        rs[0]["rows"][1]["values"]["finish_order"] = 3
    elif bad == "parser":
        rs[0]["parser_source_sha256"] = {"results": "f" * 64}
    else:
        kwargs["expected_receipt_shas"] = ["f" * 64, S.identity_sha(rs[1])]
    with pytest.raises(ValueError):
        write(env, rs, **kwargs)
    assert not list(session.scalars(select(RaceResult))) and not list(
        session.scalars(select(OfficialWinPayout))
    )
    assert all(r.jockey_id is not None for r in session.scalars(select(RaceHorse)))


def test_existing_legacy_or_partial_results_are_never_corrected(env):
    session, entry = env
    r = entry["native_rows"][0]
    session.add(
        RaceResult(
            race_id=r["race_id"],
            horse_id=r["horse_id"],
            finish_order=2,
            result_status="finished",
        )
    )
    session.commit()
    with pytest.raises(
        ValueError, match="SETTLEMENT_EXISTING_OR_PARTIAL_RESULTS_REFUSED"
    ):
        write(env)
    assert session.get(RaceResult, (r["race_id"], r["horse_id"])).finish_order == 2
    assert not list(session.scalars(select(OfficialWinPayout)))


def test_database_flush_failure_rolls_back_results_people_and_payouts(env):
    session, entry = env

    def fail(conn, cursor, statement, params, ctx, many):
        if statement.lstrip().upper().startswith("INSERT INTO OFFICIAL_WIN_PAYOUTS"):
            raise RuntimeError("synthetic failure")

    event.listen(session.bind, "before_cursor_execute", fail)
    try:
        with pytest.raises(RuntimeError, match="synthetic failure"):
            write(env)
    finally:
        event.remove(session.bind, "before_cursor_execute", fail)
    assert not list(session.scalars(select(RaceResult)))
    assert not list(session.scalars(select(OfficialWinPayout)))
    assert all(r.jockey_id is not None for r in session.scalars(select(RaceHorse)))


def test_second_race_legacy_conflict_rolls_back_first_requested_race(env):
    import copy
    from horseracing_db.models.core import Race
    from horseracing_db.models.provenance import (
        RaceFieldProvenance,
        RaceHorseFieldProvenance,
    )

    session, entry = env
    first = entry["native_rows"][0]["race_id"]
    second = first[:-2] + "02"
    r = session.get(Race, first)
    session.add(
        Race(
            **{
                c.name: (second if c.name == "race_id" else getattr(r, c.name))
                for c in Race.__table__.columns
                if c.name not in {"created_at", "updated_at"}
            }
        )
    )
    session.flush()
    for model in (RaceHorse, RaceFieldProvenance, RaceHorseFieldProvenance):
        for row in list(session.scalars(select(model).where(model.race_id == first))):
            session.add(
                model(
                    **{
                        c.name: (
                            second if c.name == "race_id" else getattr(row, c.name)
                        )
                        for c in model.__table__.columns
                        if c.name not in {"created_at", "updated_at"}
                    }
                )
            )
    session.flush()
    legacy_horse = entry["native_rows"][0]["horse_id"]
    session.add(
        RaceResult(
            race_id=second,
            horse_id=legacy_horse,
            finish_order=2,
            result_status="finished",
        )
    )
    session.commit()
    native = copy.deepcopy(entry)
    native["native_rows"] += [
        {**r, "race_id": second, "race_number": 2} for r in entry["native_rows"]
    ]
    native["entries"] = 4
    native["races"] = 2
    rs = receipts(entry)
    other = copy.deepcopy(rs)
    for receipt in other:
        receipt["race_id"] = second
        if receipt["kind"] == "results":
            receipt["race_header"]["race_id"] = second
    with pytest.raises(
        ValueError, match="SETTLEMENT_EXISTING_OR_PARTIAL_RESULTS_REFUSED"
    ):
        write((session, native), rs + other)
    assert [
        (r.race_id, r.finish_order) for r in session.scalars(select(RaceResult))
    ] == [(second, 2)]
    assert not list(session.scalars(select(OfficialWinPayout)))
    assert all(r.jockey_id is not None for r in session.scalars(select(RaceHorse)))


def test_changed_official_fact_never_rewrites_saved_native_result(env):
    session, entry = env
    write(env)
    session.commit()
    rs = receipts(entry)
    rs[0]["rows"][1]["values"]["last_3f"] = 38.0
    with pytest.raises(ValueError, match="SETTLEMENT_EXISTING_FACTS_DIFFER"):
        write(env, rs)
    assert all(float(r.last_3f) == 36.9 for r in session.scalars(select(RaceResult)))


def test_late_official_last_3f_fills_null_once(env):
    session, entry = env
    early = receipts(entry)
    for row in early[0]["rows"]:
        row["values"]["last_3f"] = None
    write(env, early)
    session.commit()

    applied = write(env)
    assert applied["fact_rows_inserted"] == 0
    assert applied["last_3f_rows_filled"] == 2
    session.commit()
    assert write(env)["last_3f_rows_filled"] == 0


def test_late_official_laps_and_result_details_are_filled_together(env):
    session, entry = env
    rid = entry["native_rows"][0]["race_id"]
    early = receipts(entry)
    early[0]["lap_times"] = []
    early[0]["pace_last_3f"] = None
    for row in early[0]["rows"]:
        row["values"]["last_3f"] = None
        row["values"]["corner_orders"] = None
    write(env, early)
    session.commit()
    assert session.get(RaceLaps, rid) is None

    applied = write(env)
    assert applied["fact_rows_inserted"] == 1
    assert applied["result_rows_enriched"] == applied["last_3f_rows_filled"] == 2
    session.commit()
    assert session.get(RaceLaps, rid).lap_times == [12.3] * 8
    assert all(row.corner_orders == ["1", "2"] for row in session.scalars(select(RaceResult)))
    assert write(env)["fact_rows_inserted"] == 0


@pytest.mark.parametrize("already_settled", [False, True])
def test_official_results_fill_only_missing_body_weights(env, already_settled):
    session, entry = env
    horses = list(session.scalars(select(RaceHorse).order_by(RaceHorse.horse_number)))
    missing, recorded = horses
    assert (missing.weight, missing.weight_diff) == (None, None)
    recorded.weight, recorded.weight_diff = 500, 0
    session.commit()
    if already_settled:
        write(env)
        session.commit()

    official = receipts(entry)
    first, second = official[0]["rows"]
    first["values"].update(weight=434, weight_diff=6)
    second["values"].update(weight=496, weight_diff=-4)
    assert write(env, official)["body_weight_rows_filled"] == 1
    session.commit()
    assert (missing.weight, missing.weight_diff) == (434, 6)
    assert (recorded.weight, recorded.weight_diff) == (500, 0)
    proof = session.get(RaceHorseFieldProvenance, (missing.race_id, missing.horse_id, "body_weight"))
    assert proof.source == "jra_official"
    assert write(env, official)["body_weight_rows_filled"] == 0


@pytest.mark.parametrize("already_settled", [False, True])
def test_official_rider_display_uses_result_without_assigning_a_native_id(env, already_settled):
    session, entry = env
    if already_settled:
        write(env)
        session.commit()

    official = receipts(entry)
    detail = official[0]["rows"][0]["values"]
    detail.update(jockey_name="石神 深道", jockey_weight=56.0)
    assert write(env, official)["result_rows_enriched"] == int(already_settled)
    session.commit()

    rid = entry["native_rows"][0]["race_id"]
    key = (rid, detail["horse_id"])
    result = session.get(RaceResult, key)
    assert (result.jra_jockey_name, result.jra_jockey_weight) == ("石神 深道", 56)
    assert session.get(RaceHorse, key).jockey_id is None

    assert write(env)["result_rows_enriched"] == 0
    session.commit()
    assert (result.jra_jockey_name, result.jra_jockey_weight) == ("石神 深道", 56)
    detail["jockey_name"] = "別の騎手"
    with pytest.raises(ValueError, match="SETTLEMENT_EXISTING_FACTS_DIFFER"):
        write(env, official)
