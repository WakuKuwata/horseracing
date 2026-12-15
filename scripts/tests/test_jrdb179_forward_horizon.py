"""Future manual horizon with invented CAS/SQLite inputs; no network or fitting."""

from __future__ import annotations

import copy
import datetime as dt
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from horseracing_db.models import RaceHorse
from horseracing_live.near_post import frame_sha256
from horseracing_scrape.jrdb.research179.receipts import (
    make_archive_receipt,
    make_member_receipt,
)
from horseracing_training.jrdb_feature_cycle179.cli import _decode
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from scripts.jrdb179_forward import forward as F
from scripts.jrdb179_forward import qualify as Q
from scripts.tests.test_jrdb179_forward_qualification import (
    DAY,
    JST,
    RID,
    X,
    Y,
    prepared,  # noqa: F401 -- imported pytest fixture
    qualification,
    raw_member,
    seal,
)

DATES = [
    "2026-11-22",
    "2026-11-23",
    "2026-11-28",
    "2026-11-29",
    "2026-12-05",
    "2026-12-06",
    "2026-12-12",
    "2026-12-13",
    "2026-12-19",
    "2026-12-20",
    "2026-12-26",
    "2026-12-27",
]


@pytest.fixture
def ready(prepared, monkeypatch):  # noqa: F811 -- pytest fixture injection
    p = prepared
    p.runtime["training_registration_sha"] = "d" * 64
    monkeypatch.setattr(F, "ROOT", p.root)
    monkeypatch.setattr(F, "ART", p.store.root)
    monkeypatch.setattr(F, "verify_runtime", Q.verify_runtime)
    monkeypatch.setattr(F, "load_predictors", lambda runtime: p.predictions)
    config = p.root / "config"
    config.mkdir()
    (config / "source-operations.json").write_text(
        json.dumps({"capture_only_dates": DATES})
    )
    p.sealed = seal(p)
    p.ready = qualification(p, p.sealed)
    assert p.ready["status"] == "READY_FOR_FORWARD_REGISTRATION"
    p.ready_path = p.store.write_json("synthetic/ready.json", p.ready)
    return p


def register(p, *, dates=DATES, qualification_path=None):
    return F.register_forward(
        qualification_path or p.ready_path,
        dates,
        runtime_path=p.runtime_path,
        store=p.store,
        clock=p.clock,
    )


def future_seal(p):
    """A genuinely separate invented next-day archive, field and 08:50 seal."""
    day = dt.date.fromisoformat(DATES[0])
    rid = "202605050201"
    p.clock.now = dt.datetime.combine(day, dt.time(8, 50), JST)
    base = p.base.copy()
    base["race_id"] = rid
    base["race_date"] = pd.to_datetime([day, day])
    directory = p.root / "artifacts/near_post" / day.isoformat()
    directory.mkdir()
    morning = directory / f"features-{frame_sha256(base)[:12]}.parquet"
    base.to_parquet(morning, index=False)
    capture = {
        "status": "COMPLETE",
        "runtime_registration_sha": "a" * 64,
        "runtime_file_sha": Q.sha(p.runtime_path),
        "errors": [],
        "archive_receipts": [],
        "member_receipts": [],
        "dry_run": False,
        "requests_sent": 2,
        "unresolved": [],
    }
    for kind in ("KYI", "CYB"):
        raw = raw_member(kind).replace(b"05265101", b"05265201")
        name = f"{kind}{day:%y%m%d}.txt"
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as packed:
            packed.writestr(name, raw)
        archive_bytes = stream.getvalue()
        p.store.put_blob(raw)
        p.store.put_blob(archive_bytes)
        archive = make_archive_receipt(
            archive_bytes,
            source_url_sha256="c" * 64,
            requested_at="2026-11-21T23:20:00Z",
            fetched_at="2026-11-21T23:20:01Z",
            processing_completed_at="2026-11-21T23:20:02Z",
            requested_variant="daily",
            requested_kind=kind,
            requested_date=day,
        )
        member = make_member_receipt(archive, name, raw, kind=kind, data_date=day)
        capture["archive_receipts"].append(archive)
        capture["member_receipts"].append(member)
    captured = p.store.write_json("synthetic/next-capture.json", capture)
    decoded = _decode(
        SimpleNamespace(
            receipt_manifest=str(captured),
            catalog=str(p.store.path("synthetic/catalog.json")),
        ),
        p.store,
        p.root,
        lambda: dt.datetime.combine(day, dt.time(8, 30), JST),
    )
    assert decoded["status"] == "COMPLETE" and decoded["rows"] == 4
    decoded_path = p.store.write_json("synthetic/next-decode.json", decoded)
    # Test setup alone writes this isolated SQLite fixture, before the observer.
    with p.engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA query_only=OFF")
        connection.commit()
    with Session(p.engine) as session:
        stamp = dt.datetime.combine(day, dt.time(), dt.UTC)
        for number, hid in [(1, X), (2, "nk:" + Y)]:
            session.add(
                RaceHorse(
                    race_id=rid,
                    horse_id=hid,
                    horse_number=number,
                    entry_status="started",
                    created_at=stamp,
                    updated_at=stamp,
                )
            )
        session.commit()
    sealed = Q.freeze_day(
        day,
        morning_path=morning,
        capture_path=captured,
        decode_path=decoded_path,
        runtime_path=p.runtime_path,
        engine=p.engine,
        store=p.store,
        clock=p.clock,
    )
    quote = copy.deepcopy(p.quote)
    quote.update(
        decision_quote_id="synthetic-future-quote",
        race_id=rid,
        race_date=day.isoformat(),
        features_sha256=frame_sha256(base),
    )
    for key in ("captured_at", "official_at", "post_time"):
        quote[key] += dt.timedelta(days=1)
    p.clock.now = dt.datetime.combine(day, dt.time(10), JST)
    return day, sealed, quote


def observe_once(p, candidate_path, day, sealed, quotes, monkeypatch):
    monkeypatch.setattr(F, "load_quote_snapshots", lambda engine, day: quotes)

    def end_day(seconds):
        p.clock.now = dt.datetime.combine(day, dt.time(19), JST)

    return F.observe_forward(
        candidate_path,
        day,
        input_manifest=sealed["input_manifest"],
        engine=p.engine,
        store=p.store,
        clock=p.clock,
        sleep=end_day,
    )


def test_ready_does_not_automatically_start_horizon_and_manual_registration(ready):
    p = ready
    assert not list(p.store.root.glob("shadow/*/horizon.json"))
    result = register(p)
    assert result["status"] == "REGISTERED_FUTURE_HORIZON"
    candidate, runtime = F.verify_forward(result["candidate_path"], p.store)
    assert candidate["horizon_dates"] == DATES
    assert candidate["qualification_file_sha"] == Q.sha(p.ready_path)
    assert candidate["qualification_input_seal_sha"] == p.ready["input_seal_sha"]
    assert runtime["operational_registration_sha"] == "a" * 64
    report = F.forward_status(result["candidate_path"], store=p.store, clock=p.clock)
    assert len(report["days"]) == 12
    assert all(day == {"observed": 0, "eligible": 0} for day in report["days"].values())
    assert report["qualification_records_included"] is False
    assert report["formal_display_eligibility"] is False and report["new_fits"] == 0


@pytest.mark.parametrize(
    "case",
    ["short", "today", "past", "unapproved", "wrongyear", "duplicate", "unsorted"],
)
def test_register_refuses_invalid_future_dates(ready, case):
    dates = list(DATES)
    if case == "short":
        dates.pop()
    elif case == "today":
        dates[0] = DAY.isoformat()
    elif case == "past":
        dates[0] = (DAY - dt.timedelta(days=1)).isoformat()
    elif case == "unapproved":
        dates[0] = "2026-11-24"
        dates.sort()
    elif case == "wrongyear":
        dates[-1] = "2027-01-02"
        policy = ready.root / "config/source-operations.json"
        policy.write_text(json.dumps({"capture_only_dates": dates}))
    elif case == "duplicate":
        dates[1] = dates[0]
    else:
        dates.reverse()
    with pytest.raises(
        ValueError, match="TWELVE_FUTURE_APPROVED_EXACT_YEAR_DATES_REQUIRED"
    ):
        register(ready, dates=dates)
    assert not list(ready.store.root.glob("shadow/*/horizon.json"))


def test_register_requires_ready_real_qualification(ready):
    invalid = {**ready.ready, "status": "WAITING_ORIGINAL_INPUT"}
    path = ready.store.write_json("synthetic/not-ready.json", invalid)
    with pytest.raises(ValueError, match="REAL_INPUT_QUALIFICATION_REQUIRED"):
        register(ready, qualification_path=path)


@pytest.mark.parametrize("target", ["input", "completion"])
def test_registration_refuses_changed_original_proof(ready, target):
    path = Path(ready.sealed["input_manifest"])
    if target == "completion":
        path = path.parent / "completion-witness.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        register(ready)


def test_registered_proof_is_rechecked_for_status(ready):
    registered = register(ready)
    ready.ready_path.write_bytes(ready.ready_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="FORWARD_CANDIDATE_SCOPE_CHANGED"):
        F.forward_status(
            registered["candidate_path"], store=ready.store, clock=ready.clock
        )


@pytest.mark.parametrize("target", ["input", "completion"])
def test_registered_original_seal_and_completion_are_rechecked(ready, target):
    registered = register(ready)
    path = Path(ready.sealed["input_manifest"])
    if target == "completion":
        path = path.parent / "completion-witness.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="REGISTERED_QUALIFICATION_INPUT_CHANGED"):
        F.forward_status(
            registered["candidate_path"], store=ready.store, clock=ready.clock
        )


def test_one_day_actual_common_gates_and_restart_are_durable(ready, monkeypatch):
    p = ready
    registered = register(p)
    day, sealed, quote = future_seal(p)
    report = observe_once(
        p, registered["candidate_path"], day, sealed, [quote], monkeypatch
    )
    candidate, _ = F.verify_forward(registered["candidate_path"], p.store)
    path = p.store.path(
        f"shadow/{candidate['candidate_id']}/{day}/{quote['race_id']}.json"
    )
    record = p.store.read_json(path)
    assert record["eligible"] is True and record["status"] == "PREDICTED"
    assert record["qualification_only"] is False and record["horizon_started"] is True
    assert record["baseline_replay_max_abs_diff"] == 0
    assert record["input_seal_sha"] != p.ready["input_seal_sha"]
    assert record["quote_sha"] == identity_sha(quote)
    assert report["days"][day.isoformat()] == {"observed": 1, "eligible": 1}
    assert sum(d["observed"] == 0 for d in report["days"].values()) == 11
    before = path.read_bytes()
    p.clock.now = dt.datetime.combine(day, dt.time(10), JST)
    monkeypatch.setattr(
        F, "qualify_day", lambda *a, **k: pytest.fail("repeat qualification")
    )
    observe_once(p, registered["candidate_path"], day, sealed, [quote], monkeypatch)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("change", "expected_reason"),
    [
        ("version", "NO_SAVED_V5_DECISION_QUOTE"),
        ("manifest", "V5_MANIFEST_IDENTITY_DIFFERS"),
        ("probability", "REFUSED_REPLAY"),
        ("late", "LATE_PREDICTION"),
    ],
)
def test_quote_common_gates_are_preserved_in_forward(
    ready, monkeypatch, change, expected_reason
):
    p = ready
    registered = register(p)
    day, sealed, quote = future_seal(p)
    if change == "version":
        quote["ensemble_version"] = "invented-old-version"
    elif change == "manifest":
        quote["ensemble_manifest_sha256"] = "0" * 64
    elif change == "probability":
        quote["pred"][0]["p_ens"] = 0.7
    else:
        p.clock.now += dt.timedelta(seconds=31)
    report = observe_once(
        p, registered["candidate_path"], day, sealed, [quote], monkeypatch
    )
    candidate, _ = F.verify_forward(registered["candidate_path"], p.store)
    record = p.store.read_json(
        f"shadow/{candidate['candidate_id']}/{day}/{quote['race_id']}.json"
    )
    assert record["eligible"] is False
    assert record["reason"] == expected_reason
    assert record["qualification_only"] is False
    assert report["days"][day.isoformat()] == {"observed": 1, "eligible": 0}


def test_different_quote_cannot_replace_one_race_record(ready, monkeypatch):
    p = ready
    registered = register(p)
    day, sealed, quote = future_seal(p)
    observe_once(p, registered["candidate_path"], day, sealed, [quote], monkeypatch)
    candidate, _ = F.verify_forward(registered["candidate_path"], p.store)
    path = p.store.path(
        f"shadow/{candidate['candidate_id']}/{day}/{quote['race_id']}.json"
    )
    before = path.read_bytes()
    changed = {**quote, "decision_quote_id": "impossible-second-quote"}
    p.clock.now = dt.datetime.combine(day, dt.time(10), JST)
    with pytest.raises(ValueError, match="create-once artifact content differs"):
        observe_once(
            p, registered["candidate_path"], day, sealed, [changed], monkeypatch
        )
    assert path.read_bytes() == before


def test_observation_requires_current_registered_day(ready):
    p = ready
    registered = register(p)
    with pytest.raises(ValueError, match="NOT_CURRENT_REGISTERED_HORIZON_DAY"):
        F.observe_forward(
            registered["candidate_path"],
            DAY,
            input_manifest=p.sealed["input_manifest"],
            engine=p.engine,
            store=p.store,
            clock=p.clock,
        )
    # A scheduled future date is still refused when it is not the actual day.
    with pytest.raises(ValueError, match="NOT_CURRENT_REGISTERED_HORIZON_DAY"):
        F.observe_forward(
            registered["candidate_path"],
            DATES[0],
            input_manifest=p.sealed["input_manifest"],
            engine=p.engine,
            store=p.store,
            clock=p.clock,
        )


def test_horizon_end_reports_all_twelve_missing_days(ready):
    p = ready
    registered = register(p)
    p.clock.now = dt.datetime(2026, 12, 28, 0, tzinfo=JST)
    report = F.forward_status(
        registered["candidate_path"], store=p.store, clock=p.clock
    )
    assert report["status"] == "HORIZON_ENDED"
    assert list(report["days"]) == DATES
    assert all(day["observed"] == 0 for day in report["days"].values())
    assert report["formal_display_eligibility"] is False


def test_forward_status_report_cannot_enter_legacy_settlement_record_glob(
    ready, monkeypatch
):
    p = ready
    registered = register(p)
    day, sealed, quote = future_seal(p)
    observe_once(p, registered["candidate_path"], day, sealed, [quote], monkeypatch)
    report = F.forward_status(
        registered["candidate_path"], store=p.store, clock=p.clock
    )
    candidate, _ = F.verify_forward(registered["candidate_path"], p.store)
    candidate_id = candidate["candidate_id"]
    # Keep the broader legacy settle/handoff glob exactly as those readers use it.
    paths = list(p.store.path(f"shadow/{candidate_id}").glob("*/*.json"))
    assert paths == [
        p.store.path(f"shadow/{candidate_id}/{day}/{quote['race_id']}.json")
    ]
    assert all(p.store.read_json(path)["race_date"] in DATES for path in paths)
    report_path = p.store.path(
        f"forward-reports/{candidate_id}/{identity_sha(report)}.json"
    )
    assert p.store.read_json(report_path) == report


def test_status_rejects_record_outside_registered_dates(ready):
    p = ready
    registered = register(p)
    candidate, _ = F.verify_forward(registered["candidate_path"], p.store)
    p.store.write_json(
        f"shadow/{candidate['candidate_id']}/{DAY}/{RID}.json",
        {
            "candidate_id": candidate["candidate_id"],
            "candidate_sha": candidate["candidate_sha"],
            "qualification_only": False,
            "race_date": DAY.isoformat(),
            "race_id": RID,
            "decision_quote_id": "outside",
            "eligible": False,
        },
    )
    with pytest.raises(ValueError, match="record outside frozen horizon"):
        F.forward_status(registered["candidate_path"], store=p.store, clock=p.clock)
