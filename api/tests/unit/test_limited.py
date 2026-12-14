import datetime as dt
import json

import pytest

from horseracing_api.limited import JST, read_limited

DAY = dt.date(2026, 12, 19)
NOW = dt.datetime(2026, 12, 19, 15, 20, tzinfo=JST)
REC = {"since": "2026-12-19", "bets": 3, "hits": 1, "stake": 300.0, "pnl": 50.0, "pending": 1,
       "roi": 1.1667}


def _state(tmp_path, **over):
    st = {"version": "limited-v1", "heartbeat": NOW.isoformat(), "integrity": [], "display": True,
          "record": REC, **over}
    (tmp_path / "state.json").write_text(json.dumps(st))


def _dec(tmp_path, rows):
    d = tmp_path / DAY.isoformat()
    d.mkdir(exist_ok=True)
    (d / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


OK = {"race_id": "202606050411", "status": "OK", "version": "limited-v1", "date": "2026-12-19",
      "post_at": "2026-12-19T15:25+09:00",
      "decided_at": "2026-12-19T15:14:00+09:00", "tyb_acquired_at": "2026-12-19T15:13:10+09:00",
      "horses": [1, 2, 3, 4, 5], "odds": [2.0, 5.0, 9.0, 20.0, 40.0], "p": [0.4, 0.25, 0.12, 0.1, 0.03],
      "ev": [0.8, 1.25, 1.08, 2.0, 1.2], "candidates": [2, 3, 4, 5]}


def pub(race_id="202606050411", at="2026-12-19T15:14:02+09:00", before=True):
    return {"race_id": race_id, "status": "PUBLISHED", "version": "limited-v1", "date": "2026-12-19",
            "published_at": at, "published_before_post": before}


def test_not_generated(tmp_path):
    r = read_limited(DAY, tmp_path, NOW)
    assert r.status == "unavailable" and r.reason == "not_generated" and r.decisions == []


def test_available_returns_only_published_before_post(tmp_path):
    _state(tmp_path)
    late = dict(OK, race_id="202606050412")
    unpublished = dict(OK, race_id="202606050413")
    skipped = {"race_id": "202606050401", "status": "NO_VERSION_IN_WINDOW", "version": "limited-v1",
               "date": "2026-12-19"}
    _dec(tmp_path, [OK, pub(), late, pub("202606050412", before=False), unpublished, skipped])
    r = read_limited(DAY, tmp_path, NOW)
    assert r.status == "available"
    assert [d.race_id for d in r.decisions] == ["202606050411"]
    assert [c.horse_number for c in r.decisions[0].candidates] == [2, 3, 4, 5]
    assert r.notes and r.record.bets == 3


def test_integrity_failure_hides_everything(tmp_path):
    _state(tmp_path, integrity=["SHA:x"], display=False)
    _dec(tmp_path, [OK, pub()])
    r = read_limited(DAY, tmp_path, NOW)
    assert r.status == "unavailable" and r.reason == "integrity_failed" and r.decisions == []


def test_poor_record_does_not_stop_display(tmp_path):
    # 前向きの成績が悪くても表示は止めない(採否・継続は過去データだけで決める)
    _state(tmp_path, record={**REC, "pnl": -90000.0, "roi": 0.2})
    _dec(tmp_path, [OK, pub()])
    assert read_limited(DAY, tmp_path, NOW).status == "available"


def test_stale_heartbeat_during_live_hours(tmp_path):
    _state(tmp_path, heartbeat=(NOW - dt.timedelta(minutes=11)).isoformat())
    _dec(tmp_path, [OK, pub()])
    assert read_limited(DAY, tmp_path, NOW).reason == "stale"
    # 開催時間の後(16:46 以降)でも当日は鮮度を見る
    late = NOW.replace(hour=17, minute=0)
    assert read_limited(DAY, tmp_path, late).reason == "stale"
    # 過去の日の閲覧は heartbeat を問わない
    assert read_limited(DAY, tmp_path, NOW + dt.timedelta(days=2)).status == "available"


def test_candidate_rule_violation_is_invalid(tmp_path):
    _state(tmp_path)
    _dec(tmp_path, [dict(OK, candidates=[1, 2]), pub()])  # 1 番は期待値 0.8
    assert read_limited(DAY, tmp_path, NOW).reason == "invalid_file"


def test_broken_state_is_invalid(tmp_path):
    (tmp_path / "state.json").write_text("{")
    assert read_limited(DAY, tmp_path, NOW).reason == "invalid_file"


def test_rejects_bad_time_order_version_and_date(tmp_path):
    _state(tmp_path)
    _dec(tmp_path, [OK, pub(at="2026-12-19T15:26:00+09:00")])  # 発走後の公開に真の印
    assert read_limited(DAY, tmp_path, NOW + dt.timedelta(days=1)).reason == "invalid_file"
    _dec(tmp_path, [dict(OK, version="limited-v0"), pub()])
    assert read_limited(DAY, tmp_path, NOW + dt.timedelta(days=1)).reason == "invalid_file"
    _dec(tmp_path, [dict(OK, date="2026-12-20"), pub()])
    assert read_limited(DAY, tmp_path, NOW + dt.timedelta(days=1)).reason == "invalid_file"


def test_rejects_future_or_naive_heartbeat(tmp_path):
    _state(tmp_path, heartbeat=(NOW + dt.timedelta(minutes=5)).isoformat())
    assert read_limited(DAY, tmp_path, NOW).reason == "invalid_file"
    _state(tmp_path, heartbeat="2026-12-19T15:20:00")
    assert read_limited(DAY, tmp_path, NOW).reason == "invalid_file"


@pytest.mark.parametrize(
    "integrity,reason,detail",
    [
        (["SHA:scripts/roi_loop/limited/run.py"], "integrity_failed", []),
        (["LOCK_MISSING"], "integrity_failed", []),
        (["ERROR:ValueError:x"], "job_error", []),
        (["RECORD_UNAVAILABLE"], "job_error", []),
        (["NO_MODEL_FOR_YEAR:2027"], "no_model_for_year", ["NO_MODEL_FOR_YEAR:2027"]),
        (["INPUT_UKC_INCOMPLETE:370/499"], "input_incomplete", ["INPUT_UKC_INCOMPLETE:370/499"]),
        (["INPUT_KYI_EMPTY"], "input_incomplete", ["INPUT_KYI_EMPTY"]),
        (["SHA:x", "INPUT_KYI_EMPTY"], "integrity_failed", []),
        (["SOMETHING_NEW"], "integrity_failed", []),
    ],
)
def test_stop_reason_is_classified(tmp_path, integrity, reason, detail):
    _state(tmp_path, integrity=integrity, display=False)
    r = read_limited(NOW.date(), tmp_path, NOW)
    assert r.status == "unavailable" and r.reason == reason and r.detail == detail and r.decisions == []
