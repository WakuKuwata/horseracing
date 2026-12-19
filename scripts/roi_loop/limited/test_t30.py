"""226 t30.py の単体テスト(受領の読み取り・決め方・整合)。モデルは差し替える(実物の一致は replay の G1 で測る)。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_t30.py -q
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t30 as T  # noqa: E402

JST = T.JST
DAY = dt.date(2026, 12, 19)
RACE = "202606050501"
POST = dt.datetime(2026, 12, 19, 10, 5, tzinfo=JST)


def _rows(n, vals):
    return [{"horse_id": f"H{i}", "horse_number": i, "values": vals(i)} for i in range(1, n + 1)]


def _digest(v):
    return hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_odds(service: Path, *, n=6, odds=None, status=None, suffix="abc", race=RACE, observed="2026-12-19T00:36:36+00:00",
               tamper=False):
    d = service / DAY.isoformat() / "automatic184" / f"prediction-{race}-{suffix}-30"
    d.mkdir(parents=True, exist_ok=True)
    odds, status = odds or {}, status or {}
    s = {"race_id": race, "race_date": DAY.isoformat(), "source": "jra_official", "kind": "win_place_odds",
         "nominal_offset_minutes": 30, "observed_at": observed, "official_at": "2026-12-19T09:36:00+09:00",
         "scheduled_post_at": POST.isoformat(),
         "rows": _rows(n, lambda i: {"entry_status": status.get(i, "started"), "win_odds": odds.get(i, float(i + 1)),
                                      "place_low": 1.1, "place_high": 1.5})}
    s["quote_sha"] = "0" * 64 if tamper else _digest(s)
    (d / "official-win-place-odds.json").write_text(json.dumps(s))
    return d


def write_weights(service: Path, *, n=6, offset=60, weight=None, committed=True, tamper=False, suffix="abc", race=RACE,
                  committed_at="2026-12-19T00:08:02+00:00", observed="2026-12-19T00:07:38+00:00"):
    d = service / DAY.isoformat() / "automatic184" / f"prediction-{race}-{suffix}-{offset}"
    d.mkdir(parents=True, exist_ok=True)
    weight = weight or {}
    recs = [
        {"kind": "odds", "source": "jra_official", "race_id": race, "observed_at": observed, "body_sha256": "B",
         "rows": _rows(n, lambda i: {"odds": float(i + 1)})},
        {"kind": "changes", "source": "jra_official", "race_id": race, "observed_at": observed, "body_sha256": "B",
         "rows": _rows(n, lambda i: {"entry_status": "started", "weight": weight.get(i, 450 + i), "weight_diff": 2})},
    ]
    p = d / "compute-receipt.json"
    p.write_text(json.dumps({"race_id": race, "race_date": DAY.isoformat(), "official_receipts": recs}))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if committed:
        (d / "compute-receipt.committed.json").write_text(json.dumps(
            {"status": "COMMITTED", "race_id": race, "receipt_file_sha": "0" * 64 if tamper else sha, "receipt_sha": "r",
             "committed_at": committed_at}))
    return d


def make_receipt(service: Path, *, n=6, odds=None, status=None, weight=None, w_n=None):
    write_weights(service, n=w_n or n, weight=weight)
    write_odds(service, n=n, odds=odds, status=status)


def write_failed_slot(service):
    slot = f"prediction-{RACE}-abc-30"
    (service / DAY.isoformat() / "automatic184" / slot).mkdir(parents=True, exist_ok=True)
    event_path = service.parents[1] / "jrdb-morning184" / "runs" / DAY.isoformat() / "events" / slot
    event_path.mkdir(parents=True)
    event = {"event_key": slot, "race_id": RACE, "offset_minutes": 30, "status": "NOT_READY",
             "reasons": ["OFFICIAL_PAGE_PARSE_FAILED"],
             "started_at": (POST - dt.timedelta(minutes=30)).isoformat(),
             "completed_at": (POST - dt.timedelta(minutes=29)).isoformat()}
    (event_path / "result.json").write_text(json.dumps({**event, "event_sha": _digest(event)}))


def write_manual(service, *, lead=20, missing_weight=False, tamper=False):
    job = "e" * 8 + "-aaaa-bbbb-cccc-" + "a" * 12
    attempt, run_id = "a" * 32, "run"
    root = service.parent / "ops" / job / attempt
    root.mkdir(parents=True)
    committed = POST - dt.timedelta(minutes=lead)
    observed = committed - dt.timedelta(seconds=20)
    info = {"source": "jra_official", "race_id": RACE, "race_date": DAY.isoformat(),
            "observed_at": observed.isoformat(), "body_sha256": "c" * 64}
    receipts = [
        {**info, "kind": "odds", "official_at": observed.isoformat(),
         "rows": _rows(6, lambda i: {"odds": 1.0 + i})},
        {**info, "kind": "changes",
         "rows": _rows(6, lambda i: {"entry_status": "started",
                                     "weight": None if i == 2 and missing_weight else 450 + i,
                                     "weight_diff": 2})},
    ]
    body = {"kind": "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1", "race_id": RACE, "run_id": run_id,
            "status": "PREPARED", "race_date": DAY.isoformat(), "computed_at": committed.isoformat(),
            "projection_audit": {"post_times": {RACE: POST.isoformat()}},
            "official_receipts": receipts, "official_receipt_shas": [_digest(r) for r in receipts]}
    body["receipt_sha"] = _digest(body)

    def saved(name, value):
        raw = json.dumps(value).encode()
        (root / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    body_sha = saved("compute-receipt.json", body)
    commit = {"kind": "SOURCE_EXCLUSIVE180_COMMIT_V1", "race_id": RACE, "run_id": run_id,
              "status": "COMMITTED", "committed_at": committed.isoformat(), "receipt_file_sha": body_sha,
              "receipt_sha": body["receipt_sha"]}
    commit["commit_sha"] = _digest(commit)
    commit_sha = saved("compute-receipt.committed.json", commit)
    result_sha = saved("result.json", {
        "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1", "action": "refresh", "status": "NATIVE_REFRESH_COMMITTED",
        "race_id": RACE, "day": DAY.isoformat(), "run_id": run_id, "receipt_file_sha": body_sha,
    })
    index = service / DAY.isoformat() / "manual-refresh" / RACE
    index.mkdir(parents=True)
    (index / f"{job}-{attempt}.json").write_text(json.dumps({
        "kind": "NATIVE180_MANUAL_REFRESH_V1", "race_id": RACE, "day": DAY.isoformat(),
        "job_id": job, "attempt_id": attempt, "run_id": run_id, "published_at": committed.isoformat(),
        "result_file_sha": result_sha, "compute_file_sha": body_sha,
        "commit_file_sha": "0" * 64 if tamper else commit_sha,
    }))


def test_nothing_until_odds_and_weights(tmp_path):
    assert T.receipt_for(DAY, RACE, tmp_path) == (None, None)
    write_odds(tmp_path)
    assert T.receipt_for(DAY, RACE, tmp_path) == (None, None)  # 馬体重の受領がまだ
    write_weights(tmp_path, committed=False)
    assert T.receipt_for(DAY, RACE, tmp_path) == (None, None)  # 封印前は使わない


def test_receipt_sha_mismatch_is_refused(tmp_path):
    write_odds(tmp_path)
    write_weights(tmp_path, tamper=True)
    rec, why = T.receipt_for(DAY, RACE, tmp_path)
    assert rec is None and why == "T30_RECEIPT_SHA"


def test_odds_seal_is_checked(tmp_path):
    write_odds(tmp_path, tamper=True)
    write_weights(tmp_path)
    assert T.receipt_for(DAY, RACE, tmp_path) == (None, "T30_ODDS_SEAL")


def test_receipt_reads_odds_weight_status_and_post(tmp_path):
    make_receipt(tmp_path, odds={2: 12.3}, status={3: "cancelled"}, weight={4: None})
    rec, why = T.receipt_for(DAY, RACE, tmp_path)
    assert why is None
    f = rec["frame"].set_index("horse_number")
    assert f.loc[2, "odds"] == 12.3 and f.loc[3, "entry_status"] == "cancelled" and np.isnan(f.loc[4, "weight"])
    assert rec["post_at"] == POST and rec["weights"]["offset"] == 60
    assert rec["odds_observed_at"] == dt.datetime(2026, 12, 19, 9, 36, 36, tzinfo=JST)


def test_newest_weight_receipt_wins(tmp_path):
    write_odds(tmp_path)
    write_weights(tmp_path, offset=60, weight={1: 400})
    write_weights(tmp_path, offset=30, weight={1: 402}, committed_at="2026-12-19T00:37:01+00:00",
                  observed="2026-12-19T00:36:36+00:00")
    rec, _ = T.receipt_for(DAY, RACE, tmp_path)
    assert rec["weights"]["offset"] == 30 and rec["frame"].set_index("horse_number").loc[1, "weight"] == 402
    early = dt.datetime(2026, 12, 19, 9, 36, 50, tzinfo=JST)  # 30 分前の受領の封印より前
    rec, _ = T.receipt_for(DAY, RACE, tmp_path, seen_by=early)
    assert rec["weights"]["offset"] == 60


def test_weight_rows_must_match_horses(tmp_path):
    make_receipt(tmp_path, n=6, w_n=5)
    assert T.receipt_for(DAY, RACE, tmp_path) == (None, "T30_WEIGHT_ROWS_DIFFER")


def test_two_slots_are_ambiguous(tmp_path):
    write_weights(tmp_path)
    write_odds(tmp_path, suffix="a")
    write_odds(tmp_path, suffix="b")
    assert T.receipt_for(DAY, RACE, tmp_path) == (None, "T30_SLOT_AMBIGUOUS")


# ---------- decide(モデルは差し替え) ----------
@pytest.fixture
def env(tmp_path, monkeypatch):
    feats = pd.DataFrame({"race_id": RACE, "horse_id": [f"H{i}" for i in range(1, 7)], "horse_number": range(1, 7),
                          "post_min": 605.0})
    prior5 = pd.Series(450.0, index=feats.horse_id)
    monkeypatch.setattr(T, "_morning", lambda day, limited, b: (feats, prior5))
    monkeypatch.setattr(T.R, "_bundle", lambda day: None)
    monkeypatch.setattr(T.L, "manifest", lambda b: {"predict_year": 2026})
    seen = {}

    def fake_compute(ff, live, prior5, man, b):
        seen["horses"] = list(ff.horse_number)
        seen["weights"] = list(live.weight)
        odds = live.odds.to_numpy(float)
        p = (1 / odds) / (1 / odds).sum()
        f = np.zeros(len(odds))
        f[0] = 1.5  # 1 番だけ上げる(期待値 1.0 を超える)
        p = p * np.exp(f) / (p * np.exp(f)).sum()
        return {"f": f, "p": p, "ev": p * odds, "odds": odds, "weight_missing": int(np.isnan(live.weight).sum()), "raw": None}

    monkeypatch.setattr(T, "compute", fake_compute)
    service, out = tmp_path / "source-exclusive180" / "service", tmp_path / "out"
    return {"service": service, "out": out, "seen": seen}


def _decide(env, now):
    return T.decide(DAY, now, env["out"], tmp_limited(env), env["service"], clock=lambda: now)


def tmp_limited(env):
    return env["out"].parent / "limited"


def test_ok_decision_and_publish(env):
    make_receipt(env["service"])
    now = POST - dt.timedelta(minutes=27)
    rows = _decide(env, now)
    assert len(rows) == 1 and rows[0]["status"] == "OK" and rows[0]["published_before_post"]
    assert rows[0]["candidates"] == [1]
    assert rows[0]["odds_observed_at"].startswith("2026-12-19T09:36:36")
    # 2 回目は決め直さない
    assert _decide(env, now + dt.timedelta(minutes=1)) == []


def test_manual_update_can_fill_failed_automatic_slot(env):
    write_failed_slot(env["service"])
    write_manual(env["service"])
    assert _decide(env, POST - dt.timedelta(minutes=21)) == []
    now = POST - dt.timedelta(minutes=14)
    row, = _decide(env, now)
    assert row["status"] == "OK" and row["published_before_post"]
    assert row["decided_at"] == now.isoformat()
    assert row["odds_source"]["kind"] == "manual_refresh"
    assert env["seen"]["weights"] == [451, 452, 453, 454, 455, 456]
    assert _decide(env, now + dt.timedelta(minutes=1)) == []


@pytest.mark.parametrize("options", [{"lead": 14}, {"missing_weight": True}, {"tamper": True}])
def test_manual_update_requires_timely_verified_complete_input(env, options):
    write_failed_slot(env["service"])
    write_manual(env["service"], **options)
    row, = _decide(env, POST - dt.timedelta(minutes=13))
    assert row["status"] == "T30_NO_RECEIPT"


def test_automatic_receipt_has_priority_over_manual(env):
    make_receipt(env["service"])
    write_failed_slot(env["service"])
    write_manual(env["service"], lead=27)
    row, = _decide(env, POST - dt.timedelta(minutes=26))
    assert row["status"] == "OK" and row["odds_source"].get("kind") is None


def test_cancelled_horse_is_excluded(env):
    make_receipt(env["service"], status={6: "cancelled"}, odds={6: None})
    rows = _decide(env, POST - dt.timedelta(minutes=27))
    assert rows[0]["status"] == "OK" and rows[0]["horses"] == [1, 2, 3, 4, 5]


def test_missing_odds_is_refused(env):
    make_receipt(env["service"], odds={3: 0.0})
    assert _decide(env, POST - dt.timedelta(minutes=27))[0]["status"] == "T30_ODDS_INCOMPLETE"


def test_under_five_is_refused(env):
    make_receipt(env["service"], status={5: "cancelled", 6: "excluded"})
    assert _decide(env, POST - dt.timedelta(minutes=27))[0]["status"] == "FIELD_UNDER_5"


def test_horse_not_in_morning_is_refused(env):
    make_receipt(env["service"], n=7)
    assert _decide(env, POST - dt.timedelta(minutes=27))[0]["status"] == "T30_HORSE_NOT_IN_MORNING"


def test_weight_missing_is_kept_and_counted(env):
    make_receipt(env["service"], weight={2: None})
    r = _decide(env, POST - dt.timedelta(minutes=27))[0]
    assert r["status"] == "OK" and r["weight_missing"] == 1


def test_no_receipt_waits_then_gives_up_at_15_min(env):
    assert _decide(env, POST - dt.timedelta(minutes=20)) == []
    r = _decide(env, POST - dt.timedelta(minutes=15))
    assert r[0]["status"] == "T30_NO_RECEIPT"


def test_receipt_after_deadline_is_too_late(env):
    make_receipt(env["service"])
    assert _decide(env, POST - dt.timedelta(minutes=14))[0]["status"] == "T30_TOO_LATE"


def test_replay_does_not_see_odds_before_observed(env):
    make_receipt(env["service"])
    before = dt.datetime(2026, 12, 19, 9, 36, tzinfo=JST)
    assert T.decide(DAY, before, env["out"], tmp_limited(env), env["service"], clock=lambda: before, seen_by=before) == []


def test_publish_after_post_is_marked(env):
    make_receipt(env["service"])
    now = POST - dt.timedelta(minutes=27)
    r = T.decide(DAY, now, env["out"], tmp_limited(env), env["service"], clock=lambda: POST + dt.timedelta(seconds=1))
    assert r[0]["published_before_post"] is False


# ---------- 整合 ----------
def test_self_lock(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    assert T.self_integrity(lock) == ["T30_LOCK_MISSING"]
    T.write_lock(lock)
    assert T.self_integrity(lock) == []
    obj = json.loads(lock.read_text())
    obj["files"][T.SELF_FILES[0]] = "0" * 64
    lock.write_text(json.dumps(obj))
    assert T.self_integrity(lock) == [f"SHA:{T.SELF_FILES[0]}"]


def test_cycle_fails_closed(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("x")
    monkeypatch.setattr(T.R, "integrity", boom)
    T.cycle(dt.datetime(2026, 12, 19, 9, 0, tzinfo=JST), tmp_path)
    assert json.loads((tmp_path / "state.json").read_text())["display"] is False


def test_integrity_failure_blocks_display_and_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(T.R, "integrity", lambda: ["SHA:x"])
    called = []
    monkeypatch.setattr(T, "decide", lambda *a, **k: called.append(1) or [])
    r = T._cycle(dt.datetime(2026, 12, 19, 9, 0, tzinfo=JST), tmp_path, tmp_path / "lim", tmp_path / "svc")
    assert r["display"] is False and not called
