import datetime as dt
import hashlib
import json
from types import SimpleNamespace

import pytest

from horseracing_api import purchase_candidates as panel


DAY = dt.date(2026, 11, 28)
RACE = "202605051107"
NOMINAL = dt.datetime.combine(DAY, dt.time(10), panel.JST)
POST = NOMINAL + dt.timedelta(hours=3)
ODDS_SHA = "b" * 64


def write(path, seal, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({**values, seal: panel.C.digest(values)}).encode()
    path.write_bytes(raw)
    return panel.C.digest(values), hashlib.sha256(raw).hexdigest()


def horse_key(n):
    return f"202300{n:04}", n


def official(stamp, count=10):
    return {
        "race_id": RACE, "race_date": DAY.isoformat(), "kind": "win_place_odds", "source": "jra_official",
        "source_contract_version": panel.C.VERSION, "source_contract_sha": panel.C.CONTRACT_SHA,
        "scheduled_post_at": POST.isoformat(), "official_at": stamp.isoformat(),
        "observed_at": (stamp + dt.timedelta(seconds=30)).isoformat(), "win_odds_receipt_sha": ODDS_SHA,
        "rows": [{"horse_id": horse_key(n)[0], "horse_number": n,
                  "values": {"entry_status": "started", "win_odds": n + 1}} for n in range(1, count + 1)],
    }


def race():
    return SimpleNamespace(race_date=DAY, race_id=RACE, track_type="芝", post_time=POST, win_odds_observed_at=None)


def event_root(root):
    return root / "artifacts/source-exclusive180/service" / DAY.isoformat()


def morning(root):
    quote = official(NOMINAL)
    decision = {
        "status": "PUBLISHED", "schema_version": "jrdb-10am-purchase-v2", "race_date": DAY.isoformat(), "race_id": RACE,
        "official_quote": quote, "official_receipt_shas": [ODDS_SHA], "nominal_time": NOMINAL.isoformat(),
        "scheduled_post_at": POST.isoformat(), "prediction_as_of": quote["observed_at"],
        "computation_started_at": (NOMINAL + dt.timedelta(minutes=1)).isoformat(),
        "published_at": (NOMINAL + dt.timedelta(minutes=2)).isoformat(),
        "purchase_rule": {"default_threshold": 1.2, "longshot_rank_inclusive": 10, "longshot_threshold": 1.4,
                          "popularity": "official_10am_win_odds_ascending_minimum_rank_on_ties", "comparison": "strictly_greater_than"},
        "starters": [],
    }
    for n in range(1, 11):
        multiplier = {1: 1.0, 2: 3.25, 10: 2.8}.get(n, 1.0)
        limit = 1.4 if n == 10 else 1.2
        p = 0.5 if n == 10 else 0.4
        decision["starters"].append({"horse_id": horse_key(n)[0], "horse_number": n, "morning_rank": n,
                                     "odds": n + 1, "p_win": p, "predicted_payout_multiplier": multiplier,
                                     "purchase_threshold": limit, "purchase_score": p * multiplier, "selected": n == 2})
    dest = event_root(root) / "automatic1000/races" / RACE / "decision.json"
    write(dest, "decision_sha", decision)


def standard(root):
    path = event_root(root) / "automatic184" / f"prediction-{RACE}-0123456789-15"
    quote = official(POST - dt.timedelta(minutes=14), count=2)
    quote.update(event_key=path.name, nominal_offset_minutes=15)
    qpath = path / "official-win-place-odds.json"
    qs, qh = write(qpath, "quote_sha", quote)
    version = panel.C.MODEL_VERSIONS["winSK"]
    preds = [{"race_id": RACE, "race_date": DAY.isoformat(), "horse_id": horse_key(n)[0], "horse_number": n,
              "odds": n + 1, "p_raw": 0.7, "expected_return": 0.7 * (n + 1)} for n in (1, 2)]
    proof = {"source_contract_version": panel.C.VERSION, "source_contract_sha": panel.C.CONTRACT_SHA}
    record = {
        **proof, "kind": "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1", "status": "PREPARED", "race_id": RACE,
        "race_date": DAY.isoformat(), "run_id": "saved-run", "model_version": version,
        "official_win_place_snapshot": {"path": str(qpath), "file_sha": qh, "quote_sha": qs, "status": "CAPTURED",
                                        "available_at": quote["observed_at"]},
        "official_receipt_shas": [ODDS_SHA], "predictions": preds,
        "field": [{"horse_id": row["horse_id"], "horse_number": row["horse_number"], "odds_used": row["odds"]} for row in preds],
        "computed_at": (POST - dt.timedelta(minutes=13)).isoformat(),
        "projection_audit": {"post_times": {RACE: POST.isoformat()}},
    }
    rpath = path / "compute-receipt.json"
    rs, rh = write(rpath, "receipt_sha", record)
    marker = {
        **proof, "kind": "SOURCE_EXCLUSIVE180_COMMIT_V1", "status": "COMMITTED", "race_id": RACE,
        "run_id": "saved-run", "model_version": version, "written": 2, "receipt_path": str(rpath),
        "receipt_file_sha": rh, "receipt_sha": rs, "committed_at": (POST - dt.timedelta(minutes=12)).isoformat(),
    }
    write(path / "compute-receipt.committed.json", "commit_sha", marker)
    return qpath


def test_morning_reads_saved_selection_and_distinguishes_newer_odds(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "ROOT", tmp_path)
    morning(tmp_path)
    current = {horse_key(n): n + 1 for n in range(1, 11)}
    before_post = NOMINAL + dt.timedelta(minutes=10)
    subject = race()
    subject.win_odds_observed_at = NOMINAL - dt.timedelta(minutes=1)
    current[horse_key(2)] = 99
    saved = panel.read_candidates(subject, current, False, now=before_post).slots[0]
    assert saved.status == "available"
    assert [row.horse_number for row in saved.candidates] == [2]
    assert saved.candidates[0].estimated_payout_yen == 325
    subject.win_odds_observed_at = NOMINAL + dt.timedelta(minutes=4)
    stale = panel.read_candidates(subject, current, False, now=before_post).slots[0]
    assert stale.status == "historical" and stale.reason == "odds_changed" and stale.candidates == saved.candidates


def test_regular_slot_reads_only_sealed_prepost_records(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "ROOT", tmp_path)
    qpath = standard(tmp_path)
    subject = race()
    current = {horse_key(1): 2, horse_key(2): 3}
    now = POST - dt.timedelta(minutes=10)
    result = panel.read_candidates(subject, current, False, now=now)
    before = result.slots[4]
    assert before.slot == "t15" and before.status == "available" and len(before.candidates) == 2
    assert before.candidates[0].estimated_payout_yen is None and before.candidates[0].threshold == 1.2
    assert result.slots[5].status == "pending"
    changed = panel.read_candidates(subject, {horse_key(1): 2}, False, now=now).slots[4]
    assert changed.status == "historical" and changed.reason == "field_changed"
    qpath.write_bytes(qpath.read_bytes() + b" ")
    invalid = panel.read_candidates(subject, current, False, now=now).slots[4]
    assert invalid.status == "unavailable" and invalid.reason == "evidence_invalid" and not invalid.candidates


def test_morning_failed_capture_is_distinct_from_a_late_record(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "ROOT", tmp_path)
    write(tmp_path / "artifacts/sk-10am-purchase-live/release.json", "release_sha",
          {"status": "ACTIVE", "first_day": DAY.isoformat(), "last_day": "2026-12-31"})
    assert panel.read_candidates(race(), {}, False, now=NOMINAL).slots[0].status == "pending"
    write(event_root(tmp_path) / "automatic1000/status.json", "status_sha",
          {"day": DAY.isoformat(), "race_results": {RACE: {"status": "EXACT_QUOTE_UNAVAILABLE"}}})
    absent = panel.read_candidates(race(), {}, False, now=NOMINAL + dt.timedelta(minutes=10)).slots[0]
    assert absent.status == "unavailable" and absent.reason == "official_odds_unavailable"


@pytest.mark.parametrize(
    ("official_seconds", "observed_seconds", "published_seconds", "valid"),
    [
        (-300, 0, 29 * 60, True),  # Exactly five minutes old at 10:00.
        (2 * 60, 7 * 60, 29 * 60, True),
        (-301, 0, 60, False),
        (0, -1, 60, False),
        (8 * 60, 8 * 60, 9 * 60, False),
        (61, 60, 120, False),
        (0, 1, 30 * 60, False),
    ],
)
def test_morning_quote_window_and_publication_deadline(
    tmp_path, monkeypatch, official_seconds, observed_seconds, published_seconds, valid
):
    monkeypatch.setattr(panel, "ROOT", tmp_path)
    morning(tmp_path)
    path = event_root(tmp_path) / "automatic1000/races" / RACE / "decision.json"
    saved = json.loads(path.read_text())
    saved.pop("decision_sha")
    saved["schema_version"] = "jrdb-10am-purchase-v3"
    official_at = NOMINAL + dt.timedelta(seconds=official_seconds)
    observed_at = NOMINAL + dt.timedelta(seconds=observed_seconds)
    saved["quote_timing"] = {"nominal_time": NOMINAL.isoformat(), "official_at": official_at.isoformat(),
                             "observed_at": observed_at.isoformat(),
                             "status": "EXACT_10AM" if official_at == NOMINAL else "AROUND_10AM"}
    saved["official_quote"]["official_at"] = official_at.isoformat()
    saved["official_quote"]["observed_at"] = observed_at.isoformat()
    saved["prediction_as_of"] = observed_at.isoformat()
    saved["computation_started_at"] = observed_at.isoformat()
    saved["published_at"] = (NOMINAL + dt.timedelta(seconds=published_seconds)).isoformat()
    write(path, "decision_sha", saved)
    current = {horse_key(n): n + 1 for n in range(1, 11)}
    result = panel.read_candidates(race(), current, False, now=NOMINAL + dt.timedelta(minutes=31)).slots[0]
    assert result.status == ("available" if valid else "unavailable")
    if valid:
        assert result.official_at == official_at
        assert result.observed_at == observed_at
    else:
        assert result.reason == "evidence_invalid"
