"""226: 発走 30 分前の版の読み取り(limited/races/{id}/t30)。形と止める条件は limited-v1 と同じで、置き場・版・時刻の欄だけが違う。"""
import datetime as dt
import json

from horseracing_api import limited
from horseracing_api.limited import JST, T30_VERSION, VERSION, CurrentOdds, read_limited_race
from horseracing_eval import stable_slots

DAY = dt.date(2026, 12, 19)
NOW = dt.datetime(2026, 12, 19, 9, 40, tzinfo=JST)
REC = {"since": "2026-12-19", "bets": 0, "hits": 0, "stake": 0.0, "pnl": 0.0, "pending": 0, "roi": None}
RACE = "202606050501"
HORSES = [1, 2, 3, 4, 5]
ODDS = [2.0, 5.0, 9.0, 20.0, 40.0]
POST = dt.datetime(2026, 12, 19, 10, 5, tzinfo=JST)


def _write(tmp_path, *, state_version=T30_VERSION, row_over=None):
    st = {"version": state_version, "heartbeat": NOW.isoformat(), "integrity": [], "display": True, "record": REC}
    (tmp_path / "state.json").write_text(json.dumps(st))
    q = [1 / o for o in ODDS]
    p = [x / sum(q) * w for x, w in zip(q, [0.9, 1.3, 1.0, 1.0, 0.8], strict=True)]
    p = [x / sum(p) for x in p]
    ev = [a * b for a, b in zip(p, ODDS, strict=True)]
    row = {"race_id": RACE, "status": "OK", "version": T30_VERSION, "date": DAY.isoformat(),
           "post_at": "2026-12-19T10:05+09:00", "decided_at": "2026-12-19T09:37:00+09:00",
           "odds_observed_at": "2026-12-19T09:36:36+09:00", "horses": HORSES, "odds": ODDS, "p": p, "ev": ev,
           "candidates": [n for n, e in zip(HORSES, ev, strict=True) if e > 1.0], **(row_over or {})}
    pub = {"race_id": RACE, "status": "PUBLISHED", "version": T30_VERSION, "date": DAY.isoformat(),
           "published_at": "2026-12-19T09:37:01+09:00", "published_before_post": True}
    d = tmp_path / DAY.isoformat()
    d.mkdir(exist_ok=True)
    (d / "decisions.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(pub) + "\n")
    return ev


def _read(tmp_path, current=None, now=NOW, version=T30_VERSION):
    current = current or CurrentOdds(observed_at=None, odds={n: None for n in HORSES})
    return read_limited_race(RACE, DAY, current, tmp_path, now, version=version, post_at=POST)


def test_t30_decision_is_read_with_odds_time(tmp_path):
    ev = _write(tmp_path)
    r = _read(tmp_path)
    assert r.status == "available" and r.version == T30_VERSION
    assert r.odds_at == dt.datetime(2026, 12, 19, 9, 36, 36, tzinfo=JST)
    assert [h.ev for h in r.horses] == ev
    assert r.place == [] and r.place_reason is None  # 複勝は 226 では出さない
    assert r.current_reason == "no_newer_odds"


def test_t30_recomputes_with_newer_odds(tmp_path):
    _write(tmp_path)
    cur = CurrentOdds(observed_at=dt.datetime(2026, 12, 19, 9, 39, tzinfo=JST), odds={1: 2.1, 2: 4.8, 3: 9.5, 4: 19.0, 5: 45.0})
    r = _read(tmp_path, cur)
    assert r.current_reason is None and [h.odds for h in r.current] == [2.1, 4.8, 9.5, 19.0, 45.0]


def test_versions_are_not_mixed(tmp_path):
    _write(tmp_path, state_version=VERSION)  # 置き場の状態が limited-v1 のもの
    r = _read(tmp_path)
    assert r.status == "unavailable" and r.reason == "invalid_file"
    _write(tmp_path, row_over={"version": VERSION})  # 行が limited-v1 のもの
    r = _read(tmp_path)
    assert r.status == "unavailable" and r.reason == "invalid_file"


def test_t30_odds_after_decision_is_invalid(tmp_path):
    _write(tmp_path, row_over={"odds_observed_at": "2026-12-19T09:38:00+09:00"})
    assert _read(tmp_path).reason == "invalid_file"


def test_t30_not_generated_keeps_version(tmp_path):
    r = _read(tmp_path)
    assert r.status == "unavailable" and r.reason == "not_generated" and r.version == T30_VERSION


def test_t30_distinguishes_waiting_from_verified_automatic_failure(tmp_path, monkeypatch):
    _write(tmp_path)
    (tmp_path / DAY.isoformat() / "decisions.jsonl").unlink()
    runs = tmp_path / "runs"
    monkeypatch.setattr(limited, "T30_EVENTS_ROOT", runs)
    name = f"prediction-{RACE}-abcdef0123-30"
    event = runs / DAY.isoformat() / "events" / name
    event.mkdir(parents=True)
    assert _read(tmp_path).reason == "not_decided"
    result = stable_slots.seal({
        "event_key": name, "kind": "prediction", "race_id": RACE, "offset_minutes": 30,
        "reference_post": POST.isoformat(), "started_at": (NOW - dt.timedelta(minutes=4)).isoformat(),
        "completed_at": (NOW - dt.timedelta(minutes=2)).isoformat(),
        "status": "NOT_READY", "reasons": ["OFFICIAL_PAGE_PARSE_FAILED"],
        "official_win_place_snapshot": {"status": "OFFICIAL_QUOTE_NOT_COLLECTED"},
    }, "event_sha")
    path = event / "result.json"
    path.write_text(json.dumps(result))
    assert _read(tmp_path).reason == "auto_fetch_failed"
    assert _read(tmp_path, now=POST - dt.timedelta(minutes=15)).reason == "awaiting_decision"
    path.write_text(json.dumps({**result, "reasons": ["CHANGED"]}))
    assert _read(tmp_path).reason == "not_decided"


def test_t30_finished_without_inputs_and_manual_recovery_source(tmp_path):
    _write(tmp_path, row_over={"odds_source": {"kind": "manual_refresh"}})
    path = tmp_path / DAY.isoformat() / "decisions.jsonl"
    terminal = {"race_id": RACE, "status": "T30_NO_RECEIPT", "version": T30_VERSION, "date": DAY.isoformat()}
    valid = path.read_text()
    path.write_text(json.dumps(terminal) + "\n")
    assert _read(tmp_path).reason == "acquisition_failed"
    path.write_text(valid)
    assert _read(tmp_path).decision_source == "manual_refresh"


def test_tyb_finished_without_eligible_version(tmp_path):
    _write(tmp_path, state_version=VERSION)
    path = tmp_path / DAY.isoformat() / "decisions.jsonl"
    path.write_text(json.dumps({
        "race_id": RACE, "status": "RACE_NOT_IN_VERSION", "version": VERSION, "date": DAY.isoformat(),
    }) + "\n")
    assert _read(tmp_path, version=VERSION).reason == "acquisition_failed"
