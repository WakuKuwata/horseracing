"""timed-v1(前日の参考の買い・specs/211)の読み取り API。"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import shutil

import pytest

from horseracing_api import timed as TM

JST = TM.JST
DAY = dt.date(2026, 12, 19)
NOW = dt.datetime(2026, 12, 19, 9, 0, tzinfo=JST)
CUT = dt.datetime(2026, 12, 18, 23, 30, tzinfo=JST)
RULE26 = {"thr": 0.9, "cap": 20, "payout_adjust": True, "per_race": "top1"}
MSHA = "a" * 64
BSHA = "c" * 64
VECTORS = Path(__file__).resolve().parent / "timed_rule_vectors.json"


def _write_lock(path: Path, years: dict) -> None:
    path.write_text(json.dumps({"version": "timed-v1", "years": years, "files": {}, "modules": [], "sex_codes": {}}))


@pytest.fixture(autouse=True)
def lock(tmp_path_factory, monkeypatch):
    """既定の lock(2026 年だけ登録)。本物の lock.json は読まない。"""
    p = tmp_path_factory.mktemp("lock") / "lock.json"
    _write_lock(p, {"2026": {"manifest_sha256": MSHA, "rule": RULE26}})
    monkeypatch.setattr(TM, "LOCK", p)
    return p


def _state(root: Path, *, integrity=(), heartbeat=NOW - dt.timedelta(minutes=2), display=None, lock_sha="current"):
    st = {"version": "timed-v1", "time_point": "prev", "heartbeat": heartbeat.isoformat(), "integrity": list(integrity),
          "display": not integrity if display is None else display,
          "record": {"since": "2026-12-19", "bets": 0, "hits": 0, "stake": 0.0, "pnl": 0.0, "pending": 0, "refunds": 0, "roi": None},
          "lock_sha256": _sha(TM.LOCK) if lock_sha == "current" else lock_sha}
    (root / "state.json").write_text(json.dumps(st))


def _race(rid: str, p: list[float], O: list[float], pick, post="2026-12-19T10:00+09:00", r=None):
    n = len(p)
    p, O, r = list(p), list(O), list(r or [1.0] * n)
    return {"race_id": rid, "date": DAY.isoformat(), "version": "timed-v1", "time_point": "prev", "bundle_sha256": BSHA,
            "decision_id": TM.decision_id(DAY, rid, BSHA, MSHA),
            "decided_at": (CUT + dt.timedelta(minutes=1)).isoformat(), "status": "OK", "post_at": post,
            "horses": list(range(1, n + 1)), "O": O, "p": p, "r": r, "ev": [a * b * c for a, b, c in zip(p, O, r)], "pick": pick}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _day(root: Path, rows: list[dict], *, published=CUT + dt.timedelta(minutes=2), status="PUBLISHED", extra=None, pub_rows=None):
    d = root / DAY.isoformat()
    d.mkdir(parents=True, exist_ok=True)
    (d / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pubs = pub_rows if pub_rows is not None else rows
    (d / "published.jsonl").write_text("".join(json.dumps(
        {"race_id": r["race_id"], "date": DAY.isoformat(), "version": "timed-v1", "time_point": "prev",
         "decision_id": r["decision_id"], "status": "PUBLISHED", "published_at": published.isoformat(),
         "valid_until": "2026-12-19T16:25+09:00", "published_before_post": True}) + "\n" for r in pubs))
    meta = {"date": DAY.isoformat(), "version": "timed-v1", "status": status, "cutoff": CUT.isoformat(),
            "decided_at": (CUT + dt.timedelta(minutes=1)).isoformat(), "published_at": published.isoformat(),
            "valid_until": "2026-12-19T16:25+09:00", "decisions_sha256": _sha(d / "decisions.jsonl"),
            "published_sha256": _sha(d / "published.jsonl"), "manifest_sha256": MSHA, **(extra or {})}
    (d / "day.json").write_text(json.dumps(meta))
    return d


P = [0.15, 0.15, 0.056, 0.08, 0.0075]
O = [3.0, 8.0, 25.0, 12.0, 40.0]  # 期待値 0.45・1.2・1.4・0.96・0.3。3 番は期待値最大だが 20 倍超 → 2 番


@pytest.fixture
def hist():
    return TM.TimedHistory(period="p", bets=1, hits=0, roi=0.9, lower=0.8, loss_per_100=10.0, controls_roi={}, by_year=[],
                           replay_races=1, replay_changed=0)


def test_available_and_pick(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "available" and r.day.status == "PUBLISHED" and not r.day.after_post
    assert r.races[0].pick.horse_number == 2 and r.races[0].field == 5


def test_no_pick_when_nothing_over_threshold(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", [0.15, 0.1, 0.008, 0.008, 0.0075], O, None)])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].pick is None


@pytest.mark.parametrize("pick", [3, 1, None])
def test_pick_rule_violation_is_invalid(tmp_path, hist, pick):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, pick)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == "invalid_file" and r.races == []


def test_tie_takes_lower_number(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", [0.3, 0.3, 0.01, 0.01, 0.01], [4.0, 4.0, 25.0, 12.0, 40.0], 1)])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].pick.horse_number == 1


def test_unpublished_rows_hidden(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2), _race("202606050102", P, O, 2)],
         pub_rows=[_race("202606050101", P, O, 2)])
    assert [x.race_id for x in TM.read_timed(DAY, tmp_path, NOW, history=hist).races] == ["202606050101"]


def test_tampered_published_invalid(tmp_path, hist):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    with (d / "published.jsonl").open("a") as f:
        f.write("\n")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


@pytest.mark.parametrize("bad", ["ev", "p_one", "r_low", "o_zero", "dup_horse", "nan"])
def test_bad_numbers_invalid(tmp_path, hist, bad):
    _state(tmp_path)
    r = _race("202606050101", P, O, 2)
    if bad == "ev":
        r["ev"][0] += 1e-12
    elif bad == "p_one":
        r["p"][4], r["ev"][4] = 1.0, 40.0
    elif bad == "r_low":
        r["r"][4], r["ev"][4] = 0.1, 0.0075 * 40.0 * 0.1
    elif bad == "o_zero":
        r["O"][4], r["ev"][4] = 0.0, 0.0
    elif bad == "dup_horse":
        r["horses"][4] = 4
    elif bad == "nan":
        r["ev"][4] = float("nan")
    _day(tmp_path, [r])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_day_json_not_a_dict_invalid(tmp_path, hist):
    _state(tmp_path)
    d = tmp_path / DAY.isoformat()
    d.mkdir()
    (d / "day.json").write_text("[1, 2]")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_settlement_shown(tmp_path, hist):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    (d / "settle.jsonl").write_text(json.dumps({"decision_id": _race("202606050101", P, O, 2)["decision_id"], "horse": 2, "refund": False, "return": 800.0}) + "\n")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].settlement.returned == 800.0


def test_tampered_decisions_invalid(tmp_path, hist):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    with (d / "decisions.jsonl").open("a") as f:
        f.write("\n")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_published_after_post_invalid(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2, post="2026-12-18T23:31+09:00")])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_decided_before_cutoff_invalid(tmp_path, hist):
    _state(tmp_path)
    r = _race("202606050101", P, O, 2)
    r["decided_at"] = (CUT - dt.timedelta(minutes=5)).isoformat()
    _day(tmp_path, [r])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_stale_today_but_not_past_days(tmp_path, hist):
    _state(tmp_path, heartbeat=NOW - dt.timedelta(minutes=16))
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "stale"
    later = dt.datetime(2026, 12, 21, 9, 0, tzinfo=JST)
    _state(tmp_path, heartbeat=later - dt.timedelta(hours=3))
    r = TM.read_timed(DAY, tmp_path, later, history=hist)
    assert r.status == "available" and r.day.after_post


@pytest.mark.parametrize(("integrity", "reason"), [
    (["SHA:scripts/x.py"], "integrity_failed"), (["ERROR:ValueError"], "job_error"),
    (["NO_MODEL_FOR_YEAR:2027"], "no_model_for_year"), (["SOMETHING_NEW"], "integrity_failed"),
])
def test_stop_reasons(tmp_path, hist, integrity, reason):
    _state(tmp_path, integrity=integrity)
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == reason and r.races == [] and r.history is not None


def test_not_generated_and_not_decided(tmp_path, hist):
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "not_generated"
    _state(tmp_path)
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "available" and r.day.status == "NOT_DECIDED"


def test_day_unavailable_reasons(tmp_path, hist):
    _state(tmp_path)
    d = tmp_path / DAY.isoformat()
    d.mkdir()
    (d / "day.json").write_text(json.dumps({"date": DAY.isoformat(), "version": "timed-v1", "status": "UNAVAILABLE",
                                            "cutoff": CUT.isoformat(), "reasons": ["INPUT_MISSING:KYI"]}))
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.day.status == "UNAVAILABLE" and r.day.reasons == ["INPUT_MISSING:KYI"] and r.races == []


def test_history_checks_sha(tmp_path):
    bad = tmp_path / "r.json"
    bad.write_text("{}")
    assert TM.read_history(bad, bad) is None
    h = TM.read_history()
    assert h is not None and h.bets == 74410 and round(h.roi, 4) == 0.9658 and h.replay_changed == 18


def test_default_date():
    assert TM.default_date(dt.datetime(2026, 12, 18, 18, 59, tzinfo=JST)) == dt.date(2026, 12, 18)
    assert TM.default_date(dt.datetime(2026, 12, 18, 19, 0, tzinfo=JST)) == dt.date(2026, 12, 19)


# ---------- 年の登録・規則(2027 年の年替わり) ----------
def _new_row(rid: str, p, O, r, rule, picks, *, year=2026, msha=MSHA, post="2026-12-19T10:00+09:00", day=DAY):
    """パッチ後の run.py が書く行(年・規則・manifest・picks つき)。期待値は規則の式で作る。"""
    ev = [a * b * c if rule["payout_adjust"] else a * b for a, b, c in zip(p, O, r)]
    return {"race_id": rid, "date": day.isoformat(), "version": "timed-v1", "time_point": "prev", "bundle_sha256": BSHA,
            "decision_id": TM.decision_id(day, rid, BSHA, msha),
            "decided_at": (dt.datetime.combine(day - dt.timedelta(days=1), dt.time(23, 31), JST)).isoformat(), "status": "OK",
            "post_at": post, "predict_year": year,
            "rule": rule, "manifest_sha256": msha, "horses": list(range(1, len(p) + 1)), "O": list(O), "p": list(p), "r": list(r),
            "ev": ev, "picks": picks, "pick": (picks[0] if picks else None) if rule["per_race"] == "top1" else None}


def test_notes_for_2026_unchanged_and_built_from_rule():
    assert TM.notes_for(2026, True, RULE26) == TM.NOTES
    assert "期待値が 0.9 を超え、O が 20 倍以下の馬のうち、期待値が最大の 1 頭を選びます。" in TM.NOTES[5]
    all_ = TM.notes_for(2027, True, {"thr": 1.0, "cap": None, "payout_adjust": False, "per_race": "all"})
    assert "2027 年の規則は、2026 年までの成績だけで選び直したものです。" in all_
    assert any("期待値 = p × O(r̂ の補正は使いません)。" in n and "期待値が 1.0 を超える馬をすべて選びます" in n for n in all_)
    assert any("買いを出しません" in n for n in TM.notes_for(2027, True, None))
    assert any("まだ登録されていません" in n for n in TM.notes_for(2027, False, None))


def test_rules_match_research_candidates():
    """API の 36 候補と並びが研究(r6.CANDS → run.py の RULES)と同じ。"""
    assert json.loads(VECTORS.read_text())["rules"] == TM.RULES


def test_select_matches_bet_mask_for_all_36_rules():
    """保存したベクトル(run.py 側のテストが r6.bet_mask と同じことを確かめている)で、API の選び直しが一致する。"""
    v = json.loads(VECTORS.read_text())
    for i, rule in enumerate(v["rules"]):
        for c in v["cases"]:
            ev = [p * o * r if rule["payout_adjust"] else p * o for p, o, r in zip(c["p"], c["O"], c["r"])]
            assert TM.select(c["horses"], c["O"], ev, rule) == v["picks"][str(i)].get(c["race_id"], []), (i, c["race_id"])


def test_new_rows_with_registration_fields(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_new_row("202606050101", P, O, [1.0] * 5, RULE26, [2])],
         extra={"predict_year": 2026, "rule": RULE26})
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "available" and r.predict_year == 2026 and r.rule.cap == 20
    assert r.races[0].pick.horse_number == 2 and [p.horse_number for p in r.races[0].picks] == [2]


@pytest.mark.parametrize("bad", ["row_year", "row_manifest", "row_rule", "row_rule_float_cap", "row_partial_keys",
                                 "meta_manifest", "meta_year", "meta_rule", "meta_no_manifest", "picks_wrong", "pick_with_picks"])
def test_registration_mismatch_is_invalid(tmp_path, hist, bad):
    _state(tmp_path)
    row = _new_row("202606050101", P, O, [1.0] * 5, RULE26, [2])
    extra = {"predict_year": 2026, "rule": RULE26}
    if bad == "row_year":
        row["predict_year"] = 2027
    elif bad == "row_manifest":
        row["manifest_sha256"] = "b" * 64
    elif bad == "row_rule":
        row["rule"] = {**RULE26, "thr": 1.0}
    elif bad == "row_rule_float_cap":
        row["rule"] = {**RULE26, "cap": 20.0}
    elif bad == "row_partial_keys":
        del row["rule"]
    elif bad == "meta_manifest":
        extra["manifest_sha256"] = "b" * 64
    elif bad == "meta_year":
        extra["predict_year"] = 2027
    elif bad == "meta_rule":
        extra["rule"] = {**RULE26, "per_race": "all"}
    elif bad == "meta_no_manifest":
        extra["manifest_sha256"] = None
    elif bad == "picks_wrong":
        row["picks"] = [3]
    elif bad == "pick_with_picks":
        row["pick"] = 3
    _day(tmp_path, [row], extra=extra)
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == "invalid_file" and r.races == []


def test_lock_generation_mismatch(tmp_path, hist, lock):
    _state(tmp_path, lock_sha="0" * 64)  # 監視が照合したのは前の世代の lock
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == "lock_changed" and r.races == []


def test_state_without_lock_generation_is_invalid(tmp_path, hist):
    _state(tmp_path)
    st = json.loads((tmp_path / "state.json").read_text())
    del st["lock_sha256"]  # パッチ前の監視が書いた state
    (tmp_path / "state.json").write_text(json.dumps(st))
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


@pytest.mark.parametrize("years", [
    {}, {"2026": {"manifest_sha256": MSHA, "rule": {**RULE26, "cap": 20.0}}}, {"2026": {"manifest_sha256": MSHA}},
    {"2026": {"manifest_sha256": "a" * 10, "rule": RULE26}}, {"2025": {"manifest_sha256": MSHA, "rule": RULE26}},
])
def test_bad_lock_stops(tmp_path, hist, lock, years):
    _write_lock(lock, years)
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == "integrity_failed" and r.races == []


def test_unregistered_year(tmp_path, hist):
    day = dt.date(2027, 1, 5)
    now = dt.datetime(2027, 1, 4, 20, 0, tzinfo=JST)
    _state(tmp_path, heartbeat=now - dt.timedelta(minutes=2))
    r = TM.read_timed(day, tmp_path, now, history=hist)
    assert r.status == "unavailable" and r.reason == "no_model_for_year" and r.detail == ["NO_MODEL_FOR_YEAR:2027"]
    assert r.predict_year is None and r.rule is None and any("まだ登録されていません" in n for n in r.notes)


def test_two_years_registered_each_reads_its_own(tmp_path, hist, lock):
    """2027 年を登録した後も、2026 年の判断は 2026 年の登録で読む(2026 年の行は変わらない)。"""
    rule27 = {"thr": 1.0, "cap": 10, "payout_adjust": False, "per_race": "all"}
    _write_lock(lock, {"2026": {"manifest_sha256": MSHA, "rule": RULE26}, "2027": {"manifest_sha256": "b" * 64, "rule": rule27}})
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2)])  # パッチ前の 2026 年の行
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "available" and r.races[0].pick.horse_number == 2 and r.rule.thr == 0.9


def _day_at(root: Path, day: dt.date, rows: list[dict], meta_extra: dict, *, settle=()):
    d = root / day.isoformat()
    d.mkdir(parents=True, exist_ok=True)
    cut = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(23, 30), JST)
    (d / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "published.jsonl").write_text("".join(json.dumps(
        {"race_id": r["race_id"], "date": day.isoformat(), "version": "timed-v1", "time_point": "prev", "decision_id": r["decision_id"],
         "status": "PUBLISHED", "published_at": (cut + dt.timedelta(minutes=2)).isoformat(), "valid_until": None,
         "published_before_post": True}) + "\n" for r in rows))
    if settle:
        (d / "settle.jsonl").write_text("".join(json.dumps(s) + "\n" for s in settle))
    meta = {"date": day.isoformat(), "version": "timed-v1", "status": "PUBLISHED", "cutoff": cut.isoformat(),
            "decided_at": (cut + dt.timedelta(minutes=1)).isoformat(), "published_at": (cut + dt.timedelta(minutes=2)).isoformat(),
            "decisions_sha256": _sha(d / "decisions.jsonl"), "published_sha256": _sha(d / "published.jsonl"), **meta_extra}
    (d / "day.json").write_text(json.dumps(meta))
    return d


def test_multi_horse_rule_with_partial_settlement(tmp_path, hist, lock):
    rule27 = {"thr": 0.9, "cap": None, "payout_adjust": True, "per_race": "all"}
    m27 = "b" * 64
    _write_lock(lock, {"2026": {"manifest_sha256": MSHA, "rule": RULE26}, "2027": {"manifest_sha256": m27, "rule": rule27}})
    day = dt.date(2027, 1, 5)
    now = dt.datetime(2027, 1, 5, 18, 0, tzinfo=JST)
    _state(tmp_path, heartbeat=now - dt.timedelta(minutes=2))
    # 期待値 0.45・1.2・1.4・0.96・0.3 → 上限なしの全頭: 2・3・4 番
    row = _new_row("202706010101", P, O, [1.0] * 5, rule27, [2, 3, 4], year=2027, msha=m27, post="2027-01-05T10:00+09:00", day=day)
    _day_at(tmp_path, day, [row], {"predict_year": 2027, "rule": rule27, "manifest_sha256": m27},
            settle=[{"decision_id": row["decision_id"], "horse": 2, "refund": False, "return": 800.0},
                    {"decision_id": row["decision_id"], "horse": 4, "refund": True, "return": 0.0}])
    r = TM.read_timed(day, tmp_path, now, history=hist)
    assert r.status == "available" and r.predict_year == 2027 and r.rule.per_race == "all"
    race = r.races[0]
    assert race.pick is None and race.settlement is None
    assert [(p.horse_number, p.settlement.returned if p.settlement else None, p.settlement.refund if p.settlement else None)
            for p in race.picks] == [(2, 800.0, False), (3, None, None), (4, 0.0, True)]
    assert any("馬をすべて選びます" in n for n in r.notes)


def test_no_adjust_rule_checks_ev_without_rhat(tmp_path, hist, lock):
    rule = {"thr": 0.9, "cap": 20, "payout_adjust": False, "per_race": "top1"}
    _write_lock(lock, {"2026": {"manifest_sha256": MSHA, "rule": rule}})
    _state(tmp_path)
    r_hat = [1.3, 0.5, 2.0, 1.0, 0.7]
    row = _new_row("202606050101", P, O, r_hat, rule, [2])  # 補正なし: 期待値 = p × O(0.45・1.2・1.4・0.96・0.3)
    _day(tmp_path, [row], extra={"predict_year": 2026, "rule": rule})
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].pick.horse_number == 2
    row["ev"] = [a * b * c for a, b, c in zip(P, O, r_hat)]  # r̂ を掛けた期待値は、補正なしの規則では信用しない
    _state(tmp_path)
    _day(tmp_path, [row], extra={"predict_year": 2026, "rule": rule})
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_no_bet_year(tmp_path, hist, lock):
    m27 = "b" * 64
    _write_lock(lock, {"2026": {"manifest_sha256": MSHA, "rule": RULE26}, "2027": {"manifest_sha256": m27, "rule": None}})
    day = dt.date(2027, 1, 5)
    now = dt.datetime(2027, 1, 4, 23, 40, tzinfo=JST)
    _state(tmp_path, heartbeat=now - dt.timedelta(minutes=2))
    d = tmp_path / day.isoformat()
    d.mkdir()
    meta = {"date": day.isoformat(), "version": "timed-v1", "status": "NO_BET_YEAR", "predict_year": 2027, "rule": None,
            "manifest_sha256": m27, "cutoff": "2027-01-04T23:30+09:00", "reasons": ["NO_BET_YEAR:2027"], "races": 0}
    (d / "day.json").write_text(json.dumps(meta))
    r = TM.read_timed(day, tmp_path, now, history=hist)
    assert r.status == "available" and r.day.status == "NO_BET_YEAR" and r.races == [] and r.rule is None
    assert any("買いを出しません" in n for n in r.notes)
    (d / "day.json").write_text(json.dumps({**meta, "status": "PUBLISHED"}))  # 規則 null の年に公開の印は信用しない
    assert TM.read_timed(day, tmp_path, now, history=hist).reason == "invalid_file"


# ---------- Codex レビュー(2026-12-15・パッチ)の指摘 ----------
def _rewrite(d: Path, rows: list[dict] | None = None, pubs: list[dict] | None = None):
    """チェックサムを合わせ直す(ファイルの sha だけでは改ざんを止められない場合の検査)。"""
    if rows is not None:
        (d / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if pubs is not None:
        (d / "published.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pubs))
    meta = json.loads((d / "day.json").read_text())
    meta.update(decisions_sha256=_sha(d / "decisions.jsonl"), published_sha256=_sha(d / "published.jsonl"))
    (d / "day.json").write_text(json.dumps(meta))


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


@pytest.mark.parametrize("bad", ["race_swapped", "pub_race", "pub_date", "dup_race"])
def test_published_mark_must_match_the_row(tmp_path, hist, bad):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2), _race("202606050102", P, O, 2)])
    rows, pubs = _jl(d / "decisions.jsonl"), _jl(d / "published.jsonl")
    if bad == "race_swapped":  # 行のレースだけを書き換えて、元のレースの公開印で表示させる
        rows[0]["race_id"] = "202606050109"
    elif bad == "pub_race":
        pubs[0]["race_id"] = "202606050109"
    elif bad == "pub_date":
        pubs[0]["date"] = "2026-12-20"
    elif bad == "dup_race":
        rows[1] = {**rows[0]}
        rows[1]["decision_id"] = rows[1]["decision_id"][:-1] + "0"
    _rewrite(d, rows, pubs)
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == "invalid_file"


def test_legacy_rows_only_for_2026(tmp_path, hist, lock):
    rule27 = {"thr": 0.9, "cap": None, "payout_adjust": True, "per_race": "all"}
    m27 = "b" * 64
    _write_lock(lock, {"2026": {"manifest_sha256": MSHA, "rule": RULE26}, "2027": {"manifest_sha256": m27, "rule": rule27}})
    day = dt.date(2027, 1, 5)
    now = dt.datetime(2027, 1, 5, 9, 0, tzinfo=JST)
    _state(tmp_path, heartbeat=now - dt.timedelta(minutes=2))
    row = _new_row("202706010101", P, O, [1.0] * 5, rule27, [2, 3, 4], year=2027, msha=m27, post="2027-01-05T10:00+09:00", day=day)
    for k in ("predict_year", "rule", "manifest_sha256"):
        del row[k]  # 3 つとも消せば最初の版に見える
    _day_at(tmp_path, day, [row], {"predict_year": 2027, "rule": rule27, "manifest_sha256": m27})
    assert TM.read_timed(day, tmp_path, now, history=hist).reason == "invalid_file"
    shutil.rmtree(tmp_path / day.isoformat())
    row = _new_row("202706010101", P, O, [1.0] * 5, rule27, [2, 3, 4], year=2027, msha=m27, post="2027-01-05T10:00+09:00", day=day)
    _day_at(tmp_path, day, [row], {"manifest_sha256": m27})  # 日のメタの年・規則の欄の欠け
    assert TM.read_timed(day, tmp_path, now, history=hist).reason == "invalid_file"


@pytest.mark.parametrize("bad", ["year_float", "year_bool", "picks_float", "pick_float", "no_picks", "legacy_with_picks"])
def test_strict_types(tmp_path, hist, bad):
    _state(tmp_path)
    row = _new_row("202606050101", P, O, [1.0] * 5, RULE26, [2])
    if bad == "year_float":
        row["predict_year"] = 2026.0
    elif bad == "year_bool":
        row["predict_year"] = True
    elif bad == "picks_float":
        row["picks"] = [2.0]
    elif bad == "pick_float":
        row["pick"] = 2.0
    elif bad == "no_picks":
        del row["picks"]
    elif bad == "legacy_with_picks":
        row = _race("202606050101", P, O, 2)
        row["picks"] = [2]
    _day(tmp_path, [row], extra={"predict_year": 2026, "rule": RULE26})
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


@pytest.mark.parametrize("bad", ["dup", "negative", "nan_like", "refund_with_return", "refund_not_bool", "horse_str"])
def test_bad_settlement_rows(tmp_path, hist, bad):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    did = _race("202606050101", P, O, 2)["decision_id"]
    s = {"decision_id": did, "horse": 2, "refund": False, "return": 800.0}
    rows = [s]
    if bad == "dup":
        rows = [s, {**s, "return": 0.0}]
    elif bad == "negative":
        rows = [{**s, "return": -100.0}]
    elif bad == "nan_like":
        rows = [{**s, "return": 1e400}]
    elif bad == "refund_with_return":
        rows = [{**s, "refund": True}]
    elif bad == "refund_not_bool":
        rows = [{**s, "refund": 0}]
    elif bad == "horse_str":
        rows = [{**s, "horse": "2"}]
    (d / "settle.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_no_bet_year_shown_from_registry_without_day_file(tmp_path, hist, lock):
    _write_lock(lock, {"2026": {"manifest_sha256": MSHA, "rule": RULE26}, "2027": {"manifest_sha256": "b" * 64, "rule": None}})
    day = dt.date(2027, 1, 5)
    now = dt.datetime(2027, 1, 4, 20, 0, tzinfo=JST)
    _state(tmp_path, heartbeat=now - dt.timedelta(minutes=2))
    r = TM.read_timed(day, tmp_path, now, history=hist)  # 入力が届いていなくても、日のファイルが無くても
    assert r.status == "available" and r.day.status == "NO_BET_YEAR" and r.day.reasons == ["NO_BET_YEAR:2027"]
