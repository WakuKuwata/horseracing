from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/highhit_forward_evaluation_20261107/run.py"
SPEC = importlib.util.spec_from_file_location("highhit_forward_evaluation", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
UTC = dt.timezone.utc


def moment(minute=50):
    return dt.datetime(2026, 11, 7, 6, minute, tzinfo=UTC)


def forecasts(two_races=True):
    rows, targets = [], []
    for index in range(2 if two_races else 1):
        rid = f"20260805011{index+1}"
        target = {"race_id": rid, "race_date": "2026-11-07", "saved_post": moment(45).isoformat(),
                  "registered_at": moment(29).isoformat(), "forecast_ready": moment(26).isoformat(),
                  "decision_at": moment(26).isoformat(), "admitted": index == 0,
                  "admission_reasons": [] if index == 0 else ["win_price_not_fresh"], "n": 6}
        targets.append(target)
        for number, p in enumerate([.4, .3, .2, .04, .03, .03], 1):
            rows.append({**target, "horse_id": str(number), "horse_number": number,
                         "p_win": p, "p_top2": p*2, "p_top3": [.9, .8, .7, .2, .2, .2][number-1],
                         "p_place": p*2, "saved_win_odds": [3., 4., 6., 30., 40., 40.][number-1],
                         "saved_place_low": 2., "saved_place_high": 3.})
    return pd.DataFrame(rows), targets


def evidence_for(frame):
    records = []
    for rid, group in frame.groupby("race_id"):
        records.append({"race_id": rid, "post_guard_passed": True, "post_guard_reason": None,
                        "current_race": {"race_id": rid, "race_date": "2026-11-07", "post_time": moment(45)},
                        "entries": [{"race_id": rid, "horse_id": row.horse_id, "horse_number": row.horse_number,
                                     "entry_status": "started", "odds": row.saved_win_odds} for row in group.itertuples()],
                        "results": [{"race_id": rid, "horse_id": str(number), "finish_order": number,
                                     "result_status": "finished"} for number in range(1, 7)],
                        "win_payouts": [{"horse_number": 1, "payout_yen": 300}],
                        "place_payouts": [{"selection": [1], "odds": "1.5"}, {"selection": [2], "odds": "1.8"}]})
    return {"records": records}


class Cursor:
    def __init__(self, one=None, rows=()):
        self.one, self.rows = one, rows

    def fetchone(self):
        return self.one

    def fetchall(self):
        return self.rows


class Connection:
    def __init__(self, evidence, clock=moment(50), current_post=None):
        self.records = {row["race_id"]: row for row in evidence["records"]}
        self.clock, self.current_post, self.statements = clock, current_post, []
        self.rolled_back, self.closed = False, False

    def execute(self, sql, parameters):
        self.statements.append(sql)
        if sql.startswith("SET TRANSACTION"):
            return Cursor()
        if sql == m.SQL_CLOCK:
            return Cursor(one={"snapshot_begin": self.clock, "db_wall": self.clock,
                               "read_only": "on", "isolation": "repeatable read"})
        record = self.records[parameters["rid"]]
        if sql == m.SQL_RACE:
            race = copy.deepcopy(record["current_race"])
            if self.current_post is not None:
                race["post_time"] = self.current_post
            return Cursor(one=race)
        for statement, key in ((m.SQL_ENTRIES, "entries"), (m.SQL_RESULTS, "results"),
                               (m.SQL_WIN, "win_payouts"), (m.SQL_PLACE, "place_payouts")):
            if sql == statement:
                return Cursor(rows=record[key])
        raise AssertionError(sql)

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def test_before_either_post_no_result_or_payout_query_is_issued():
    frame, targets = forecasts()
    evidence = evidence_for(frame)
    for clock, current_post in ((moment(44), None), (moment(44), moment(40)), (moment(50), moment(20)),
                                (moment(50), dt.datetime(2026, 11, 7, 7, 0, tzinfo=UTC))):
        connection = Connection(evidence, clock, current_post)
        captured = m.fetch_evidence(targets, connector=lambda _: connection, clock_fn=lambda: clock)
        assert all(not row["results_queried"] and not row["payouts_queried"] for row in captured["records"])
        assert not any(sql in connection.statements for sql in (m.SQL_RESULTS, m.SQL_WIN, m.SQL_PLACE))
        assert connection.rolled_back and connection.closed


def test_after_post_results_for_forecasts_but_payouts_only_for_admitted():
    frame, targets = forecasts()
    connection = Connection(evidence_for(frame))
    result = m.fetch_evidence(targets, connector=lambda _: connection, clock_fn=lambda: moment(50))
    assert all(row["results_queried"] for row in result["records"])
    assert [row["payouts_queried"] for row in result["records"]] == [True, False]
    assert connection.statements.count(m.SQL_WIN) == connection.statements.count(m.SQL_PLACE) == 1


def test_clock_skew_aborts_before_any_outcome_values():
    frame, targets = forecasts()
    connection = Connection(evidence_for(frame), moment(40))
    with pytest.raises(ValueError, match="clock_proof_failed"):
        m.fetch_evidence(targets, connector=lambda _: connection, clock_fn=lambda: moment(50))
    assert m.SQL_RESULTS not in connection.statements


def test_fixed_eighteen_selection_is_inclusive_and_outcome_independent():
    frame, _ = forecasts()
    first = m.select_bets(frame)
    assert len(list(m.selectors())) == 18
    assert not first.race_id.eq("202608050112").any()
    assert first.loc[first.policy.eq("win_ge_040__ev_ge_120"), "horse_number"].tolist() == [1]
    frame["y_win"], frame["y_place"], frame["win_return_yen"] = 0, 1, 99999
    second = m.select_bets(frame)
    assert first[["policy", *m.KEYS]].equals(second[["policy", *m.KEYS]])


@pytest.mark.parametrize("fault", ["missing_result", "missing_win", "missing_place", "wrong_payout_set", "invalid_amount"])
def test_incomplete_results_or_payouts_stay_pending_not_losses(fault):
    frame, _ = forecasts(False)
    evidence = evidence_for(frame)
    row = evidence["records"][0]
    if fault == "missing_result":
        row["results"] = row["results"][:-1]
    elif fault == "missing_win":
        row["win_payouts"] = []
    elif fault == "missing_place":
        row["place_payouts"] = []
    elif fault == "wrong_payout_set":
        row["place_payouts"][0]["selection"] = [6]
    else:
        row["place_payouts"][0]["odds"] = "1.001"
    selected = m.select_bets(frame)
    summary, _, bets, _ = m.evaluate(frame, selected, evidence, b=20)
    assert len(summary["policies"]) == 18
    ticket = "win" if fault == "missing_win" else "place"
    affected = bets if fault == "missing_result" else bets.loc[bets.ticket.eq(ticket)]
    assert affected.settlement_state.eq("pending").all()
    assert affected.hit.isna().all() and affected.return_yen.isna().all()


@pytest.mark.parametrize("fault", ["tie", "cancelled", "unknown_result"])
def test_identity_changes_and_ties_are_excluded(fault):
    frame, _ = forecasts(False)
    evidence = evidence_for(frame)
    row = evidence["records"][0]
    if fault == "tie":
        row["results"][1]["finish_order"] = 1
    elif fault == "cancelled":
        row["entries"][0]["entry_status"] = "cancelled"
    else:
        row["results"].append({"horse_id": "unexpected", "finish_order": 7, "result_status": "finished"})
    _, _, bets, _ = m.evaluate(frame, m.select_bets(frame), evidence, b=20)
    assert bets.settlement_state.eq("excluded").all()
    assert bets.hit.isna().all() and bets.return_yen.isna().all()


def test_single_day_official_accounting_and_calibration_cohorts():
    frame, _ = forecasts()
    summary, _, bets, _ = m.evaluate(frame, m.select_bets(frame), evidence_for(frame), b=20)
    assert summary["quality"]["forecast_only"]["races"] == 2
    assert summary["quality"]["both_official"]["races"] == 1
    assert all(row["intervals"] is None for row in summary["policies"])
    assert summary["single_day_diagnostic"] and not summary["can_adopt"]
    cell = next(row for row in summary["policies"] if row["policy"] == "win_ge_040__ev_ge_100")
    assert cell["n"] == 1 and cell["hits"] == 1 and cell["roi"] == 3
    assert cell["race_coverage"] == .5
    assert not any(row["meets_monitoring_targets"] for row in summary["decisions"])
    assert bets.settlement_state.eq("settled").all()


def test_two_days_have_registered_bootstrap_but_zero_investment_is_null():
    frame, _ = forecasts(False)
    later = frame.copy()
    later["race_id"], later["race_date"] = "202608050211", "2026-11-08"
    joined = pd.concat([frame, later], ignore_index=True)
    evidence = evidence_for(joined)
    for record in evidence["records"]:
        record["current_race"]["race_date"] = joined.loc[joined.race_id.eq(record["race_id"]), "race_date"].iloc[0]
    summary, _, _, _ = m.evaluate(joined, m.select_bets(joined), evidence, b=40)
    assert not summary["single_day_diagnostic"]
    assert all(row["intervals"] is not None for row in summary["policies"])
    joined["saved_win_odds"], joined["saved_place_low"] = 1., 1.
    summary, _, bets, _ = m.evaluate(joined, m.select_bets(joined), evidence, b=40)
    assert bets.empty
    assert all(row["intervals"]["roi"]["ci"] is None for row in summary["policies"])


def make_capture(tmp_path, monkeypatch, admission=True, audit_pass=True):
    capture = tmp_path/"capture"
    audit_dir = tmp_path/"audit"
    capture.mkdir()
    audit_dir.mkdir()
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "AUDIT", audit_dir/"audit.json")
    frame, targets = forecasts(False)
    target = targets[0]
    rid = target["race_id"]
    prediction = {"race_id": rid, "race_date": target["race_date"], "regime": "preweight", "new_fits": 0,
                  "computed_at": moment(26).isoformat(), "stage_discount": {"fit_through": "2025-12-28"},
                  "rows": frame[["horse_id", "horse_number", "p_win", "p_top2", "p_top3", "p_place"]].to_dict("records")}
    quotes = [{"horse_id": row.horse_id, "horse_number": row.horse_number, "entry_status": "started",
               "odds": row.saved_win_odds, "place_odds_low": 2., "place_odds_high": 3.} for row in frame.itertuples()]
    race = {"race_id": rid, "race_date": "2026-11-07", "post_time": moment(45).isoformat(),
            "win_odds_observed_at": moment(20).isoformat(), "place_odds_observed_at": moment(20).isoformat()}

    def write(name, value):
        (capture/name).write_text(json.dumps(value))

    write(f"prediction-{rid}.json", prediction)
    write("predictions.json", {"predictions": [prediction]})
    write("first-snapshot.json", {"targets": [{"race": race, "entries": quotes}]})
    write("second-snapshot.json", {"records": [{"race_id": rid, "race": race, "entries": quotes}]})
    decision = {"all_material_known_at_decision": True, "reasons": [], "decision_at": moment(26).isoformat(),
                "prediction_sha256": m.base.sha(capture/f"prediction-{rid}.json"),
                "quote_snapshot_sha256": m.base.sha(capture/"second-snapshot.json")}
    write(f"decision-{rid}.json", decision)
    write(f"decision-status-{rid}.json", {"decision_durable_receipt": {"sha256": m.base.sha(capture/f"decision-{rid}.json")}})
    write(f"admission-completion-{rid}.json", {"eligible": admission, "reasons": [], "status_completed_at": moment(26).isoformat(),
                                             "status_durable_receipt": {"sha256": m.base.sha(capture/f"decision-status-{rid}.json")}})
    write("report.json", {"status": "CAPTURED", "recipe": m.C.RECIPE, "results_values_read": False, "payout_values_read": False, "candidate_races": 1})
    write("ready.json", {"forecast_ready": moment(26).isoformat(),
                         "prediction_file": {"completed_at": moment(26).isoformat(), "sha256": m.base.sha(capture/"predictions.json")},
                         "raw_input_snapshot": m.base.sha(capture/"first-snapshot.json")})
    write("files-sha256.json", {p.name: m.base.sha(p) for p in capture.iterdir()})
    capture_paths = list(capture.iterdir())
    registration = {"policy_count": 18, "results_values_read": False, "payout_values_read": False,
                    "registered_at_utc": moment(29).isoformat(), "initial_eligible_race_ids": [rid],
                    "initial_saved_post_time": {rid: moment(45).isoformat()},
                    "inputs_and_source_sha256": {str(path): m.base.sha(path) for path in capture_paths}}
    registration_path = tmp_path/"registration.json"
    registration_path.write_text(json.dumps(registration))
    audit_protocol = audit_dir/"protocol-retry01.json"
    audit_protocol.write_text(json.dumps({"inputs_and_source_sha256": registration["inputs_and_source_sha256"]}))
    m.AUDIT.write_text(json.dumps({"status": "PASS" if audit_pass else "FAIL", "pre_post_bindings_equal": True,
                                   "capture_root": "capture", "protocol_path": "audit/protocol-retry01.json",
                                   "protocol_sha256": m.base.sha(audit_protocol), "capture_report_sha256": m.base.sha(capture/"report.json"),
                                   "capture_files_manifest_sha256": m.base.sha(capture/"files-sha256.json"), "admitted_race_ids": [rid]}))
    paths = [PATH, m.CONTRACT, m.BASE_METRICS, registration_path, capture/"files-sha256.json", m.AUDIT, audit_protocol]
    protocol = {"bootstrap": m.BOOTSTRAP, "inputs_and_source_sha256": {str(path): m.base.sha(path) for path in paths}}
    return registration_path, capture, protocol


def test_capture_requires_verified_durable_registration_and_independent_audit(tmp_path, monkeypatch):
    registration, capture, protocol = make_capture(tmp_path, monkeypatch)
    frame, targets, _ = m.verified_capture(registration, capture, protocol)
    assert len(frame) == 6 and len(targets) == 1 and frame.admitted.all()


def test_capture_member_mutation_is_detected_even_when_manifest_did_not_change(tmp_path, monkeypatch):
    registration, capture, protocol = make_capture(tmp_path, monkeypatch)
    m.verified_capture(registration, capture, protocol)
    prediction = capture/"prediction-202608050111.json"
    prediction.write_text(prediction.read_text()+" ")
    with pytest.raises(ValueError, match="frozen_binding_changed") as error:
        m.verified_capture(registration, capture, protocol)
    assert str(error.value).endswith(str(prediction))


@pytest.mark.parametrize("fault", ["admission", "audit"])
def test_missing_admission_or_audit_never_reaches_database(tmp_path, monkeypatch, fault):
    registration, capture, protocol = make_capture(tmp_path, monkeypatch, admission=fault != "admission", audit_pass=fault != "audit")
    with pytest.raises(ValueError):
        m.verified_capture(registration, capture, protocol)


def test_registration_must_precede_saved_post():
    with pytest.raises(ValueError, match="registration_not_before"):
        m.check_registration_time(moment(45), moment(45))
    m.check_registration_time(moment(29), moment(45))


def test_parquet_pending_values_roundtrip_and_durable_body_receipt(tmp_path):
    frame, _ = forecasts(False)
    evidence = evidence_for(frame)
    evidence["records"][0]["win_payouts"] = []
    _, _, bets, _ = m.evaluate(frame, m.select_bets(frame), evidence, b=20)
    path = tmp_path/"bets.parquet"
    m.publish_frame(path, bets)
    readback = pd.read_parquet(path)
    assert readback.loc[readback.ticket.eq("win"), "return_yen"].isna().all()
    receipt = m.publish(tmp_path/"receipt.json", {"body_sha256": m.base.sha(path), "pending_not_loss": True})
    assert receipt["sha256"] == m.base.sha(tmp_path/"receipt.json")
    assert np.isfinite(readback.loc[readback.ticket.eq("place"), "return_yen"]).all()
