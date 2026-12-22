import copy
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
from types import SimpleNamespace

import pytest

from . import evaluate as E
from .contract import publish, sha
from horseracing_eval.baselines import harville_topk

UTC = dt.timezone.utc


@pytest.fixture
def environment(tmp_path, monkeypatch):
    reg = {
        "window": {"from": "2026-11-08", "to": "2027-02-07", "min_eval_days": 24},
        "records_root": "records", "final_receipt": "final/decision.json",
        "bootstrap": {"b": 4000, "seed": 20261108, "alpha": .0125, "unit": "race_day"},
        "capture": {"margin_seconds": 300, "max_clock_skew_seconds": 5},
        "coverage": {"minimum_race_fraction": .8, "unknown_schedule_blocks_adoption": True},
        "arms": {arm: {"model_version": arm, "bundle_sha256": arm[0]*64} for arm in E.ARMS},
        "source_and_artifact_sha256": {"model.bin": "f"*64},
        "guards": {"top_noninferior": {"top2": .0005, "top3": .0005},
            "calibration": {"noninferior_width": .001, "emergency_abs_ece": .05},
            "subgroup_guard": {"critical_subgroups": ["canonical", "nk", "recent_year_only"],
                "non_inferior_margin_winner_nll": .005, "non_inferior_margin_horse_logloss": .001}},
    }
    path = tmp_path/"registration.json"
    publish(path, reg)
    monkeypatch.setattr(E, "ROOT", tmp_path)
    monkeypatch.setattr(E, "load_registration", lambda _path: copy.deepcopy(reg))
    monkeypatch.setattr(E, "stages", lambda _reg: {name: SimpleNamespace(lambda2=1., lambda3=1.) for name in ("preweight", "full")})
    monkeypatch.setattr(E, "utc_now", lambda: dt.datetime(2027, 2, 8, 0, tzinfo=UTC))
    return reg, path, tmp_path/"records"


def pair_for(day, index=1, candidate_win=None):
    rid = f"20270101{index:04d}"
    horses = [("a", 1), ("nk:b", 2), ("c", 3), ("nk:d", 4)]
    outputs = {}
    for arm, win in (("control", [.4, .3, .2, .1]), ("candidate", candidate_win or [.5, .25, .15, .1])):
        p2, p3 = harville_topk(win)
        outputs[arm] = [{"horse_id": horse, "horse_number": number, "p_win": win[i],
            "p_top2": p2[i], "p_top3": p3[i]} for i, (horse, number) in enumerate(horses)]
    ready = dt.datetime.combine(day, dt.time(0, 0), tzinfo=UTC)
    return {"recipe": "forecast_adoption_pair_v1", "race_id": rid, "day": str(day),
        "started_field": [{"horse_id": horse, "horse_number": number} for horse, number in horses],
        "stage_discount": {regime: {"lambda2": 1., "lambda3": 1.} for regime in ("preweight", "full")},
        "forecast_ready_at": ready.isoformat(),
        "regimes": {regime: {"input_sha256": "a"*64, "arms": {arm: {"model_version": arm,
            "bundle_sha256": arm[0]*64, "input_sha256": "a"*64, "rows": copy.deepcopy(outputs[arm])}
            for arm in E.ARMS}} for regime in ("preweight", "full")}}


def sealed_pair(directory, reg, registration_path, pair, *, seconds=4):
    directory.mkdir(parents=True, exist_ok=True)
    rid = pair["race_id"]
    pair = copy.deepcopy(pair)
    binding = json.dumps(reg["source_and_artifact_sha256"], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    pair["source_binding_sha256"] = hashlib.sha256(binding).hexdigest()
    pair["registration_sha256"] = sha(registration_path)
    for name in ("first-snapshot.json", "fresh-snapshot.json"):
        publish(directory/name, {"metadata_only": True})
        pair[name.removesuffix(".json").replace("-", "_")+"_sha256"] = sha(directory/name)
    for regime in ("preweight", "full"):
        for name in ("input", "history"):
            file = f"{name}-{regime}.bin"
            (directory/file).write_bytes(b"immutable synthetic input")
            pair["regimes"][regime][name+"_file"] = file
            pair["regimes"][regime][name+"_sha256"] = sha(directory/file)
        for arm in E.ARMS:
            pair["regimes"][regime]["arms"][arm]["input_sha256"] = pair["regimes"][regime]["input_sha256"]
    pair_path = directory/f"pair-{rid}.json"
    publish(pair_path, pair)
    time = E.aware(pair["forecast_ready_at"])
    common = {"registration_sha256": sha(registration_path), "race_id": rid, "day": pair["day"],
        "post_time": (time+dt.timedelta(hours=1)).isoformat()}
    status = {**common, "pair_sha256": sha(pair_path), "ready_at": time.isoformat(),
        "pair_completed_at": (time+dt.timedelta(seconds=1)).isoformat(), "eligible_before_completion": True}
    status_path = directory/f"pair-status-{rid}.json"
    publish(status_path, status)
    completion = {**common, "pair_file": pair_path.name, "pair_sha256": sha(pair_path),
        "status_file": status_path.name, "status_sha256": sha(status_path),
        "completed_at": (time+dt.timedelta(seconds=2)).isoformat(), "eligible": True}
    completion_path = directory/f"completion-{rid}.json"
    publish(completion_path, completion)
    seal = {**common, "completion_file": completion_path.name, "completion_sha256": sha(completion_path),
        "completed_at": (time+dt.timedelta(seconds=seconds)).isoformat(), "eligible": True, "reasons": []}
    seal_path = directory/f"seal-{rid}.json"
    publish(seal_path, seal)
    publish(directory/"report.json", {"status": "CAPTURED", "registration_sha256": sha(registration_path),
        "seal_receipts": {rid: {"file": seal_path.name, "sha256": sha(seal_path),
            "completed_at": (time+dt.timedelta(seconds=seconds+1)).isoformat()}}})
    return pair


def evidence_for(records, *, partial=False, changed=False, dead_heat=False):
    races, entries, results = [], [], []
    for rid, record in records.items():
        pair = record["pair"]
        races.append({"race_id": rid, "race_date": pair["day"], "post_time": record["post_time"],
            "race_status": "finished", "n_started": 4, "n_result_rows": 4})
        for i, horse in enumerate(pair["started_field"]):
            entries.append({"race_id": rid, "horse_id": horse["horse_id"], "horse_number": horse["horse_number"],
                "entry_status": "cancelled" if changed and i == 0 else "started"})
            if not partial or i != 0:
                results.append({"race_id": rid, "horse_id": horse["horse_id"], "result_status": "finished",
                    "finish_order": 1 if dead_heat and i < 2 else i+1})
    return {"planned_races": races, "current_races": races, "entries": entries, "results": results,
        "calendar_pending_race_ids": [], "captured_race_fraction": 1., "labels_read": True}


def many_pairs(environment, count=24):
    reg, registration, records_dir = environment
    for index in range(count):
        day = dt.date(2027, 1, 1)+dt.timedelta(days=index)
        sealed_pair(records_dir/f"run-{index:02d}", reg, registration, pair_for(day, index+1))
    return E.load_pairs(reg, records_dir, sha(registration))[0]


def provide_evidence(monkeypatch, evidence):
    def fetch(*args, **kwargs):
        if evidence["labels_read"]:
            kwargs["before_labels"](evidence)
        return evidence
    monkeypatch.setattr(E, "fetch_evidence", fetch)


def test_before_window_reads_neither_records_nor_result_database(environment, monkeypatch):
    reg, registration, records_dir = environment
    monkeypatch.setattr(E, "utc_now", lambda: dt.datetime(2026, 11, 7, tzinfo=UTC))
    monkeypatch.setattr(E, "load_pairs", lambda *args: pytest.fail("read records before end"))
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("connected to result DB"))
    result = E.evaluate(registration, records_dir, None)
    assert result["status"] == "WAITING_FOR_WINDOW"
    assert result["labels_read"] is False
    assert not (E.ROOT/reg["final_receipt"]).exists()


def test_earliest_eligible_durable_pair_wins_not_later_predictions(environment):
    reg, registration, records_dir = environment
    pair = pair_for(dt.date(2027, 1, 1))
    sealed_pair(records_dir/"early", reg, registration, pair, seconds=3)
    sealed_pair(records_dir/"late", reg, registration, pair_for(dt.date(2027, 1, 1), candidate_win=[.7, .1, .1, .1]), seconds=8)
    selected, coverage = E.load_pairs(reg, records_dir, sha(registration))
    assert len(selected) == 1 and coverage["capture_attempts"] == 2
    assert "early" in selected[pair["race_id"]]["seal_path"]


def test_capture_file_tampering_fails_closed(environment):
    reg, registration, records_dir = environment
    pair = pair_for(dt.date(2027, 1, 1))
    sealed_pair(records_dir/"one", reg, registration, pair)
    (records_dir/"one"/f"pair-{pair['race_id']}.json").write_text("{}")
    with pytest.raises(ValueError, match="hash_changed"):
        E.load_pairs(reg, records_dir, sha(registration))


def test_partial_prediction_field_is_not_intersected():
    pair = pair_for(dt.date(2027, 1, 1))
    rows = pair["regimes"]["preweight"]["arms"]["control"]["rows"]
    with pytest.raises(ValueError, match="partial"):
        E.validate_heads(rows[:-1], [horse["horse_id"] for horse in pair["started_field"]])


def test_started_field_change_excludes_without_renormalization_and_partial_results_stay_pending(environment):
    records = many_pairs(environment, count=1)
    frame, states = E.build_frames(records, evidence_for(records, changed=True))
    assert frame.empty
    assert states[0]["state"] == "EXCLUDED" and states[0]["reason"] == "started_field_changed"
    frame, states = E.build_frames(records, evidence_for(records, partial=True))
    assert frame.empty and states[0]["state"] == "PENDING"


def test_dead_heat_uses_existing_population_rules(environment):
    records = many_pairs(environment, count=1)
    frame, states = E.build_frames(records, evidence_for(records, dead_heat=True))
    assert not frame.empty and not states[0]["eligible"]
    assert states[0]["complete_results"] is True


def test_pending_window_does_not_calculate_or_expose_statistics(environment, monkeypatch):
    reg, registration, records_dir = environment
    records = many_pairs(environment)
    evidence = evidence_for(records)
    evidence["results"] = []
    evidence["labels_read"] = False
    evidence["calendar_pending_race_ids"] = ["uncaptured-pending-race"]
    provide_evidence(monkeypatch, evidence)
    monkeypatch.setattr(E, "statistics", lambda *args: pytest.fail("looked at performance while pending"))
    result = E.evaluate(registration, records_dir, None)
    assert result["status"] == "WAITING_RESULTS" and result["statistics"] is None
    assert not (E.ROOT/reg["final_receipt"]).exists()


def test_low_capture_coverage_seals_a_single_no_statistics_final(environment, monkeypatch):
    reg, registration, records_dir = environment
    records = many_pairs(environment, count=2)
    evidence = evidence_for(records)
    evidence["results"] = []
    evidence["labels_read"] = False
    provide_evidence(monkeypatch, evidence)
    monkeypatch.setattr(E, "statistics", lambda *args: pytest.fail("scored fewer than 24 days"))
    first = E.evaluate(registration, records_dir, None)
    assert first["status"] == "INSUFFICIENT_COVERAGE"
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("reread after fixed FINAL"))
    assert E.evaluate(registration, records_dir, E.ROOT/"copy.json") == first


def test_twenty_four_sparse_capture_days_do_not_pass_race_fraction(environment, monkeypatch):
    reg, registration, records_dir = environment
    records = many_pairs(environment)
    evidence = evidence_for(records)
    evidence["captured_race_fraction"] = .1
    evidence["results"] = []
    evidence["labels_read"] = False
    provide_evidence(monkeypatch, evidence)
    result = E.evaluate(registration, records_dir, None)
    assert result["status"] == "INSUFFICIENT_COVERAGE" and result["statistics"] is None


def test_actual_evaluated_days_are_required_not_capture_days(environment, monkeypatch):
    reg, registration, records_dir = environment
    records = many_pairs(environment)
    evidence = evidence_for(records, dead_heat=True)
    provide_evidence(monkeypatch, evidence)
    result = E.evaluate(registration, records_dir, None)
    assert result["status"] == "INSUFFICIENT_COVERAGE"
    assert result["coverage"]["actual_evaluated_days"] == 0
    assert result["statistics"] is None


def test_fixed_final_replays_without_new_labels_even_if_output_copy_failed(environment, monkeypatch):
    reg, registration, records_dir = environment
    records = many_pairs(environment)
    evidence = evidence_for(records)
    provide_evidence(monkeypatch, evidence)
    destination = E.ROOT/"copy.json"
    destination.write_text('{"different": true}')
    with pytest.raises(FileExistsError):
        E.evaluate(registration, records_dir, destination)
    authoritative = json.loads((E.ROOT/reg["final_receipt"]).read_text())
    assert authoritative["can_adopt"] is False
    assert authoritative["statistics"]["primary_paired_interval"]["ci_high"] < 0
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("queried labels after FINAL"))
    monkeypatch.setattr(E, "statistics", lambda *args: pytest.fail("recalculated after FINAL"))
    assert E.evaluate(registration, records_dir, None) == authoritative


def test_subgroups_use_horse_ids_and_race_year_not_winner_identity(environment):
    reg, _registration, _records_dir = environment
    records = many_pairs(environment)
    frame, _ = E.build_frames(records, evidence_for(records))
    primary = frame.loc[frame.regime.eq("preweight")]
    report = E.subgroup_guards(primary, reg)
    assert report["cases"]["canonical"]["interval"]["n_observations"] == 48
    assert report["cases"]["nk"]["interval"]["n_observations"] == 48
    assert report["cases"]["recent_year_only"]["interval"]["n_observations"] == 24
    assert report["cases"]["recent_year_only"]["target_year"] == 2027


def test_missing_recent_year_subgroup_is_not_a_pass(environment):
    reg, _registration, _records_dir = environment
    records = many_pairs(environment, count=2)
    frame, _ = E.build_frames(records, evidence_for(records))
    frame["race_date"] = frame.race_date.map(lambda value: value.replace(year=2026))
    report = E.subgroup_guards(frame.loc[frame.regime.eq("preweight")], reg)
    assert report["cases"]["recent_year_only"]["status"] == "INCONCLUSIVE_LOW_PRECISION"
    assert report["passed"] is False


def test_calibration_emergency_boundary_is_strict(environment, monkeypatch):
    reg, _registration, _records_dir = environment
    records = many_pairs(environment, count=2)
    frame, _ = E.build_frames(records, evidence_for(records))
    original = E.arm_metrics

    def at_boundary(selected):
        result = original(selected)
        result["mean_ece"] = .05
        return result

    monkeypatch.setattr(E, "arm_metrics", at_boundary)
    result = E.statistics(frame, reg)
    assert result["quality_guards"]["calibration_noninferior"] is True
    assert result["quality_guards"]["calibration_not_emergency"] is False
    assert result["confirmation_passed"] is False


def test_stop_marker_blocks_adoption_without_result_access(environment, monkeypatch):
    reg, registration, records_dir = environment
    publish(registration.parent/"active-control-stop.json", {"reason": "active_control_changed"})
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("read results after stop"))
    result = E.evaluate(registration, records_dir, None)
    assert result["status"] == "STOPPED_ACTIVE_CHANGE" and result["can_adopt"] is False


def test_empty_result_calendar_is_not_proof_of_complete_results(environment):
    reg, _registration, _records_dir = environment
    assert E.calendar_pending([{"race_id": "r", "race_status": None, "n_started": 0, "n_result_rows": 0}], reg) == ["r"]


def test_interrupted_statistics_cannot_trigger_a_second_result_read(environment, monkeypatch):
    reg, registration, records_dir = environment
    records = many_pairs(environment)
    evidence = evidence_for(records)
    provide_evidence(monkeypatch, evidence)
    monkeypatch.setattr(E, "statistics", lambda *args: (_ for _ in ()).throw(RuntimeError("interrupted after snapshot")))
    with pytest.raises(RuntimeError, match="interrupted after snapshot"):
        E.evaluate(registration, records_dir, None)
    assert (E.ROOT/"final/evidence.json").exists()
    assert (E.ROOT/"final/final-attempt.json").exists()
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("new outcome snapshot after final attempt"))
    with pytest.raises(RuntimeError, match="requires_review"):
        E.evaluate(registration, records_dir, None)


def test_dependency_stop_stays_terminal_without_result_access(environment, monkeypatch):
    _reg, registration, records_dir = environment
    publish(registration.parent/"dependency-stop.json", {"reason": "dependency_changed"})
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("read results after dependency stop"))
    result = E.evaluate(registration, records_dir, None)
    assert result["status"] == "STOPPED_FROZEN_DEPENDENCY_CHANGE"
    assert result["statistics"] is None and result["can_adopt"] is False


def test_seal_itself_must_have_been_durable_before_deadline(environment):
    reg, registration, records_dir = environment
    pair = pair_for(dt.date(2027, 1, 1))
    directory = records_dir/"one"
    sealed_pair(directory, reg, registration, pair)
    report = json.loads((directory/"report.json").read_text())
    report["seal_receipts"][pair["race_id"]]["completed_at"] = (
        E.aware(pair["forecast_ready_at"])+dt.timedelta(seconds=3300)).isoformat()
    (directory/"report.json").write_text(json.dumps(report))
    selected, coverage = E.load_pairs(reg, records_dir, sha(registration))
    assert not selected
    assert coverage["capture_exclusion_reasons"]["seal_itself_preserved_after_deadline"] == 1


def test_parallel_final_calls_share_one_result_snapshot(environment, monkeypatch):
    _reg, registration, records_dir = environment
    records = many_pairs(environment)
    evidence = evidence_for(records)
    calls = []

    def fetch(*args, **kwargs):
        calls.append(True)
        kwargs["before_labels"](evidence)
        return evidence

    monkeypatch.setattr(E, "fetch_evidence", fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(E.evaluate, registration, records_dir, None) for _ in range(2)]
        results = [future.result() for future in futures]
    assert len(calls) == 1
    assert results[0] == results[1]


def test_ambiguous_result_query_failure_does_not_retry_outcome_read(environment, monkeypatch):
    _reg, registration, records_dir = environment
    many_pairs(environment)

    def failed_query(*args, **kwargs):
        kwargs["before_labels"]({"opening": {"read_only": "on"}})
        raise OSError("connection lost after query may have started")

    monkeypatch.setattr(E, "fetch_evidence", failed_query)
    with pytest.raises(OSError):
        E.evaluate(registration, records_dir, None)
    monkeypatch.setattr(E, "fetch_evidence", lambda *args, **kwargs: pytest.fail("retried ambiguous query"))
    with pytest.raises(RuntimeError, match="requires_review"):
        E.evaluate(registration, records_dir, None)
