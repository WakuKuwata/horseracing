"""New boundary tests only; no DB, native prediction, fitting or real inputs."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("today_db_preliminary_subject", Path(__file__).with_name("run.py"))
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def material(monkeypatch):
    forecasts = pd.DataFrame({"race_id": ["202601010101"] * 5, "race_date": ["2026-11-08"] * 5,
        "horse_id": [f"synthetic-{i}" for i in range(5)], "horse_number": list(range(1, 6)), "n": 5,
        "p_win": [.4, .2, .15, .15, .1], "p_top2": [.7, .5, .4, .3, .1],
        "p_top3": [.9, .7, .6, .5, .3], "p_place": [.7, .5, .4, .3, .1],
        "saved_win_odds": [3., 4., 6., 8., 10.], "saved_place_low": [2.] * 5,
        "saved_place_high": [3.] * 5, "admitted": True})
    selected = subject.select_bets(forecasts)
    policies = [{"policy": name, "ticket": ticket, "probability_threshold": p, "saved_EV_threshold": ev,
        "stake_yen_per_horse": 100, "inclusive": True, "horse_rank_or_count_cap": None}
        for name, ticket, p, ev in subject.selectors()]
    registration = {"policies": policies, "initial_eligible_race_ids": ["202601010101"],
                    "registered_at_utc": "2026-11-08T00:29:12+00:00"}
    sealed_forecasts = [{**row, "captured_admitted": row["admitted"]} for row in forecasts.to_dict("records")]
    sealed = [{**row, "saved_selection_EV": row["selection_ev"],
               "saved_odds": row["saved_win_odds" if row["ticket"] == "win" else "saved_place_low"]}
              for row in selected.to_dict("records")]
    receipt = {"registration_sha256": subject.REGISTRATION.name, "capture_manifest_sha256": "files-sha256.json",
        "forecasts_sha256": "forecasts-before-outcomes.json", "selection_sha256": "selection-before-outcomes.json",
        "source_sha256": subject.PRESEAL_SOURCE.name, "today_results_values_read": False,
        "today_payout_values_read": False, "DB_calls": 0, "fit_calls": 0, "ROI_scores": 0,
        "eligible_races": 1, "completed_at_utc": "2026-11-08T00:32:30+00:00",
        "policy_selection_counts": {name: int(selected.policy.eq(name).sum()) for name, _, _, _ in subject.selectors()}}
    inputs = {subject.REGISTRATION: registration, subject.PRESEALED/"forecasts-before-outcomes.json": sealed_forecasts,
              subject.PRESEALED/"selection-before-outcomes.json": sealed,
              subject.PRESEALED/"selection-receipt.json": receipt}
    bound = {p.resolve() for p in inputs} | {subject.PRESEAL_SOURCE.resolve()}
    monkeypatch.setattr(subject, "read", lambda path: inputs[Path(path)])
    monkeypatch.setattr(subject, "verify_bindings", lambda value: bound)
    monkeypatch.setattr(subject.base, "sha", lambda path: Path(path).name)
    targets = [{"race_id": "202601010101", "saved_post": "2026-11-08T00:45:00+00:00", "admitted": True}]
    return forecasts, selected, targets, inputs


def test_original_seal_keys_values_and_completion_time(monkeypatch):
    forecasts, selected, targets, inputs = material(monkeypatch)
    result = subject.verify_presealed_selection(subject.REGISTRATION, subject.CAPTURE, {}, forecasts, selected, targets)
    assert result["original_selection_completed_at_utc"] == "2026-11-08T00:32:30+00:00"
    assert result["current_reproduction_is_not_original_forward_seal"] is True
    inputs[subject.PRESEALED/"selection-before-outcomes.json"][0]["p"] += .01
    with pytest.raises(ValueError, match="presealed_selected_value_differs"):
        subject.verify_presealed_selection(subject.REGISTRATION, subject.CAPTURE, {}, forecasts, selected, targets)
    inputs[subject.PRESEALED/"selection-receipt.json"]["completed_at_utc"] = "2026-11-08T00:45:00+00:00"
    with pytest.raises(ValueError, match="not_saved_before"):
        subject.verify_presealed_selection(subject.REGISTRATION, subject.CAPTURE, {}, forecasts, selected, targets)


def test_ENV_required_before_any_connector_and_safe_error(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    calls = []
    def connector(*args, **kwargs):
        calls.append(1)
        raise AssertionError("must not connect")
    with pytest.raises(ValueError, match="database_url_environment_required"):
        subject.fetch_evidence([], connector=connector)
    assert calls == []
    try:
        raise RuntimeError("synthetic_private_message_never_save")
    except RuntimeError as error:
        safe = subject.safe_error(error)
    assert "synthetic_private_message_never_save" not in str(safe)
    assert all(set(frame) == {"file", "line", "function"} for frame in safe["traceback_frames_only"])


def test_unknown_null_and_evidence_tier_do_not_promote():
    original = pd.DataFrame({"hit": [np.nan], "return_yen": [np.nan]})
    result = subject.preliminary_frame(original)
    assert result[["hit", "return_yen"]].isna().all().all()
    assert result.evidence_tier.eq(subject.EVIDENCE_TIER).all()
    for name in ["can_adopt", "eligible_for_formal_verdict", "goal_achieved", "published_positive_completeness_verified"]:
        assert result[name].eq(False).all()


def test_old_audit_PASS_schema_rejected_before_forecast_read(monkeypatch):
    protocol = {"bootstrap": copy.deepcopy(subject.BOOTSTRAP)}
    registration = {"policy_count": 18, "results_values_read": False, "payout_values_read": False}
    bound = {Path(subject.__file__).resolve(), subject.CONTRACT.resolve(), subject.BASE_METRICS.resolve(),
             subject.REGISTRATION.resolve(), (subject.CAPTURE/"files-sha256.json").resolve(), subject.AUDIT.resolve()}
    monkeypatch.setattr(subject, "verify_bindings", lambda value: bound)
    def read(path):
        path = Path(path)
        if path == subject.REGISTRATION:
            return registration
        if path == subject.CAPTURE/"files-sha256.json":
            return {}
        if path == subject.AUDIT:
            return {"status": "PASS", "pre_post_bindings_equal": True}
        raise AssertionError("forecast or DB input must remain unread")
    monkeypatch.setattr(subject, "read", read)
    with pytest.raises(ValueError, match="independent_capture_audit_not_pass"):
        subject.verified_capture(subject.REGISTRATION, subject.CAPTURE, protocol)
