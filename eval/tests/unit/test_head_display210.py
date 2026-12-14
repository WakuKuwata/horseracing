import datetime as dt

import pytest

from horseracing_eval import head_display210 as D
from horseracing_eval.source_exclusive180 import SourceNotReady, digest

DAY = dt.date(2026, 12, 19)


def bundle(tmp_path, *, top2="FAIL", top3="PASS"):
    evidence = tmp_path / "evidence.json"
    evidence.write_text('{"diagnosis": "fixed"}')
    quality = {"registration_sha": "r" * 64, "heads": {"win77": "PASS", "top2": top2, "top3": top3}}
    activation = {
        "quality_file_sha": "a" * 64,
        "registration_sha": "r" * 64,
        "completed_receipt_shas": {"top2": ["1" * 64, "2" * 64, "3" * 64], "top3": ["4" * 64]},
    }
    return activation, quality, evidence


def authorize(activation, quality, evidence, /, **changes):
    value = D.build(
        activation, quality, authorized_on=dt.date(2026, 12, 14),
        effective_from=dt.date(2026, 12, 14), evidence_path=evidence,
    )
    if changes:
        value = {**value, **changes}
        value["authorization_sha"] = digest({k: v for k, v in value.items() if k != "authorization_sha"})
    return {**activation, D.KEY: value}


def test_gate_pass_is_shown_without_any_record(tmp_path):
    activation, quality, _ = bundle(tmp_path, top2="PASS")
    assert D.head_state(activation, quality, "top2", day=DAY) == (True, None)
    assert D.head_state(activation, quality, "top3", day=DAY) == (True, None)
    assert D.validate(activation, quality) is None


def test_failed_head_stays_hidden_without_an_authorization(tmp_path):
    activation, quality, _ = bundle(tmp_path)
    assert D.head_state(activation, quality, "top2", day=DAY) == (False, None)


def test_bound_authorization_shows_the_failed_top2_and_keeps_the_verdict(tmp_path):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    shown, record = D.head_state(signed, quality, "top2", day=DAY)
    assert shown and record == {
        "basis": D.BASIS, "authorization_sha": signed[D.KEY]["authorization_sha"],
    }
    assert quality["heads"]["top2"] == "FAIL" and signed[D.KEY]["quality_gate_changed"] is False
    assert D.validate(signed, quality, check_evidence=True) == signed[D.KEY]


def test_authorization_is_not_a_general_fail_release(tmp_path):
    activation, quality, evidence = bundle(tmp_path, top3="FAIL")
    signed = authorize(activation, quality, evidence)
    assert D.head_state(signed, quality, "top3", day=DAY) == (False, None)
    assert D.head_state(signed, quality, "top2", day=DAY)[0] is True


@pytest.mark.parametrize("state", ["INSUFFICIENT", "PASS", None])
def test_only_an_exact_fail_can_be_authorized(tmp_path, state):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    quality["heads"]["top2"] = state
    if state == "PASS":
        assert D.head_state(signed, quality, "top2", day=DAY) == (True, None)
    else:
        assert D.head_state(signed, quality, "top2", day=DAY) == (False, None)
    with pytest.raises(SourceNotReady, match="TARGET_DIFFERS"):
        D.validate(signed, quality)


@pytest.mark.parametrize(
    "changes",
    [
        {"head": "top3"},
        {"kind": "OTHER"},
        {"purpose": "purchase"},
        {"basis": "QUALITY_PASS"},
        {"authorized_by": "claude"},
        {"quality_gate_changed": True},
        {"roi_validation": "confirmed"},
        {"quality_state": "PASS"},
        {"quality_file_sha": "b" * 64},
        {"registration_sha": "q" * 64},
        {"head_receipt_shas": ["1" * 64]},
        {"effective_from": "2026-12-13"},
        {"effective_from": "not-a-day"},
        {"evidence": {"path": "x"}},
        {"note": "extra field"},
    ],
)
def test_resealed_authorization_aimed_elsewhere_is_refused(tmp_path, changes):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence, **changes)
    assert D.head_state(signed, quality, "top2", day=DAY) == (False, None)
    with pytest.raises(SourceNotReady):
        D.validate(signed, quality)


def test_altered_or_malformed_authorization_is_refused(tmp_path):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    for broken in (
        {**signed[D.KEY], "authorized_on": "2026-12-01"},  # seal no longer matches
        {k: v for k, v in signed[D.KEY].items() if k != "evidence"},
        "top2",
        [],
    ):
        assert D.head_state({**signed, D.KEY: broken}, quality, "top2", day=DAY) == (False, None)


def test_another_model_or_quality_file_is_not_covered(tmp_path):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    for moved in (
        {**signed, "quality_file_sha": "b" * 64},
        {**signed, "registration_sha": "q" * 64},
        {**signed, "completed_receipt_shas": {"top2": ["9" * 64]}},
    ):
        assert D.head_state(moved, quality, "top2", day=DAY) == (False, None)


def test_days_before_the_effective_day_stay_hidden(tmp_path):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    assert D.head_state(signed, quality, "top2", day=dt.date(2026, 12, 13)) == (False, None)
    assert D.head_state(signed, quality, "top2", day=dt.date(2026, 12, 14))[0] is True


def test_changed_evidence_fails_the_release_check_only(tmp_path):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    evidence.write_text("changed")
    with pytest.raises(SourceNotReady, match="EVIDENCE_CHANGED"):
        D.validate(signed, quality, check_evidence=True)
    evidence.unlink()
    with pytest.raises(SourceNotReady, match="EVIDENCE_CHANGED"):
        D.validate(signed, quality, check_evidence=True)


def test_build_refuses_a_head_that_did_not_fail(tmp_path):
    activation, quality, evidence = bundle(tmp_path, top2="PASS")
    with pytest.raises(SourceNotReady, match="TARGET_DIFFERS"):
        authorize(activation, quality, evidence)


def receipt(record=None, day="2026-12-19"):
    audit = {"hidden_heads": {}}
    if record is not None:
        audit[D.AUDIT_KEY] = {"top2": record}
    return {"race_date": day, "prediction_audit": audit}


def test_stored_prediction_needs_the_authorization_it_was_computed_under(tmp_path):
    activation, quality, evidence = bundle(tmp_path)
    signed = authorize(activation, quality, evidence)
    record = D.head_state(signed, quality, "top2", day=DAY)[1]
    states = D.receipt_head_states(receipt(record), signed, quality)
    assert states == {"top2": (True, record), "top3": (True, None)}
    assert D.reason(states) == D.AUTHORIZED_REASON
    # Computed before the authorization, or under another one: never re-qualified afterwards.
    for old in (receipt(), receipt({**record, "authorization_sha": "0" * 64}), {"race_date": "2026-12-19"}):
        states = D.receipt_head_states(old, signed, quality)
        assert states["top2"] == (False, None)
        assert D.reason(states) == "top2_quality_not_pass"
    # The receipt claims an authorization the settings of its day do not hold.
    states = D.receipt_head_states(receipt(record), activation, quality)
    assert states["top2"] == (False, None)


def test_reason_codes(tmp_path):
    record = {"basis": D.BASIS, "authorization_sha": "s" * 64}
    assert D.reason({"top2": (True, None), "top3": (True, None)}) is None
    assert D.reason({"top2": (True, record), "top3": (True, None)}) == D.AUTHORIZED_REASON
    assert D.reason({"top2": (True, record), "top3": (False, None)}) == "top3_quality_not_pass"
    assert D.reason({"top2": (False, None), "top3": (False, None)}) == "top2_and_top3_quality_not_pass"
