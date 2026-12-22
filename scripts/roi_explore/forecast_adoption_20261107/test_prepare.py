import copy
import datetime as dt
import json

import pytest

from . import contract as C
from . import prepare as P
from . import scheduler as S

NOW = dt.datetime(2026, 11, 7, 12, tzinfo=dt.timezone.utc)


def manifest(index=0):
    return {
        "bundle_id": f"ensemble-{index}",
        "bundle_manifest_sha256": f"{index:064x}",
        "anchor_model_sha256": "a" * 64,
        "protocol_payload_sha256": "b" * 64,
        "confirmation_kind": "fixed_all_seed_ensemble_v1",
        "deployment": {
            "kind": "fixed_all_seed_mixture",
            "seeds": [42, 43, 44],
            "member_count": 12,
        },
        "eval_window": {"from": "2026-11-08", "to": "2027-02-07", "min_eval_days": 24},
        "frozen_at": NOW.isoformat(),
        "selection_used_through": "2026-11-07",
    }


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    policy = copy.deepcopy(C.read_json(P.POLICY))
    policy_path = tmp_path / "policy.json"
    C.publish(policy_path, policy)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(P, "POLICY", policy_path)
    monkeypatch.setattr(P, "LEDGER", tmp_path / "shared/ledger.json")
    return P.LEDGER


def test_real_ensemble_consumes_one_shared_slot_and_exact_recovery_keeps_it(ledger):
    before = manifest()
    first = P.reserve(before, actual_now=NOW)
    second = P.reserve(copy.deepcopy(before), actual_now=NOW)
    assert first == second
    assert first["year"] == 2026 and first["slot"] == 1
    assert len(C.read_json(ledger)["reservations"]) == 1
    assert (
        "selected_seed"
        not in C.read_json(ledger)["reservations"][0]["manifest"]["deployment"]
    )


def test_renamed_identical_body_cannot_obtain_new_slot(ledger):
    P.reserve(manifest(), actual_now=NOW)
    renamed = manifest()
    renamed["bundle_id"] = "different-name"
    with pytest.raises(ValueError, match="already_reserved"):
        P.reserve(renamed, actual_now=NOW)
    assert len(C.read_json(ledger)["reservations"]) == 1


def test_shared_eight_slot_budget_is_not_reset_for_ensemble(ledger):
    for index in range(8):
        assert P.reserve(manifest(index), actual_now=NOW)["slot"] == index + 1
    with pytest.raises(ValueError, match="budget_exhausted"):
        P.reserve(manifest(8), actual_now=NOW)


def test_no_fake_selected_seed_or_missing_member_seed(ledger):
    wrong = manifest()
    wrong["deployment"]["selected_seed"] = 42
    with pytest.raises(ValueError, match="all_seed"):
        P.reserve(wrong, actual_now=NOW)
    wrong = manifest()
    wrong["deployment"]["seeds"] = [42]
    with pytest.raises(ValueError, match="all_seed"):
        P.reserve(wrong, actual_now=NOW)
    assert not ledger.exists()


def test_actual_JST_day_must_precede_window_not_only_UTC(ledger):
    after_midnight_jst = dt.datetime(2026, 11, 7, 15, 1, tzinfo=dt.timezone.utc)
    with pytest.raises(ValueError, match="future_JST"):
        P.reserve(manifest(), actual_now=after_midnight_jst)
    assert not ledger.exists()


def test_selection_cannot_overlap_new_trial(ledger):
    wrong = manifest()
    wrong["selection_used_through"] = "2026-11-08"
    with pytest.raises(ValueError, match="future_JST"):
        P.reserve(wrong, actual_now=NOW)


def test_scheduler_waits_without_reading_environment_or_results(tmp_path, monkeypatch):
    reg = {"window": {"from": "2099-01-01", "to": "2099-03-31"}}
    monkeypatch.setattr(C, "load_registration", lambda path: reg)
    monkeypatch.setattr(
        S,
        "database_url",
        lambda: (_ for _ in ()).throw(AssertionError("DSN read before window")),
    )
    monkeypatch.setattr(
        S, "request_refresh", lambda day: pytest.fail("HTTP before window")
    )
    result = S.run_once(tmp_path / "registration.json")
    assert (
        result["status"] == "WAITING_FOR_WINDOW"
        and result["target_result_values_read"] is False
    )


def test_scheduler_redacts_errors(tmp_path, monkeypatch):
    def fail(path):
        raise ValueError(
            "postgresql://private-user:private-password@private-host/database"
        )

    monkeypatch.setattr(C, "load_registration", fail)
    result = S.run_once(tmp_path / "registration.json")
    assert result["status"] == "OBSERVATION_STOPPED_ERROR"
    assert "private" not in str(result)
    assert "private" not in (tmp_path / "scheduler-status.json").read_text()


def test_daily_buckets_are_fixed_and_final_has_no_interim_score():
    reg = {"window": {"from": "2026-11-08", "to": "2027-02-07"}}
    assert S.action(reg, dt.datetime(2026, 11, 8, 8, 5, tzinfo=C.JST)) == (
        "CAPTURE",
        "20261108-0800",
    )
    assert (
        S.action(reg, dt.datetime(2026, 11, 8, 16, tzinfo=C.JST))[0]
        == "WAITING_FOR_CAPTURE_TIME"
    )
    assert S.action(reg, dt.datetime(2027, 2, 8, tzinfo=C.JST))[0] == "FINAL_CHECK"


def test_preparation_is_fixed_to_7am_and_window_dates():
    reg = {"window": {"from": "2026-11-08", "to": "2027-02-07"}}
    for minute in (0, 24):
        clock = dt.datetime(2026, 11, 8, 7, minute, tzinfo=C.JST)
        assert S.action(reg, clock) == ("PREPARE", "20261108-0700")
        assert S.refresh_days(reg, clock) == ["2026-11-08"]
    assert (
        S.action(reg, dt.datetime(2026, 11, 8, 7, 25, tzinfo=C.JST))[0]
        == "WAITING_FOR_CAPTURE_TIME"
    )
    assert S.refresh_days(reg, dt.datetime(2026, 11, 9, 7, tzinfo=C.JST)) == [
        "2026-11-09",
        "2026-11-08",
    ]
    for day in (8, 14):
        clock = dt.datetime(2027, 2, day, 7, 5, tzinfo=C.JST)
        assert S.action(reg, clock)[0] == "PREPARE_FINAL"
        assert S.refresh_days(reg, clock) == ["2027-02-07"]
    assert S.action(reg, dt.datetime(2027, 2, 15, 7, tzinfo=C.JST))[0] == "FINAL_CHECK"
    assert not S.refresh_days(reg, dt.datetime(2027, 2, 15, 7, tzinfo=C.JST))


def test_observer_profile_has_no_environment_or_owner_fallback(tmp_path, monkeypatch):
    profile = tmp_path / "observer.env"
    monkeypatch.setattr(S, "ENVIRONMENT", profile)
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://owner:password@127.0.0.1:15432/horseracing"
    )
    with pytest.raises(FileNotFoundError):
        S.database_url()
    correct = "postgresql+psycopg://hr_forecast_observer_20261107:secret@127.0.0.1:15432/horseracing"
    profile.write_text("DATABASE_URL=" + correct + "\n")
    profile.chmod(0o600)
    assert S.database_url() == correct
    for wrong in (
        correct.replace("observer_20261107", "owner"),
        correct.replace("127.0.0.1", "localhost"),
        correct.replace("15432", "5432"),
        correct + "?host=remote",
        correct.replace("/horseracing", "/other"),
    ):
        profile.write_text("DATABASE_URL=" + wrong)
        with pytest.raises(ValueError, match="dedicated_forecast_observer"):
            S.database_url()
    profile.write_text("DATABASE_URL=" + correct)
    profile.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        S.database_url()
    profile.chmod(0o600)
    link = tmp_path / "symlink.env"
    link.symlink_to(profile)
    monkeypatch.setattr(S, "ENVIRONMENT", link)
    with pytest.raises(ValueError, match="symlinks"):
        S.database_url()


def test_refresh_uses_only_fixed_local_http_force_false_and_validates_reply(
    monkeypatch,
):
    calls = []
    trace = "f470a4e7-c5c4-49b1-8e0d-06ec54aca447"
    body = {
        "trace_id": trace,
        "scope": "day",
        "scope_value": "2026-11-08",
        "status": "queued",
        "poll_url": f"/ops/v1/batches/{trace}",
        "children": [],
    }

    class Response:
        status = 202

        def getheader(self, name, default):
            return "application/json"

        def read(self, limit):
            assert limit == 65537
            return json.dumps(body).encode()

    class Connection:
        def __init__(self, host, port, *, timeout):
            calls.append((host, port, timeout))

        def request(self, method, path, *, body, headers):
            calls.append((method, path, json.loads(body), headers))

        def getresponse(self):
            return Response()

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(S.http.client, "HTTPConnection", Connection)
    assert S.request_refresh("2026-11-08")["trace_id"] == trace
    assert calls[0] == ("127.0.0.1", 8001, 15)
    assert calls[1][:3] == ("POST", "/ops/v1/days/2026-11-08/refresh", {"force": False})
    assert calls[-1] == "closed"
    body["scope_value"] = "2026-11-09"
    with pytest.raises(ValueError, match="schema"):
        S.request_refresh("2026-11-08")
    Response.status = 302
    with pytest.raises(ValueError, match="response_rejected"):
        S.request_refresh("2026-11-08")
    Response.status = 202
    monkeypatch.setattr(Response, "read", lambda self, limit: b" " * limit)
    with pytest.raises(ValueError, match="response_rejected"):
        S.request_refresh("2026-11-08")


def test_preparation_attempt_prevents_retry_after_ambiguous_send(tmp_path, monkeypatch):
    reg = {"window": {"from": "2026-11-08", "to": "2027-02-07"}}
    registration = tmp_path / "registration.json"
    C.publish(registration, reg)
    calls = []

    def fail(day):
        calls.append(day)
        raise OSError("unknown whether accepted")

    monkeypatch.setattr(S, "request_refresh", fail)
    instant = dt.datetime(2026, 11, 9, 7, tzinfo=C.JST)
    with pytest.raises(OSError):
        S.prepare_bucket(tmp_path, registration, reg, "20261109-0700", instant)
    answer = S.prepare_bucket(tmp_path, registration, reg, "20261109-0700", instant)
    assert calls == ["2026-11-09"]
    assert (
        answer["status"] == "PREPARATION_BUCKET_ALREADY_ATTEMPTED"
        and answer["requires_attention"] is True
    )


@pytest.fixture
def scheduled(tmp_path, monkeypatch):
    reg = {
        "window": {"from": "2026-11-08", "to": "2027-02-07"},
        "records_root": "records",
        "final_receipt": "final/decision.json",
    }
    path = tmp_path / "registration.json"
    C.publish(path, reg)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(C, "load_registration", lambda path: copy.deepcopy(reg))
    return reg, path


def test_morning_preparation_does_not_open_observer_database(scheduled, monkeypatch):
    _reg, path = scheduled
    monkeypatch.setattr(
        S, "utc_now", lambda: dt.datetime(2026, 11, 9, 7, 5, tzinfo=C.JST)
    )
    monkeypatch.setattr(
        S, "database_url", lambda: pytest.fail("observer DB during preparation")
    )
    calls = []
    monkeypatch.setattr(
        S,
        "request_refresh",
        lambda day: calls.append(day) or {"day": day, "status": "queued"},
    )
    result = S.run_once(path)
    assert (
        result["status"] == "PREPARATION_REQUESTED"
        and result["requires_attention"] is False
    )
    S.run_once(path)
    assert calls == ["2026-11-09", "2026-11-08"]


def test_after_window_refresh_then_final_waiting_and_final_replay_skips_http(
    scheduled, monkeypatch
):
    from . import evaluate as E

    reg, path = scheduled
    monkeypatch.setattr(
        S, "utc_now", lambda: dt.datetime(2027, 2, 8, 7, 5, tzinfo=C.JST)
    )
    monkeypatch.setattr(S, "database_url", lambda: "dedicated-observer")
    calls = []
    monkeypatch.setattr(
        S,
        "request_refresh",
        lambda day: calls.append(day) or {"day": day, "status": "queued"},
    )

    def final(*args, **kwargs):
        calls.append(kwargs["database_url"])
        return {"status": "WAITING_RESULTS", "labels_read": False}

    monkeypatch.setattr(E, "evaluate", final)
    result = S.run_once(path)
    assert calls == ["2027-02-07", "dedicated-observer"]
    assert (
        result["status"] == "WAITING_RESULTS" and result["requires_attention"] is False
    )
    C.publish(C.resolve(reg["final_receipt"]), {"synthetic_final": True})
    monkeypatch.setattr(
        S, "request_refresh", lambda day: pytest.fail("refresh after FINAL")
    )
    monkeypatch.setattr(S, "database_url", lambda: pytest.fail("DSN after FINAL"))
    S.run_once(path)
    assert calls[-1] is None


def test_final_failure_redacts_and_does_not_claim_results_unread(
    scheduled, monkeypatch
):
    from . import evaluate as E

    _reg, path = scheduled
    monkeypatch.setattr(S, "utc_now", lambda: dt.datetime(2027, 2, 15, tzinfo=C.JST))
    monkeypatch.setattr(S, "database_url", lambda: "dedicated-observer")

    def fail(*args, **kwargs):
        raise OSError("postgresql://owner:private@database")

    monkeypatch.setattr(E, "evaluate", fail)
    result = S.run_once(path)
    assert (
        result["status"] == "OBSERVATION_STOPPED_ERROR"
        and result["requires_attention"] is True
    )
    assert result["target_result_values_read"] is None
    assert "private" not in str(result)


def test_final_review_status_requires_attention(scheduled, monkeypatch):
    from . import evaluate as E

    _reg, path = scheduled
    monkeypatch.setattr(S, "utc_now", lambda: dt.datetime(2027, 2, 15, tzinfo=C.JST))
    monkeypatch.setattr(S, "database_url", lambda: "dedicated-observer")
    monkeypatch.setattr(
        E, "evaluate", lambda *args, **kwargs: {"status": "PROMOTION_REVIEW_REQUIRED"}
    )
    assert S.run_once(path)["requires_attention"] is True


def test_launch_agent_uses_frozen_runtime_with_separate_workspace():
    document = S.launch_agent_document()
    assert document["WorkingDirectory"] == str(C.STUDY / "runtime")
    assert document["EnvironmentVariables"]["HORSERACING_FORECAST_WORKSPACE"] == str(
        C.ROOT
    )
    assert document["ProgramArguments"][0] == str(C.ROOT / "training/.venv/bin/python")


def test_durable_json_is_create_only(tmp_path):
    path = tmp_path / "immutable.json"
    C.publish(path, {"first": True})
    with pytest.raises(FileExistsError):
        C.publish(path, {"first": False})
    assert C.read_json(path) == {"first": True}
