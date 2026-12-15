"""Calendar, cutoffs, durable dispatch and actual-head accounting: no real IO."""

import datetime as dt
from contextlib import contextmanager
from pathlib import Path

import pytest

from scripts.jrdb_morning184 import common as C
from scripts.jrdb_morning184 import scheduler as S

JST = S.JST
DAY = dt.date(2026, 11, 21)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    settings = {
        "enabled": True,
        "settings_sha": "sealed-settings",
        "artifact_root": str(tmp_path / "runs"),
        "expires": "2026-12-31",
        "capture_slots": ["07:30", "08:00", "08:30", "08:45"],
        "capture_deadline": "08:55",
        "prediction_offsets_minutes": [15, 5],
        "results_offsets_minutes": [15, 45],
        "model_config_path": str(tmp_path / "config.json"),
    }
    config = {
        "serving_through": "2026-12-31",
        "entry_receipts": {},
        "official_calendar": {
            "coverage_from": "2026-11-01",
            "coverage_through": "2026-12-31",
            "venues_by_day": {"2026-11-21": ["03", "08"], "2026-11-23": ["03", "05"]},
        },
    }
    C.write(settings["model_config_path"], C.seal(config, "activation_sha"))
    policy = {"collection_paused": False, "capture_only_dates": ["2026-11-21", "2026-11-23"]}
    monkeypatch.setattr(C, "load_settings", lambda _: (settings, config, policy))

    class Backend:
        calls = []
        status = "READY_112"
        terminal = False

        def morning(self, settings, day, *, clock):
            self.calls.append(("morning", day, clock()))
            return {"status": self.status, "terminal_blocked": self.terminal, "requests_sent": 5}

        def posts(self, settings, day, races):
            return races

        def race(self, settings, day, rid, *, action, event_key, clock):
            self.calls.append((action, rid, clock()))
            return {
                "status": "NATIVE_REFRESH_COMMITTED"
                if action == "quote"
                else "NATIVE_RESULTS_COMMITTED",
                "verified_committed": action == "quote",
                "observed_head": "win112" if action == "quote" else None,
                "requests_sent": 3,
            }

    return settings, config, policy, Backend()


def at(text, day=DAY):
    return lambda: dt.datetime.combine(day, dt.time.fromisoformat(text), JST)


def test_official_non_meeting_never_constructs_backend(setup):
    settings, _, _, backend = setup
    result = S.tick("unused", send=True, backend=backend, clock=at("07:30", dt.date(2026, 11, 22)))
    assert result["status"] == "WAITING_NEXT_MEETING"
    assert result["next_meeting"] == "2026-11-23"
    assert backend.calls == []
    assert C.read(Path(settings["artifact_root"]) / "latest.json")["status"] == result["status"]


def test_holiday_monday_is_scheduled_from_calendar(setup):
    _, _, _, backend = setup
    result = S.tick("unused", send=True, backend=backend, clock=at("07:30", dt.date(2026, 11, 23)))
    assert result["registered_input_status"] == "READY_112"
    assert len(backend.calls) == 1


def test_before_slot_and_dry_plan_are_zero_dispatch(setup):
    _, _, _, backend = setup
    assert S.tick("unused", backend=backend, clock=at("08:30"))["status"] == "PLAN_ONLY"
    S.tick("unused", send=True, backend=backend, clock=at("07:29"))
    assert backend.calls == []


def test_wake_uses_latest_elapsed_slot_once_at_actual_time(setup):
    settings, _, _, backend = setup
    S.tick("unused", send=True, backend=backend, clock=at("08:35"))
    S.tick("unused", send=True, backend=backend, clock=at("08:36"))
    assert len(backend.calls) == 1
    assert backend.calls[0][2].time() == dt.time(8, 35)
    state = C.read(Path(settings["artifact_root"]) / str(DAY) / "scheduler-state.json")
    assert set(state["events"]) == {"morning-0830"}


def test_partial_only_retries_at_next_slot_and_authentication_blocks(setup):
    _, _, _, backend = setup
    backend.status = "READY_100"
    S.tick("unused", send=True, backend=backend, clock=at("07:30"))
    S.tick("unused", send=True, backend=backend, clock=at("07:59"))
    assert len(backend.calls) == 1
    backend.terminal = True
    S.tick("unused", send=True, backend=backend, clock=at("08:00"))
    S.tick("unused", send=True, backend=backend, clock=at("08:30"))
    assert len(backend.calls) == 2


def test_after_cutoff_does_not_collect_and_after09_only_verifies(setup):
    _, _, _, backend = setup
    S.tick("unused", send=True, backend=backend, clock=at("08:56"))
    assert backend.calls == []
    S.tick("unused", send=True, backend=backend, clock=at("09:01"))
    S.tick("unused", send=True, backend=backend, clock=at("09:02"))
    assert len(backend.calls) == 1  # pipeline's after-09 branch is verification-only


def test_real_pipeline_terminal_refusal_shape_blocks_later_capture_slots(setup):
    _, _, _, backend = setup

    def refused(settings, day, *, clock):
        backend.calls.append(("morning", day, clock()))
        return {
            "status": "NOT_READY",
            "terminal_refusal": True,
            "retryable": False,
            "reasons": ["HISTORY_OFFICIAL_SOURCE_REFUSED"],
        }

    backend.morning = refused
    S.tick("unused", send=True, backend=backend, clock=at("07:30"))
    S.tick("unused", send=True, backend=backend, clock=at("08:00"))
    assert len(backend.calls) == 1


def test_pre_race_prediction_has_priority_over_settlement_and_is_durable(setup, monkeypatch):
    settings, _, _, backend = setup
    races = {"202603030401": at("09:30")(), "202608050501": at("10:00")()}
    monkeypatch.setattr(S, "registered_races", lambda *_: races)
    result = S.tick("unused", send=True, backend=backend, clock=at("09:45"))
    calls = [x[0] for x in backend.calls]
    assert calls == ["morning", "quote", "results"]
    assert result["actual_live112_prediction_observed"]
    assert result["committed_prediction_races_by_head"]["win112"] == ["202608050501"]
    S.tick("unused", send=True, backend=backend, clock=at("09:46"))
    assert [x[0] for x in backend.calls] == calls
    stored = next(
        (Path(settings["artifact_root"]) / str(DAY) / "events").glob("prediction-*/result.json")
    )
    assert C.read(stored)["race_id"] == "202608050501"
    audit_path = Path(result["t15_save_audit"]["path"])
    audit = C.sealed(C.read(audit_path), "audit_sha")
    assert audit["planned_races"] == 2
    assert audit["counts"]["official_odds"] == {"AWAITING_SAVE": 1, "MISSING": 1}
    assert audit["counts"]["s_and_k_win_probability"] == {"OTHER_MODEL": 1, "MISSING": 1}


def test_no_post_race_or_last90_second_prediction(setup, monkeypatch):
    _, _, _, backend = setup
    monkeypatch.setattr(S, "registered_races", lambda *_: {"202608050501": at("10:00")()})
    S.tick("unused", send=True, backend=backend, clock=at("09:59"))
    S.tick("unused", send=True, backend=backend, clock=at("10:00"))
    assert all(call[0] != "quote" for call in backend.calls)


def test_interrupted_event_is_never_automatically_redispatched(tmp_path):
    state = {"events": {"x": {"status": "STARTED_REQUIRES_RECONCILIATION"}}}

    def forbidden():
        pytest.fail("unconfirmed request was dispatched twice")

    result = S._event(tmp_path, state, "x", "prediction", forbidden, at("09:45"))
    assert result["status"] == "STARTED_REQUIRES_RECONCILIATION"


def test_start_without_state_does_not_poison_the_tick_or_repeat_work(tmp_path):
    state = {"events": {}}
    C.write(
        tmp_path / "events/x/start.json",
        C.seal(
            {"event_key": "x", "kind": "prediction", "started_at": at("09:45")().isoformat()},
            "start_sha",
        ),
    )
    result = S._event(
        tmp_path, state, "x", "prediction", lambda: pytest.fail("duplicate"), at("09:46")
    )
    assert result["status"] == "STARTED_REQUIRES_RECONCILIATION"
    assert "x" in C.read(tmp_path / "scheduler-state.json")["events"]


def test_completed_result_is_rehydrated_without_a_second_dispatch(tmp_path):
    state = {"events": {}}
    first = S._event(
        tmp_path,
        state,
        "x",
        "prediction",
        lambda: {"status": "NATIVE_REFRESH_COMMITTED", "verified_committed": True},
        at("09:45"),
    )
    state["events"]["x"] = {"status": "STARTED_REQUIRES_RECONCILIATION"}
    assert (
        S._event(tmp_path, state, "x", "prediction", lambda: pytest.fail("duplicate"), at("09:46"))
        == first
    )


def test_lock_and_state_hash_refuse_corruption(setup):
    settings, _, _, backend = setup
    path = Path(settings["artifact_root"]) / "scheduler.lock"
    with C.lock(path):
        with pytest.raises(C.AutomationNotReady, match="AUTOMATION_ALREADY_ACTIVE"):
            S.tick("unused", send=True, backend=backend, clock=at("07:30"))
    S.tick("unused", send=True, backend=backend, clock=at("07:30"))
    state_path = path.parent / str(DAY) / "scheduler-state.json"
    value = C.read(state_path)
    value["day"] = "2026-11-23"
    C.write(state_path, value)
    with pytest.raises(C.AutomationNotReady, match="AUTOMATION_SEAL_CHANGED"):
        S.tick("unused", send=True, backend=backend, clock=at("08:00"))


def test_six_snapshot_budget_survives_post_time_revisions():
    rid = "202608050501"
    events = {str(i): {"kind": "prediction", "race_id": rid} for i in range(6)}
    assert (
        S.due_events(
            {"prediction_offsets_minutes": [15, 5]},
            {rid: at("10:00")()},
            {"events": events},
            at("09:45")(),
        )
        == []
    )


def test_daily_early_slot_waits_for_sk_and_stores_each_offset_once(setup, monkeypatch):
    settings, config, _, backend = setup
    settings["prediction_offsets_minutes"] = [90, 15, 5]
    config["jrdb_sk_adoption"] = {"promotion_file_sha": "synthetic"}
    C.write(settings["model_config_path"], C.seal(config, "activation_sha"))
    rid = "202608050501"
    monkeypatch.setattr(S, "registered_races", lambda *_: {rid: at("10:00")()})
    dispatch = backend.race

    def record(settings, day, race_id, *, action, event_key, clock):
        result = dispatch(settings, day, race_id, action=action, event_key=event_key, clock=clock)
        offsets = {dt.time(8, 46): "-90", dt.time(9, 45): "-15", dt.time(9, 55): "-5"}
        assert event_key.endswith(offsets[clock().time()])
        return {**result, "observed_head": "winSK"}

    backend.race = record
    S.tick("unused", send=True, backend=backend, clock=at("08:30"))
    assert all(call[0] != "quote" for call in backend.calls)
    backend.status = "READY_SK"
    for time in ("08:46", "08:47", "09:45", "09:46", "09:55", "09:56"):
        status = S.tick("unused", send=True, backend=backend, clock=at(time))
    assert status["committed_prediction_races_by_offset_minutes"] == {
        "90": [rid], "15": [rid], "5": [rid],
    }
    state = settings["artifact_root"]
    assert len(list((Path(state) / str(DAY) / "events").glob("prediction-*/result.json"))) == 3


@pytest.mark.parametrize(
    ("now", "expected"),
    [("08:29:59", []), ("08:30", [90]), ("08:59:59", [90]), ("09:00", []),
     ("09:35", []), ("09:45", [15]), ("09:55", [5])],
)
def test_early_window_and_post_revision_do_not_consume_near_post_budget(now, expected):
    rid = "202608050501"
    state = {
        "morning_status": "READY_SK",
        "events": {
            str(i): {"kind": "prediction", "race_id": rid, "offset_minutes": offset}
            for i, offset in enumerate([90, 90, 15, 5, 15, 5, 15])
        },
    }
    plans = S.due_events(
        {"prediction_offsets_minutes": [90, 15, 5]},
        {rid: at("10:00")()},
        state,
        at(now)(),
    )
    assert [plan["offset"] for plan in plans] == expected


@pytest.mark.parametrize("invalid_commit", [False, True])
def test_actual112_accounting_requires_matching_native_commit(
    tmp_path, monkeypatch, invalid_commit
):
    from horseracing_eval.source_exclusive180 import MODEL_VERSIONS

    from scripts.jrdb_morning184 import pipeline

    monkeypatch.setattr(C, "ROOT", tmp_path)
    rid = "202608050501"

    def native(action, day, race_id, output, settings, *, clock):
        assert action == "quote" and race_id == rid
        assert output.is_relative_to(tmp_path / "artifacts/source-exclusive180/service")
        receipt = C.seal(
            {
                "race_id": rid,
                "race_date": str(DAY),
                "predictions": [{"p_raw": 0.3}],
                "model_version": MODEL_VERSIONS["win112"],
                "prediction_audit": {"head": "win112", "additional_input": "VERIFIED_T2M1_T1"},
            },
            "receipt_sha",
        )
        path = C.write(output / "compute-receipt.json", receipt)
        C.write(
            output / "compute-receipt.committed.json",
            C.seal(
                {
                    "status": "COMMITTED",
                    "receipt_file_sha": C.file_sha(path),
                    "receipt_sha": receipt["receipt_sha"],
                    "written": 0 if invalid_commit else 1,
                },
                "commit_sha",
            ),
        )
        return {
            "status": "NATIVE_REFRESH_COMMITTED",
            "model_version": receipt["model_version"],
            "receipt_path": str(path),
            "receipt_file_sha": C.file_sha(path),
        }

    monkeypatch.setattr(pipeline, "run_service_native", native)
    if invalid_commit:
        with pytest.raises(C.AutomationNotReady, match="AUTOMATION_NATIVE_COMMIT_NOT_VERIFIED"):
            S.NativeBackend().race({}, DAY, rid, action="quote", event_key="x", clock=at("09:45"))
    else:
        result = S.NativeBackend().race(
            {}, DAY, rid, action="quote", event_key="x", clock=at("09:45")
        )
        assert (
            result["verified_committed"]
            and result["observed_head"] == "win112"
            and result["horses"] == 1
        )


def test_official_post_lookup_is_read_only_and_time_bounded(monkeypatch):
    from scripts.source_exclusive180 import manual, service

    rid = "202608050501"
    calls = []

    @contextmanager
    def deadline(*, send, day_scope):
        assert send and not day_scope
        calls.append("deadline")
        yield

    @contextmanager
    def session(profile, *, read_only):
        assert read_only

        class ReadOnly:
            def execute(self, statement):
                sql = str(statement.compile(compile_kwargs={"literal_binds": True}))
                assert "jra_official" in sql and "post_time" in sql
                return [(rid, at("10:10")())]

        calls.append("read_only")
        yield ReadOnly()

    monkeypatch.setattr(service, "runtime_deadline", deadline)
    monkeypatch.setattr(service, "bound_session", session)
    monkeypatch.setattr(manual, "read_profile", lambda _: object())
    result = S.NativeBackend().posts({"database_profile": "unused"}, DAY, {rid: at("10:00")()})
    assert result[rid] == at("10:10")()
    assert calls == ["deadline", "read_only"]


def test_same_post_instant_in_utc_or_jst_is_one_event_key():
    rid = "202608050501"
    jst = at("10:00")()
    settings = {"prediction_offsets_minutes": [15, 5]}
    keys = {
        S.due_events(settings, {rid: post}, {"events": {}}, at("09:45")())[0]["key"]
        for post in (jst, jst.astimezone(dt.UTC))
    }
    assert len(keys) == 1
    revised = S.due_events(settings, {rid: at("10:05")()}, {"events": {}}, at("09:50")())
    assert revised[0]["key"] not in keys


def test_jra_proven_post_in_utc_does_not_repeat_the_early_slot(setup, monkeypatch):
    # 2026-12-05: the first T-90 refresh wrote the JRA post_time provenance, the next tick read
    # the same instant back from the DB in UTC, and T-90 ran a second time for 7 of 8 races.
    settings, config, _, backend = setup
    settings["prediction_offsets_minutes"] = [90, 15, 5]
    config["jrdb_sk_adoption"] = {"promotion_file_sha": "synthetic"}
    C.write(settings["model_config_path"], C.seal(config, "activation_sha"))
    rid = "202608050501"
    post = at("10:00")()
    monkeypatch.setattr(S, "registered_races", lambda *_: {rid: post})
    backend.status = "READY_SK"
    backend.posts = lambda settings, day, races: {rid: post.astimezone(dt.UTC)}
    S.tick("unused", send=True, backend=backend, clock=at("08:31"))
    backend.posts = lambda settings, day, races: {rid: post}
    for time in ("08:34", "08:37", "08:40"):
        S.tick("unused", send=True, backend=backend, clock=at(time))
    early = [c for c in backend.calls if c[0] == "quote"]
    assert len(early) == 1
    started = [
        C.read(p)["reference_post"]
        for p in (Path(settings["artifact_root"]) / str(DAY) / "events").glob("prediction-*/start.json")
    ]
    assert started == [post.isoformat()]


def test_event_already_keyed_by_the_utc_spelling_is_not_repeated():
    # Mid-day upgrade (spec 206): today's state may hold keys stamped from the UTC spelling.
    rid = "202608050501"
    post = at("10:00")()
    utc_key = S.due_events(
        {"prediction_offsets_minutes": [15, 5]}, {rid: post.astimezone(dt.UTC)}, {"events": {}}, at("09:45")()
    )
    legacy_stamp = C.digest({"post": post.astimezone(dt.UTC).isoformat()})[:10]
    assert utc_key[0]["key"] != f"prediction-{rid}-{legacy_stamp}-15"  # new keys use JST
    state = {"events": {f"prediction-{rid}-{legacy_stamp}-15": {"kind": "prediction", "race_id": rid}}}
    assert S.due_events({"prediction_offsets_minutes": [15, 5]}, {rid: post}, state, at("09:46")()) == []
    assert [p["offset"] for p in S.due_events(
        {"prediction_offsets_minutes": [15, 5]}, {rid: post}, state, at("09:55")()
    )] == [5]
