"""The shadow branch observes exact committed production data without changing its result."""

import datetime as dt
import pytest

from horseracing_eval.source_exclusive180 import MODEL_VERSIONS
from scripts.jrdb_clr_shadow199 import capture, score
from scripts.jrdb_morning184 import common as C, pipeline, scheduler

DAY = dt.date(2026, 11, 21)
RACE = "202608050501"


@pytest.fixture
def event(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(C, "ROOT", root)
    config = C.write(root / "shadow.json", {})
    settings = {"clr_shadow199": {"config_path": str(config), "config_file_sha": C.file_sha(config)}}
    prediction = object()
    calls = []
    model = MODEL_VERSIONS["winCLR"]
    clock = lambda: dt.datetime(2026, 11, 21, 2, tzinfo=dt.UTC)  # noqa: E731

    def run(action, day, race_id, output, settings, *, clock, backend=None):
        calls.append(("native", action, backend))
        if action == "results":
            return {"status": "NATIVE_RESULTS_COMMITTED", "commit_marker_path": str(output / "settlement-receipt.committed.json")}
        if backend is not None:
            backend.committed_prediction = prediction
        receipt = C.seal({"race_id": race_id, "race_date": day.isoformat(), "model_version": model,
                          "predictions": [{}], "prediction_audit": {"head": "winCLR", "additional_input": "CLR"}}, "receipt_sha")
        path = C.write(output / "compute-receipt.json", receipt, immutable=True)
        marker = C.write(output / "compute-receipt.committed.json", C.seal({
            "status": "COMMITTED", "receipt_sha": receipt["receipt_sha"],
            "receipt_file_sha": C.file_sha(path), "written": 1,
        }, "commit_sha"), immutable=True)
        return {"status": "NATIVE_REFRESH_COMMITTED", "receipt_path": str(path),
                "receipt_file_sha": C.file_sha(path), "model_version": model,
                "commit_marker_path": str(marker)}

    monkeypatch.setattr(pipeline, "run_service_native", run)
    monkeypatch.setattr(capture, "select", lambda day, rid, path: path.name.endswith("-5"))
    return settings, calls, prediction, clock


@pytest.mark.parametrize("offset", [5, 15])
def test_only_t5_observes_committed_prediction(event, monkeypatch, offset):
    settings, calls, prediction, clock = event

    def capture_after_commit(day, race_id, output, receipt, receipt_path, marker_path, actual, clock):
        assert receipt_path.is_file() and marker_path.is_file() and actual is prediction
        calls.append(("shadow", race_id))
        return {"status": "RECORDED"}

    monkeypatch.setattr(capture, "record", capture_after_commit)
    result = scheduler.NativeBackend().race(settings, DAY, RACE, action="quote", event_key=f"prediction-{RACE}-123abcdead-{offset}", clock=clock)
    assert result["verified_committed"] is True
    if offset == 5:
        assert calls[0][2].capture_clr is True
        assert calls[1:] == [("shadow", RACE)]
        assert result["clr_shadow199"]["status"] == "RECORDED"
    else:
        assert len(calls) == 1
        assert calls[0][2].capture_clr is False
        assert calls[0][2].quote_recorder is not None
        assert "clr_shadow199" not in result


def test_capture_failure_preserves_native_commit(event, monkeypatch):
    settings, _, _, clock = event

    def fail(*_):
        raise OSError("storage failed")

    monkeypatch.setattr(capture, "record", fail)
    result = scheduler.NativeBackend().race(settings, DAY, RACE, action="quote", event_key=f"prediction-{RACE}-123abcdead-5", clock=clock)
    assert result["status"] == "NATIVE_REFRESH_COMMITTED" and result["verified_committed"]
    assert result["clr_shadow199"]["status"] == "SHADOW_UNAVAILABLE"


@pytest.mark.parametrize("offset", [90, 15, 5])
def test_scheduled_odds_snapshot_is_independent_of_prediction_commit(event, monkeypatch, offset):
    settings, _, _, clock = event
    post = clock() + dt.timedelta(minutes=offset)
    values = {"entry_status": "started", "win_odds": 3.2, "place_low": 1.4, "place_high": 1.8}
    quote = {
        "source": "jra_official", "kind": "win_place_odds", "race_id": RACE,
        "race_date": DAY.isoformat(), "scheduled_post_at": post.isoformat(),
        "official_at": (clock() - dt.timedelta(seconds=20)).isoformat(),
        "observed_at": clock().isoformat(), "rows": [{"values": values}],
    }

    def run(action, day, race_id, output, settings, *, clock, backend):
        assert backend.require_early_sk == (offset == 90)
        backend.odds_capture = backend.quote_recorder(quote)
        assert backend.quote_recorder(quote) == backend.odds_capture
        return {"status": "NOT_READY", "requests_sent": 4}

    monkeypatch.setattr(pipeline, "run_service_native", run)
    result = scheduler.NativeBackend().race(
        settings, DAY, RACE, action="quote", event_key=f"prediction-{RACE}-123abcdead-{offset}",
        clock=clock,
    )
    assert result["verified_committed"] is False
    capture = result["official_win_place_snapshot"]
    assert capture["status"] == "CAPTURED"
    assert capture["file_sha"] == C.file_sha(capture["path"])
    assert capture["coverage"] == {"active_horses": 1, "win_quoted_horses": 1, "place_quoted_horses": 1}
    saved = C.sealed(C.read(capture["path"]), "quote_sha")
    assert saved["nominal_offset_minutes"] == offset
    assert saved["observed_seconds_to_post"] == offset * 60
    assert saved["rows"][0]["values"] == values


def test_committed_official_settlement_triggers_daily_scorer(event, monkeypatch):
    settings, calls, _, clock = event

    def settle(day, race_id, output, source, marker, *, clock):
        assert source == output / "settlement-source.json"
        assert marker == output / "settlement-receipt.committed.json"
        calls.append(("score", race_id))
        return {"status": "SCORED"}

    monkeypatch.setattr(score, "settle", settle)
    result = scheduler.NativeBackend().race(settings, DAY, RACE, action="results", event_key=f"results-{RACE}-123abcdead-15", clock=clock)
    assert calls == [("native", "results", None), ("score", RACE)]
    assert result["status"] == "NATIVE_RESULTS_COMMITTED"
    assert result["clr_shadow199"]["status"] == "SCORED"


def test_scope_uses_registered_races_and_retains_first_receipt(event):
    settings, _, _, _ = event
    entry_path = C.write(C.ROOT / "entry.json", {})
    config = {"entry_receipts": {DAY.isoformat(): {"path": str(entry_path), "file_sha": C.file_sha(entry_path)}}}
    scope = scheduler._shadow_scope(settings, config, DAY, {RACE: None})
    saved = C.sealed(C.read(scope["path"]), "scope_sha")
    assert saved["scheduled_race_ids"] == [RACE]
    assert saved["source_refs"] == {str(entry_path): C.file_sha(entry_path)}
    assert scheduler._shadow_scope(settings, config, DAY, {RACE: None}) == scope
    assert scheduler._shadow_scope(settings, config, DAY, {"202608050502": None})["status"] == "SHADOW_SCOPE_UNAVAILABLE"
    assert C.sealed(C.read(scope["path"]), "scope_sha") == saved
