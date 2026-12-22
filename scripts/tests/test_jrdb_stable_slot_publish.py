from contextlib import nullcontext
import datetime as dt
from types import SimpleNamespace

from horseracing_eval import stable_slots
from scripts import jrdb_10am_purchase_live as ten_am, jrdb_stable_slot_publish as writer
from scripts.jrdb_morning184 import common, scheduler
from scripts.source_exclusive180 import service


def test_ten_am_capture_dispatches_stable_model_without_loading_legacy_models(tmp_path, monkeypatch):
    day = dt.date(2026, 12, 5)
    nominal = dt.datetime.combine(day, dt.time(10), ten_am.JST)
    clock = lambda: nominal + dt.timedelta(seconds=15)
    rid = "202605050912"
    post = nominal + dt.timedelta(hours=3)
    monkeypatch.setattr(common, "ROOT", tmp_path)
    output = tmp_path / "service"
    release_path = tmp_path / "release.json"
    policy = tmp_path / "policy.json"
    common.write(policy, {"status": "active"})
    common.write(release_path, common.seal({
        "status": "ACTIVE", "purchase_rule": ten_am.PURCHASE_RULE,
        "source_policy": ten_am.ref(policy), "first_day": str(day), "last_day": str(day),
    }, "release_sha"))
    monkeypatch.setattr(ten_am, "OUTPUT", output)
    monkeypatch.setattr(ten_am, "RELEASE", release_path)
    common.write(stable_slots.activation_path(tmp_path), stable_slots.seal({
        "schema_version": stable_slots.SCHEMA,
        "activated_at": (nominal-dt.timedelta(minutes=30)).isoformat(),
    }, "activation_sha"))
    entry = {"native_rows": [{"race_id": rid, "track_type": "芝"}]}
    receipt = common.write(tmp_path / "entries.json", entry)
    config = {"official_calendar": {"venues_by_day": {str(day): ["05"]}},
              "entry_receipts": {str(day): {"path": str(receipt), "file_sha": common.file_sha(receipt),
                                           "semantic_sha": common.digest(entry)}}}
    monkeypatch.setattr(common, "load_settings", lambda _path: (
        {"policy_path": str(policy), "enabled": True}, config, {"capture_only_dates": [str(day)]},
    ))
    monkeypatch.setattr(scheduler, "registered_races", lambda *_: {rid: post})
    monkeypatch.setattr(scheduler.NativeBackend, "posts", lambda _self, _settings, _day, races: races)
    monkeypatch.setattr(service, "runtime_deadline", lambda **_: nullcontext())
    collector = SimpleNamespace(fetcher=SimpleNamespace(requests_sent=2))
    monkeypatch.setattr(ten_am, "collector_session", lambda *_, **__: nullcontext(collector))
    monkeypatch.setattr(ten_am, "prepare_official_context", lambda *_: {})
    monkeypatch.setattr(ten_am, "capture_quotes", lambda *_, **__: ({rid: "page"}, {rid: {"status": "CAPTURED"}}))
    quote = {"win_odds_receipt_sha": "pinned"}
    monkeypatch.setattr(ten_am, "collect_bound_quote", lambda *_: {
        "win_place_quotes": {rid: quote}, "receipt_shas": ["pinned"],
    })

    def legacy(*_, **__):
        raise AssertionError("Legacy payout or winner model was loaded")

    monkeypatch.setattr(ten_am, "load_release", legacy)
    monkeypatch.setattr(service, "load_runtime", legacy)
    issued = []

    def publish(raw, out, capture_day, race_id, offset, *, clock):
        assert (raw, capture_day, race_id, offset) == (quote, day, rid, None)
        assert clock() < post and out.name == rid
        issued.append(race_id)
        return {"status": "STABLE_SLOT_PUBLISHED", "model_version": stable_slots.stable.REFINED_MODEL}

    monkeypatch.setattr(writer, "publish", publish)
    result = ten_am.run(send=True, clock=clock)
    assert issued == [rid]
    assert result["status"] == "PUBLISHED" and result["published_races"] == 1
    assert result["race_results"][rid]["model_version"] == stable_slots.stable.REFINED_MODEL
