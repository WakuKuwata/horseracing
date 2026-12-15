"""Full-roster runtime191 invariants and seal replay; no HTTP/DB or fits."""

import copy
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_production191 import relative as L

DAY = dt.date(2026, 11, 21)
BEFORE = dt.datetime(2026, 11, 20, 23, 30, tzinfo=dt.UTC)
AFTER = dt.datetime(2026, 11, 21, 4, tzinfo=dt.UTC)


def inputs(day=DAY, *, missing=False):
    keys = pd.DataFrame({"race_id": ["202605010101"] * 3,
                         "horse_id": ["2020000001", "2020000002", "2020000003"],
                         "horse_number": [1, 2, 3], "race_date": [day.isoformat()] * 3})
    obs = keys.copy()
    obs["kind"] = "CYB"
    obs["validated_values"] = ([{"workout_index": None, "finish_index": None}] * 3 if missing else
                               [{"workout_index": 10, "finish_index": 0}, {"workout_index": 20, "finish_index": 1}, {"workout_index": 100, "finish_index": 2}])
    p = keys.copy()
    for signal in list(L.R.SIGNALS.values())[2:]:
        p[signal] = [np.nan] * 3 if missing else [.2, .4, .8]
    return keys, obs, p


def test_projection_exact_frozen190_formula_and_entire_roster():
    keys, obs, p = inputs()
    actual, peers, audit = L.project_all(keys, obs, p)
    expected, _, _ = L.R.build_rows(keys, peers)
    assert actual.equals(expected)
    assert len(actual) == 3 and audit["declared_peer_rows"] == 3
    assert actual.loc[0, "jrdb190_r_workout_peer_median_delta"] == -50


def test_current_cancelled_peer_still_contributes_and_status_is_not_an_input():
    keys, obs, p = inputs()
    first, _, _ = L.project_all(keys, obs, p)
    changed = keys.assign(entry_status=["started", "cancelled", "excluded"], won=[1, 0, 0])
    second, _, _ = L.project_all(changed, obs, p)
    assert first.equals(second)


def test_legitimate_all_na_measurements_are_valid():
    keys, obs, p = inputs(missing=True)
    result, _, audit = L.project_all(keys, obs, p)
    assert result[list(L.R.PAIRED) + list(L.R.PRESSURE)].isna().all().all()
    assert result[L.R.META[0]].eq(3).all()
    assert result[list(L.R.META[1:])].eq(0).all().all()
    assert audit["CYB_raw_known"] == {s: 0 for s in list(L.R.SIGNALS.values())[:2]}


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate", "wrong_horse"])
def test_whole_declared_authorized_cyb_scope_must_match(kind):
    keys, obs, p = inputs()
    if kind == "missing":
        obs = obs.iloc[:2]
    elif kind == "extra":
        extra = obs.iloc[:1].copy()
        extra["horse_id"], extra["horse_number"] = "2020000004", 4
        obs = pd.concat([obs, extra])
    elif kind == "duplicate":
        obs = pd.concat([obs, obs.iloc[:1]])
    else:
        obs.loc[2, "horse_id"] = "2020999999"
    with pytest.raises(L.RelativeNotReady, match="CYB"):
        L.project_all(keys, obs, p)


def test_past_active_only_frame_is_rejected():
    keys, obs, p = inputs()
    with pytest.raises(L.RelativeNotReady, match="PAST_ROSTER"):
        L.project_all(keys, obs, p.iloc[:2])


def test_live_nonweekend_R_mask_matches_training_without_destroying_raw_audit():
    keys, obs, p = inputs(dt.date(2026, 11, 23))
    result, peers, audit = L.project_all(keys, obs, p)
    assert peers[list(L.R.SIGNALS.values())[:2]].isna().all().all()
    assert audit["CYB_raw_known"][L.R.SIGNALS["workout"]] == 3
    assert audit["CYB_usable_known"][L.R.SIGNALS["workout"]] == 0
    assert result[L.R.META[1]].eq(0).all()


def test_raw_declared_roster_uses_blood_ids_and_all_rows():
    rows = []
    for number in (1, 2, 3):
        raw = bytearray(b" " * 1022)
        raw[:8], raw[8:10], raw[10:18] = b"05261101", f"{number:02d}".encode(), f"2000000{number}".encode()
        rows.append(bytes(raw) + b"\r\n")
    roster = L.declared_roster(b"".join(rows), DAY)
    assert roster.horse_id.tolist() == ["2020000001", "2020000002", "2020000003"]
    assert roster.horse_number.tolist() == [1, 2, 3]
    assert len(roster) == 3


@pytest.mark.parametrize("offset", [0, 1])
def test_create_requires_strictly_before_nine_and_current_day(offset):
    at = dt.datetime.combine(DAY + dt.timedelta(days=offset), dt.time(9), L.JST)
    with pytest.raises(L.RelativeNotReady, match="0900|CURRENT_DAY"):
        L._now(lambda: at, DAY, creating=True)


def fixture_seal(tmp_path, monkeypatch, *, missing=False):
    monkeypatch.setattr(L, "ROOT", tmp_path)
    monkeypatch.setattr(L, "code_hashes", lambda: {"frozen": "source"})
    keys, obs, p = inputs(missing=missing)
    rows, peers, audit = L.project_all(keys, obs, p)
    audit.update({"full_declared_roster_sha": L.cohort_sha(keys), "decode_ready_at": BEFORE.isoformat(),
                  "authorized_at": BEFORE.isoformat(), "active_scope_not_used_for_peers": True})
    source = tmp_path / "parent-proof.json"
    source.write_text("{}")
    refs = {str(source): L.C.file_sha(source)}
    entry_rows = keys.assign(entry_status=["started", "started", "cancelled"])
    entry = {"day": DAY.isoformat(), "native_rows": entry_rows.to_dict("records"), "raw_sha256": {"KYI": "raw"}}
    context = {"morning_metadata": {"proof": 1}, "past_metadata": {"proof": 2},
               "entry_receipt_sha": L.records.identity_sha(entry), "entry_kyi_sha": "raw"}
    calls = []

    def build(*args, **kwargs):
        calls.append(kwargs)
        return rows.copy(), peers.copy(), copy.deepcopy(audit), refs.copy(), copy.deepcopy(context)

    monkeypatch.setattr(L, "_build", build)
    activation = {"relative_schema_sha": L.SCHEMA_SHA}
    out = tmp_path / "artifacts/source-adoption191/test-day"
    doc, path = L.create_relative(None, entry_receipt=entry, expected_entry_receipt_sha=L.records.identity_sha(entry),
                                  activation=activation, morning_metadata={}, past_metadata={}, out=out, clock=lambda: BEFORE)
    metadata = {"manifest_path": str(path), "file_sha": L.C.file_sha(path), "receipt_sha": doc["receipt_sha"]}
    activation["relative_inputs"] = {DAY.isoformat(): metadata}
    return keys, entry, activation, doc, path, metadata, calls


def test_seal_loader_returns_active_subset_in_requested_order_and_separate_cohort_audit(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    current = keys.iloc[[1, 0]].copy()
    current.index = [24, 13]
    loaded = L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation,
                             current_rows=current, clock=lambda: AFTER)
    assert loaded["frame"][L.KEYS].equals(current)
    assert loaded["audit"]["declared_rows"] == 3 and loaded["audit"]["requested_rows"] == 2
    assert loaded["audit"]["full_declared_roster_sha"] != loaded["audit"]["requested_prediction_universe_sha"]
    assert len(calls) == 2 and calls[0]["ready"] is None
    assert calls[1]["ready"] == BEFORE


def test_loader_default_active_scope_preserves_cancelled_peer_context(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    loaded = L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation, clock=lambda: AFTER)
    assert len(loaded["frame"]) == 2
    assert loaded["frame"].iloc[0].jrdb190_r_workout_peer_median_delta == -50


def test_seal_load_keeps_legitimate_na_and_does_not_fall_back_on_missing_measurement(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch, missing=True)
    loaded = L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation, clock=lambda: AFTER)
    assert loaded["frame"][list(L.R.PAIRED)].isna().all().all()


def test_unregistered_relative_input_is_typed_unavailable(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    activation["relative_inputs"] = {}
    with pytest.raises(L.RelativeNotReady, match="NOT_REGISTERED"):
        L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation, clock=lambda: AFTER)


def test_missing_requested_horse_refuses_whole_relative_projection(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    current = keys.iloc[:1].copy()
    current["horse_id"] = "2020999999"
    with pytest.raises(L.RelativeNotReady, match="NOT_DECLARED"):
        L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation,
                        current_rows=current, clock=lambda: AFTER)


def test_production_validation_checks_full_source_context_and_returns_current_subset(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    bundle = L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation, clock=lambda: AFTER)
    projection = SimpleNamespace(current_rows=keys.iloc[:1], audit={"cutoff": AFTER.isoformat(),
        "day": DAY.isoformat(), "entry_receipt_sha": L.records.identity_sha(entry), "entry_raw_sha256": {"KYI": "raw"}})
    frame = L.validate_relative(projection, bundle, activation)
    assert len(frame) == 1 and frame[L.KEYS].equals(keys.iloc[:1])
    projection.audit["entry_raw_sha256"]["KYI"] = "changed"
    with pytest.raises(L.RelativeNotReady, match="CONTEXT_DIFFERS"):
        L.validate_relative(projection, bundle, activation)


def test_source_or_frame_mutation_refuses_replay(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    Path(doc["frame"]["path"]).write_bytes(b"changed")
    with pytest.raises(L.RelativeNotReady, match="REPLAY_DIFFERS"):
        L.load_relative(metadata, history=None, entry_receipt=entry, activation=activation, clock=lambda: AFTER)


def test_public_loader_masks_untrusted_exception_messages(monkeypatch):
    def fail(*a, **k):
        raise KeyError("private content")
    monkeypatch.setattr(L, "_load", fail)
    with pytest.raises(L.RelativeNotReady, match="^RELATIVE_INPUT_INVALID$"):
        L.load_relative({}, history=None, entry_receipt={}, activation={})


def test_feature_schema_exports_exact190_R18_and_distinct_operational_schema():
    assert L.FEATURE_SCHEMA_SHA == L.R.SCHEMA_SHA
    assert L.R_FEATURES == L.R_NUM and len(L.R_NUM) == 18
    assert L.SCHEMA_SHA != L.FEATURE_SCHEMA_SHA


@pytest.mark.parametrize("missing_extra_cyb", [False, True])
def test_full_build_reauthorizes_extra_declared_horse_from_real_invented_T2_capsule(tmp_path, monkeypatch, missing_extra_cyb):
    """Real180 decoding/authorization, while past transport/history is invented.

    Existing180 seal covers only the first active horse. New191 must actually
    authorize the extra KYI horse and obtain its all-ID past values separately.
    """
    import io
    import zipfile
    from scripts.tests import test_source_exclusive180_morning as old
    from horseracing_scrape.jrdb.research179.receipts import make_archive_receipt, make_member_receipt

    monkeypatch.setattr(L, "ROOT", tmp_path)
    env = old.env.__wrapped__(tmp_path, monkeypatch)
    proof = env["proof"]
    for kind in ("KYI", "CYB"):
        prefix = kind.lower()
        first = proof["blobs"][proof[prefix + "_member"]["member_sha256"]]
        second = bytearray(first)
        second[8:10] = b"02"
        if kind == "KYI":
            second[10:18] = b"21100002"
        else:
            second[29:35] = b" 80 90"
        raw = first if kind == "CYB" and missing_extra_cyb else first + bytes(second)
        output = io.BytesIO()
        name = f"{kind}261121.txt"
        with zipfile.ZipFile(output, "w") as zipped:
            zipped.writestr(name, raw)
        packed = output.getvalue()
        archive = make_archive_receipt(packed, source_url_sha256=old.M.source_url_sha256(old.M.url_single(kind, DAY)),
                    requested_at="2026-11-20T23:20:00Z", fetched_at="2026-11-20T23:20:01Z",
                    processing_completed_at="2026-11-20T23:20:02Z", requested_variant="daily",
                    requested_kind=kind, requested_date=DAY)
        member = make_member_receipt(archive, name, raw, kind=kind, data_date=DAY)
        proof[prefix + "_archive"], proof[prefix + "_member"] = archive, member
        proof["blobs"][member["member_sha256"]] = raw
        proof["blobs"][archive["archive_sha256"]] = packed
    env["entry"]["raw_sha256"]["KYI"] = proof["kyi_member"]["member_sha256"]
    envelope, morning_path = old.create(env)
    activation = env["activation"]
    activation.update(relative_schema_sha=L.SCHEMA_SHA,
                      history_raw_rows_sha=env["hsha"], past_base_bundle={"invented": True})
    entry_path = tmp_path / "entry.json"
    L.C.write(entry_path, env["entry"])
    activation["entry_receipts"] = {DAY.isoformat(): {"path": str(entry_path),
        "file_sha": L.C.file_sha(entry_path), "semantic_sha": L.records.identity_sha(env["entry"])}}
    morning_meta = {"manifest_path": str(morning_path), "file_sha": L.C.file_sha(morning_path), "receipt_sha": envelope["receipt_sha"]}
    activation["morning_inputs"] = {DAY.isoformat(): morning_meta}
    past_file = tmp_path / "past-parent.json"
    past_file.write_text("{}")
    past_meta = {"manifest_path": str(past_file), "file_sha": L.C.file_sha(past_file), "receipt_sha": "invented"}
    activation["past_inputs"] = {DAY.isoformat(): past_meta}
    for name in ("history_raw", "history_manifest", "history_fast_seal"):
        path = tmp_path / (name + ".json")
        path.write_text("{}")
        activation[name + "_path"], activation[name + "_file_sha"] = str(path), L.C.file_sha(path)
    raw_kyi = proof["blobs"][proof["kyi_member"]["member_sha256"]]
    all_keys = L.declared_roster(raw_kyi, DAY)
    all_p = all_keys.copy()
    for signal in list(L.R.SIGNALS.values())[2:]:
        all_p[signal] = [.2, .8]
    past_frame = tmp_path / "past-active.parquet"
    all_p.iloc[:1].to_parquet(past_frame, index=False)
    monkeypatch.setattr(L.past, "load_past", lambda *a, **k: {"frame": all_p.iloc[:1].copy(),
        "seal": {"audit": {"source_metadata": {}}, "frame_path": str(past_frame), "frame_file_sha": L.C.file_sha(past_frame)}})
    witnessed = []

    def all_history(roster, *args):
        witnessed.append(set(roster.horse_id))
        assert set(roster.horse_id) == {"2021100001", "2021100002"}
        return all_p.copy(), {}

    monkeypatch.setattr(L, "_all_past", all_history)
    observed_scopes = []
    original_observations = old.M._observations

    def observe_scope(base, *args, **kwargs):
        observed_scopes.append(len(base))
        return original_observations(base, *args, **kwargs)

    monkeypatch.setattr(old.M, "_observations", observe_scope)
    if missing_extra_cyb:
        with pytest.raises(L.RelativeNotReady):
            L.create_relative(env["history"], entry_receipt=env["entry"], expected_entry_receipt_sha=L.records.identity_sha(env["entry"]),
                activation=activation, morning_metadata=morning_meta, past_metadata=past_meta,
                out=tmp_path / "artifacts/source-adoption191/missing-extra", clock=lambda: BEFORE)
        assert not witnessed
        assert 2 in observed_scopes
    else:
        rows, peers, audit, refs, context = L._build(env["history"], env["entry"], activation, morning_meta, past_meta,
                                                  clock=lambda: BEFORE, ready=None, authorized=None)
        assert witnessed == [{"2021100001", "2021100002"}]
        assert len(rows) == 2 and len(env["entry"]["native_rows"]) == 1
        assert rows.iloc[0].jrdb190_r_workout_peer_median_delta == -15
        assert peers.iloc[1][L.R.SIGNALS["workout"]] == 80
        assert audit["decode_ready_at"] == BEFORE.isoformat()
        assert audit["full_declared_roster_sha"] == L.cohort_sha(all_keys)
        assert 2 in observed_scopes


def test_daily_roster_can_restrict_only_whole_registered_races():
    rows = []
    for key, number in ((b"05261101", 1), (b"05261101", 2), (b"05261102", 3)):
        raw = bytearray(b" " * 1022)
        raw[:8], raw[8:10], raw[10:18] = key, f"{number:02d}".encode(), f"2000000{number}".encode()
        rows.append(bytes(raw) + b"\r\n")
    selected = L.declared_roster(b"".join(rows), DAY, race_ids={"202605010101"})
    assert selected.horse_number.tolist() == [1, 2]
    with pytest.raises(L.RelativeNotReady, match="REGISTERED_RACE"):
        L.declared_roster(b"".join(rows), DAY, race_ids={"202605010112"})


def test_all_past_helper_requests_every_declared_id_and_keeps_nonactive_history(tmp_path, monkeypatch):
    keys, _, _ = inputs()
    facts = keys.copy()
    facts["race_date"] = "2026-11-14"
    facts["race_id"] = "202605010201"
    facts["source_exists"] = True
    for signal in L.past.METRICS:
        facts[signal] = [.2, .4, .8]
    proof_path = tmp_path / "formal-originals.json"
    proof_path.write_text('{"selected":[]}')
    facts_path = tmp_path / "facts.parquet"
    facts.to_parquet(facts_path, index=False)
    bundle_path = tmp_path / "base.json"
    bundle_path.write_text('{}')
    base = {"observed_at": "2026-11-20T22:00:00Z", "proof_path": str(proof_path),
            "proof_file_sha": L.C.file_sha(proof_path), "facts_path": str(facts_path),
            "facts_file_sha": L.C.file_sha(facts_path)}
    raw = keys.iloc[:1].copy()
    raw["race_date"] = "2026-11-01"
    monkeypatch.setattr(L.past, "_history", lambda *a: raw)
    monkeypatch.setattr(L.past, "required_days", lambda *a: [])
    requested = []

    def open_base(metadata, clock, *, horse_ids):
        requested.append(horse_ids)
        return base, facts.copy()

    monkeypatch.setattr(L.past, "_open_base", open_base)
    activation = {"past_base_bundle": {"manifest_path": str(bundle_path), "file_sha": L.C.file_sha(bundle_path)}}
    result, refs = L._all_past(keys, raw, activation, {}, lambda: BEFORE, DAY)
    assert requested == [set(keys.horse_id)]
    assert result[L.R.SIGNALS["early_position"]].tolist() == [.2, .4, .8]
    assert len(result) == 3 and len(raw) == 1


def test_registration_replays_under_shared_lock_and_only_adds_relative_pointer(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    activation.pop("relative_inputs")
    original = copy.deepcopy(activation)
    config_path = tmp_path / "activation.json"
    original["activation_sha"] = L.records.identity_sha(original)
    L.C.write(config_path, original)
    actual = L.register_relative(config_path, path, history=None, entry_receipt=entry, clock=lambda: BEFORE)
    loaded = L.past.sealed(L.C.read(config_path), "activation_sha")
    assert actual == metadata
    assert loaded["relative_inputs"] == {DAY.isoformat(): metadata}
    assert {k: v for k, v in loaded.items() if k not in {"activation_sha", "relative_inputs"}} == activation
    assert config_path.with_name(config_path.name + ".morning180.lock").is_file()


def test_registration_crossing_cutoff_restores_exact_config_and_marks_unusable(tmp_path, monkeypatch):
    keys, entry, activation, doc, path, metadata, calls = fixture_seal(tmp_path, monkeypatch)
    activation.pop("relative_inputs")
    activation["activation_sha"] = L.records.identity_sha(activation)
    config_path = tmp_path / "activation.json"
    L.C.write(config_path, activation)
    original_bytes = config_path.read_bytes()
    count = 0

    def clock():
        nonlocal count
        count += 1
        return BEFORE if count <= 3 else AFTER

    with pytest.raises(L.RelativeNotReady, match="0900"):
        L.register_relative(config_path, path, history=None, entry_receipt=entry, clock=clock)
    assert config_path.read_bytes() == original_bytes
    assert path.with_name("unusable.json").is_file()
