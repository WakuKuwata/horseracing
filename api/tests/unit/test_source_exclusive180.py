import datetime as dt
import json
import uuid
from types import SimpleNamespace as Row

import pytest

from horseracing_api import source_exclusive180 as A


def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ROOT", tmp_path)
    folder = tmp_path / "artifacts/source-exclusive180/service"
    folder.mkdir(parents=True)
    path = folder / "compute-receipt.json"
    now = dt.datetime(2026, 11, 21, 1, 0, 1, tzinfo=dt.UTC)
    obs = now - dt.timedelta(seconds=1)
    run = uuid.uuid4()
    version = A.C.MODEL_VERSIONS["win77"]
    rid = "202605050501"
    predictions = [
        dict(
            race_id=rid,
            horse_id=f"202000000{n}",
            horse_number=n,
            p_raw=p,
            odds=3.0,
            expected_return=3 * p,
            p_top2_raw=p + 0.2,
            p_top3_raw=p + 0.4,
        )
        for n, p in ((1, 0.2), (2, 0.3))
    ]
    receipt = dict(
        kind="SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1",
        status="PREPARED",
        source_contract_sha=A.C.CONTRACT_SHA,
        source_contract_version=A.C.VERSION,
        race_id=rid,
        race_date="2026-11-21",
        model_version=version,
        run_id=str(run),
        computed_at=now.isoformat(),
        binding_sha="b" * 64,
        activation_sha="c" * 64,
        model_config_file_sha="d" * 64,
        field=[
            {
                **{k: r[k] for k in ("race_id", "horse_id", "horse_number")},
                "odds_used": r["odds"],
                "odds_observed_at": obs.isoformat(),
            }
            for r in predictions
        ],
        predictions=predictions,
    )
    receipt["receipt_sha"] = A.C.digest(receipt)
    path.write_text(json.dumps(receipt))
    sha = A.C.file_sha(path)
    marker = dict(
        kind="SOURCE_EXCLUSIVE180_COMMIT_V1",
        status="COMMITTED",
        source_contract_sha=A.C.CONTRACT_SHA,
        source_contract_version=A.C.VERSION,
        race_id=rid,
        model_version=version,
        run_id=str(run),
        receipt_path=str(path),
        receipt_file_sha=sha,
        receipt_sha=receipt["receipt_sha"],
        written=2,
    )
    marker["commit_sha"] = A.C.digest(marker)
    (folder / "compute-receipt.committed.json").write_text(json.dumps(marker))
    rows = [
        Row(
            race_id=rid,
            horse_id=r["horse_id"],
            horse_number=r["horse_number"],
            run_id=run,
            model_version=version,
            booster=str(path),
            booster_sha256=sha,
            win_prob=r["p_raw"],
            odds_used=r["odds"],
            expected_return=r["expected_return"],
            odds_observed_at=obs,
            computed_at=now,
            result_pending_at_compute=True,
            logic_version="native180:" + receipt["binding_sha"],
        )
        for r in predictions
    ]
    activation = dict(
        activation_sha=receipt["activation_sha"],
        history_watermark={"verified_through": "2026-11-15"},
    )
    quality = dict(heads={"win77": "PASS", "win100": "PASS", "top2": "PASS", "top3": "PASS"})
    return rows, receipt, activation, quality, folder


def test_native_receipt_and_confirmed_whole_field(tmp_path, monkeypatch):
    rows, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    assert (
        A.verified_receipt(
            rows, activation=activation, quality=quality, activation_file_sha="d" * 64
        )
        == receipt
    )
    rows[0].win_prob += 0.01
    with pytest.raises(ValueError, match="VALUES_DIFFER"):
        A.verified_receipt(
            rows, activation=activation, quality=quality, activation_file_sha="d" * 64
        )


@pytest.mark.parametrize("body", [None, [], 3, "invalid-object"])
def test_malformed_compute_json_is_typed_unavailable(tmp_path, monkeypatch, body):
    rows, _, activation, quality, folder = bundle(tmp_path, monkeypatch)
    (folder / "compute-receipt.json").write_text(json.dumps(body))
    for row in rows:
        row.booster_sha256 = A.C.file_sha(folder / "compute-receipt.json")
    setup(monkeypatch, rows, activation, quality)
    got = A.source_race(race(), None, policy={})
    assert got.status == "unavailable" and got.reason == "source_unavailable"


def test_unconfirmed_commit_never_becomes_available(tmp_path, monkeypatch):
    rows, _, activation, quality, folder = bundle(tmp_path, monkeypatch)
    (folder / "compute-receipt.committed.json").unlink()
    setup(monkeypatch, rows, activation, quality)
    assert A.source_race(race(), None, policy={}).status == "unavailable"


@pytest.mark.parametrize("exception", [ValueError, A.C.SourceNotReady])
def test_external_uppercase_exception_text_is_never_exposed(tmp_path, monkeypatch, exception):
    rows, _, activation, quality, _ = bundle(tmp_path, monkeypatch)
    setup(monkeypatch, rows, activation, quality)
    def reject(*args, **kwargs):
        raise exception("PRIVATE_MEMBER_TOKEN_123")
    monkeypatch.setattr(A, "read_activation", reject)
    result = A.source_race(race(), None, policy={})
    assert result.source.reason == "SOURCE_INPUT_OR_RECEIPT_NOT_READY"
    assert "PRIVATE_MEMBER" not in result.model_dump_json()


def race():
    return Row(
        race_id="202605050501",
        race_date=dt.date(2026, 11, 21),
        venue_code="05",
        race_number=1,
        post_time=None,
    )


def setup(monkeypatch, rows, activation, quality):
    monkeypatch.setattr(A, "read_activation", lambda *a: (activation, quality, "d" * 64))
    monkeypatch.setattr(A, "archive_fence", lambda *a: dt.date(2026, 11, 16))
    calls = []

    def query(_s, _r, *, model_version):
        assert model_version in A.C.MODEL_VERSIONS.values(), "legacy version read prohibited"
        calls.append(model_version)
        return rows if model_version == rows[0].model_version else []

    monkeypatch.setattr(A, "market_ev_rows", query)
    monkeypatch.setattr(
        A, "started_win_odds_by_horse", lambda *a: {r.horse_id: r.odds_used for r in rows}
    )
    monkeypatch.setattr(
        A, "current_entry_keys", lambda *a: {(r.horse_id, r.horse_number) for r in rows}
    )
    return calls


def test_day_uses_validated_snapshot_once_without_second_query(tmp_path, monkeypatch):
    rows, _, activation, quality, _ = bundle(tmp_path, monkeypatch)
    calls = setup(monkeypatch, rows, activation, quality)
    monkeypatch.setattr(A, "runtime_policy", lambda: ({}, True))
    monkeypatch.setattr(A, "races_on_date", lambda *a: [race()])
    monkeypatch.setattr(A, "race_ids_with_results", lambda *a: set())
    got = A.market_ev_day(race().race_date, None)
    assert calls == list(A.C.MODEL_VERSIONS.values())
    assert got.n_available == 1 and got.items[0].model_version == rows[0].model_version


@pytest.mark.parametrize("kind", ["renumbered", "nonfinite_price"])
def test_strict_current_keys_and_finite_price(tmp_path, monkeypatch, kind):
    rows, _, activation, quality, _ = bundle(tmp_path, monkeypatch)
    setup(monkeypatch, rows, activation, quality)
    if kind == "renumbered":
        monkeypatch.setattr(
            A, "current_entry_keys", lambda *a: {(r.horse_id, 3 - r.horse_number) for r in rows}
        )
    else:
        monkeypatch.setattr(
            A, "started_win_odds_by_horse", lambda *a: {r.horse_id: float("nan") for r in rows}
        )
    assert A.source_race(race(), None, policy={}).status == "unavailable"


def test_individually_qualified_top3_survives_rejected_top2(tmp_path, monkeypatch):
    rows, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    quality["heads"]["top2"] = "FAIL"
    setup(monkeypatch, rows, activation, quality)
    result = A.source_race(race(), None, policy={})
    assert result.status == "available"
    assert result.independent_heads.status == "partial"
    assert result.independent_heads.reason == "top2_quality_not_pass"
    assert all(h.top2_prob is None for h in result.horses)
    assert [h.top3_prob for h in result.horses] == [r["p_top3_raw"] for r in receipt["predictions"]]


def test_known_probability_order_violation_hides_the_whole_race(tmp_path, monkeypatch):
    _, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    quality["heads"]["top2"] = "FAIL"
    receipt["predictions"][0]["p_top3_raw"] = 0.1
    record = A._head_record(receipt, activation, quality)
    assert record["info"]["status"] == "unavailable"
    assert record["info"]["reason"] == "inconsistent_probabilities"
    assert all(v["top2_prob"] is None and v["top3_prob"] is None for v in record["horses"].values())


def test_archive_fence_uses_first_cutover_after_configuration_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ROOT", tmp_path)
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"source_mode_started_at": "2026-11-15T16:00:00+00:00",
                                "activated_at": "2026-11-21T00:00:00+00:00"}))
    monkeypatch.setenv("HORSERACING_SOURCE180_MODEL_CONFIG", str(path))
    checked = []
    monkeypatch.setattr(A, "read_activation", lambda policy, day: checked.append(day))
    assert A.archive_fence({}) == dt.date(2026, 11, 16)
    assert checked == [dt.date(2026, 11, 16)]


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_only_pre_cutover_dates_read_legacy_saved_predictions(tmp_path, monkeypatch, offset):
    rows, _, activation, quality, _ = bundle(tmp_path, monkeypatch)
    native_queries = setup(monkeypatch, rows, activation, quality)
    day = dt.date(2026, 11, 16) + dt.timedelta(days=offset)
    target = race()
    target.race_date = day
    monkeypatch.setattr(A, "runtime_policy", lambda: ({}, True))
    monkeypatch.setattr(A, "get_race", lambda *a: target)
    calls = []
    def old(*args):
        calls.append(args)
        return A.MarketEvUnavailable(status="unavailable", race_id=target.race_id,
                                    reason="not_computed", threshold=1.0)
    monkeypatch.setattr(A.legacy, "race_market_ev", old)
    result = A.race_market_ev(target.race_id, None)
    assert len(calls) == int(offset < 0)
    if offset < 0:
        assert not native_queries
        assert result.source.status == "legacy_historical"
        assert result.source.source_contract_version is None
        assert result.source.allowed_sources == []
    else:
        assert native_queries
        assert result.source.status == "unavailable"


@pytest.mark.parametrize("error", [ValueError("INVALID"), KeyError("broken"), TypeError("broken")])
def test_invalid_archive_gate_never_reads_either_series(tmp_path, monkeypatch, error):
    rows, _, activation, quality, _ = bundle(tmp_path, monkeypatch)
    native_queries = setup(monkeypatch, rows, activation, quality)
    monkeypatch.setattr(A, "runtime_policy", lambda: ({}, True))
    def reject(*args):
        raise error
    monkeypatch.setattr(A, "archive_fence", reject)
    monkeypatch.setattr(A, "get_race", lambda *a: race())
    monkeypatch.setattr(A, "races_on_date", lambda *a: [race()])
    monkeypatch.setattr(A.legacy, "race_market_ev", lambda *a: pytest.fail("legacy read"))
    monkeypatch.setattr(A.legacy, "market_ev_day", lambda *a: pytest.fail("legacy read"))
    assert A.race_market_ev(race().race_id, None).source.reason == "SOURCE_POLICY_NOT_READY"
    result = A.market_ev_day(race().race_date, None)
    assert result.source.reason == "SOURCE_POLICY_NOT_READY" and result.n_available == 0
    assert not native_queries


def test_native_receipt_survives_later_entry_registration_only_with_pinned_snapshot(tmp_path, monkeypatch):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    snapshot = {"activation_sha": receipt["activation_sha"], "registration_sha": "reg",
                "quality_file_sha": "quality"}
    snapshot_path = folder / "model-config-snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot))
    receipt.update(model_config_snapshot_path=str(snapshot_path),
                   model_config_file_sha=A.C.file_sha(snapshot_path))
    receipt.pop("receipt_sha")
    receipt["receipt_sha"] = A.C.digest(receipt)
    (folder / "compute-receipt.json").write_text(json.dumps(receipt))
    sha = A.C.file_sha(folder / "compute-receipt.json")
    for row in rows:
        row.booster_sha256 = sha
    marker_path = folder / "compute-receipt.committed.json"
    marker = json.loads(marker_path.read_text())
    marker.update(receipt_file_sha=sha, receipt_sha=receipt["receipt_sha"])
    marker.pop("commit_sha")
    marker["commit_sha"] = A.C.digest(marker)
    marker_path.write_text(json.dumps(marker))
    activation.update(activation_sha="new", registration_sha="reg", quality_file_sha="quality")
    checked = []
    monkeypatch.setattr(A.C, "validate_activation", lambda value, **kw: checked.append((value, kw)))
    assert A.verified_receipt(rows, activation=activation, quality=quality,
                              activation_file_sha="updated") == receipt
    assert checked[0][0] == snapshot and checked[0][1]["day"] == race().race_date
    assert A._head_record(receipt, activation, quality)["info"]["activation_sha256"] == receipt["activation_sha"]
    snapshot_path.write_text(json.dumps({**snapshot, "registration_sha": "different"}))
    with pytest.raises(ValueError, match="SOURCE_ACTIVATION_SNAPSHOT_CHANGED"):
        A.verified_receipt(rows, activation=activation, quality=quality,
                           activation_file_sha="updated")


# --- 210: user-authorized display of a top2 head whose registered quality gate says FAIL ---


def authorized(tmp_path, activation, quality, receipt):
    from horseracing_eval import head_display210 as D

    evidence = tmp_path / "top2-display-evidence.json"
    evidence.write_text("{}")
    quality["heads"]["top2"] = "FAIL"
    quality["registration_sha"] = "e" * 64
    activation.update(
        quality_file_sha="f" * 64,
        registration_sha="e" * 64,
        completed_receipt_shas={"top2": ["1" * 64, "2" * 64, "3" * 64]},
    )
    signed = {
        **activation,
        D.KEY: D.build(
            activation, quality, authorized_on=dt.date(2026, 11, 20),
            effective_from=dt.date(2026, 11, 21), evidence_path=evidence,
        ),
    }
    record = {"basis": D.BASIS, "authorization_sha": signed[D.KEY]["authorization_sha"]}
    receipt["prediction_audit"] = {"hidden_heads": {}, "head_display": {"top2": record}}
    return signed


def rewrite(folder, rows, receipt):
    """Store a changed receipt the way the service would have: new seals, marker and row pins."""
    receipt.pop("receipt_sha", None)
    receipt["receipt_sha"] = A.C.digest(receipt)
    path = folder / "compute-receipt.json"
    path.write_text(json.dumps(receipt))
    sha = A.C.file_sha(path)
    marker = json.loads((folder / "compute-receipt.committed.json").read_text())
    marker.pop("commit_sha")
    marker.update(receipt_file_sha=sha, receipt_sha=receipt["receipt_sha"])
    marker["commit_sha"] = A.C.digest(marker)
    (folder / "compute-receipt.committed.json").write_text(json.dumps(marker))
    for row in rows:
        row.booster_sha256 = sha


def test_user_authorized_failed_top2_is_shown_with_its_own_reason(tmp_path, monkeypatch):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    signed = authorized(tmp_path, activation, quality, receipt)
    rewrite(folder, rows, receipt)
    setup(monkeypatch, rows, signed, quality)
    result = A.source_race(race(), None, policy={})
    assert result.status == "available"
    assert result.independent_heads.status == "available"
    assert result.independent_heads.reason == "top2_quality_fail_user_authorized"
    assert [h.top2_prob for h in result.horses] == [r["p_top2_raw"] for r in receipt["predictions"]]
    assert [h.top3_prob for h in result.horses] == [r["p_top3_raw"] for r in receipt["predictions"]]
    assert {h.heads_reason for h in result.horses} == {"top2_quality_fail_user_authorized"}
    assert [h.expected_return for h in result.horses] == [
        r["expected_return"] for r in receipt["predictions"]
    ]


def test_prediction_stored_before_the_authorization_is_never_requalified(tmp_path, monkeypatch):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    signed = authorized(tmp_path, activation, quality, receipt)
    del receipt["prediction_audit"]["head_display"]
    rewrite(folder, rows, receipt)
    setup(monkeypatch, rows, signed, quality)
    result = A.source_race(race(), None, policy={})
    assert result.independent_heads.status == "partial"
    assert result.independent_heads.reason == "top2_quality_not_pass"
    assert all(h.top2_prob is None for h in result.horses)
    assert [h.top3_prob for h in result.horses] == [r["p_top3_raw"] for r in receipt["predictions"]]


def test_authorization_missing_from_the_settings_of_the_day_hides_top2(tmp_path, monkeypatch):
    _, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    authorized(tmp_path, activation, quality, receipt)
    record = A._head_record(receipt, activation, quality)  # settings without the authorization
    assert record["info"]["reason"] == "top2_quality_not_pass"
    assert all(v["top2_prob"] is None for v in record["horses"].values())


@pytest.mark.parametrize("column,value", [("p_top2_raw", 0.1), ("p_top2_raw", 0.95), ("p_top2_raw", 1.2)])
def test_authorized_top2_order_violation_hides_the_whole_race(tmp_path, monkeypatch, column, value):
    _, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    signed = authorized(tmp_path, activation, quality, receipt)
    receipt["predictions"][0][column] = value  # below win, above top3, above 1
    record = A._head_record(receipt, signed, quality)
    assert record["info"]["status"] == "unavailable"
    assert record["info"]["reason"] == "inconsistent_probabilities"
    assert all(v["top2_prob"] is None and v["top3_prob"] is None for v in record["horses"].values())


def test_authorized_top2_at_the_equality_boundaries_is_kept(tmp_path, monkeypatch):
    _, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    signed = authorized(tmp_path, activation, quality, receipt)
    receipt["predictions"][0]["p_top2_raw"] = receipt["predictions"][0]["p_raw"]
    receipt["predictions"][1]["p_top2_raw"] = receipt["predictions"][1]["p_top3_raw"]
    record = A._head_record(receipt, signed, quality)
    assert record["info"]["status"] == "available"
    assert [v["top2_prob"] for v in record["horses"].values()] == [0.2, 0.7]


def test_authorized_top2_withheld_alone_keeps_top3_and_says_why(tmp_path, monkeypatch):
    _, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    signed = authorized(tmp_path, activation, quality, receipt)
    top3 = [row["p_top3_raw"] for row in receipt["predictions"]]
    for row in receipt["predictions"]:
        row["p_top2_raw"] = None  # the computation withheld top2 alone (it broke the order)
    record = A._head_record(receipt, signed, quality)
    assert record["info"]["status"] == "partial"
    assert record["info"]["reason"] == "top2_authorized_order_invalid"
    assert [v["top3_prob"] for v in record["horses"].values()] == top3
    assert {v["top2_prob"] for v in record["horses"].values()} == {None}
    assert {v["heads_reason"] for v in record["horses"].values()} == {"top2_authorized_order_invalid"}


def test_authorized_race_without_stored_place_values_is_plainly_unavailable(tmp_path, monkeypatch):
    _, receipt, activation, quality, _ = bundle(tmp_path, monkeypatch)
    signed = authorized(tmp_path, activation, quality, receipt)
    for row in receipt["predictions"]:
        row["p_top2_raw"] = row["p_top3_raw"] = None  # the computation hid the race (raw order)
    record = A._head_record(receipt, signed, quality)
    assert record["info"]["status"] == "unavailable"
    assert record["info"]["reason"] == "native_heads_unavailable"
    assert {v["heads_reason"] for v in record["horses"].values()} == {"native_heads_unavailable"}
