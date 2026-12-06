"""The API separates187 blend quality,183 fallback quality, and original180 quality."""

import copy
import datetime as dt
import json

import pytest
from horseracing_api import source_exclusive180 as A
from horseracing_eval import jrdb_production187 as B50

from tests.unit.test_source_exclusive180 import bundle


def persist(rows, receipt, folder):
    receipt["receipt_sha"] = A.C.digest({k: v for k, v in receipt.items() if k != "receipt_sha"})
    path = folder / "compute-receipt.json"
    path.write_text(json.dumps(receipt))
    sha = A.C.file_sha(path)
    marker_path = folder / "compute-receipt.committed.json"
    marker = json.loads(marker_path.read_bytes())
    marker.update(
        model_version=receipt["model_version"],
        receipt_file_sha=sha,
        receipt_sha=receipt["receipt_sha"],
    )
    marker["commit_sha"] = A.C.digest({k: v for k, v in marker.items() if k != "commit_sha"})
    marker_path.write_text(json.dumps(marker))
    for row in rows:
        row.model_version = receipt["model_version"]
        row.booster_sha256 = sha


def path_quality(root, namespace, release, quality):
    folder = root / f"artifacts/{namespace}/{release}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "quality.json"
    path.write_text(json.dumps(quality))
    return path, A.C.file_sha(path)


def historical_bundle(tmp_path, monkeypatch, head):
    rows, receipt, activation, base_quality, folder = bundle(tmp_path, monkeypatch)
    old_quality = copy.deepcopy(base_quality)
    if head == "win112":
        old_quality["adopted_heads"] = {"win112": "PASS"}
    namespace = "source-adoption183" if head == "win112" else "source-exclusive180"
    old_path, old_sha = path_quality(tmp_path, namespace, "previous", old_quality)
    parent183 = tmp_path / "artifacts/source-adoption183/previous/promotion.json"
    parent187 = tmp_path / "artifacts/source-adoption187/current/promotion.json"
    snapshot = {
        "activation_sha": receipt["activation_sha"],
        "registration_sha": "base-reg",
        "quality_file_sha": old_sha,
    }
    if head == "win112":
        snapshot["jrdb112_adoption"] = {"promotion_path": str(parent183)}
    snapshot_path = folder / "previous-config.json"
    snapshot_path.write_text(json.dumps(snapshot))
    receipt.update(
        model_version=A.C.MODEL_VERSIONS[head],
        model_config_snapshot_path=str(snapshot_path),
        model_config_file_sha=A.C.file_sha(snapshot_path),
    )
    persist(rows, receipt, folder)
    activation.update(
        activation_sha="current187",
        registration_sha="base-reg",
        quality_file_sha="quality187",
        jrdb112_adoption={"promotion_path": str(parent183)},
        jrdb_b50_adoption={"promotion_path": str(parent187)},
    )
    current_quality = copy.deepcopy(base_quality)
    current_quality.update(adopted_heads={"win112": "PASS"}, blended_heads={"winB50": "PASS"})
    key = "previous" if head == "win112" else "base"
    current_quality.update(
        {key + "_quality_path": str(old_path), key + "_quality_file_sha": old_sha}
    )
    checked = []
    monkeypatch.setattr(
        A.C, "validate_activation", lambda value, **kwargs: checked.append((value, kwargs))
    )
    return rows, receipt, activation, current_quality, folder, old_path, old_quality, checked


def test_blend_quality_is_scoped_to_its_exact187_promotion_release(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ROOT", tmp_path)
    path, _ = path_quality(tmp_path, "source-adoption187", "release", {})
    activation = {
        "jrdb_b50_adoption": {"promotion_path": str(path.parent / "promotion.json")},
        "jrdb112_adoption": {
            "promotion_path": str(tmp_path / "artifacts/source-adoption183/old/promotion.json")
        },
    }
    assert A._quality_artifact(path, activation) == path
    other, _ = path_quality(tmp_path, "source-adoption187", "other", {})
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_QUALITY_PATH_INVALID"):
        A._quality_artifact(other, activation)
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_QUALITY_PATH_INVALID"):
        A._quality_artifact(path, {"jrdb112_adoption": activation["jrdb112_adoption"]})
    old, _ = path_quality(tmp_path, "source-adoption183", "old", {})
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_QUALITY_PATH_INVALID"):
        A._quality_artifact(old, activation)
    assert A._quality_artifact(old, {"jrdb112_adoption": activation["jrdb112_adoption"]}) == old


@pytest.mark.parametrize("state", [None, "FAIL", "INSUFFICIENT", "PASS"])
def test_b50_receipt_requires_its_own_blended_head_quality(tmp_path, monkeypatch, state):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    receipt["model_version"] = A.C.MODEL_VERSIONS["winB50"]
    persist(rows, receipt, folder)
    quality["adopted_heads"] = {"win112": "PASS"}
    quality["heads"]["winB50"] = "PASS"  # An unrelated table cannot authorize the blend.
    monkeypatch.setattr(A, "validate_blend", lambda *args, **kwargs: None)
    if state is not None:
        quality["blended_heads"] = {"winB50": state}
    if state == "PASS":
        assert (
            A.verified_receipt(
                rows, activation=activation, quality=quality, activation_file_sha="d" * 64
            )
            == receipt
        )
    else:
        with pytest.raises(A.C.SourceNotReady, match="SOURCE_HEAD_NOT_QUALIFIED"):
            A.verified_receipt(
                rows, activation=activation, quality=quality, activation_file_sha="d" * 64
            )


def test_old183_receipt_uses_previous183_quality_under187(tmp_path, monkeypatch):
    rows, receipt, a, q, _, old_path, old_quality, checked = historical_bundle(
        tmp_path, monkeypatch, "win112"
    )
    q["adopted_heads"] = {"win112": "FAIL"}
    q["blended_heads"] = {"winB50": "FAIL"}
    assert (
        A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="new187-config")
        == receipt
    )
    assert checked[0][1]["quality"] == old_quality
    assert checked[0][1]["quality_file_sha"] == A.C.file_sha(old_path)
    assert "jrdb112_adoption" in checked[0][0] and "jrdb_b50_adoption" not in checked[0][0]


@pytest.mark.parametrize("head", ["win77", "win100"])
def test_old180_receipt_keeps_its_original_base_quality(tmp_path, monkeypatch, head):
    rows, receipt, a, q, _, old_path, old_quality, checked = historical_bundle(
        tmp_path, monkeypatch, head
    )
    q["heads"][head] = "FAIL"
    previous, _ = path_quality(
        tmp_path, "source-adoption183", "other", {"adopted_heads": {"win112": "PASS"}}
    )
    q.update(previous_quality_path=str(previous), previous_quality_file_sha=A.C.file_sha(previous))
    assert (
        A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="new187-config")
        == receipt
    )
    assert checked[0][1]["quality"] == old_quality
    assert checked[0][1]["quality_file_sha"] == A.C.file_sha(old_path)


@pytest.mark.parametrize("head", ["win77", "win112"])
def test_current187_quality_cannot_requalify_a_failed_old_head(tmp_path, monkeypatch, head):
    rows, receipt, a, q, folder, old_path, old_quality, _ = historical_bundle(
        tmp_path, monkeypatch, head
    )
    table = "adopted_heads" if head == "win112" else "heads"
    old_quality[table][head] = "FAIL"
    old_path.write_text(json.dumps(old_quality))
    old_sha = A.C.file_sha(old_path)
    key = "previous" if head == "win112" else "base"
    q[key + "_quality_file_sha"] = old_sha
    snapshot_path = folder / "previous-config.json"
    snapshot = json.loads(snapshot_path.read_bytes())
    snapshot["quality_file_sha"] = old_sha
    snapshot_path.write_text(json.dumps(snapshot))
    receipt["model_config_file_sha"] = A.C.file_sha(snapshot_path)
    persist(rows, receipt, folder)
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_HEAD_NOT_QUALIFIED"):
        A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="new187-config")


@pytest.mark.parametrize("head", ["win77", "win112"])
def test_changed_historical_quality_bytes_are_rejected(tmp_path, monkeypatch, head):
    rows, _, a, q, _, old_path, _, _ = historical_bundle(tmp_path, monkeypatch, head)
    old_path.write_text('{"tampered":true}')
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_BASE_QUALITY_CHANGED"):
        A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="new187-config")


def test_183_previous_quality_cannot_be_replaced_by_an187_directory(tmp_path, monkeypatch):
    rows, _, a, q, _, old_path, old_quality, _ = historical_bundle(tmp_path, monkeypatch, "win112")
    rogue, _ = path_quality(tmp_path, "source-adoption187", "rogue", old_quality)
    assert A.C.file_sha(rogue) == A.C.file_sha(old_path)
    q["previous_quality_path"] = str(rogue)
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_QUALITY_PATH_INVALID"):
        A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="new187-config")


def test_snapshot_tampering_is_not_hidden_by_current187_quality(tmp_path, monkeypatch):
    rows, _, a, q, folder, _, _, _ = historical_bundle(tmp_path, monkeypatch, "win112")
    (folder / "previous-config.json").write_text("{}")
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_ACTIVATION_SNAPSHOT_CHANGED"):
        A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="new187-config")


def authorized_blend_bundle(tmp_path, monkeypatch):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    parent = {
        "promotion_path": str(tmp_path / "artifacts/source-adoption183/old/promotion.json"),
        "promotion_file_sha": "a" * 64,
    }
    promotion = {
        "schema_version": "jrdb-b50-promotion187-v1",
        "status": "PROMOTED",
        "model_version": B50.MODEL_VERSION,
        "user_authorization": B50.AUTHORIZATION,
        "source_contract_sha": A.C.CONTRACT_SHA,
        "source_contract_version": A.C.VERSION,
        "baseline_registration_sha": "base-reg",
        "parent112_adoption": parent,
        "weights": B50.WEIGHTS,
        "research_improvement_supported": False,
        "noninferiority_pass": True,
        "automatic_adoption": False,
        "research_artifacts_modified": False,
        "probability_renormalization": False,
        "calibration_fit": False,
        "new_fits": 0,
        "effective_from": "2026-11-17",
        "effective_through": "2026-12-31",
    }
    promotion["promotion_sha"] = A.C.digest(promotion)
    path = tmp_path / "artifacts/source-adoption187/current/promotion.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(promotion))
    descriptor = {"promotion_path": str(path), "promotion_file_sha": A.C.file_sha(path)}
    activation.update(
        registration_sha="base-reg", jrdb112_adoption=parent, jrdb_b50_adoption=descriptor
    )
    quality.update(
        adopted_heads={"win112": "PASS"},
        blended_heads={"winB50": "PASS"},
        jrdb_b50_adoption=descriptor,
        jrdb_b50_promotion_sha=promotion["promotion_sha"],
        blend_adoption_decision={
            "authorization": B50.AUTHORIZATION,
            "promotion_sha": promotion["promotion_sha"],
            "research_improvement_supported": False,
            "noninferiority_pass": True,
            "statistical_superiority_claimed": False,
            "automatic_adoption": False,
            "historical_point_in_time_proven": False,
            "prospective_roi_proven": False,
        },
    )
    receipt["model_version"] = B50.MODEL_VERSION
    return rows, receipt, activation, quality, folder


@pytest.mark.parametrize("day,permitted", [("2026-11-16", False), ("2026-11-17", True)])
def test_actual_blend_promotion_does_not_backdate_a_receipt(tmp_path, monkeypatch, day, permitted):
    rows, receipt, a, q, folder = authorized_blend_bundle(tmp_path, monkeypatch)
    receipt["race_date"] = day
    persist(rows, receipt, folder)
    if permitted:
        assert (
            A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="d" * 64)
            == receipt
        )
    else:
        with pytest.raises(A.C.SourceNotReady, match="B50_ADOPTION_NOT_EFFECTIVE"):
            A.verified_receipt(rows, activation=a, quality=q, activation_file_sha="d" * 64)


def installed_blend_config(tmp_path, monkeypatch, adopted_at):
    _, _, a, q, _ = authorized_blend_bundle(tmp_path, monkeypatch)
    q["legacy_mapping_dependency"] = False
    quality_path = tmp_path / "artifacts/source-adoption187/current/quality.json"
    quality_path.write_text(json.dumps(q))
    a.update(
        quality_path=str(quality_path),
        quality_file_sha=A.C.file_sha(quality_path),
        source_mode_started_at="2026-11-15T15:00:00+00:00",
    )
    if adopted_at is not None:
        a["adopted_at"] = adopted_at
    path = tmp_path / "model-config.json"
    path.write_text(json.dumps(a))
    monkeypatch.setenv("HORSERACING_SOURCE180_MODEL_CONFIG", str(path))
    return a, q, path


def test_archive_fence_validates_current187_authority_on_adoption_day(tmp_path, monkeypatch):
    a, q, _ = installed_blend_config(tmp_path, monkeypatch, "2026-11-16T15:00:00+00:00")
    checked = []
    monkeypatch.setattr(
        A.C, "validate_activation", lambda value, **kwargs: checked.append((value, kwargs))
    )
    assert A.archive_fence({}) == dt.date(2026, 11, 16)
    assert checked[0][1]["day"] == dt.date(2026, 11, 17)
    assert checked[0][0] == a and checked[0][1]["quality"] == q


def test_future_adoption_is_rejected_without_validating_as_current(tmp_path, monkeypatch):
    installed_blend_config(tmp_path, monkeypatch, "2099-01-01T00:00:00+00:00")
    monkeypatch.setattr(
        A.C, "validate_activation", lambda *a, **k: pytest.fail("must refuse future adoption first")
    )
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_CUTOVER_IN_FUTURE"):
        A.read_activation({}, dt.date(2026, 11, 16))


def test_missing_adoption_timestamp_becomes_typed_unavailable(tmp_path, monkeypatch):
    installed_blend_config(tmp_path, monkeypatch, None)
    monkeypatch.setattr(
        A, "market_ev_rows", lambda *a, **k: pytest.fail("invalid activation cannot reach DB query")
    )
    from tests.unit.test_source_exclusive180 import race

    result = A.source_race(race(), None, policy={})
    assert result.status == "unavailable" and result.reason == "source_unavailable"
    assert result.source.reason == "SOURCE_INPUT_OR_RECEIPT_NOT_READY"
