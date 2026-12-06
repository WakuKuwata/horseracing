"""The API accepts the separately qualified 112 head and rejects unqualified rows."""

import json

import pytest

from horseracing_api import source_exclusive180 as A
from tests.unit.test_source_exclusive180 import bundle


def test_adopted_quality_path_is_scoped_to_its_promotion_release(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ROOT", tmp_path)
    folder = tmp_path / "artifacts/source-adoption183/release"
    folder.mkdir(parents=True)
    quality = folder / "quality.json"
    quality.write_text("{}")
    activation = {"jrdb112_adoption": {"promotion_path": str(folder / "promotion.json")}}
    assert A._quality_artifact(quality, activation) == quality
    other = folder.parent / "other"
    other.mkdir()
    (other / "quality.json").write_text("{}")
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_QUALITY_PATH_INVALID"):
        A._quality_artifact(other / "quality.json", activation)
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_QUALITY_PATH_INVALID"):
        A._quality_artifact(quality, {})


def test_promoted112_receipt_requires_its_own_head_quality(tmp_path, monkeypatch):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    version = A.C.MODEL_VERSIONS["win112"]
    receipt["model_version"] = version
    receipt["receipt_sha"] = A.C.digest({k: v for k, v in receipt.items() if k != "receipt_sha"})
    path = folder / "compute-receipt.json"
    path.write_text(json.dumps(receipt))
    digest = A.C.file_sha(path)
    marker_path = folder / "compute-receipt.committed.json"
    marker = json.loads(marker_path.read_bytes())
    marker.update(model_version=version, receipt_file_sha=digest, receipt_sha=receipt["receipt_sha"])
    marker["commit_sha"] = A.C.digest({k: v for k, v in marker.items() if k != "commit_sha"})
    marker_path.write_text(json.dumps(marker))
    for row in rows:
        row.model_version, row.booster_sha256 = version, digest
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_HEAD_NOT_QUALIFIED"):
        A.verified_receipt(rows, activation=activation, quality=quality, activation_file_sha="d" * 64)

    quality["adopted_heads"] = {"win112": "PASS"}
    assert A.verified_receipt(rows, activation=activation, quality=quality, activation_file_sha="d" * 64) == receipt
    quality["adopted_heads"]["win112"] = "FAIL"
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_HEAD_NOT_QUALIFIED"):
        A.verified_receipt(rows, activation=activation, quality=quality, activation_file_sha="d" * 64)


@pytest.mark.parametrize("head", ["win77", "win112"])
def test_prior_native_receipt_uses_its_pinned_base_quality(tmp_path, monkeypatch, head):
    rows, receipt, activation, quality, folder = bundle(tmp_path, monkeypatch)
    if head == "win112":
        receipt["model_version"] = A.C.MODEL_VERSIONS[head]
        for row in rows:
            row.model_version = receipt["model_version"]
    base_path = folder / "base-quality.json"
    base_path.write_text(json.dumps(quality))
    base_sha = A.C.file_sha(base_path)
    snapshot = {"activation_sha": receipt["activation_sha"], "registration_sha": "base-reg", "quality_file_sha": base_sha}
    snapshot_path = folder / "previous-config.json"
    snapshot_path.write_text(json.dumps(snapshot))
    receipt.update(model_config_snapshot_path=str(snapshot_path), model_config_file_sha=A.C.file_sha(snapshot_path))
    receipt["receipt_sha"] = A.C.digest({k: v for k, v in receipt.items() if k != "receipt_sha"})
    path = folder / "compute-receipt.json"
    path.write_text(json.dumps(receipt))
    marker_path = folder / "compute-receipt.committed.json"
    marker = json.loads(marker_path.read_bytes())
    marker.update(model_version=receipt["model_version"], receipt_file_sha=A.C.file_sha(path), receipt_sha=receipt["receipt_sha"])
    marker["commit_sha"] = A.C.digest({k: v for k, v in marker.items() if k != "commit_sha"})
    marker_path.write_text(json.dumps(marker))
    for row in rows:
        row.booster_sha256 = A.C.file_sha(path)
    activation.update(activation_sha="new", registration_sha="base-reg", quality_file_sha="new-quality")
    new_quality = {**quality, "base_quality_path": str(base_path), "base_quality_file_sha": base_sha, "adopted_heads": {"win112": "PASS"}}
    checked = []
    monkeypatch.setattr(A.C, "validate_activation", lambda value, **kwargs: checked.append((value, kwargs)))
    if head == "win112":
        with pytest.raises(A.C.SourceNotReady, match="SOURCE_HEAD_NOT_QUALIFIED"):
            A.verified_receipt(rows, activation=activation, quality=new_quality, activation_file_sha="new-config")
        return
    assert A.verified_receipt(rows, activation=activation, quality=new_quality, activation_file_sha="new-config") == receipt
    assert checked[0][1]["quality"] == quality
    assert checked[0][1]["quality_file_sha"] == base_sha
    base_path.write_text("tampered")
    with pytest.raises(A.C.SourceNotReady, match="SOURCE_BASE_QUALITY_CHANGED"):
        A.verified_receipt(rows, activation=activation, quality=new_quality, activation_file_sha="new-config")
