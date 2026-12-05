"""Spec 206 amend 2: a day's entry manifest is found from its registered receipt, whoever asks.

The eve forecast calls ``history._entry`` with its own artifact root; the morning scheduler's
manifest sits beside the receipt it registered (``<runs>/<day>/morning/collector``). Synthetic
files only."""

import datetime as dt
import json
from types import SimpleNamespace

import pytest

from scripts.jrdb_morning184 import history as H

DAY = dt.date(2026, 12, 5)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    return path


@pytest.fixture
def tree(tmp_path, monkeypatch):
    runs = tmp_path / "artifacts/jrdb-morning184/runs"
    raw = {kind: put(tmp_path / f"artifacts/jrdb/{kind}.txt", f"{kind} raw".encode()) for kind in H.KINDS}
    entry = {
        "status": "COMMITTED",
        "day": DAY.isoformat(),
        "decode_profile": "jrdb_canonical",
        "source_contract_sha": H.contract.CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "raw_sha256": {kind: H.file_sha(path) for kind, path in raw.items()},
        "native_rows": [],
    }
    receipt = put(runs / DAY.isoformat() / "morning/entries/attempt-0001/entry-receipt.json", entry)
    manifest = {
        "source_contract_sha": H.contract.CONTRACT_SHA,
        "day": DAY.isoformat(),
        "files": {
            kind: {"path": str(path), "source": "jrdb", "sha256": H.file_sha(path)} for kind, path in raw.items()
        },
    }
    manifest_path = put(runs / DAY.isoformat() / "morning/collector/entry-manifest.json", manifest)
    config = {"entry_receipts": {DAY.isoformat(): {
        "path": str(receipt), "file_sha": H.file_sha(receipt), "semantic_sha": H.identity_sha(entry),
    }}}
    decoded = []
    monkeypatch.setattr(H, "decode_native_entries", lambda **kwargs: decoded.append(kwargs) or "decoded")

    def settings(artifact_root):
        return SimpleNamespace(
            owner_root=tmp_path, artifact_root=artifact_root, policy_path=tmp_path / "p.json",
            model_config_path=tmp_path / "m.json",
        )

    return SimpleNamespace(root=tmp_path, runs=runs, raw=raw, config=config, manifest=manifest,
                           manifest_path=manifest_path, decoded=decoded, settings=settings)


def test_the_eve_forecast_finds_the_morning_manifest_from_the_receipt(tree):
    eve = tree.root / "artifacts/source-exclusive180/eve"
    entry, bundle = H._entry(tree.settings(eve), tree.config, DAY)
    assert entry["day"] == DAY.isoformat() and bundle == "decoded"
    assert tree.decoded[0]["files"] == tree.raw


def test_the_morning_scheduler_still_finds_it_first_by_its_own_root(tree):
    entry, bundle = H._entry(tree.settings(tree.runs), tree.config, DAY)
    assert bundle == "decoded"


def test_a_manifest_found_beside_the_receipt_is_still_verified(tree):
    tree.manifest["files"]["KYI"]["sha256"] = "0" * 64
    put(tree.manifest_path, tree.manifest)
    with pytest.raises(H.HistoryNotReady, match="HISTORY_SELECTED_ENTRY_RAW_CHANGED"):
        H._entry(tree.settings(tree.root / "artifacts/source-exclusive180/eve"), tree.config, DAY)
    tree.manifest["day"] = "2026-12-04"
    put(tree.manifest_path, tree.manifest)
    with pytest.raises(H.HistoryNotReady, match="HISTORY_ENTRY_MANIFEST_SCOPE_INVALID"):
        H._entry(tree.settings(tree.root / "artifacts/source-exclusive180/eve"), tree.config, DAY)


def test_no_manifest_anywhere_is_still_missing(tree):
    tree.manifest_path.unlink()
    with pytest.raises(H.HistoryNotReady, match="HISTORY_SELECTED_ENTRY_RAW_MISSING"):
        H._entry(tree.settings(tree.root / "artifacts/source-exclusive180/eve"), tree.config, DAY)
