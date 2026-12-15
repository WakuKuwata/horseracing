"""Deployment-document checks use synthetic receipts and no live DB/model fits."""

import json

import pytest

from scripts.source_exclusive180 import activate as A


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ROOT", tmp_path)
    config = {"status": "ACTIVE", "source_contract_version": A.VERSION,
              "source_contract_sha": A.CONTRACT_SHA, "entry_receipts": {},
              "activated_at": "2026-11-16T01:00:00+00:00",
              "source_mode_started_at": "2026-11-16T01:00:00+00:00"}
    config["activation_sha"] = A.C.digest(config)
    receipt = {"status": "COMMITTED", "source_contract_version": A.VERSION,
               "source_contract_sha": A.CONTRACT_SHA, "write_profile": "current",
               "decode_profile": "jrdb_canonical", "legacy_mapping_dependency": False,
               "day": "2026-11-21", "observed_at": "2026-11-15T09:00:00+09:00",
               "horse_master_used_as_identity_only": True,
               "raw_sha256": {"BAC": "a" * 64, "KYI": "b" * 64, "UKC": "c" * 64},
               "entries": 2, "races": 1,
               "native_rows": [
                   {"race_id": "202605050701", "horse_id": f"202310000{number}",
                    "horse_number": number, "race_date": "2026-11-21",
                    "frame": 1, "sex": "male", "age": 3, "weight": None,
                    "weight_diff": None, "jockey_weight": 55, "venue_code": "05",
                    "race_number": 1, "distance": 1600, "track_type": "turf",
                    "race_class": "1勝", "grade": None, "prize_money": 500,
                    "post_time": "2026-11-21T10:00:00+09:00", "entry_status": "started",
                    "jockey_id": "jrdb:jockey:00123", "trainer_id": "jrdb:trainer:00456",
                    "sire_line": "1104", "damsire_line": "1102", "running_style": None}
                   for number in (1, 2)
               ]}
    return write(tmp_path / "model.json", config), write(tmp_path / "entry.json", receipt)


def test_entry_registration_keeps_first_cutover_and_byte_exact_old_config(tmp_path, monkeypatch):
    config, receipt = setup(tmp_path, monkeypatch)
    original = config.read_bytes()
    old_sha = A.runner.file_sha(config)
    result = A.register_entry(config_path=config, receipt_path=receipt,
                              expected_receipt_sha=A.runner.file_sha(receipt))
    assert result["source_mode_started_at"] == "2026-11-16T01:00:00+00:00"
    assert result["activated_at"] == "2026-11-16T01:00:00+00:00"
    archive = tmp_path / "artifacts/source-exclusive180/deployment/config-archive"
    assert (archive / (old_sha + ".json")).read_bytes() == original
    assert result["entry_receipts"]["2026-11-21"]["file_sha"] == A.runner.file_sha(receipt)
    assert result["activation_sha"] == A.C.digest({k: v for k, v in result.items() if k != "activation_sha"})
    assert json.loads(config.read_text()) == result
    assert config.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("change", ["file_bytes", "uncommitted", "legacy_mapping", "wrong_contract"])
def test_bad_entry_cannot_replace_or_archive_active_config(tmp_path, monkeypatch, change):
    config, receipt = setup(tmp_path, monkeypatch)
    original = config.read_bytes()
    expected = A.runner.file_sha(receipt)
    value = json.loads(receipt.read_text())
    value.update({"file_bytes": {"x": 1}, "uncommitted": {"status": "PREPARED"},
                  "legacy_mapping": {"legacy_mapping_dependency": True},
                  "wrong_contract": {"source_contract_sha": "0" * 64}}[change])
    write(receipt, value)
    if change != "file_bytes":
        expected = A.runner.file_sha(receipt)
    with pytest.raises(ValueError, match="COMMITTED_NATIVE_ENTRY_RECEIPT_REQUIRED"):
        A.register_entry(config_path=config, receipt_path=receipt, expected_receipt_sha=expected)
    assert config.read_bytes() == original
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("change", ["empty", "duplicate", "wrong_day", "raw_missing", "no_observed",
                                    "naive_observed", "future_observed", "missing_column", "wrong_counts",
                                    "old_person", "wrong_post_day"])
def test_invalid_native_field_refused_before_config_or_archive_write(tmp_path, monkeypatch, change):
    config, receipt = setup(tmp_path, monkeypatch)
    original = config.read_bytes()
    value = json.loads(receipt.read_text())
    if change == "empty":
        value["native_rows"] = []
    elif change == "duplicate":
        value["native_rows"][1] = value["native_rows"][0]
    elif change == "wrong_day":
        value["native_rows"][0]["race_date"] = "2026-11-22"
    elif change == "raw_missing":
        value["raw_sha256"].pop("KYI")
    elif change == "no_observed":
        value.pop("observed_at")
    elif change == "naive_observed":
        value["observed_at"] = "2026-11-15T09:00:00"
    elif change == "future_observed":
        value["observed_at"] = "2099-11-15T09:00:00+09:00"
    elif change == "missing_column":
        value["native_rows"][0].pop("jockey_id")
    elif change == "old_person":
        value["native_rows"][0]["jockey_id"] = "nk:00123"
    elif change == "wrong_post_day":
        value["native_rows"][0]["post_time"] = "2026-11-22T10:00:00+09:00"
    else:
        value["entries"] = 1
    write(receipt, value)
    with pytest.raises(ValueError, match="COMMITTED_NATIVE_ENTRY_FIELD_INVALID"):
        A.register_entry(config_path=config, receipt_path=receipt,
                         expected_receipt_sha=A.runner.file_sha(receipt))
    assert config.read_bytes() == original
    assert not (tmp_path / "artifacts").exists()


def test_entry_registration_refuses_while_morning_holds_the_shared_config_lock(tmp_path, monkeypatch):
    import fcntl
    import os

    config, receipt = setup(tmp_path, monkeypatch)
    original = config.read_bytes()
    lock = str(config) + ".morning180.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="NATIVE_CONFIG_REGISTRATION_BUSY"):
            A.register_entry(config_path=config, receipt_path=receipt,
                             expected_receipt_sha=A.runner.file_sha(receipt))
        assert config.read_bytes() == original
        assert not (tmp_path / "artifacts").exists()
        assert not config.with_name(config.name + ".native180-tmp").exists()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_entry_update_preserves_previously_registered_morning_and_cutover(tmp_path, monkeypatch):
    config, receipt = setup(tmp_path, monkeypatch)
    current = json.loads(config.read_text())
    morning = {"2026-11-21": {"manifest_path": "/invented/private/morning-input.json", "file_sha": "a" * 64}}
    current["morning_inputs"] = morning
    current.pop("activation_sha")
    current["activation_sha"] = A.C.digest(current)
    write(config, current)
    result = A.register_entry(config_path=config, receipt_path=receipt,
                              expected_receipt_sha=A.runner.file_sha(receipt))
    assert result["morning_inputs"] == morning
    assert result["source_mode_started_at"] == current["source_mode_started_at"]


def test_changed_config_bytes_refused_before_archive_or_replace(tmp_path, monkeypatch):
    from scripts.source_exclusive180 import official

    config, receipt = setup(tmp_path, monkeypatch)
    validate = official._field
    changed = b'{"external_writer":"must-not-be-overwritten"}\n'

    def external_update(*args):
        result = validate(*args)
        config.write_bytes(changed)
        return result

    monkeypatch.setattr(official, "_field", external_update)
    with pytest.raises(ValueError, match="NATIVE_CONFIG_CHANGED_BEFORE_REGISTER"):
        A.register_entry(config_path=config, receipt_path=receipt,
                         expected_receipt_sha=A.runner.file_sha(receipt))
    assert config.read_bytes() == changed
    assert not (tmp_path / "artifacts").exists()

