"""Prepare only reviewable artifacts and retain the current release byte for byte."""

import datetime as dt
import json

from horseracing_eval import source_exclusive180 as C
from scripts.jrdb_production187 import model as M, release as L


def test_prepare_stages_quality_and_config_without_installing(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ROOT", tmp_path)
    old_source = tmp_path / "runtime.py"
    old_source.write_text("# existing runtime\n")
    old_quality = {
        "status": "PASS",
        "registration_sha": "base180",
        "source_contract_sha": C.CONTRACT_SHA,
        "source_contract_version": C.VERSION,
        "heads": {h: "PASS" for h in ("win77", "win100", "top2", "top3")},
        "adopted_heads": {"win112": "PASS"},
        "base_quality_path": "original180/quality.json",
        "base_quality_file_sha": "a" * 64,
        "jrdb112_promotion_sha": "old183",
    }
    quality_path = tmp_path / "old183-quality.json"
    quality_path.write_text(json.dumps(old_quality))
    config = {
        "status": "ACTIVE",
        "legacy_model_fallback_allowed": False,
        "registration_sha": "base180",
        "code_hashes": {str(old_source): L.sha(old_source)},
        "jrdb112_adoption": {
            "promotion_path": "old183/promotion.json",
            "promotion_file_sha": "b" * 64,
        },
        "quality_path": str(quality_path),
        "quality_file_sha": L.sha(quality_path),
    }
    config = L.seal(config, "activation_sha")
    config_path = tmp_path / "config/source-exclusive-model180.json"
    config_path.parent.mkdir()
    config_path.write_text(json.dumps(config))
    before_config, before_source = config_path.read_bytes(), old_source.read_bytes()
    promotion = {
        "promotion_sha": "c" * 64,
        "terminal_file_sha": "d" * 64,
        "acceptance_file_sha": "e" * 64,
    }
    monkeypatch.setattr(L, "promotion_document", lambda *a, **k: promotion)
    monkeypatch.setattr(M, "validate_promotion", lambda descriptor: promotion)
    result = L.prepare(
        config_path,
        tmp_path / "artifacts/source-adoption187/test",
        clock=lambda: dt.datetime(2026, 11, 17, tzinfo=dt.UTC),
    )
    assert result["status"] == "STAGED_REQUIRES_INSTALL_AND_INDEPENDENT_REVIEW"
    assert result["runtime_activated"] is False and result["new_fits"] == 0
    assert result["code_pins_require_install_reissue"] is True
    staged = L.sealed(L.read(result["config_path"]), "activation_sha")
    q = L.read(staged["quality_path"])
    assert staged["jrdb112_adoption"] == config["jrdb112_adoption"]
    assert q["base_quality_path"] == old_quality["base_quality_path"]
    assert q["previous_quality_path"] == str(quality_path)
    assert q["blended_heads"] == {"winB50": "PASS"}
    assert (
        config_path.read_bytes() == before_config
        and old_source.read_bytes() == before_source
    )
