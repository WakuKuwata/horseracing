"""Prepare only reviewable artifacts and retain the current release byte for byte."""

import datetime as dt
import json

from horseracing_eval import source_exclusive180 as C
from scripts.jrdb_production191 import model as M, release as L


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
        "blended_heads": {"winB50": "PASS"},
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
        "jrdb_b50_adoption": {
            "promotion_path": "old187/promotion.json",
            "promotion_file_sha": "f" * 64,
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
        "scientific_terminal_file_sha": "d" * 64,
        "operational_terminal_file_sha": "1" * 64,
        "feature_schema_sha": "2" * 64,
        "acceptance_file_sha": "e" * 64,
    }
    monkeypatch.setattr(
        L,
        "next_effective_meeting",
        lambda config, now: (
            dt.date(2026, 11, 21),
            dt.date(2026, 11, 17),
            quality_path,
            ["03", "08"],
        ),
    )
    monkeypatch.setattr(L, "promotion_document", lambda *a, **k: promotion)
    monkeypatch.setattr(M, "validate_promotion", lambda descriptor: promotion)
    result = L.prepare(
        config_path,
        tmp_path / "artifacts/source-adoption191/test",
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
    assert q["blended_heads"] == {"winB50": "PASS", "winCLR": "PASS"}
    assert staged["jrdb_b50_adoption"] == config["jrdb_b50_adoption"]
    assert result["next_official_meeting_date"] == "2026-11-21"
    assert result["effective_from"] == "2026-11-17"
    assert q["clr_adoption_decision"]["statistical_superiority_claimed"] is False
    assert (
        config_path.read_bytes() == before_config
        and old_source.read_bytes() == before_source
    )


def calendar(tmp_path):
    value = L.seal(
        {
            "status": "OFFICIAL_CALENDAR_VERIFIED",
            "source": "jra_official",
            "source_contract_sha": C.CONTRACT_SHA,
            "policy_dates_used_as_calendar": False,
            "inferred_from_weekday": False,
            "venues_by_day": {
                "2026-11-21": ["03", "08"],
                "2026-11-22": ["05", "08"],
                "2026-11-23": ["03", "05"],
            },
        },
        "receipt_sha",
    )
    path = tmp_path / "calendar.json"
    path.write_text(json.dumps(value))
    return {
        "official_calendar_path": str(path),
        "official_calendar_file_sha": L.sha(path),
        "source_contract_sha": C.CONTRACT_SHA,
    }


def test_next_official_day_comes_from_calendar_with_JST_boundary(tmp_path):
    config = calendar(tmp_path)
    assert L.next_effective_meeting(config, dt.datetime(2026, 11, 17, tzinfo=dt.UTC))[
        0
    ] == dt.date(2026, 11, 21)
    # UTC20th16:00 is already21st inJapan: the next future calendar date is22nd.
    assert L.next_effective_meeting(
        config, dt.datetime(2026, 11, 20, 16, tzinfo=dt.UTC)
    )[0] == dt.date(2026, 11, 22)
    assert L.next_effective_meeting(
        config, dt.datetime(2026, 11, 21, 16, tzinfo=dt.UTC)
    )[0] == dt.date(2026, 11, 23)


def test_calendar_hash_drift_is_refused(tmp_path):
    import pytest

    config = calendar(tmp_path)
    from pathlib import Path

    Path(config["official_calendar_path"]).write_text("{}")
    with pytest.raises(L.ReleaseRefused, match="CALENDAR_CHANGED"):
        L.next_effective_meeting(config, dt.datetime(2026, 11, 17, tzinfo=dt.UTC))
