"""Pure authorization tests never import an ML runtime into the API contract."""

import datetime as dt
import json

import pytest
from horseracing_eval import source_exclusive180 as C
from horseracing_eval import jrdb_production183 as E


@pytest.fixture
def authorized(tmp_path):
    value = {"status": "PROMOTED", "model_version": E.MODEL_VERSION,
             "user_authorization": E.AUTHORIZATION, "source_contract_sha": C.CONTRACT_SHA,
             "source_contract_version": C.VERSION, "baseline_registration_sha": "base",
             "research_improvement_supported": False, "noninferiority_pass": True,
             "automatic_adoption": False, "effective_from": "2026-11-16"}
    value["promotion_sha"] = C.digest(value)
    path = tmp_path / "promotion.json"
    path.write_text(json.dumps(value))
    activation = {"registration_sha": "base", "jrdb112_adoption": {"promotion_path": str(path), "promotion_file_sha": C.file_sha(path)}}
    quality = {"adopted_heads": {"win112": "PASS"}, "jrdb112_promotion_sha": value["promotion_sha"]}
    return activation, quality, path, value


def test_separate_authorization_keeps_research_superiority_false(authorized):
    activation, quality, _, _ = authorized
    value = E.validate_adoption(activation, quality, day=dt.date(2026, 11, 21))
    assert value["research_improvement_supported"] is False
    assert E.head_quality(quality, "win112") == "PASS"


@pytest.mark.parametrize("key,value", [("noninferiority_pass", False), ("research_improvement_supported", True), ("automatic_adoption", True), ("baseline_registration_sha", "other"), ("user_authorization", "AUTO")])
def test_cannot_substitute_an_automatic_or_rewritten_research_decision(authorized, key, value):
    activation, quality, path, promotion = authorized
    promotion[key] = value
    promotion["promotion_sha"] = C.digest({k: v for k, v in promotion.items() if k != "promotion_sha"})
    path.write_text(json.dumps(promotion))
    activation["jrdb112_adoption"]["promotion_file_sha"] = C.file_sha(path)
    quality["jrdb112_promotion_sha"] = promotion["promotion_sha"]
    with pytest.raises(C.SourceNotReady, match="JRDB112_ADOPTION_NOT_AUTHORIZED"):
        E.validate_adoption(activation, quality, day=dt.date(2026, 11, 21))


def test_quality_and_effective_day_are_bound(authorized):
    activation, quality, _, _ = authorized
    with pytest.raises(C.SourceNotReady, match="JRDB112_ADOPTION_NOT_EFFECTIVE"):
        E.validate_adoption(activation, quality, day=dt.date(2026, 11, 15))
    quality["jrdb112_promotion_sha"] = "other"
    with pytest.raises(C.SourceNotReady, match="JRDB112_QUALITY_BINDING_DIFFERS"):
        E.validate_adoption(activation, quality, day=dt.date(2026, 11, 21))


def test_no_adoption_cannot_claim_a_qualified112():
    with pytest.raises(C.SourceNotReady, match="ADOPTED_HEAD_WITHOUT_AUTHORIZATION"):
        E.validate_adoption({}, {"adopted_heads": {"win112": "PASS"}}, day=dt.date(2026, 11, 21))
