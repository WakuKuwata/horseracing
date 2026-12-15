"""Stdlib-only B50 activation and preservation of183 fallback quality."""

import copy
import datetime as dt
import json
import subprocess
from pathlib import Path

import pytest

from horseracing_eval import jrdb_production187 as S
from horseracing_eval import source_exclusive180 as C
from scripts.jrdb_production187 import release as L


def documents(tmp_path):
    parent = {
        "promotion_path": str(tmp_path / "parent183.json"),
        "promotion_file_sha": "a" * 64,
    }
    p = {
        "schema_version": "jrdb-b50-promotion187-v1",
        "status": "PROMOTED",
        "model_version": S.MODEL_VERSION,
        "user_authorization": S.AUTHORIZATION,
        "source_contract_sha": C.CONTRACT_SHA,
        "source_contract_version": C.VERSION,
        "baseline_registration_sha": "b" * 64,
        "parent112_adoption": parent,
        "weights": S.WEIGHTS,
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
    p["promotion_sha"] = C.digest(p)
    path = tmp_path / "promotion.json"
    path.write_text(json.dumps(p))
    descriptor = {"promotion_path": str(path), "promotion_file_sha": L.sha(path)}
    activation = {
        "registration_sha": "b" * 64,
        "jrdb112_adoption": parent,
        "jrdb_b50_adoption": descriptor,
    }
    quality = {
        "adopted_heads": {"win112": "PASS"},
        "heads": {"win77": "PASS"},
        "blended_heads": {"winB50": "PASS"},
        "jrdb_b50_adoption": descriptor,
        "jrdb_b50_promotion_sha": p["promotion_sha"],
        "blend_adoption_decision": {
            "authorization": S.AUTHORIZATION,
            "promotion_sha": p["promotion_sha"],
            "research_improvement_supported": False,
            "noninferiority_pass": True,
            "statistical_superiority_claimed": False,
            "automatic_adoption": False,
            "historical_point_in_time_proven": False,
            "prospective_roi_proven": False,
        },
    }
    return activation, quality, p, path


def test_stdlib_adoption_authorizes_exact_mix_and_preserves_quality(tmp_path):
    a, q, p, _ = documents(tmp_path)
    assert S.validate_adoption(a, q, day=dt.date(2026, 11, 21)) == p
    assert S.head_quality(q, "winB50") == "PASS"
    assert S.head_quality(q, "win112") == "PASS"
    assert S.head_quality(q, "win77") == "PASS"


@pytest.mark.parametrize(
    "mutation",
    ["quality", "parent", "weights", "date", "expiry", "renormalized", "superiority"],
)
def test_api_rejects_unbound_or_changed_authorization(tmp_path, mutation):
    a, q, p, path = documents(tmp_path)
    day = dt.date(2026, 11, 21)
    if mutation == "quality":
        q["blended_heads"] = {"winB50": "FAIL"}
    elif mutation == "parent":
        a["jrdb112_adoption"] = {"different": "parent"}
    elif mutation == "date":
        day = dt.date(2026, 11, 16)
    elif mutation == "expiry":
        day = dt.date(2027, 1, 1)
    else:
        p.pop("promotion_sha")
        if mutation == "weights":
            p["weights"] = {"win112": 0.25, "win128": 0.75}
        elif mutation == "renormalized":
            p["probability_renormalization"] = True
        else:
            p["research_improvement_supported"] = True
        p["promotion_sha"] = C.digest(p)
        path.write_text(json.dumps(p))
        a["jrdb_b50_adoption"]["promotion_file_sha"] = L.sha(path)
        q["jrdb_b50_promotion_sha"] = p["promotion_sha"]
        q["blend_adoption_decision"]["promotion_sha"] = p["promotion_sha"]
    with pytest.raises(ValueError):
        S.validate_adoption(a, q, day=day)


def test_duplicate_json_key_cannot_override_promotion(tmp_path):
    a, q, _, path = documents(tmp_path)
    path.write_text('{"status":"PROMOTED","status":"OTHER"}')
    a["jrdb_b50_adoption"]["promotion_file_sha"] = L.sha(path)
    with pytest.raises(ValueError, match="DUPLICATE"):
        S.validate_adoption(a, q, day=dt.date(2026, 11, 21))


def test_legacy_quality_without_blend_remains_valid():
    assert S.validate_adoption({}, {}, day=dt.date(2026, 11, 21)) is None
    with pytest.raises(ValueError):
        S.validate_adoption(
            {}, {"blended_heads": {"winB50": "PASS"}}, day=dt.date(2026, 11, 21)
        )


def test_quality_pointer_chain_keeps180_base_and183_previous(tmp_path):
    base = {
        "status": "PASS",
        "registration_sha": "native180",
        "heads": {"win77": "PASS", "win100": "PASS", "top2": "PASS", "top3": "PASS"},
        "adopted_heads": {"win112": "PASS"},
        "jrdb112_promotion_sha": "old183",
        "base_quality_path": "original180/quality.json",
        "base_quality_file_sha": "1" * 64,
    }
    path = tmp_path / "old183-quality.json"
    path.write_text(json.dumps(base))
    descriptor = {
        "promotion_path": "new187/promotion.json",
        "promotion_file_sha": "2" * 64,
    }
    before = copy.deepcopy(base)
    new = L.quality_document(
        base,
        descriptor,
        promotion={"promotion_sha": "new187"},
        previous_quality_path=path,
    )
    assert base == before
    assert new["base_quality_path"] == base["base_quality_path"]
    assert new["base_quality_file_sha"] == base["base_quality_file_sha"]
    assert new["previous_quality_path"] == str(path)
    assert new["previous_quality_file_sha"] == L.sha(path)
    assert new["jrdb112_promotion_sha"] == "old183"
    assert new["adopted_heads"] == {"win112": "PASS"} and new["blended_heads"] == {
        "winB50": "PASS"
    }


def test_quality_cannot_claim_superiority_or_prospective_roi(tmp_path):
    for flag in (
        "statistical_superiority_claimed",
        "prospective_roi_proven",
        "automatic_adoption",
    ):
        a, q, _, _ = documents(tmp_path)
        q["blend_adoption_decision"][flag] = True
        with pytest.raises(ValueError, match="QUALITY_AUTHORIZATION"):
            S.validate_adoption(a, q, day=dt.date(2026, 11, 21))


def test_api_runtime_import_has_no_ml_dependency():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            str(root / "api/.venv/bin/python"),
            "-c",
            "from horseracing_eval import jrdb_production187 as s; import sys; "
            "assert not ({'numpy','pandas','lightgbm'} & set(sys.modules)); "
            "assert s.head_quality({'heads':{'win77':'PASS'}},'win77')=='PASS'; "
            "assert not ({'numpy','pandas','lightgbm'} & set(sys.modules))",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
