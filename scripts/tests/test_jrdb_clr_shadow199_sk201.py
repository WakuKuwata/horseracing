"""201 source compatibility keeps199's frozen comparison separate from displayed SK."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.jrdb_clr_shadow199 import capture as A, score as S
from scripts.jrdb_clr_shadow199 import build as B
from scripts.tests.test_jrdb_clr_shadow199_capture import (
    sample as _capture_sample,
    record,
    write,
)
from scripts.tests.test_jrdb_clr_shadow199_score import (
    evidence as _score_evidence,
    invoke,
    put,
    republish_pair,
)

sample = _capture_sample
evidence = _score_evidence


def sk_capture(s):
    audit = s.prediction.audit
    p112, pclr = s.prediction.clr_snapshot[1:]
    psk = np.array([0.45, 0.55])
    audit.update(
        head="winSK",
        clr_reference_features_sha=audit["native_features_sha"],
        native_features_sha="d" * 64,
    )
    audit["clr_blend"]["reference_only"] = True
    audit["model_shas"]["winSK"] = [f"{i:064x}" for i in range(1, 16)]
    audit["sk_blend"] = {
        "weights": {"win112": 0.5, "winSK": 0.5},
        "parent112_probability_sha": A.vector_sha(p112),
        "parentSK_probability_sha": A.vector_sha(psk),
        "parentSK_probabilities": psk.tolist(),
    }
    s.prediction.frame["p_raw"] = 0.5 * p112 + 0.5 * psk
    audit["prediction_rows_sha"] = A.native_frame_sha(s.prediction.frame)
    promotion_path = s.output / "sk-promotion.json"
    write(
        promotion_path,
        {
            "schema_version": "jrdb-sk-promotion201-v1",
            "status": "PROMOTED",
            "head": "winSK",
            "model_version": A.SK_VERSION,
            "model_shas": audit["model_shas"]["winSK"],
            "weights": {"win112": 0.5, "winSK": 0.5},
            "parent112_model_shas": audit["model_shas"]["win112"],
        },
        "promotion_sha",
    )
    s.config["production_promotions"] = {
        "jrdb_clr_adoption": {
            "promotion_path": "frozen191",
            "promotion_file_sha": "f" * 64,
        }
    }
    activation = {
        "jrdb_clr_adoption": s.config["production_promotions"]["jrdb_clr_adoption"],
        "jrdb_sk_adoption": {
            "promotion_path": str(promotion_path),
            "promotion_file_sha": B.sha(promotion_path),
        },
    }
    snapshot = Path(s.receipt["model_config_snapshot_path"])
    write(snapshot, activation, "activation_sha")
    s.receipt.update(
        model_version=A.SK_VERSION,
        model_config_file_sha=B.sha(snapshot),
        prediction_audit=audit,
        predictions=[
            {
                "horse_id": row.horse_id,
                "horse_number": row.horse_number,
                "p_raw": row.p_raw,
            }
            for row in s.prediction.frame.itertuples()
        ],
    )
    s.receipt.pop("receipt_sha")
    s.receipt = write(s.receiptpath, s.receipt, "receipt_sha")
    marker = B.read(s.markerpath)
    marker.pop("commit_sha")
    marker.update(
        model_version=A.SK_VERSION,
        receipt_file_sha=B.sha(s.receiptpath),
        receipt_sha=s.receipt["receipt_sha"],
    )
    write(s.markerpath, marker, "commit_sha")
    return s


def test_sk_capture_keeps_counterfactual_control_and_real_displayed_separate(sample):
    s = sk_capture(sample)
    result = record(s)
    assert result["status"] == "CAPTURED"
    pair = B.read(result["pair_path"], seal="pair_sha")
    assert pair["schema_version"] == A.SK_PAIR_SCHEMA
    assert pair["control_role"] == A.REFERENCE_ROLE
    assert pair["displayed_role"] == "REAL_COMMITTED_SK"
    assert (
        pair["feature_snapshot"]["native_features_sha"]
        == s.prediction.audit["clr_reference_features_sha"]
    )
    assert (
        pair["actual_production_native_features_sha"]
        != pair["feature_snapshot"]["native_features_sha"]
    )
    assert [p["p_raw"] for p in pair["predictions"]["control"]] == pytest.approx(
        [0.5, 0.45]
    )
    assert [p["p_raw"] for p in pair["predictions"]["displayed"]] == pytest.approx(
        [0.425, 0.525]
    )
    assert pair["parent_probabilities"]["winSK"] == [0.45, 0.55]


@pytest.mark.parametrize(
    "kind",
    ["reference_role", "sk_hash", "sk_vector", "displayed", "old_model", "promotion"],
)
def test_sk_capture_refuses_binding_mutations(sample, kind):
    s = sk_capture(sample)
    audit = s.prediction.audit
    if kind == "reference_role":
        audit["clr_blend"]["reference_only"] = False
    if kind == "sk_hash":
        audit["sk_blend"]["parentSK_probability_sha"] = "0" * 64
    if kind == "sk_vector":
        audit["sk_blend"]["parentSK_probabilities"] = [0.5, 0.5]
    if kind == "displayed":
        s.prediction.frame.loc[0, "p_raw"] += 0.01
    if kind == "old_model":
        audit["model_shas"] = {**audit["model_shas"], "winCLR": ["changed"]}
    if kind == "promotion":
        p = s.output / "sk-promotion.json"
        p.write_bytes(p.read_bytes() + b" ")
    # The receipt itself remains immutable; even a corresponding in-memory audit change is refused.
    assert record(s)["status"] == "SHADOW_UNAVAILABLE"


def sk_score(e):
    pair = json.loads(e["pair"].read_bytes())
    pdsc = pair["source"]["receipt"]
    cdsc = pair["source"]["commit_marker"]
    prod = json.loads(Path(pdsc["path"]).read_bytes())
    config = json.loads(Path(pair["config"]["path"]).read_bytes())
    config["production_model_shas"] = {"win112": ["b"], "winCLR": ["c"]}
    config["production_promotions"] = {
        "jrdb_clr_adoption": {
            "promotion_path": "frozen191",
            "promotion_file_sha": "f" * 64,
        }
    }
    config = put(Path(pair["config"]["path"]), config, "config_sha")
    pair["config"].update(
        file_sha=S.sha(pair["config"]["path"]), config_sha=config["config_sha"]
    )
    pair["physical_references"][pair["config"]["path"]] = pair["config"]["file_sha"]
    audit = copy.deepcopy(prod["prediction_audit"])
    psk = [0.4, 0.6]
    audit.update(
        head="winSK",
        clr_reference_features_sha=audit["native_features_sha"],
        native_features_sha="d" * 64,
        model_shas={
            **config["production_model_shas"],
            "winSK": [f"{i:064x}" for i in range(1, 16)],
        },
    )
    audit["clr_blend"]["reference_only"] = True
    audit["sk_blend"] = {
        "weights": {"win112": 0.5, "winSK": 0.5},
        "parent112_probability_sha": audit["clr_blend"]["parent112_probability_sha"],
        "parentSK_probability_sha": A.vector_sha(psk),
        "parentSK_probabilities": psk,
    }
    promotion_path = e["root"] / "sk-promotion.json"
    put(
        promotion_path,
        {
            "schema_version": "jrdb-sk-promotion201-v1",
            "status": "PROMOTED",
            "head": "winSK",
            "model_version": S.SK_VERSION,
            "model_shas": audit["model_shas"]["winSK"],
            "weights": {"win112": 0.5, "winSK": 0.5},
            "parent112_model_shas": audit["model_shas"]["win112"],
        },
        "promotion_sha",
    )
    descriptor = {
        "promotion_path": str(promotion_path),
        "promotion_file_sha": S.sha(promotion_path),
    }
    snapshot_path = e["root"] / "actual-activation.json"
    put(
        snapshot_path,
        {
            "jrdb_sk_adoption": descriptor,
            "jrdb_clr_adoption": config["production_promotions"]["jrdb_clr_adoption"],
        },
        "activation_sha",
    )
    displayed = copy.deepcopy(pair["predictions"]["control"])
    for i, row in enumerate(displayed):
        row["p_raw"] = 0.5 * pair["parent_probabilities"]["win112"][i] + 0.5 * psk[i]
    prod.update(
        model_version=S.SK_VERSION,
        prediction_audit=audit,
        predictions=displayed,
        model_config_snapshot_path=str(snapshot_path),
        model_config_file_sha=S.sha(snapshot_path),
    )
    prod = put(Path(pdsc["path"]), prod, "receipt_sha")
    pdsc.update(file_sha=S.sha(pdsc["path"]), receipt_sha=prod["receipt_sha"])
    commit = json.loads(Path(cdsc["path"]).read_bytes())
    commit.update(
        model_version=S.SK_VERSION,
        receipt_file_sha=pdsc["file_sha"],
        receipt_sha=prod["receipt_sha"],
    )
    commit = put(Path(cdsc["path"]), commit, "commit_sha")
    cdsc.update(file_sha=S.sha(cdsc["path"]), commit_sha=commit["commit_sha"])
    pair.update(
        schema_version=S.SK_PAIR_SCHEMA,
        control_role=S.REFERENCE_ROLE,
        displayed_role="REAL_COMMITTED_SK",
        reference_control_model_version=config["production_model_version"],
        actual_production_native_features_sha=audit["native_features_sha"],
        production_prediction_audit=audit,
        actual_production_binding={
            "model_version": S.SK_VERSION,
            "promotion": descriptor,
            "model_shas": audit["model_shas"]["winSK"],
            "activation_snapshot": {
                "path": str(snapshot_path),
                "file_sha": S.sha(snapshot_path),
            },
        },
    )
    pair["predictions"]["displayed"] = displayed
    pair["parent_probabilities"]["winSK"] = psk
    republish_pair(e, pair)
    return e


def test_sk_settlement_uses_frozen_clr_not_actual_displayed(evidence):
    e = sk_score(evidence)
    assert invoke(e)["status"] == "SHADOW_SCORED"
    daily = json.loads((e["root"] / "daily-score.json").read_bytes())
    assert daily["counterfactual_control_races"] == 1
    assert daily["control_is_actual_displayed_for_all"] is False
    assert daily["metrics"]["control"]["winner_nll"] == pytest.approx(
        -np.log(0.5 / 0.85)
    )


@pytest.mark.parametrize(
    "kind", ["role", "displayed", "parent", "promotion", "reference_hash"]
)
def test_sk_settlement_refuses_resealed_pair_mutations(evidence, kind):
    e = sk_score(evidence)
    pair = json.loads(e["pair"].read_bytes())
    if kind == "role":
        pair["control_role"] = "ACTUAL_DISPLAYED"
    if kind == "displayed":
        pair["predictions"]["displayed"][0]["p_raw"] += 0.01
    if kind == "parent":
        pair["parent_probabilities"]["winSK"] = [0.5, 0.5]
    if kind == "promotion":
        pair["actual_production_binding"]["promotion"]["promotion_file_sha"] = "0" * 64
    if kind == "reference_hash":
        pair["feature_snapshot"]["native_features_sha"] = "d" * 64
    republish_pair(e, pair)
    assert invoke(e)["status"] == "SHADOW_SCORE_ERROR"
