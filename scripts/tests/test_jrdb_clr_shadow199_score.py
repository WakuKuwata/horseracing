"""Generated official receipts and paired records; no HTTP/DB/model operations."""

import copy
import datetime as dt
import json
import math
from pathlib import Path
import struct
import hashlib
import numpy as np
import pandas as pd
import pytest
from scripts.jrdb_clr_shadow199 import score as S

DAY = "2026-11-21"
RID = "202605050101"
POST = "2026-11-21T01:00:00+00:00"
NOW = dt.datetime.fromisoformat("2026-11-21T01:20:00+00:00")
HIDS = ("2020000001", "2020000002")


def put(path, value, seal=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = copy.deepcopy(value)
    if seal:
        value.pop(seal, None)
        value[seal] = S.identity_sha(value)
    path.write_bytes(S.canonical(value) + b"\n")
    return value


def vector_sha(values):
    return hashlib.sha256(b"".join(struct.pack("<d", x) for x in values)).hexdigest()


def contract(value):
    return {
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        **value,
    }


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "BASE", tmp_path / "shadow")
    S._HASH_CACHE.clear()
    out = tmp_path / "native"
    root = S.BASE / DAY
    field = [
        {
            "race_id": RID,
            "horse_id": h,
            "horse_number": i + 1,
            "result_status": "finished",
            "finish_order": i + 1,
        }
        for i, h in enumerate(HIDS)
    ]
    off = []
    for kind, stamp in [
        ("results", "2026-11-21T01:10:00+00:00"),
        ("payouts", "2026-11-21T01:11:00+00:00"),
    ]:
        receipt = contract(
            {
                "kind": kind,
                "source": "jra_official",
                "block_state": "published",
                "race_id": RID,
                "race_date": DAY,
                "source_url": f"https://www.jra.go.jp/test/{kind}",
                "source_policy_sha256": "b" * 64,
                "body_sha256": "c" * 64,
                "parser_source_sha256": {kind: "d" * 64},
                "observed_at": stamp,
            }
        )
        if kind == "results":
            receipt.update(
                race_header={"post_time": POST},
                rows=[
                    {
                        "horse_id": x["horse_id"],
                        "horse_number": x["horse_number"],
                        "values": {
                            "result_status": x["result_status"],
                            "finish_order": x["finish_order"],
                        },
                    }
                    for x in field
                ],
            )
        off.append(receipt)
    source = put(
        out / "settlement-source.json",
        contract(
            {
                "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_SOURCE_V1",
                "status": "PREPARED",
                "day": DAY,
                "race_id": RID,
                "entry_receipt_sha": "a" * 64,
                "source_policy_sha256": "b" * 64,
                "official_receipts": off,
                "official_receipt_shas": [S.identity_sha(x) for x in off],
            }
        ),
        "receipt_sha",
    )
    body = put(
        out / "settlement-receipt.json",
        contract(
            {
                "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_WRITE_V1",
                "status": "STAGED",
                "day": DAY,
                "race_ids": [RID],
                "field": field,
                "entry_receipt_sha": "a" * 64,
                "source_policy_sha256": "b" * 64,
                "official_receipt_shas": source["official_receipt_shas"],
                "fact_rows_inserted": 4,
                "payout_unit": "JPY_PER_100_YEN",
                **{
                    k: 0
                    for k in (
                        "legacy_results_modified",
                        "prediction_rows_written",
                        "decision_rows_written",
                        "purchase_rows_written",
                        "horse_rows_written",
                        "new_fits",
                    )
                },
            }
        ),
        "receipt_sha",
    )
    put(
        out / "settlement-receipt.committed.json",
        contract(
            {
                "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_COMMIT_V1",
                "status": "COMMITTED",
                "day": DAY,
                "race_id": RID,
                "source_path": str(out / "settlement-source.json"),
                "source_file_sha": S.sha(out / "settlement-source.json"),
                "receipt_path": str(out / "settlement-receipt.json"),
                "receipt_file_sha": S.sha(out / "settlement-receipt.json"),
                "receipt_sha": body["receipt_sha"],
                "written": 4,
                "committed_at": "2026-11-21T01:12:00+00:00",
            }
        ),
        "commit_sha",
    )
    configpath = tmp_path / "config.json"
    config = put(
        configpath,
        {
            "schema_version": "jrdb-clr-shadow199-config-v1",
            "condition": "YEAR_END_RATE25",
            "weights": {"win112": 0.5, "winCLR": 0.375, "yearend_small": 0.125},
            "post_blend_normalization": False,
            "production_model_version": "control191",
        },
        "config_sha",
    )
    feature = tmp_path / "features.parquet"
    feature.write_bytes(b"pre-race native fixture")
    parent = {"win112": [0.4, 0.3], "winCLR": [0.6, 0.4], "yearend_small": [0.8, 0.2]}
    audit = {
        "head": "winCLR",
        "native_features_sha": "f" * 64,
        "clr_blend": {
            "parent112_probability_sha": vector_sha(parent["win112"]),
            "parentCLR_probability_sha": vector_sha(parent["winCLR"]),
        },
    }
    control = [0.5, 0.35]
    shadow = [0.525, 0.325]
    predictions = {
        a: [
            {"horse_id": h, "horse_number": i + 1, "p_raw": v[i]}
            for i, h in enumerate(HIDS)
        ]
        for a, v in [("control", control), ("shadow", shadow)]
    }
    pdir = tmp_path / "prediction"
    prod = put(
        pdir / "compute-receipt.json",
        contract(
            {
                "kind": "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1",
                "status": "PREPARED",
                "race_id": RID,
                "race_date": DAY,
                "entry_receipt_sha": "a" * 64,
                "computed_at": "2026-11-21T00:55:00+00:00",
                "model_version": "control191",
                "prediction_audit": audit,
                "predictions": predictions["control"],
                "legacy_model_fallback": False,
                "probabilities_normalized": False,
                "field": [
                    {"horse_id": h, "horse_number": i + 1, "odds_used": (2.0, 4.0)[i]}
                    for i, h in enumerate(HIDS)
                ],
            }
        ),
        "receipt_sha",
    )
    pc = put(
        pdir / "compute-receipt.committed.json",
        contract(
            {
                "kind": "SOURCE_EXCLUSIVE180_COMMIT_V1",
                "status": "COMMITTED",
                "race_id": RID,
                "model_version": "control191",
                "receipt_path": str(pdir / "compute-receipt.json"),
                "receipt_file_sha": S.sha(pdir / "compute-receipt.json"),
                "receipt_sha": prod["receipt_sha"],
                "committed_at": "2026-11-21T00:55:01+00:00",
            }
        ),
        "commit_sha",
    )
    pp = root / "pairs" / f"{RID}.json"
    pair = put(
        pp,
        {
            "schema_version": "jrdb-clr-shadow199-pair-v1",
            "status": "CAPTURED",
            "day": DAY,
            "race_id": RID,
            "condition": "YEAR_END_RATE25",
            "post_time": POST,
            "cutoff": "2026-11-21T00:54:58+00:00",
            "production_completed_at": "2026-11-21T00:55:00+00:00",
            "completed_at": "2026-11-21T00:55:02+00:00",
            "capture_time": "2026-11-21T00:55:03+00:00",
            "predictions": predictions,
            "field": [
                {"horse_id": h, "horse_number": i + 1, "odds": (2.0, 4.0)[i]}
                for i, h in enumerate(HIDS)
            ],
            "ordered_horse_keys": [[RID, h, i + 1] for i, h in enumerate(HIDS)],
            "parent_probabilities": parent,
            "production_prediction_audit": audit,
            "config": {
                "path": str(configpath),
                "file_sha": S.sha(configpath),
                "config_sha": config["config_sha"],
            },
            "feature_snapshot": {
                "path": str(feature),
                "file_sha": S.sha(feature),
                "native_features_sha": "f" * 64,
            },
            "source": {
                "receipt": {
                    "path": str(pdir / "compute-receipt.json"),
                    "file_sha": S.sha(pdir / "compute-receipt.json"),
                    "receipt_sha": prod["receipt_sha"],
                },
                "commit_marker": {
                    "path": str(pdir / "compute-receipt.committed.json"),
                    "file_sha": S.sha(pdir / "compute-receipt.committed.json"),
                    "commit_sha": pc["commit_sha"],
                },
            },
            "post_blend_normalization": False,
            "automatic_adoption": False,
            "physical_references": {
                str(feature): S.sha(feature),
                str(configpath): S.sha(configpath),
            },
        },
        "pair_sha",
    )
    pubpath = root / "pair-publications" / f"{RID}.json"
    put(
        pubpath,
        {
            "day": DAY,
            "race_id": RID,
            "status": "ON_TIME",
            "pair_path": str(pp),
            "pair_file_sha": S.sha(pp),
            "pair_sha": pair["pair_sha"],
            "published_at": "2026-11-21T00:55:04+00:00",
            "post_time": POST,
        },
        "publication_sha",
    )
    return {
        "out": out,
        "root": root,
        "pair": pp,
        "publication": pubpath,
        "source": out / "settlement-source.json",
        "marker": out / "settlement-receipt.committed.json",
        "body": out / "settlement-receipt.json",
    }


def invoke(e):
    return S.settle(DAY, RID, e["out"], e["source"], e["marker"], clock=lambda: NOW)


@pytest.mark.parametrize(
    ("enrichment", "written", "accepted"),
    [
        ({"result_rows_enriched": 1, "last_3f_rows_filled": 1, "body_weight_rows_filled": 1}, 6, True),
        ({"last_3f_rows_filled": 1}, 5, True),
        ({"result_rows_enriched": 1, "last_3f_rows_filled": 1}, 6, False),
        ({"result_rows_enriched": 1, "last_3f_rows_filled": 2}, 5, False),
        ({"result_rows_enriched": True}, 5, False),
    ],
)
def test_settlement_counts_inserted_and_enriched_rows_once(evidence, enrichment, written, accepted):
    body = put(evidence["body"], {**S.read(evidence["body"]), **enrichment}, "receipt_sha")
    put(
        evidence["marker"],
        {**S.read(evidence["marker"]), "written": written, "receipt_sha": body["receipt_sha"],
         "receipt_file_sha": S.sha(evidence["body"])},
        "commit_sha",
    )
    args = (DAY, RID, evidence["out"], evidence["source"], evidence["marker"], NOW, {})
    if accepted:
        assert S._settlement(*args)["receipt"]["receipt_sha"] == body["receipt_sha"]
    else:
        with pytest.raises(S.ScoreRefused, match="SETTLEMENT_COMMIT_PROFILE_CHANGED"):
            S._settlement(*args)


def republish_pair(e, pair):
    pair = put(e["pair"], pair, "pair_sha")
    pub = json.loads(e["publication"].read_text())
    pub.update(pair_file_sha=S.sha(e["pair"]), pair_sha=pair["pair_sha"])
    put(e["publication"], pub, "publication_sha")


def republish_official(e, field):
    source = json.loads(e["source"].read_text())
    source["official_receipts"][0]["rows"] = [
        {
            "horse_id": r["horse_id"],
            "horse_number": r["horse_number"],
            "values": {
                "result_status": r["result_status"],
                "finish_order": r["finish_order"],
            },
        }
        for r in field
    ]
    source["official_receipt_shas"] = [
        S.identity_sha(x) for x in source["official_receipts"]
    ]
    source = put(e["source"], source, "receipt_sha")
    body = json.loads(e["body"].read_text())
    body.update(field=field, official_receipt_shas=source["official_receipt_shas"])
    body = put(e["body"], body, "receipt_sha")
    marker = json.loads(e["marker"].read_text())
    marker.update(
        source_file_sha=S.sha(e["source"]),
        receipt_file_sha=S.sha(e["body"]),
        receipt_sha=body["receipt_sha"],
    )
    put(e["marker"], marker, "commit_sha")


def test_committed_paired_score_and_idempotent_daily_repair(evidence):
    e = evidence
    result = invoke(e)
    assert result["status"] == "SHADOW_SCORED"
    eventpath = e["root"] / "settlements" / f"{RID}.json"
    before = eventpath.read_bytes()
    daily = json.loads((e["root"] / "daily-score.json").read_text())
    assert daily["eligible_paired_races"] == daily["denominator_races"] == 1
    assert daily["coverage_scope"] == "OBSERVED_PAIRS_AND_NATIVE_RESULTS_ONLY"
    assert (
        abs(daily["delta_nll"] - (-math.log(0.525 / 0.85) + math.log(0.5 / 0.85)))
        < 1e-14
    )
    assert daily["metrics"]["shadow"]["mean_sum_p"] == pytest.approx(0.85)
    assert (
        daily["noninferiority_pass"] is None
        and daily["nominal_improvement_supported"] is None
    )
    (e["root"] / "daily-score.json").unlink()
    assert (
        invoke(e)["status"] == "SHADOW_ALREADY_SETTLED"
        and eventpath.read_bytes() == before
    )
    assert (e["root"] / "daily-score.json").exists()


@pytest.mark.parametrize(
    "kind",
    [
        "missing_pair",
        "late",
        "missing_publication",
        "cancellation",
        "deadheat",
        "field_changed",
    ],
)
def test_ineligible_race_records_explicit_symmetric_exclusion(evidence, kind):
    e = evidence
    if kind == "missing_pair":
        e["pair"].unlink()
    elif kind == "late":
        pub = json.loads(e["publication"].read_text())
        pub["status"] = "LATE"
        pub["published_at"] = "2026-11-21T01:00:01+00:00"
        put(e["publication"], pub, "publication_sha")
    elif kind == "missing_publication":
        e["publication"].unlink()
    else:
        body = json.loads(e["body"].read_text())
        field = body["field"]
        if kind == "cancellation":
            field[1].update(result_status="cancelled", finish_order=None)
        elif kind == "deadheat":
            field[1]["finish_order"] = 1
        else:
            field[1]["horse_id"] = "2020000003"
        republish_official(e, field)
    result = invoke(e)
    assert result["status"] == "SHADOW_EXCLUDED"
    event = json.loads((e["root"] / "settlements" / f"{RID}.json").read_text())
    assert event["status"] == "EXCLUDED" and event["reason"] and event["rows"] == []
    daily = json.loads((e["root"] / "daily-score.json").read_text())
    assert daily["eligible_paired_races"] == 0 and daily["delta_nll"] is None
    assert sum(daily["excluded_by_reason"].values()) == 1


@pytest.mark.parametrize(
    "kind",
    [
        "source_bytes",
        "unpublished",
        "future",
        "pair_late_reseal",
        "control",
        "odds",
        "formula",
        "parent",
        "feature",
    ],
)
def test_bad_evidence_is_operational_error_not_model_exclusion(evidence, kind):
    e = evidence
    if kind == "source_bytes":
        e["source"].write_text("{}")
    elif kind in {"unpublished", "future"}:
        source = json.loads(e["source"].read_text())
        if kind == "unpublished":
            source["official_receipts"][0]["block_state"] = "pending"
        else:
            source["official_receipts"][0]["observed_at"] = "2026-11-21T02:00:00+00:00"
        source["official_receipt_shas"] = [
            S.identity_sha(x) for x in source["official_receipts"]
        ]
        source = put(e["source"], source, "receipt_sha")
        body = json.loads(e["body"].read_text())
        body["official_receipt_shas"] = source["official_receipt_shas"]
        body = put(e["body"], body, "receipt_sha")
        marker = json.loads(e["marker"].read_text())
        marker.update(
            source_file_sha=S.sha(e["source"]),
            receipt_file_sha=S.sha(e["body"]),
            receipt_sha=body["receipt_sha"],
        )
        put(e["marker"], marker, "commit_sha")
    else:
        pair = json.loads(e["pair"].read_text())
        if kind == "pair_late_reseal":
            pair["completed_at"] = "2026-11-21T01:00:01+00:00"
        elif kind == "control":
            pair["predictions"]["control"][0]["p_raw"] += 0.01
        elif kind == "odds":
            pair["field"][0]["odds"] = 9.0
        elif kind == "formula":
            pair["predictions"]["shadow"][0]["p_raw"] += 0.01
        elif kind == "parent":
            pair["parent_probabilities"]["win112"][0] += 0.01
        else:
            Path(pair["feature_snapshot"]["path"]).write_bytes(b"changed")
        republish_pair(e, pair)
    result = invoke(e)
    assert result["status"] == "SHADOW_SCORE_ERROR"
    assert not (e["root"] / "settlements" / f"{RID}.json").exists()
    errors = list((e["root"] / "operational-errors").glob("*.json"))
    assert (
        len(errors) == 1
        and json.loads(errors[0].read_text())["automatic_retry_by_scorer"] is False
    )


def test_scoped_denominator_accepts_optional_dispatched_and_counts_pending(evidence):
    e = evidence
    ref = e["root"] / "entry-scope.json"
    put(ref, {"races": [RID, "202605050102"]})
    put(
        e["root"] / "scope.json",
        {
            "schema_version": "jrdb-clr-shadow199-scope-v1",
            "day": DAY,
            "scheduled_race_ids": [RID, "202605050102"],
            "source_refs": {str(ref): S.sha(ref)},
        },
        "scope_sha",
    )
    assert invoke(e)["status"] == "SHADOW_SCORED"
    daily = json.loads((e["root"] / "daily-score.json").read_text())
    assert (
        daily["scheduled_denominator_proven"] is True
        and daily["denominator_races"] == 2
    )
    assert (
        daily["pending_races"] == ["202605050102"]
        and daily["status"] == "PENDING_RESULTS"
    )


def test_result_correction_keeps_first_race_evidence(evidence):
    e = evidence
    assert invoke(e)["status"] == "SHADOW_SCORED"
    path = e["root"] / "settlements" / f"{RID}.json"
    before = path.read_bytes()
    body = json.loads(e["body"].read_text())
    field = body["field"]
    field[0]["finish_order"] = 2
    field[1]["finish_order"] = 1
    republish_official(e, field)
    assert invoke(e)["status"] == "SHADOW_SCORE_ERROR" and path.read_bytes() == before


def test_stdlib_daily_metrics_numerically_match196_for_all_raw_arms():
    from scripts.jrdb_clr_confirm196 import evaluate as E196

    events = []
    frames = {a: [] for a in S.ARMS}
    for race in range(30):
        n = 2 + race % 4
        probs = np.linspace(0.03, 0.7, n)
        rows = []
        for i in range(n):
            r = {
                "horse_number": i + 1,
                "won": int(i == race % n),
                "control": float(probs[i]),
                "shadow": float(probs[n - i - 1]),
                "old112": 0.2,
            }
            rows.append(r)
            for arm in S.ARMS:
                frames[arm].append(
                    {
                        "race_id": f"{race:012d}",
                        "horse_id": f"{race * 10 + i:010d}",
                        "horse_number": i + 1,
                        "race_date": "2026-11-15",
                        "won": r["won"],
                        "finish_order": 1 if r["won"] else 2,
                        "result_status": "finished",
                        "odds": 3.0,
                        "field_size": n,
                        "p_raw": r[arm],
                    }
                )
        events.append({"rows": rows})
    for arm in S.ARMS:
        actual = S.metrics(events, arm)
        expected = E196.summarize(pd.DataFrame(frames[arm]))
        for key in (
            "winner_nll",
            "logloss",
            "brier",
            "ece",
            "mean_sum_p",
            "min_sum_p",
            "max_sum_p",
        ):
            assert abs(actual[key] - expected[key]) < 1e-12
        assert actual["top1"]["rate"] == expected["top1"]["rate"]
    a, b, c = (S.metrics(events, x) for x in S.ARMS)
    assert (
        S.raw_gate(a, b)["pass"]
        == E196.S.raw_quality(
            pd.DataFrame(frames["control"]), pd.DataFrame(frames["shadow"])
        )["pass"]
    )
