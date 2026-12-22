"""Synthetic immutable evidence only: no model fitting, HTTP, or database."""

import copy
import datetime as dt
from pathlib import Path
import shutil

import pytest

from scripts import jrdb_expected_payout_score as P
from scripts.jrdb_clr_shadow199 import score as S

DAY = "2026-11-22"
RID = "202605050801"
POST = "2026-11-22T06:00:00+00:00"
NOW = dt.datetime.fromisoformat("2026-11-22T06:30:00+00:00")
HIDS = ("2020000001", "2020000002")


def put(path, value, seal):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {k: v for k, v in copy.deepcopy(value).items() if k != seal}
    value[seal] = S.identity_sha(value)
    path.write_bytes(S.canonical(value) + b"\n")
    return value


def native(value):
    return {
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        **value,
    }


def reference(path):
    return {"path": str(path), "sha256": S.sha(path)}


@pytest.fixture
def evidence(tmp_path):
    base, service = tmp_path / "forward", tmp_path / "service"
    out = service / DAY / "automatic184" / f"results-{RID}-test-15"
    reg = {
        "registration_sha": "e" * 64,
        "threshold": 1.2,
        "stake_yen": 100,
        "offsets_minutes": [90, 15, 5],
        "first_day": DAY,
        "last_day": DAY,
        "frozen_at": "2026-11-22T00:00:00+00:00",
        "minimum_training_lead_minutes": 90,
        "baseline_policies": {"test_policy": "fixed"},
    }
    field = [
        {
            "race_id": RID,
            "horse_id": hid,
            "horse_number": i + 1,
            "result_status": "finished",
            "finish_order": i + 1,
        }
        for i, hid in enumerate(HIDS)
    ]
    official = []
    for kind in ("results", "payouts"):
        body = native(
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
                "observed_at": "2026-11-22T06:10:00+00:00",
            }
        )
        if kind == "results":
            body.update(
                race_header={"post_time": POST},
                rows=[
                    {
                        "horse_id": r["horse_id"],
                        "horse_number": r["horse_number"],
                        "values": {k: r[k] for k in ("result_status", "finish_order")},
                    }
                    for r in field
                ],
            )
        else:
            body["payouts"] = {
                "by_bet_type": {
                    "win": {
                        "bet_type": "win",
                        "state": "complete",
                        "error": None,
                        "lines": [{"numbers": [1], "payout_yen": 350}],
                        "refunds": [],
                    }
                }
            }
        official.append(body)
    source = native(
        {
            "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_SOURCE_V1",
            "status": "PREPARED",
            "day": DAY,
            "race_id": RID,
            "entry_receipt_sha": "a" * 64,
            "source_policy_sha256": "b" * 64,
            "official_receipts": official,
        }
    )

    def settle():
        source["official_receipt_shas"] = [S.identity_sha(x) for x in official]
        put(out / "settlement-source.json", source, "receipt_sha")
        write = put(
            out / "settlement-receipt.json",
            native(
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
            native(
                {
                    "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_COMMIT_V1",
                    "status": "COMMITTED",
                    "day": DAY,
                    "race_id": RID,
                    "source_path": str(out / "settlement-source.json"),
                    "source_file_sha": S.sha(out / "settlement-source.json"),
                    "receipt_path": str(out / "settlement-receipt.json"),
                    "receipt_file_sha": S.sha(out / "settlement-receipt.json"),
                    "receipt_sha": write["receipt_sha"],
                    "written": 4,
                    "committed_at": "2026-11-22T06:12:00+00:00",
                }
            ),
            "commit_sha",
        )

    def capture(offset=90):
        pdir = service / DAY / "automatic184" / f"prediction-{RID}-{offset}"
        stamp = (S.aware(POST) - dt.timedelta(minutes=offset)).isoformat()
        qpath, ppath = (
            pdir / "official-win-place-odds.json",
            pdir / "compute-receipt.json",
        )
        q = put(
            qpath,
            native(
                {
                    "source": "jra_official",
                    "kind": "win_place_odds",
                    "race_id": RID,
                    "race_date": DAY,
                    "scheduled_post_at": POST,
                    "official_at": stamp,
                    "observed_at": stamp,
                    "nominal_offset_minutes": offset,
                    "win_odds_receipt_sha": "f" * 64,
                    "rows": [
                        {
                            "horse_id": hid,
                            "horse_number": i + 1,
                            "values": {
                                "entry_status": "started",
                                "win_odds": (3, 2)[i],
                            },
                        }
                        for i, hid in enumerate(HIDS)
                    ],
                }
            ),
            "quote_sha",
        )
        cfgpath = pdir / "model-config.snapshot.json"
        cfg = put(cfgpath, reg["baseline_policies"], "activation_sha")
        probs = [
            {
                "race_id": RID,
                "horse_id": hid,
                "horse_number": i + 1,
                "odds": (3, 2)[i],
                "p_raw": (0.5, 0.4)[i],
            }
            for i, hid in enumerate(HIDS)
        ]
        prod = put(
            ppath,
            native(
                {
                    "kind": "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1",
                    "status": "PREPARED",
                    "race_id": RID,
                    "race_date": DAY,
                    "run_id": "fake-run",
                    "entry_receipt_sha": "a" * 64,
                    "model_config_snapshot_path": str(cfgpath),
                    "model_config_file_sha": S.sha(cfgpath),
                    "activation_sha": cfg["activation_sha"],
                    "model_version": P.MODEL_VERSIONS[P.HEADS[offset]],
                    "prediction_audit": {"head": P.HEADS[offset]},
                    "computed_at": stamp,
                    "legacy_model_fallback": False,
                    "probabilities_normalized": False,
                    "official_receipt_shas": ["f" * 64],
                    "official_win_place_snapshot": {
                        "status": "CAPTURED",
                        "path": str(qpath),
                        "file_sha": S.sha(qpath),
                        "quote_sha": q["quote_sha"],
                        "available_at": stamp,
                    },
                    "projection_audit": {"post_times": {RID: POST}},
                    "predictions": probs,
                    "field": [{**r, "odds_used": r["odds"]} for r in probs],
                }
            ),
            "receipt_sha",
        )
        cpath = pdir / "compute-receipt.committed.json"
        put(
            cpath,
            native(
                {
                    "kind": "SOURCE_EXCLUSIVE180_COMMIT_V1",
                    "status": "COMMITTED",
                    "race_id": RID,
                    "run_id": "fake-run",
                    "model_version": prod["model_version"],
                    "receipt_path": str(ppath),
                    "receipt_sha": prod["receipt_sha"],
                    "receipt_file_sha": S.sha(ppath),
                    "written": 2,
                    "committed_at": stamp,
                }
            ),
            "commit_sha",
        )
        pairpath = base / "pairs" / DAY / f"{RID}-{offset}.json"
        pair = put(
            pairpath,
            {
                "race_id": RID,
                "race_date": DAY,
                "offset_minutes": offset,
                "registration_sha": reg["registration_sha"],
                "recorded_at": stamp,
                "scheduled_post_at": POST,
                "official_quote_at": stamp,
                "observed_at": stamp,
                "actual_quote_lead_minutes": offset,
                "lead_below_training_range": offset < 90,
                "baseline": reference(ppath),
                "baseline_commit": reference(cpath),
                "quote": reference(qpath),
                "win_model_version": prod["model_version"],
                "paired": [
                    {
                        **r,
                        "p_win": r["p_raw"],
                        "predicted_payout_ratio": (2, 4)[i],
                        "display_selected": i == 0,
                        "payout_selected": i == 1,
                    }
                    for i, r in enumerate(probs)
                ],
            },
            "pair_sha",
        )
        return pairpath, pair

    settle()
    path, pair = capture()
    return {
        "base": base,
        "service": service,
        "reg": reg,
        "out": out,
        "path": path,
        "pair": pair,
        "capture": capture,
        "settle": settle,
        "field": field,
        "official": official,
        "source": source,
    }


def evaluate(e):
    return P.evaluate(e["base"], e["service"], e["reg"], NOW)


def test_t15_coverage_verifies_all_three_stages_without_a_payout_pair(evidence):
    from scripts.jrdb_morning184 import t15_audit as audit

    pair_path, pair = evidence["capture"](15)
    pair_path.unlink()
    quote_path = Path(pair["quote"]["path"])
    quote = S.read(quote_path, "quote_sha")
    coverage = dict(active_horses=2, win_quoted_horses=2, place_quoted_horses=2)
    key = quote_path.parent.name
    quote = put(quote_path, {**quote, "event_key": key, "coverage": coverage}, "quote_sha")
    post = S.aware(POST)
    event = {
        "kind": "prediction", "offset_minutes": 15, "race_id": RID, "event_key": key,
        "status": "NATIVE_REFRESH_COMMITTED", "started_at": pair["observed_at"],
        "reference_post": POST, "verified_committed": True, "observed_head": "winSK",
        "receipt_path": pair["baseline"]["path"], "receipt_file_sha": pair["baseline"]["sha256"],
        "official_win_place_snapshot": {
            "status": "CAPTURED", "path": str(quote_path), "file_sha": S.sha(quote_path),
            "quote_sha": quote["quote_sha"], "available_at": pair["observed_at"], "coverage": coverage,
        },
    }
    outcome = evidence["out"]
    settlement = {
        "kind": "results", "offset_minutes": 15, "race_id": RID, "event_key": outcome.name,
        "status": "NATIVE_RESULTS_COMMITTED", "started_at": "2026-11-22T06:11:00+00:00",
        "receipt_file_sha": S.sha(outcome / "settlement-receipt.json"),
    }
    races = {RID: post, "202605050802": NOW + dt.timedelta(hours=1)}
    events = {e["event_key"]: e for e in (event, settlement)}
    args = (dt.date.fromisoformat(DAY), races, events, NOW, (15, 45))
    source = evidence["service"] / DAY / "automatic184"
    report = audit.report(*args, service=source)
    assert report["complete_races"] == 1
    assert report["counts"] == {stage: {"SAVED": 1, "NOT_DUE": 1} for stage in (
        "official_odds", "s_and_k_win_probability", "official_win_payout",
    )}
    quote_path.write_bytes(b"changed")
    report = audit.report(*args, service=source)
    row = report["races"][0]
    assert report["complete_races"] == 0
    assert row["official_odds"]["status"] == row["s_and_k_win_probability"]["status"] == "MISSING"
    assert row["official_win_payout"]["status"] == "SAVED"
    assert {issue["stage"] for issue in row["receipt_issues"]} == {"official_odds", "s_and_k_win_probability"}


def test_actual_payout_not_display_or_forecast_odds(evidence):
    report = evaluate(evidence)
    assert report["status"] == "SCORED"
    arms = report["slots"]["90"]["arms"]
    assert arms["display"]["return_yen"] == 350  # quote was 3.0, not settlement
    assert arms["display"]["roi"] == 3.5
    assert arms["payout"]["profit_yen"] == -100
    assert report["physical_references"]


def test_slots_separate_and_sum_explicitly_repeated(evidence):
    evidence["capture"](15)
    evidence["capture"](5)
    report = evaluate(evidence)
    assert report["unique_scored_races"] == 1
    assert report["scored_pairs"] == 3
    assert report["all_offsets_repeated_exposures"]["race_exposures"] == 3
    assert all(
        report["slots"][o]["arms"]["display"]["return_yen"] == 350
        for o in ("90", "15", "5")
    )
    assert report["days"][DAY]["15"]["race_exposures"] == 1


@pytest.mark.parametrize(
    "change", ["late", "decision", "raw", "sha", "fallback", "policy"]
)
def test_tampered_or_late_evidence_unscored(evidence, change):
    pair = evidence["pair"]
    if change == "late":
        pair["recorded_at"] = POST
    elif change == "decision":
        pair["paired"][0]["display_selected"] = False
    elif change == "raw":
        pair["paired"][0]["p_win"] = 0.6
    elif change == "sha":
        pair["quote"]["sha256"] = "0" * 64
    elif change == "fallback":
        pair["win_model_version"] = P.MODEL_VERSIONS["winB50"]
    else:
        evidence["reg"]["baseline_policies"]["test_policy"] = "changed"
    put(evidence["path"], pair, "pair_sha")
    report = evaluate(evidence)
    assert report["unconfirmed_pairs"] == 1
    assert report["slots"]["90"]["race_exposures"] == 0
    assert report["slots"]["90"]["arms"]["display"]["skipped_races"] == 0


@pytest.mark.parametrize("state", ["not_published", "partial", "unavailable"])
def test_missing_official_payout_is_not_a_loss(evidence, state):
    evidence["official"][1]["payouts"]["by_bet_type"]["win"]["state"] = state
    evidence["settle"]()
    report = evaluate(evidence)
    assert report["pairs"][0]["reason"] == "OFFICIAL_WIN_PAYOUT_UNCONFIRMED"
    assert report["slots"]["90"]["arms"]["display"]["roi"] is None


def test_cancelled_refund_is_not_a_hit(evidence):
    row = evidence["field"][1]
    row.update(result_status="cancelled", finish_order=None)
    evidence["official"][0]["rows"][1]["values"].update(
        result_status="cancelled", finish_order=None
    )
    evidence["official"][1]["payouts"]["by_bet_type"]["win"]["refunds"] = [2]
    evidence["settle"]()
    report = evaluate(evidence)
    arm = report["slots"]["90"]["arms"]["payout"]
    assert arm["refunds"] == 1 and arm["hits"] == 0
    assert arm["profit_yen"] == 0 and arm["return_yen"] == 100


def test_missing_refund_prevents_scoring(evidence):
    evidence["field"][1].update(result_status="cancelled", finish_order=None)
    evidence["official"][0]["rows"][1]["values"].update(
        result_status="cancelled", finish_order=None
    )
    evidence["settle"]()
    assert evaluate(evidence)["pairs"][0]["reason"] == "OFFICIAL_REFUND_STATUS_MISMATCH"


def test_cancelled_before_quote_absent_from_pair_needs_no_refund(evidence):
    cancelled = {
        "race_id": RID,
        "horse_id": "2020000003",
        "horse_number": 3,
        "result_status": "cancelled",
        "finish_order": None,
    }
    evidence["field"].append(cancelled)
    evidence["official"][0]["rows"].append(
        {
            "horse_id": cancelled["horse_id"],
            "horse_number": 3,
            "values": {"result_status": "cancelled", "finish_order": None},
        }
    )
    evidence["settle"]()
    report = evaluate(evidence)
    assert report["scored_pairs"] == 1
    assert report["slots"]["90"]["arms"]["display"]["return_yen"] == 350


def test_unselected_cancelled_horse_needs_no_refund(evidence):
    evidence["field"][1].update(result_status="excluded", finish_order=None)
    evidence["official"][0]["rows"][1]["values"].update(
        result_status="excluded", finish_order=None
    )
    evidence["settle"]()
    pair = evidence["pair"]
    pair["paired"][1].update(predicted_payout_ratio=2, payout_selected=False)
    put(evidence["path"], pair, "pair_sha")
    report = evaluate(evidence)
    assert report["scored_pairs"] == 1
    assert report["slots"]["90"]["arms"]["payout"]["skipped_races"] == 1


@pytest.mark.parametrize("number", [1, 99])
def test_refund_for_non_cancelled_or_unknown_horse_refused(evidence, number):
    evidence["official"][1]["payouts"]["by_bet_type"]["win"]["refunds"] = [number]
    evidence["settle"]()
    assert evaluate(evidence)["pairs"][0]["reason"] == "OFFICIAL_REFUND_STATUS_MISMATCH"


def test_dead_heat_two_official_winning_lines(evidence):
    evidence["field"][1]["finish_order"] = 1
    evidence["official"][0]["rows"][1]["values"]["finish_order"] = 1
    evidence["official"][1]["payouts"]["by_bet_type"]["win"]["lines"].append(
        {"numbers": [2], "payout_yen": 180}
    )
    evidence["settle"]()
    arms = evaluate(evidence)["slots"]["90"]["arms"]
    assert arms["display"]["return_yen"] == 350
    assert arms["payout"]["return_yen"] == 180
    assert arms["payout"]["hits"] == 1


def test_unsettled_pair_does_not_count_as_skip(evidence):
    (evidence["out"] / "settlement-receipt.committed.json").unlink()
    report = evaluate(evidence)
    assert report["pairs"][0]["reason"] == "OFFICIAL_SETTLEMENT_NOT_COMMITTED"
    assert report["scored_pairs"] == 0


def test_read_only_no_outputs_or_input_changes(evidence):
    root = evidence["base"].parent
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    evaluate(evidence)
    assert {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_zero_capture_is_json_with_no_roi(tmp_path, evidence):
    report = P.evaluate(tmp_path / "empty", evidence["service"], evidence["reg"], NOW)
    assert report["status"] == "NO_PAIRED_RECORDS"
    assert report["slots"]["90"]["arms"]["display"]["roi"] is None
    S.canonical(report)


def test_all_refund_returns_stake_and_zero_hits(evidence):
    for r in evidence["field"]:
        r.update(result_status="cancelled", finish_order=None)
    for r in evidence["official"][0]["rows"]:
        r["values"].update(result_status="cancelled", finish_order=None)
    win = evidence["official"][1]["payouts"]["by_bet_type"]["win"]
    win.update(state="refund_only", lines=[], refunds=[1, 2])
    evidence["settle"]()
    report = evaluate(evidence)
    assert report["scored_pairs"] == 1
    for a in report["slots"]["90"]["arms"].values():
        assert a["hits"] == 0 and a["refunds"] == 1 and a["roi"] == 1


def test_refund_only_does_not_require_refund_for_unselected_horse(evidence):
    for row in evidence["field"]:
        row.update(result_status="cancelled", finish_order=None)
    for row in evidence["official"][0]["rows"]:
        row["values"].update(result_status="cancelled", finish_order=None)
    win = evidence["official"][1]["payouts"]["by_bet_type"]["win"]
    win.update(state="refund_only", lines=[], refunds=[1])
    evidence["settle"]()
    pair = evidence["pair"]
    pair["paired"][1].update(predicted_payout_ratio=2, payout_selected=False)
    put(evidence["path"], pair, "pair_sha")
    report = evaluate(evidence)
    assert report["scored_pairs"] == 1
    assert report["slots"]["90"]["arms"]["display"]["refunds"] == 1
    assert report["slots"]["90"]["arms"]["payout"]["bets"] == 0


def test_no_tickets_is_skip_only_after_valid_settlement(evidence):
    pair = evidence["pair"]
    pair["paired"][1].update(predicted_payout_ratio=3, payout_selected=False)
    # 0.4 * 3 is actually just above 1.2 in binary floats, as in live capture.
    pair["paired"][1].update(predicted_payout_ratio=2, payout_selected=False)
    put(evidence["path"], pair, "pair_sha")
    a = evaluate(evidence)["slots"]["90"]["arms"]["payout"]
    assert a["skipped_races"] == 1 and a["bets"] == 0 and a["roi"] is None


def test_conflicting_official_commits_not_cherry_picked(evidence):
    old = evidence["out"]
    new = old.with_name(old.name.replace("-15", "-45"))
    shutil.copytree(old, new)
    source = S.read(new / "settlement-source.json")
    source["official_receipts"][1]["payouts"]["by_bet_type"]["win"]["lines"][0][
        "payout_yen"
    ] = 450
    source["official_receipt_shas"] = [
        S.identity_sha(x) for x in source["official_receipts"]
    ]
    put(new / "settlement-source.json", source, "receipt_sha")
    receipt = S.read(new / "settlement-receipt.json")
    receipt["official_receipt_shas"] = source["official_receipt_shas"]
    receipt = put(new / "settlement-receipt.json", receipt, "receipt_sha")
    marker = S.read(new / "settlement-receipt.committed.json")
    marker.update(
        source_path=str(new / "settlement-source.json"),
        source_file_sha=S.sha(new / "settlement-source.json"),
        receipt_path=str(new / "settlement-receipt.json"),
        receipt_file_sha=S.sha(new / "settlement-receipt.json"),
        receipt_sha=receipt["receipt_sha"],
    )
    put(new / "settlement-receipt.committed.json", marker, "commit_sha")
    report = evaluate(evidence)
    assert report["pairs"][0]["reason"] == "OFFICIAL_SETTLEMENTS_CONFLICT"
    assert report["scored_pairs"] == 0


def test_future_settlement_not_used(evidence):
    markerpath = evidence["out"] / "settlement-receipt.committed.json"
    marker = S.read(markerpath)
    marker["committed_at"] = (NOW + dt.timedelta(hours=1)).isoformat()
    put(markerpath, marker, "commit_sha")
    assert evaluate(evidence)["pairs"][0]["reason"] == "FUTURE_SETTLEMENT_COMMIT"


def test_missing_active_horse_in_official_results_not_used(evidence):
    evidence["field"].pop()
    evidence["official"][0]["rows"].pop()
    evidence["settle"]()
    assert evaluate(evidence)["pairs"][0]["reason"] == "SETTLEMENT_FULL_FIELD_CHANGED"


def test_source_reference_symlink_refused(evidence):
    p = evidence["path"].parent / "quote-link.json"
    p.symlink_to(evidence["pair"]["quote"]["path"])
    evidence["pair"]["quote"]["path"] = str(p)
    put(evidence["path"], evidence["pair"], "pair_sha")
    assert evaluate(evidence)["scored_pairs"] == 0
