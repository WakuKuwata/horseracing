from __future__ import annotations

import copy
import datetime as dt
from decimal import Decimal
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("highhit_forward_run_test", ROOT/"scripts/roi_explore/highhit_forward_capture_20261107/run.py")
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)
C = R.C
DAY = dt.date(2026, 11, 7)
AT = dt.datetime(2026, 11, 7, 5, 30, tzinfo=dt.timezone.utc)


def material(n=8):
    race = {"race_id": "202605050110", "race_date": DAY, "post_time": AT+dt.timedelta(minutes=20),
            "venue_code": "05", "distance": 1600, "track_type": "芝", "going": "良", "weather": "晴",
            "race_class": "1勝", "race_number": 10, "prize_money": 800, "race_status": None}
    prov = []
    for kind in ("win", "place"):
        race[kind+"_odds_observed_at"] = AT-dt.timedelta(minutes=10)
        race[kind+"_odds_official_at"] = AT-dt.timedelta(minutes=11)
        prov.append({"field_group": kind+"_odds", "observed_at": race[kind+"_odds_observed_at"],
                     "official_at": race[kind+"_odds_official_at"], "source": "jra_official"})
    entries = [{"race_id": race["race_id"], "horse_id": f"horse{i}", "horse_number": i+1,
                "entry_status": "started", "age": 3, "sex": "牡", "frame": i//2+1,
                "jockey_id": f"j{i}", "trainer_id": f"t{i}", "jockey_weight": Decimal("56"),
                "weight": 480, "weight_diff": 0, "odds": Decimal(str(2+i)),
                "place_odds_low": Decimal("1.1"), "place_odds_high": Decimal("2.0")} for i in range(n)]
    attrs = [{"horse_id": e["horse_id"], "sire_name": "sire", "owner_name": "owner"} for e in entries]
    return race, entries, prov, attrs


def check(first=None, second=None, *, ready=AT-dt.timedelta(minutes=1), at=AT, count=0):
    a = material() if first is None else first
    b = copy.deepcopy(a) if second is None else second
    return C.decision_reasons(a[0], a[1], b[0], b[1], b[2], ready=ready, decision=at,
                              result_presence_count=count, first_horse_attributes=a[3], horse_attributes=b[3])


@pytest.mark.parametrize("offset", [-1, 1])
def test_only_actual_jst_today(offset):
    C.day_is_today(DAY, AT)
    with pytest.raises(ValueError, match="actual_jst_today"):
        C.day_is_today(DAY+dt.timedelta(days=offset), AT)


def test_jst_date_boundary():
    late = dt.datetime(2026, 11, 6, 15, 0, tzinfo=dt.timezone.utc)
    C.day_is_today(DAY, late)


def test_cli_has_no_injectable_clock():
    with pytest.raises(SystemExit):
        R.parser().parse_args(["--day", str(DAY), "--out", "unused", "--protocol", "unused", "--now", AT.isoformat()])


def test_actual_loader_sql_binding_shape():
    from sqlalchemy import select
    from sqlalchemy.dialects.postgresql.psycopg import PGDialect_psycopg
    from horseracing_db.models import Race, RaceResult
    stmt = select(RaceResult.race_id, RaceResult.horse_id).join(Race, Race.race_id == RaceResult.race_id).where(
        Race.race_date >= dt.date(2007, 1, 1), Race.race_date <= DAY-dt.timedelta(days=1))
    compiled = stmt.compile(dialect=PGDialect_psycopg())
    C.guard_sql(str(compiled), compiled.params, DAY)
    changed = {k: DAY if v == DAY-dt.timedelta(days=1) else v for k, v in compiled.params.items()}
    with pytest.raises(ValueError, match="target_day_results"):
        C.guard_sql(str(compiled), changed, DAY)


def test_only_exact_presence_count_exception():
    sql = "select count(*) from race_results where race_id=%(rid)s"
    C.guard_sql(sql, {"rid": "202605050110"}, DAY)
    with pytest.raises(ValueError, match="invalid_target_result_presence"):
        C.guard_sql(sql, {"rid": "not-a-race"}, DAY)
    with pytest.raises(ValueError, match="result_select_without_prior_date_bound"):
        C.guard_sql("select finish_order from race_results where race_id=%(rid)s", {"rid": "202605050110"}, DAY)


@pytest.mark.parametrize("sql", ["DELETE FROM races", "select * from official_win_payouts", "select * from exotic_odds",
                                  "SELECT 1; SELECT 2", "SET TRANSACTION READ WRITE"])
def test_mutation_and_payout_sql_rejected(sql):
    with pytest.raises(ValueError):
        C.guard_sql(sql, {}, DAY)


def test_pandas_metadata_select_is_permitted():
    C.guard_sql("SELECT pg_catalog.pg_class.relname FROM pg_catalog.pg_class", {}, DAY)
    C.guard_sql("SHOW transaction_read_only", {}, DAY)


def test_prior_date_cannot_be_bypassed_by_or():
    with pytest.raises(ValueError, match="complex_result_query"):
        C.guard_sql("select race_results.race_id from race_results join races on true where races.race_date<=%(d)s or 1=1",
                    {"d": DAY-dt.timedelta(days=1)}, DAY)


def test_forecast_after_quote_is_valid_when_both_known_at_decision():
    assert check() == []
    assert "forecast_not_ready_at_decision" in check(ready=AT+dt.timedelta(seconds=1))


def test_unknown_status_is_flag_not_veto_with_zero_presence_count():
    assert check() == []
    assert "target_results_present_or_presence_unknown" in check(count=1)
    assert "target_results_present_or_presence_unknown" in check(count=None)


@pytest.mark.parametrize("status", ["started", "running", "finished", "cancelled", "abandoned"])
def test_nonprestart_status_is_rejected_even_with_future_post(status):
    a = material()
    b = copy.deepcopy(a)
    b[0]["race_status"] = status
    assert "race_not_confirmed_prestart" in check(a, b)


def test_changed_field_is_not_partially_renormalized():
    a = material()
    b = copy.deepcopy(a)
    b[1][-1]["entry_status"] = "cancelled"
    assert "started_field_changed" in check(a, b)
    b = copy.deepcopy(a)
    b[1][-1]["horse_number"] = 99
    assert "started_field_changed" in check(a, b)


@pytest.mark.parametrize("kind,key,value", [("race", "going", "重"), ("race", "distance", 1800),
                                             ("entry", "jockey_id", "replacement"), ("entry", "weight", 482),
                                             ("entry", "jockey_weight", Decimal("57")),
                                             ("horse", "owner_name", "changed")])
def test_all_relevant_static_inputs_are_bound(kind, key, value):
    a = material()
    b = copy.deepcopy(a)
    target = b[0] if kind == "race" else b[1][0] if kind == "entry" else b[3][0]
    target[key] = value
    assert "model_static_inputs_changed" in check(a, b)


def test_horse_updated_timestamp_alone_does_not_change_static_digest():
    a = material()
    b = copy.deepcopy(a)
    b[3][0]["updated_at"] = AT
    assert check(a, b) == []


def test_price_freshness_includes_provider_clock_and_boundaries():
    a = material()
    for kind in ("win", "place"):
        a[0][kind+"_odds_observed_at"] = AT-dt.timedelta(minutes=30)
        a[0][kind+"_odds_official_at"] = AT-dt.timedelta(minutes=30)
        p = next(p for p in a[2] if p["field_group"] == kind+"_odds")
        p["observed_at"], p["official_at"] = a[0][kind+"_odds_observed_at"], a[0][kind+"_odds_official_at"]
    assert check(a) == []
    b = copy.deepcopy(a)
    b[0]["place_odds_official_at"] -= dt.timedelta(microseconds=1)
    b[2][1]["official_at"] = b[0]["place_odds_official_at"]
    assert "place_price_not_fresh" in check(a, b)


@pytest.mark.parametrize("value", [None, Decimal("NaN"), Decimal("Infinity"), Decimal("0")])
def test_invalid_place_quote_fails_closed(value):
    a = material()
    b = copy.deepcopy(a)
    b[1][0]["place_odds_low"] = value
    assert "place_price_incomplete" in check(a, b)


def test_future_quote_and_mismatched_provenance_are_rejected():
    a = material()
    b = copy.deepcopy(a)
    b[0]["win_odds_official_at"] = AT+dt.timedelta(seconds=1)
    assert "win_price_not_fresh" in check(a, b)
    assert "win_price_provenance_mismatch" in check(a, b)


def test_five_minute_margin_is_strict():
    a = material()
    b = copy.deepcopy(a)
    b[0]["post_time"] = AT+dt.timedelta(minutes=5)
    assert "post_not_more_than_five_minutes_ahead" in check(a, b)


def test_db_host_clock_skew_and_reversal():
    assert C.clock_reasons(AT, AT+dt.timedelta(seconds=1), AT) == []
    assert "database_host_clock_skew" in C.clock_reasons(AT, AT, AT+dt.timedelta(seconds=6))
    assert "host_clock_reversal" in C.clock_reasons(AT, AT-dt.timedelta(seconds=1), AT)
    assert "database_clock_reversal" in C.clock_reasons(AT, AT, AT, db_begin=AT+dt.timedelta(seconds=6))


def test_final_admission_requires_status_durable_before_post():
    candidate = {"reasons": []}
    good = C.completion_status(candidate, status_completed_at=AT, post_time=AT+dt.timedelta(seconds=1))
    assert good["eligible"] and good["completion_receipt_required"]
    late = C.completion_status(candidate, status_completed_at=AT, post_time=AT)
    assert not late["eligible"] and "status_preserved_after_post" in late["reasons"]


@pytest.mark.parametrize("n", [6, 8])
def test_fixed_lambda_eps_zero_and_correct_place_head(n):
    ids = [f"h{i}" for i in range(n)]
    win = np.array([.35, .25]+[.4/(n-2)]*(n-2))
    stage = {"lambda2": .85, "lambda3": .71, "n_stage2": 100, "n_stage3": 100}
    rows = R.display_heads(ids, win, stage)
    C.validate_heads(rows)
    assert [r["p_win"] for r in rows] == list(win)
    assert all(r["p_place"] == r["p_top2" if n <= 7 else "p_top3"] for r in rows)


def test_future_model_calibration_or_te_cutoff_is_rejected():
    bundle = {"train_through": "2026-08-23", "coefficient_train_through": "2025-12-31",
              "members": [{"correction": {"valid_year": 2026}}]*6}
    metadata = {"m": {"train_through": "2026-08-23", "coefficient_train_through": "2025-12-31",
                       "base_metadata": {"calibration_protocol": {"oof_pred_through": "2026-08-23"}}}}
    stage = {"year": 2026, "fit_through": "2025-12-28", "fallback": False}
    C.prior_dates(bundle, metadata, stage, DAY)
    metadata["m"]["base_metadata"]["te_fit_through"] = str(DAY)
    with pytest.raises(ValueError, match="cutoff_not_prior"):
        C.prior_dates(bundle, metadata, stage, DAY)


def test_durable_json_and_parquet_exclusive_readback(tmp_path):
    data = {"at": AT, "price": Decimal("1.10")}
    receipt = R.publish(tmp_path/"x.json", data)
    assert R.sha(tmp_path/"x.json") == receipt["sha256"]
    assert json.loads((tmp_path/"x.json").read_text())["price"] == "1.1"
    with pytest.raises(FileExistsError):
        R.publish(tmp_path/"x.json", data)
    frame = pd.DataFrame({"id": ["a", "b"], "p": [None, .5]})
    r = R.publish_frame(tmp_path/"x.parquet", frame)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path/"x.parquet"), frame)
    assert r["rows"] == 2


def test_local_model_mirror_is_bound_and_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    stage = tmp_path/"artifacts/stage.json"
    stage.parent.mkdir()
    stage.write_text('{}')
    monkeypatch.setattr(R, "STAGE", stage)
    bundle_path = tmp_path/"artifacts/model/bundle.json"
    meta = bundle_path.parent/"members/m/metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text('{"train_through":"2026-08-23"}')
    bundle = {"members": [{"artifact_dir": "members/m", "files": {"metadata.json": R.sha(meta)}}]}
    bundle_path.write_text(json.dumps(bundle))
    bindings = {p: R.sha(p) for p in (stage, bundle_path, meta)}
    out = tmp_path/"out"
    out.mkdir()
    local = R.mirror_model_bodies(out, bundle_path, bundle, bindings)
    try:
        assert local.read_bytes() == bundle_path.read_bytes()
        assert local.stat().st_mode & 0o222 == 0
        R.verify_model_mirror(out)
        meta.write_text('changed original after copying')
        R.verify_model_mirror(out)
    finally:
        for p in [out/"frozen-model-repo", *[x for x in (out/"frozen-model-repo").rglob("*") if x.is_dir()]]:
            p.chmod(0o755)


def test_module_import_and_pure_tests_do_not_call_database_or_native_models():
    # This suite never invokes main/first_snapshot/second_snapshot/infer_files.
    assert "actual JST today only" in R.parser().description
    assert C.RECIPE == "highhit_forward_decision_v1"
