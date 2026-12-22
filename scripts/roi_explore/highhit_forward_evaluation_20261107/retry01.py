"""Post-start read-only settlement of registered, durably captured research decisions."""
# ruff: noqa: E402 -- thread limits must precede numerical imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
from collections import Counter
import datetime as dt
from decimal import Decimal, InvalidOperation
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "scripts/roi_explore/highhit_forward_capture_20261107/contract.py"
BASE_METRICS = ROOT / "scripts/roi_explore/highhit_20261107/metrics.py"
AUDIT = ROOT / "artifacts/highhit-forward-capture-independent-20261107/audit.json"
_spec = importlib.util.spec_from_file_location("forward_evaluation_contract", CONTRACT)
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
_spec = importlib.util.spec_from_file_location("forward_evaluation_metrics", BASE_METRICS)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

BOOTSTRAP = {"b": 40000, "seed": 20261107, "alpha": .05/54}
THRESHOLDS = {"win": (.2, .3, .4), "place": (.5, .6, .7)}
EV_THRESHOLDS = (1., 1.1, 1.2)
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
SQL_CLOCK = ("select transaction_timestamp() as snapshot_begin,clock_timestamp() as db_wall,"
             "current_setting('transaction_read_only') as read_only,current_setting('transaction_isolation') as isolation")
SQL_RACE = "select race_id,race_date,post_time,race_status from races where race_id=%(rid)s"
SQL_ENTRIES = ("select race_id,horse_id,horse_number,entry_status,odds,place_odds_low,place_odds_high "
               "from race_horses where race_id=%(rid)s order by horse_number,horse_id")
SQL_RESULTS = ("select race_id,horse_id,finish_order,result_status from race_results "
               "where race_id=%(rid)s order by horse_id")
SQL_WIN = ("select race_id,horse_number,payout_yen,source,observed_at,html_sha256,created_at,updated_at "
           "from official_win_payouts where race_id=%(rid)s order by horse_number")
SQL_PLACE = ("select exotic_odds_id,race_id,bet_type,selection,odds,coverage_scope,source,created_at,updated_at "
             "from exotic_odds where race_id=%(rid)s and bet_type='place' order by selection")


def now():
    return dt.datetime.now(dt.timezone.utc)


def read(path):
    return json.loads(Path(path).read_text())


def publish(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(C.encode(value), handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    sync_directory(Path(path).parent)
    return {"completed_at": now(), "sha256": base.sha(path)}


def publish_frame(path, frame):
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    sync_directory(Path(path).parent)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def resolve(name):
    value = Path(name)
    return value if value.is_absolute() else ROOT/value


def verify_bindings(document):
    bindings = document["inputs_and_source_sha256"]
    for name, expected in bindings.items():
        if base.sha(resolve(name)) != expected:
            raise ValueError(f"frozen_binding_changed:{name}")
    return {resolve(name).resolve(): digest for name, digest in bindings.items()}


def check_registration_time(registered_at, saved_post):
    if C.aware(registered_at) >= C.aware(saved_post):
        raise ValueError("registration_not_before_saved_post")


def saved_price_age(decision_at, observed_at):
    try:
        return (C.aware(decision_at)-C.aware(observed_at)).total_seconds()
    except (TypeError, ValueError):
        return None


def valid_preweight_regime(prediction):
    """Validate the captured prepare_race_inputs audit mapping without coercing its type."""
    regime = prediction.get("regime")
    rows = prediction.get("rows")
    audit = prediction.get("audit")
    required = {"regime", "n_started", "n_weighed_before", "weight_normalised", "diagnostic_only"}
    if not isinstance(regime, dict) or set(regime) != required or not isinstance(rows, list) or not isinstance(audit, dict):
        return False
    if (regime["regime"] != "preweight" or type(regime["n_started"]) is not int
            or regime["n_started"] != len(rows) or regime["n_started"] < 5
            or type(regime["n_weighed_before"]) is not int or regime["n_weighed_before"] != 0
            or regime["weight_normalised"] is not False or regime["diagnostic_only"] is not False):
        return False
    return (audit.get("regime") == "preweight" and type(audit.get("n_started")) is int
            and audit["n_started"] == regime["n_started"]
            and type(audit.get("n_weighed_before")) is int and audit["n_weighed_before"] == 0
            and audit.get("weight_normalised") is False and audit.get("diagnostic_only") is False)


def verified_capture(registration_path, capture, source_protocol):
    """Read immutable forecast material only; no DB or outcome access occurs here."""
    registration_path, capture = Path(registration_path), Path(capture)
    bound = verify_bindings(source_protocol)
    if source_protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("bootstrap_not_the_registered_40000_54_family")
    required = {Path(__file__).resolve(), CONTRACT.resolve(), BASE_METRICS.resolve(),
                registration_path.resolve(), (capture/"files-sha256.json").resolve(), AUDIT.resolve()}
    if not required.issubset(bound):
        raise ValueError("source_registration_capture_or_independent_audit_not_bound")
    registration = read(registration_path)
    registration_bound = verify_bindings(registration)
    if registration["policy_count"] != 18 or registration["results_values_read"] or registration["payout_values_read"]:
        raise ValueError("registration_not_outcome_free_fixed_18")
    manifest = read(capture/"files-sha256.json")
    for name, expected in manifest.items():
        path = (capture/name).resolve()
        if not path.is_relative_to(capture.resolve()) or base.sha(path) != expected:
            raise ValueError(f"capture_file_changed:{name}")
    if (capture/"files-sha256.json").resolve() not in registration_bound:
        raise ValueError("registration_does_not_bind_complete_capture_manifest")
    audit = read(AUDIT)
    audit_protocol_path = resolve(audit.get("protocol_path", str(AUDIT.with_name("protocol.json"))))
    if (audit.get("status") != "PASS" or audit.get("pre_post_bindings_equal") is not True
            or audit.get("capture_root") != str(capture.resolve().relative_to(ROOT.resolve()))
            or audit["protocol_sha256"] != base.sha(audit_protocol_path)
            or audit["capture_report_sha256"] != base.sha(capture/"report.json")
            or audit["capture_files_manifest_sha256"] != base.sha(capture/"files-sha256.json")):
        raise ValueError("independent_capture_audit_not_pass_or_not_same_capture")
    if audit_protocol_path.resolve() not in bound:
        raise ValueError("independent_audit_protocol_not_bound")
    audit_bound = verify_bindings(read(audit_protocol_path))
    for path in (capture/"report.json", capture/"files-sha256.json"):
        if path.resolve() not in audit_bound:
            raise ValueError("independent_audit_does_not_bind_capture")
    registered_ids = set(registration["initial_eligible_race_ids"])
    if set(audit["admitted_race_ids"]) != registered_ids:
        raise ValueError("independent_admission_differs_from_registration")
    first, second = read(capture/"first-snapshot.json"), read(capture/"second-snapshot.json")
    report, ready = read(capture/"report.json"), read(capture/"ready.json")
    aggregate = read(capture/"predictions.json")
    aggregate_predictions = {row["race_id"]: row for row in aggregate["predictions"]}
    if (report.get("status") != "CAPTURED" or report["recipe"] != C.RECIPE or report["results_values_read"] or report["payout_values_read"]
            or ready["prediction_file"]["sha256"] != base.sha(capture/"predictions.json")
            or ready["raw_input_snapshot"] != base.sha(capture/"first-snapshot.json")
            or C.aware(ready["prediction_file"]["completed_at"]) > C.aware(ready["forecast_ready"])):
        raise ValueError("invalid_durable_forecast_receipt")
    records = {record["race_id"]: record for record in second["records"]}
    targets, forecasts, admissions = [], [], []
    for initial in first["targets"]:
        rid = initial["race"]["race_id"]
        prediction_path = capture/f"prediction-{rid}.json"
        if prediction_path.name not in manifest or rid not in records:
            raise ValueError("planned_forecast_or_snapshot_missing")
        prediction, record = read(prediction_path), records[rid]
        race = record["race"]
        post = race["post_time"]
        check_registration_time(registration["registered_at_utc"], post)
        if (prediction != aggregate_predictions.get(rid) or prediction["race_id"] != rid
                or not valid_preweight_regime(prediction) or prediction["new_fits"] != 0
                or not C.aware(prediction["computed_at"]) <= C.aware(ready["forecast_ready"]) < C.aware(post)):
            raise ValueError("forecast_not_durable_before_saved_post")
        if dt.date.fromisoformat(prediction["stage_discount"]["fit_through"]) >= dt.date.fromisoformat(prediction["race_date"]):
            raise ValueError("future_stage_fit")
        C.validate_heads(prediction["rows"])
        pairs = C.field(record["entries"])
        predicted_pairs = sorted((row["horse_id"], int(row["horse_number"])) for row in prediction["rows"])
        if predicted_pairs != pairs or C.field(initial["entries"]) != pairs:
            raise ValueError("captured_prediction_field_differs")
        decision, status, completion = (read(capture/f"{kind}-{rid}.json")
                                        for kind in ("decision", "decision-status", "admission-completion"))
        admitted = rid in registered_ids
        if admitted:
            if (completion.get("eligible") is not True or completion["reasons"]
                    or decision.get("all_material_known_at_decision") is not True or decision["reasons"]
                    or decision["prediction_sha256"] != base.sha(prediction_path)
                    or decision["quote_snapshot_sha256"] != base.sha(capture/"second-snapshot.json")
                    or status["decision_durable_receipt"]["sha256"] != base.sha(capture/f"decision-{rid}.json")
                    or completion["status_durable_receipt"]["sha256"] != base.sha(capture/f"decision-status-{rid}.json")
                    or (capture/f"admission-completion-{rid}.json").resolve() not in audit_bound
                    or C.aware(completion["status_completed_at"]) >= C.aware(post)
                    or C.aware(registration["initial_saved_post_time"][rid]) != C.aware(post)):
                raise ValueError("formal_admission_receipt_missing_or_late")
        elif completion.get("eligible"):
            raise ValueError("capture_admission_not_registered")
        target = {"race_id": rid, "race_date": str(prediction["race_date"]), "saved_post": post,
                  "registered_at": registration["registered_at_utc"], "forecast_ready": ready["forecast_ready"],
                  "decision_at": decision["decision_at"], "admitted": admitted,
                  "admission_reasons": completion["reasons"], "n": len(pairs)}
        targets.append(target)
        admissions.append({**target, "prediction_sha256": base.sha(prediction_path)})
        quotes = {row["horse_id"]: row for row in record["entries"] if row["entry_status"] == "started"}
        win_age = saved_price_age(decision["decision_at"], race.get("win_odds_observed_at"))
        place_age = saved_price_age(decision["decision_at"], race.get("place_odds_observed_at"))
        if admitted and any(age is None or not 0 <= age <= C.MAX_AGE_SECONDS for age in (win_age, place_age)):
            raise ValueError("admitted_saved_price_clock_invalid_or_stale")
        for row in prediction["rows"]:
            quote = quotes[row["horse_id"]]
            prices = [C.finite_number(quote.get(k), 1) for k in ("odds", "place_odds_low", "place_odds_high")]
            if admitted and (any(v is None for v in prices) or prices[2] < prices[1]):
                raise ValueError("admitted_saved_prices_incomplete")
            forecasts.append({**row, **target, "n": len(pairs),
                              "saved_win_odds": None if prices[0] is None else float(prices[0]),
                              "saved_place_low": None if prices[1] is None else float(prices[1]),
                              "saved_place_high": None if prices[2] is None else float(prices[2]),
                              "win_observed_at": race.get("win_odds_observed_at"),
                              "place_observed_at": race.get("place_odds_observed_at"),
                              "win_price_age_seconds": win_age, "place_price_age_seconds": place_age})
    if len(targets) != report["candidate_races"] or len(forecasts) != sum(target["n"] for target in targets):
        raise ValueError("planned_capture_population_differs")
    return pd.DataFrame(forecasts), targets, admissions


def selectors():
    for ticket, probabilities in THRESHOLDS.items():
        for probability in probabilities:
            for ev in EV_THRESHOLDS:
                yield f"{ticket}_ge_{round(probability*100):03d}__ev_ge_{round(ev*100):03d}", ticket, probability, ev


def select_bets(forecasts):
    rows = []
    for name, ticket, probability, ev in selectors():
        p = forecasts[f"p_{ticket}"]
        odds = forecasts["saved_win_odds" if ticket == "win" else "saved_place_low"]
        selected = forecasts.loc[forecasts.admitted & p.ge(probability) & (p*odds).ge(ev)]
        bets = selected[ORDER+["horse_id", "n", "saved_win_odds", "saved_place_low", "saved_place_high"]].copy()
        bets["policy"], bets["ticket"] = name, ticket
        bets["probability_threshold"], bets["ev_threshold"] = probability, ev
        bets["p"] = selected[f"p_{ticket}"].to_numpy(float)
        bets["selection_ev"] = (selected[f"p_{ticket}"]*selected["saved_win_odds" if ticket == "win" else "saved_place_low"]).to_numpy(float)
        bets["stake_yen"] = 100
        rows.append(bets)
    return pd.concat(rows, ignore_index=True).sort_values(["policy"]+ORDER).reset_index(drop=True)


def after_both_posts(target, current_race, clock, host_before, host_after):
    if current_race is None or current_race.get("post_time") is None:
        return False, "current_post_missing"
    if current_race.get("race_id") != target["race_id"]:
        return False, "current_race_identity_changed"
    if str(current_race.get("race_date"))[:10] != target["race_date"]:
        return False, "current_race_date_changed"
    try:
        current_post, saved = C.aware(current_race["post_time"]), C.aware(target["saved_post"])
        boundary = max(current_post, saved)
        if C.aware(target["registered_at"]) >= current_post or C.aware(target["forecast_ready"]) >= current_post:
            return False, "current_post_moved_before_registration_or_forecast"
        observed = [clock["snapshot_begin"], clock["db_wall"], host_before, host_after]
        return (True, None) if all(C.aware(v) > boundary for v in observed) else (False, "post_not_passed_on_all_clocks")
    except (TypeError, ValueError, KeyError):
        return False, "post_clock_invalid"


def fetch_evidence(targets, connector=None, clock_fn=now):
    """All outcome queries are issued only here, after immutable pre-outcome selection."""
    if connector is None:
        import psycopg
        from psycopg.rows import dict_row

        def connector(dsn):
            return psycopg.connect(dsn, row_factory=dict_row,
                                   options="-c default_transaction_read_only=on -c statement_timeout=15000")
    dsn = os.environ.get("DATABASE_URL", "postgresql://aiuma:aiuma@localhost:15432/horseracing").replace("postgresql+psycopg://", "postgresql://")
    connection = connector(dsn)
    ledger, records = [], []

    def execute(statement, parameters=None):
        ledger.append({"at": clock_fn(), "statement": statement, "parameters": parameters or {}})
        return connection.execute(statement, parameters or {})

    try:
        execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        host_before = clock_fn()
        opening = dict(execute(SQL_CLOCK).fetchone())
        host_after = clock_fn()
        if (opening["read_only"] != "on" or opening["isolation"].lower() != "repeatable read"
                or C.clock_reasons(host_before, host_after, opening["db_wall"], db_begin=opening["snapshot_begin"])):
            raise ValueError("readonly_repeatable_read_clock_proof_failed")
        for target in targets:
            rid = target["race_id"]
            current = execute(SQL_RACE, {"rid": rid}).fetchone()
            current = None if current is None else dict(current)
            permitted, reason = after_both_posts(target, current, opening, host_before, host_after)
            record = {"race_id": rid, "current_race": current, "post_guard_passed": permitted,
                      "post_guard_reason": reason, "results_queried": False, "payouts_queried": False,
                      "entries": [], "results": [], "win_payouts": [], "place_payouts": []}
            if permitted:
                record["entries"] = [dict(row) for row in execute(SQL_ENTRIES, {"rid": rid}).fetchall()]
                record["results"] = [dict(row) for row in execute(SQL_RESULTS, {"rid": rid}).fetchall()]
                record["results_queried"] = True
                if target["admitted"]:
                    record["win_payouts"] = [dict(row) for row in execute(SQL_WIN, {"rid": rid}).fetchall()]
                    record["place_payouts"] = [dict(row) for row in execute(SQL_PLACE, {"rid": rid}).fetchall()]
                    record["payouts_queried"] = True
            records.append(record)
        close_before = clock_fn()
        closing = dict(execute(SQL_CLOCK).fetchone())
        close_after = clock_fn()
        if C.clock_reasons(close_before, close_after, closing["db_wall"], db_begin=opening["snapshot_begin"]):
            raise ValueError("closing_database_host_clock_proof_failed")
        return {"opening": opening, "host_before": host_before, "host_after": host_after,
                "closing": closing, "close_host_before": close_before, "close_host_after": close_after,
                "records": records, "sql": ledger, "database_writes": 0, "network_fetches": 0}
    finally:
        connection.rollback()
        connection.close()


def payout_mapping(rows, expected, ticket):
    if len(rows) != len(expected):
        return None, "official_payout_missing_or_count_mismatch"
    result = {}
    try:
        for row in rows:
            number = row["horse_number"] if ticket == "win" else row["selection"][0]
            if ticket == "place" and (not isinstance(row["selection"], list) or len(row["selection"]) != 1):
                return None, "official_place_selection_invalid"
            if isinstance(number, bool) or int(number) != Decimal(str(number)) or int(number) < 1:
                return None, "official_payout_number_invalid"
            value = Decimal(str(row["payout_yen"] if ticket == "win" else row["odds"]))*(1 if ticket == "win" else 100)
            if not value.is_finite() or value < 100 or value != value.to_integral_value() or int(number) in result:
                return None, "official_payout_amount_or_duplicate_invalid"
            result[int(number)] = int(value)
    except (KeyError, IndexError, TypeError, ValueError, InvalidOperation, OverflowError):
        return None, "official_payout_value_invalid"
    return (result, None) if set(result) == set(expected) else (None, "official_payout_winner_set_mismatch")


def result_state(saved, evidence):
    if not evidence["post_guard_passed"]:
        reason = evidence["post_guard_reason"]
        state = "excluded" if reason in {"current_race_identity_changed", "current_race_date_changed", "current_post_moved_before_registration_or_forecast"} else "pending"
        return state, reason, None, None, None
    if str((evidence.get("current_race") or {}).get("race_status", "")).lower() in {"cancelled", "canceled", "abandoned", "void"}:
        return "excluded", "race_cancelled_or_abandoned", None, None, None
    expected = sorted((row.horse_id, int(row.horse_number)) for row in saved.itertuples())
    try:
        if C.field(evidence["entries"]) != expected:
            return "excluded", "started_field_changed", None, None, None
    except (KeyError, TypeError, ValueError):
        return "excluded", "current_started_field_invalid", None, None, None
    rows = evidence["results"]
    ids = [row.get("horse_id") for row in rows]
    predicted_ids = {horse for horse, _ in expected}
    if len(ids) != len(set(ids)):
        return "excluded", "duplicate_result_identity", None, None, None
    all_entry_ids = {row.get("horse_id") for row in evidence["entries"]}
    if any(horse not in all_entry_ids for horse in ids):
        return "excluded", "unexpected_result_identity", None, None, None
    if any(row.get("horse_id") not in predicted_ids and row.get("result_status") == "finished" for row in rows):
        return "excluded", "nonstarted_finished_result", None, None, None
    selected = {row["horse_id"]: row for row in rows if row.get("horse_id") in predicted_ids}
    if set(selected) != predicted_ids:
        return "pending", "result_rows_incomplete", None, None, None
    if any(row.get("result_status") not in {"finished", "stopped"} for row in selected.values()):
        return "pending", "result_status_not_final", None, None, None
    ranks = {}
    for horse, row in selected.items():
        if row["result_status"] == "stopped":
            ranks[horse] = None
            continue
        rank = row.get("finish_order")
        try:
            if isinstance(rank, bool) or rank is None or int(rank) != rank or int(rank) < 1:
                return "pending", "finished_rank_missing_or_invalid", None, None, None
        except (ValueError, TypeError, OverflowError):
            return "pending", "finished_rank_missing_or_invalid", None, None, None
        ranks[horse] = int(rank)
    finished = [rank for rank in ranks.values() if rank is not None]
    if len(finished) != len(set(finished)):
        return "excluded", "dead_heat", None, None, None
    if any(sum(rank is not None and rank <= k for rank in ranks.values()) != k for k in (1, 2, 3)):
        return "pending", "topk_result_cardinality_incomplete", None, None, None
    numbers = dict(expected)
    win_ids = {numbers[h] for h, rank in ranks.items() if rank == 1}
    place_k = 2 if len(saved) <= 7 else 3
    place_ids = {numbers[h] for h, rank in ranks.items() if rank is not None and rank <= place_k}
    win, win_reason = payout_mapping(evidence["win_payouts"], win_ids, "win")
    place, place_reason = payout_mapping(evidence["place_payouts"], place_ids, "place")
    return "settled", None, ranks, (win, win_reason), (place, place_reason)


def outcome_frame(forecasts, evidence):
    by_race = {row["race_id"]: row for row in evidence["records"]}
    rows, states = [], []
    for rid, saved in forecasts.groupby("race_id", sort=True):
        raw = by_race[rid]
        state, reason, ranks, win_info, place_info = result_state(saved, raw)
        win, win_reason = (None, reason) if win_info is None else win_info
        place, place_reason = (None, reason) if place_info is None else place_info
        admitted = bool(saved.admitted.iloc[0])
        states.append({"race_id": rid, "state": state, "reason": reason,
                       "admitted": admitted, "n": len(saved),
                       "win_official_eligible": state == "settled" and admitted and win is not None,
                       "place_official_eligible": state == "settled" and admitted and place is not None,
                       "win_payout_reason": win_reason, "place_payout_reason": place_reason})
        current = {row["horse_id"]: row for row in raw["entries"]}
        for row in saved.to_dict("records"):
            label = None if ranks is None else ranks[row["horse_id"]]
            complete = state == "settled"
            ys = {f"y_{head}": (int(label is not None and label <= k) if complete else np.nan)
                  for head, k in (("win", 1), ("top2", 2), ("top3", 3), ("place", 2 if row["n"] <= 7 else 3))}
            number = int(row["horse_number"])
            paid_win = np.nan if win is None else float(win.get(number, 0))
            paid_place = np.nan if place is None else float(place.get(number, 0))
            current_odds = C.finite_number(current.get(row["horse_id"], {}).get("odds"), 1)
            rows.append({**row, **ys, "result_state": state, "result_reason": reason,
                         "win_return_yen": paid_win, "place_return_yen": paid_place,
                         "win_official_eligible": complete and admitted and win is not None,
                         "place_official_eligible": complete and admitted and place is not None,
                         "win_payout_reason": win_reason, "place_payout_reason": place_reason,
                         "after_post_stored_win_odds": np.nan if current_odds is None else float(current_odds),
                         "winning_paid_over_saved_win_odds": (paid_win/100/row["saved_win_odds"]
                                                               if complete and ys["y_win"] == 1 and win is not None else np.nan)})
    return pd.DataFrame(rows), states


def evaluate(forecasts, selected, evidence, b=40000, seed=20261107, alpha=.05/54):
    outcomes, states = outcome_frame(forecasts, evidence)
    merged = selected.merge(outcomes[[*KEYS, "result_state", "result_reason", "y_win", "y_place",
                                      "win_return_yen", "place_return_yen", "win_official_eligible", "place_official_eligible",
                                      "win_payout_reason", "place_payout_reason"]], on=KEYS, how="left", validate="many_to_one")
    merged["hit"], merged["return_yen"] = np.nan, np.nan
    merged["settlement_state"], merged["settlement_reason"] = "pending", "official_payout_pending"
    for ticket in THRESHOLDS:
        mask = merged.ticket.eq(ticket)
        eligible = mask & merged[f"{ticket}_official_eligible"]
        merged.loc[eligible, "hit"] = merged.loc[eligible, f"y_{ticket}"]
        merged.loc[eligible, "return_yen"] = merged.loc[eligible, f"{ticket}_return_yen"]
        merged.loc[eligible, "settlement_state"] = "settled"
        merged.loc[eligible, "settlement_reason"] = None
        other = mask & ~eligible
        merged.loc[other, "settlement_state"] = merged.loc[other, "result_state"].map(lambda s: "excluded" if s == "excluded" else "pending")
        merged.loc[other, "settlement_reason"] = merged.loc[other, f"{ticket}_payout_reason"]
    quality = {"forecast_only": base.quality(outcomes.loc[outcomes.result_state.eq("settled")])}
    for ticket in THRESHOLDS:
        quality[ticket+"_official"] = base.quality(outcomes.loc[outcomes[f"{ticket}_official_eligible"]])
    both = outcomes.win_official_eligible & outcomes.place_official_eligible
    quality["both_official"] = base.quality(outcomes.loc[both])
    union = outcomes.win_official_eligible | outcomes.place_official_eligible
    days = sorted(outcomes.loc[union, "race_date"].unique())
    weights = base.draws(days, b, seed) if len(days) >= 2 else None
    policies, daily_rows, decisions = [], [], []
    for name, ticket, probability, ev in selectors():
        attempted = merged.loc[merged.policy.eq(name)]
        settled = attempted.loc[attempted.settlement_state.eq("settled")]
        value = {"policy": name, "ticket": ticket, "probability_threshold": probability, "ev_threshold": ev,
                 **base.account(settled, forecasts), "selected_n": len(attempted),
                 "selected_stake_yen": len(attempted)*100,
                 "pending_n": int(attempted.settlement_state.eq("pending").sum()),
                 "excluded_n": int(attempted.settlement_state.eq("excluded").sum()),
                 "selected_race_coverage_planned": attempted.race_id.nunique()/forecasts.race_id.nunique(),
                 "settlement_reasons": dict(Counter(attempted.settlement_reason.dropna())),
                 "intervals": None}
        eligible_days = outcomes.loc[outcomes[f"{ticket}_official_eligible"], "race_date"].nunique()
        day_counts = settled.assign(count=1, p_sum=settled.p, gap_sum=settled.hit-settled.p)
        columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
        matrix = base.daily_matrix(day_counts, days, columns)
        daily_rows += [{"policy": name, "race_date": str(day), **dict(zip(columns, row.tolist(), strict=True))}
                       for day, row in zip(days, matrix, strict=True)]
        if weights is not None and eligible_days >= 2:
            count, hit, _, gap, returns = (weights@matrix).T
            value["intervals"] = {"roi": base.ratio_ci(returns, count*100, alpha),
                                  "hit_rate": base.ratio_ci(hit, count, alpha), "gap": base.ratio_ci(gap, count, alpha)}
        lower = None if value["intervals"] is None else value["intervals"]["roi"]["ci"]
        criteria = {"n_at_least_300": value["n"] >= 300, "purchase_days_at_least_50": value["days"] >= 50,
                    "hit_rate_meets_target": value["hit_rate"] is not None and value["hit_rate"] >= (.2 if ticket == "win" else .5),
                    "planned_race_coverage_at_least_10pct": value["race_coverage"] >= .1,
                    "corrected_roi_lower_gt_one": lower is not None and lower[0] > 1}
        decisions.append({"policy": name, "criteria": criteria, "meets_monitoring_targets": all(criteria.values()), "can_adopt": False})
        policies.append(value)
    result = {"status": "EVALUATED", "planned_races": int(forecasts.race_id.nunique()), "forecast_rows": len(forecasts),
              "admitted_decisions": int(forecasts.loc[forecasts.admitted, "race_id"].nunique()),
              "capture_exclusion_reasons": dict(Counter(reason for row in states if not row["admitted"]
                                                        for reason in forecasts.loc[forecasts.race_id.eq(row["race_id"]), "admission_reasons"].iloc[0])),
              "result_states": dict(Counter(row["state"] for row in states)), "race_states": states,
              "quality": quality, "policies": policies, "decisions": decisions,
              "bootstrap": {"b": b, "seed": seed, "alpha": alpha,
                            "family": "18 registered policies x ROI/hit_rate/gap = 54",
                            "day_universe": "union of official-eligible race days; each ticket needs at least two settled days",
                            "single_day": "no confidence interval", "undefined_replicates": "any zero denominator -> null"},
              "single_day_diagnostic": len(days) < 2, "can_adopt": False, "new_fits": 0,
              "price_semantics": "saved place lower odds are not a guaranteed final dividend or a proven expected payout",
              "risk_order": "date/race_id/horse_number, not verified within-day post-time order"}
    return result, outcomes, merged, pd.DataFrame(daily_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("New immutable evaluation output directory required")
    protocol = read(args.protocol)
    forecasts, targets, admissions = verified_capture(args.registration, args.capture, protocol)
    selected = select_bets(forecasts)
    args.out.mkdir(parents=True, exist_ok=False)
    publish_frame(args.out/"forecasts-before-outcomes.parquet", forecasts)
    publish_frame(args.out/"selection-before-outcomes.parquet", selected)
    receipt = publish(args.out/"selection-receipt.json", {"selection_frames_durable_at": now(), "registration_sha256": base.sha(args.registration),
                                                         "capture_manifest_sha256": base.sha(args.capture/"files-sha256.json"),
                                                         "selected_body_sha256": base.sha(args.out/"selection-before-outcomes.parquet"),
                                                         "results_values_read": False, "payout_values_read": False, "admissions": admissions})
    evidence = fetch_evidence(targets)
    if evidence["sql"] and C.aware(receipt["completed_at"]) > C.aware(evidence["sql"][0]["at"]):
        raise ValueError("outcome_connection_preceded_durable_selection_receipt")
    evidence["selection_receipt"] = receipt
    publish(args.out/"raw-outcome-evidence.json", evidence)
    summary, outcomes, bets, daily = evaluate(forecasts, selected, evidence, **BOOTSTRAP)
    assert selected[["policy", *KEYS]].equals(bets[["policy", *KEYS]])
    summary.update({"registration_sha256": base.sha(args.registration), "source_protocol_sha256": base.sha(args.protocol),
                    "evidence_sha256": base.sha(args.out/"raw-outcome-evidence.json"),
                    "selection_unchanged_after_outcomes": True, "completed_at": now(), "database_writes": 0,
                    "network_fetches": 0})
    for name, frame in (("outcomes.parquet", outcomes), ("policy-bets.parquet", bets), ("policy-days.parquet", daily)):
        publish_frame(args.out/name, frame)
    publish(args.out/"summary.json", summary)
    repeated_forecasts, repeated_targets, _ = verified_capture(args.registration, args.capture, protocol)
    if not forecasts.equals(repeated_forecasts) or targets != repeated_targets:
        raise ValueError("immutable_forecast_or_capture_changed_during_settlement")
    publish(args.out/"files-sha256.json", {path.name: base.sha(path) for path in sorted(args.out.iterdir()) if path.is_file()})
    print(json.dumps({"status": summary["status"], "planned_races": summary["planned_races"],
                      "admitted_decisions": summary["admitted_decisions"], "result_states": summary["result_states"],
                      "can_adopt": False, "new_fits": 0}))


if __name__ == "__main__":
    main()
