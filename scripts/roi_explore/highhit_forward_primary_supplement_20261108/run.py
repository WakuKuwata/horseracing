"""File-only accounting supplement for two fixed primary-observed full fields.

No fetch/main/credential/DB/HTTP/model function is called. Original DB records,
forecast IDs, clocks, post guards and93 registered policy keys remain immutable.
"""
# ruff: noqa: E402 -- limits precede numerical imports.
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import copy
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_forward_primary_supplement_20261108/run.py"
LIBRARY = "scripts/roi_explore/highhit_forward_evaluation_20261108/run.py"
LIBRARY_SHA = "764c96193404e220810a952d97748fffb0b5a03f3b4bf9389d804836ae5ead78"
SCORE = "artifacts/highhit-forward-db-preliminary-20261108/coordinator-private/score-first"
READER = "artifacts/highhit-forward-official-observation-20261108/independent-primary-reader-retry01.json"
READER_SHA = "4556aa3c0834d1a8a452a90996bd755d78cf2521ef7a64a496a9689213c87bbe"
OUT = "artifacts/highhit-forward-primary-supplement-20261108/coordinator-private/score-first"
RACES = ("202603030201", "202605050201")
TIER = "primary_official_page_observed_supplement"
DB_TIER = "db_internal_consistency_only_not_authenticated_public_settlement"
KEYS = ["policy", "ticket", "race_id", "race_date", "horse_id", "horse_number"]
ARRAYS = ("results", "win_payouts", "place_payouts")


def need(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def path(relative):
    p = Path(relative)
    need(not p.is_absolute() and ".." not in p.parts, "relative-artifact-path")
    result = (ROOT/p).resolve()
    need(result.is_relative_to(ROOT), "artifact-path-scope")
    return result


def read(relative):
    return json.loads(path(relative).read_text())


def verify(mapping):
    for relative, expected in mapping.items():
        need(sha(path(relative)) == expected, "frozen-input-SHA")


def library():
    need(sha(path(LIBRARY)) == LIBRARY_SHA, "fixed-pure-library-SHA")
    spec = importlib.util.spec_from_file_location("supplement_legacy_pure_library", path(LIBRARY))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def qualified_arrays(reader, forecasts, rid):
    rows = [row for row in reader["normalized_results"] if row["race_id"] == rid]
    pays = [row for row in reader["normalized_positive_payouts"] if row["race_id"] == rid]
    group = forecasts.loc[forecasts.race_id.eq(rid)]
    n = len(group)
    need(n > 0 and group.n.eq(n).all(), "forecast-whole-field")
    need(len(rows) == n and all(type(row["finish_order"]) is int and type(row["horse_number"]) is int for row in rows), "primary-rank-type-count")
    need(sorted(row["finish_order"] for row in rows) == list(range(1, n+1)), "primary-finish-contiguity")
    need(len({row["primary_reference_id"] for row in rows}) == len({row["stored_horse_id"] for row in rows}) == n and
         all(row["horse_reference_id"] == row["primary_reference_id"] for row in rows), "explicit-primary-and-stored-identities")
    need({(row["stored_horse_id"], row["horse_number"]) for row in rows} ==
         {(row.horse_id, int(row.horse_number)) for row in group.itertuples()}, "contextual-fullfield-match")
    results = [{"race_id": rid, "horse_id": row["stored_horse_id"], "finish_order": row["finish_order"],
                "result_status": "finished", "primary_reference_id": row["primary_reference_id"], "evidence_tier": TIER}
               for row in rows]
    paid = {"win": {}, "place": {}}
    for row in pays:
        ticket, number, amount = row["ticket"], row["horse_number"], row["payout_yen_per100"]
        need(ticket in paid and type(number) is int and type(amount) is int and amount >= 100 and amount % 10 == 0,
             "primary-payout-domain")
        need(number not in paid[ticket], "primary-payout-duplicate")
        paid[ticket][number] = amount
    for ticket, k in [("win", 1), ("place", 2 if n <= 7 else 3)]:
        need(set(paid[ticket]) == {row["horse_number"] for row in rows if row["finish_order"] <= k}, "primary-positive-full-set")
    win = [{"race_id": rid, "horse_number": number, "payout_yen": amount, "evidence_tier": TIER,
            "source_host": "www.jra.go.jp"} for number, amount in paid["win"].items()]
    place = [{"race_id": rid, "bet_type": "place", "selection": [number], "odds": str(Decimal(amount)/100),
              "evidence_tier": TIER, "source_host": "www.jra.go.jp"} for number, amount in paid["place"].items()]
    return {"results": results, "win_payouts": win, "place_payouts": place}, paid


def common_conflicts(original, replacement, paid):
    """Every supplied DB fact is retained; missing ranks supply no contradiction."""
    indexed = {row["horse_id"]: row for row in replacement["results"]}
    conflicts = []
    checked = {"result_rows": 0, "rank_values": 0, "status_values": 0, "win_positive_rows": 0, "place_positive_rows": 0}
    seen = set()
    for row in original["results"]:
        hid = row.get("horse_id")
        checked["result_rows"] += 1
        if hid not in indexed or hid in seen:
            conflicts.append({"scope": "result", "key": hid, "reason": "unexpected_or_duplicate_DB_identity"})
            continue
        seen.add(hid)
        for name in ("result_status", "finish_order"):
            value = row.get(name)
            if value is None:
                continue
            checked["status_values" if name == "result_status" else "rank_values"] += 1
            if value != indexed[hid][name] or (name == "finish_order" and isinstance(value, bool)):
                conflicts.append({"scope": "result", "key": hid, "column": name,
                    "DB_value": value, "primary_value": indexed[hid][name], "reason": "known_DB_primary_mismatch"})
    for ticket, name in [("win", "win_payouts"), ("place", "place_payouts")]:
        seen = set()
        for row in original[name]:
            checked[ticket+"_positive_rows"] += 1
            try:
                number = row["horse_number"] if ticket == "win" else row["selection"][0]
                if ticket == "place":
                    need(type(row["selection"]) is list and len(row["selection"]) == 1, "DB-positive-shape")
                need(not isinstance(number, bool) and Decimal(str(number)) == int(number), "DB-positive-number")
                number = int(number)
                amount = Decimal(str(row["payout_yen"] if ticket == "win" else row["odds"])) * (1 if ticket == "win" else 100)
                need(amount.is_finite() and amount >= 100 and amount == amount.to_integral_value(), "DB-positive-unit")
                need(number not in seen and number in paid[ticket] and int(amount) == paid[ticket][number], "DB-positive-conflict")
                seen.add(number)
            except (ValueError, KeyError, IndexError, TypeError, OverflowError, InvalidOperation):
                conflicts.append({"scope": ticket, "reason": "DB_positive_key_amount_duplicate_or_set_conflict",
                                  "DB_row_sha256": digest(row)})
    return conflicts, checked


def build_supplement(original, reader, forecasts, old):
    before = digest(original)
    combined = copy.deepcopy(original)
    records = {row["race_id"]: row for row in combined["records"]}
    need(len(records) == len(combined["records"]) and set(RACES).issubset(records), "original-record-scope")
    need({rid for rid, row in records.items() if row["post_guard_passed"]} == set(RACES), "original-two-postguard-scope")
    ledger, applied = [], []
    for rid in RACES:
        prior = records[rid]
        group = forecasts.loc[forecasts.race_id.eq(rid)]
        need(old.result_state(group, prior)[0] == "pending", "fixed-original-record-must-be-pending")
        reasons, conflicts, checked = [], [], {}
        replacement = None
        try:
            replacement, paid = qualified_arrays(reader, forecasts, rid)
        except (ValueError, KeyError, TypeError, IndexError):
            reasons.append("primary_fact_qualification_failed")
        if replacement is not None:
            conflicts, checked = common_conflicts(prior, replacement, paid)
            if conflicts:
                reasons.append("known_DB_primary_common_fact_conflict")
        old_counts = {name: len(prior[name]) for name in ARRAYS}
        old_hashes = {name: digest(prior[name]) for name in ARRAYS}
        if not reasons:
            for name in ARRAYS:
                prior[name] = replacement[name]  # complete replacement, never append.
            applied.append(rid)
            prior["array_value_origin"] = {name: TIER for name in ARRAYS}
            prior["SQL_flags_scope"] = "queried flags retain original DB observation; replacement array values are primary-observed"
        else:
            need(old.result_state(group, prior)[0] == "pending", "conflict-must-remain-pending")
        ledger.append({"race_id": rid, "applied": not reasons, "hold_reasons": reasons,
            "common_fact_conflicts": conflicts, "common_DB_facts_checked": checked,
            "old_array_counts": old_counts, "new_array_counts": {name: len(prior[name]) for name in ARRAYS},
            "old_array_sha256": old_hashes, "new_array_sha256": {name: digest(prior[name]) for name in ARRAYS},
            "evidence_tier": TIER if not reasons else DB_TIER,
            "original_post_clock_current_race_entries_unchanged": True})
    for row in combined["records"]:
        original_row = next(item for item in original["records"] if item["race_id"] == row["race_id"])
        if row["race_id"] not in RACES or row["race_id"] not in applied:
            need(row == original_row, "untargeted-or-held-record-changed")
        else:
            for name, value in original_row.items():
                if name not in ARRAYS:
                    need(row[name] == value, "original-post-entries-clock-changed")
    need(digest(original) == before, "original-DB-object-mutated")
    combined["supplement_provenance"] = {"tier": TIER, "applied_races": applied,
        "array_value_sources_separate_from_original_DB_SQL": True, "original_DB_evidence_unchanged": True}
    return combined, ledger, applied


def annotate(frame, applied):
    result = frame.copy()
    result["evidence_tier"] = result.race_id.isin(applied).map({True: TIER, False: DB_TIER}) if "race_id" in result else TIER
    result["observed_primary_positive_set_complete"] = result.race_id.isin(applied) if "race_id" in result else False
    for name in ("published_positive_completeness_verified", "can_adopt", "eligible_for_formal_verdict", "goal_achieved"):
        result[name] = False
    return result


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol_sha = sha(args.protocol)
    p = json.loads(args.protocol.read_text())
    need(set(p) == {"recipe", "inputs_and_source_sha256", "bootstrap", "runtime_path", "reader_path", "original_score_root", "out"} and
         p["recipe"] == "highhit_forward_primary_observed_supplement_v1" and p["reader_path"] == READER and
         p["original_score_root"] == SCORE and p["out"] == OUT, "fixed-supplement-protocol")
    inputs = p["inputs_and_source_sha256"]
    required = [SOURCE, LIBRARY, READER, SCORE+"/files-sha256.json", p["runtime_path"]]
    need(all(name in inputs for name in required) and inputs[LIBRARY] == LIBRARY_SHA and inputs[READER] == READER_SHA, "required-input-bindings")
    verify(inputs)
    old = library()
    old.verify_current_runtime(p)
    need(p["bootstrap"] == old.BOOTSTRAP, "same54family-bootstrap")
    original_manifest = read(SCORE+"/files-sha256.json")
    verify({SCORE+"/"+name: value for name, value in original_manifest.items()})
    original_summary = read(SCORE+"/summary.json")
    need(sha(path(SCORE+"/summary.json")) == "cad0b9267e0e0d02ef936dda5c4655d5457a3f3e21b289eab2cf4d9709a73427" and
         original_summary["result_states"] == {"pending": 36}, "fixed-original36pending-snapshot")
    reader = read(READER)
    need(reader["status"] == "PASS_SECOND_READER_PRIMARY_FACTS_WITH_EXPLICIT_CONTEXTUAL_ALIAS" and reader["retry_count"] == 1 and
         reader["all27_captured_contextual_alias_ID_number_date_post_exact"] is True and
         reader["all8_positive_payout_pairs_exact"] is True and reader["settlement_exception_notes_observed"] is False and
         reader["original_network_response_bytes_saved"] is False, "qualified-primary-observed-reader")
    for filename, expected in reader["input_sha256"].items():
        need(inputs.get(filename) == expected, "reader-original-source-closure-not-bound")
    forecasts, targets, _ = old.verified_capture(old.REGISTRATION, old.CAPTURE, p)
    selected = old.select_bets(forecasts)
    original_selection = old.verify_presealed_selection(old.REGISTRATION, old.CAPTURE, p, forecasts, selected, targets)
    saved = pd.read_parquet(path(SCORE+"/selection-reproduced-before-db.parquet"))
    pd.testing.assert_frame_equal(selected[KEYS+["p", "selection_ev", "stake_yen"]], saved[KEYS+["p", "selection_ev", "stake_yen"]], check_dtype=False, check_exact=True)
    need(len(forecasts) == 497 and len(selected) == 93, "unchanged497and93")
    original = read(SCORE+"/raw-outcome-evidence.json")
    combined, ledger, applied = build_supplement(original, reader, forecasts, old)
    out = path(OUT)
    out.mkdir(parents=True, exist_ok=False)
    old.publish(out/"supplement-evidence.json", combined)
    old.publish(out/"replacement-ledger.json", {"records": ledger, "original_evidence_sha256": sha(path(SCORE+"/raw-outcome-evidence.json")),
        "reader_sha256": sha(path(READER)), "new_array_values_are_not_original_DB_query_outputs": True})
    summary, outcomes, bets, daily = old.evaluate(forecasts, selected, combined, **old.BOOTSTRAP)
    need(selected[KEYS].equals(bets[KEYS]) and summary["single_day_diagnostic"] is True and all(row["intervals"] is None for row in summary["policies"]), "unchanged-selection-single-day-no-CI")
    for item in [summary, *summary["policies"], *summary["decisions"]]:
        item.update({"evidence_tier": TIER, "can_adopt": False, "eligible_for_formal_verdict": False,
                     "goal_achieved": False, "published_positive_completeness_verified": False})
    summary.update({"status": "EVALUATED_PRIMARY_OBSERVED_SUPPLEMENT", **original_selection,
        "original_DB_summary_sha256": sha(path(SCORE+"/summary.json")), "original_DB_evidence_sha256": sha(path(SCORE+"/raw-outcome-evidence.json")),
        "primary_reader_sha256": sha(path(READER)), "applied_primary_races": applied,
        "source_protocol_sha256": protocol_sha, "new_policy_or_screen_search": False,
        "original_snapshot_34_future_pending_not_reclassified_with_current_clock": True,
        "network_raw_bytes_archived": False, "new_native_predictions": 0,
        "interpretation": "Separate observed-primary page accounting, not DB repair or original-network-byte certification; one-day descriptive evidence only."})
    for name, frame in [("forecasts.parquet", forecasts), ("selection-keys.parquet", selected), ("outcomes.parquet", outcomes), ("policy-bets.parquet", bets), ("policy-days.parquet", daily)]:
        old.publish_frame(out/name, annotate(frame, applied))
    old.publish(out/"summary.json", summary)
    verify(inputs)
    verify({SCORE+"/"+name: value for name, value in original_manifest.items()})
    old.verify_current_runtime(p)
    need(sha(args.protocol) == protocol_sha, "protocol-changed")
    old.publish(out/"files-sha256.json", {file.name: sha(file) for file in sorted(out.iterdir()) if file.is_file()})
    print(json.dumps({"status": summary["status"], "applied_primary_races": len(applied), "selected_policy_rows": len(selected),
        "new_DB_queries": 0, "new_native_predictions": 0, "new_fits": 0, "can_adopt": False, "goal_achieved": False}))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "STOP_FILE_ONLY_SUPPLEMENT_FIRST_FAILURE", "error_class": type(error).__name__,
                          "raw_error_message_saved": False, "new_DB_queries": 0, "new_native_predictions": 0,
                          "new_fits": 0, "can_adopt": False, "goal_achieved": False}))
        raise SystemExit(1)
