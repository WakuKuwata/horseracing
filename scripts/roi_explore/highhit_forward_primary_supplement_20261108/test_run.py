"""Three new overlay boundaries; no DB, real artifacts, native calls or fits."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

SPEC = importlib.util.spec_from_file_location("primary_supplement_subject", Path(__file__).with_name("run.py"))
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def materials():
    forecasts, facts, pays, records = [], [], [], []
    for race in subject.RACES:
        for i in range(1, 6):
            forecasts.append({"race_id": race, "horse_id": f"nk:{race}-{i}", "horse_number": i, "n": 5})
            facts.append({"race_id": race, "horse_reference_id": f"{race}-{i}", "primary_reference_id": f"{race}-{i}",
                          "stored_horse_id": f"nk:{race}-{i}", "horse_number": i, "finish_order": i})
        for ticket, numbers in [("win", [1]), ("place", [1, 2])]:
            pays += [{"race_id": race, "ticket": ticket, "horse_number": i, "payout_yen_per100": 110} for i in numbers]
        records.append({"race_id": race, "post_guard_passed": True, "current_race": {"post": "fixed"}, "entries": ["fixed"],
            "results": [{"race_id": race, "horse_id": f"nk:{race}-1", "finish_order": 1, "result_status": "finished"}],
            "win_payouts": [{"horse_number": 1, "payout_yen": 110}], "place_payouts": [{"selection": [1], "odds": "1.1"}]})
    records.append({"race_id": "untargeted", "post_guard_passed": False, "post_guard_reason": "future", "entries": [],
                    "results": [], "win_payouts": [], "place_payouts": [], "current_race": {"post": "unchanged"}})
    original = {"records": records, "opening": {"snapshot": "fixed"}, "SQL": ["fixed-old-query"]}
    reader = {"normalized_results": facts, "normalized_positive_payouts": pays}
    old = SimpleNamespace(result_state=lambda saved, record: ("pending", "incomplete", None, None, None))
    return original, reader, pd.DataFrame(forecasts), old


def test_complete_arrays_replace_never_append():
    original, reader, forecasts, old = materials()
    before = copy.deepcopy(original)
    combined, ledger, applied = subject.build_supplement(original, reader, forecasts, old)
    assert original == before and applied == list(subject.RACES)
    for row in combined["records"][:2]:
        assert len(row["results"]) == 5 and len(row["win_payouts"]) == 1 and len(row["place_payouts"]) == 2
    assert all(row["old_array_counts"]["results"] == 1 and row["new_array_counts"]["results"] == 5 for row in ledger)


def test_rank_status_or_positive_conflict_holds_original_pending_record():
    for kind in ("rank", "status", "positive"):
        original, reader, forecasts, old = materials()
        if kind == "rank":
            original["records"][0]["results"][0]["finish_order"] = 2
        elif kind == "status":
            original["records"][0]["results"][0]["result_status"] = "stopped"
        else:
            original["records"][0]["win_payouts"][0]["payout_yen"] = 120
        before = copy.deepcopy(original)
        combined, ledger, applied = subject.build_supplement(original, reader, forecasts, old)
        assert combined["records"][0] == before["records"][0] and original == before
        assert subject.RACES[0] not in applied and ledger[0]["common_fact_conflicts"]
        assert ledger[0]["hold_reasons"] == ["known_DB_primary_common_fact_conflict"]


def test_other_records_clocks_entries_and_SQL_remain_unchanged():
    original, reader, forecasts, old = materials()
    combined, _, _ = subject.build_supplement(original, reader, forecasts, old)
    assert combined["records"][2] == original["records"][2]
    assert combined["opening"] == original["opening"] and combined["SQL"] == original["SQL"]
    for a, b in zip(combined["records"][:2], original["records"][:2], strict=True):
        for field in ("race_id", "post_guard_passed", "current_race", "entries"):
            assert a[field] == b[field]
