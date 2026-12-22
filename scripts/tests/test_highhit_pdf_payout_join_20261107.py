"""Meaningful negative joins: no guessed identities or partial official labels."""

from pathlib import Path
from copy import deepcopy
import importlib.util
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "pdf_join",
    Path(__file__).parents[1]
    / "roi_explore/highhit_pdf_payout_recovery_20261107/verify_join.py",
)
join = importlib.util.module_from_spec(spec)
spec.loader.exec_module(join)


def fixture():
    rid = "202408050501"
    n = 6
    decoded = dict(
        race_id=rid,
        race=1,
        race_date="2024-10-19",
        n=n,
        field_horse_numbers=list(range(1, n + 1)),
        win=[dict(horse_number=1, payout_yen=200)],
        place=[
            dict(horse_number=1, payout_yen=110),
            dict(horse_number=2, payout_yen=120),
        ],
    )
    field = pd.DataFrame(
        [
            dict(
                race_id=rid,
                horse_id=f"h{i}",
                horse_number=i,
                race_date="2024-10-19",
                n=n,
                price_consistent=True,
                y_win=int(i == 1),
                y_place=int(i <= 2),
            )
            for i in range(1, n + 1)
        ]
    )
    raw = field[["race_id", "horse_id", "horse_number", "race_date"]].assign(
        entry_status="started",
        n_started=n,
        result_status="finished",
        finish_order=list(range(1, n + 1)),
    )
    return decoded, field, raw


def test_complete_integer_labels_only_after_wholefield_verified():
    decoded, field, raw = fixture()
    rows = join.verify_race(decoded, field, raw)
    assert len(rows) == 6
    assert sum(r["place_return_yen"] > 0 for r in rows) == 2
    assert sum(r["place_return_yen"] for r in rows) == 230
    assert rows[-1]["place_return_yen"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "date",
        "missing_field",
        "duplicate_number",
        "wrong_winners",
        "fractional_money",
        "partial_place",
        "raw_tie",
        "raw_horse_id",
        "bad_status",
        "printed_order",
        "lower_finished_order",
        "underround",
        "bad_header",
    ],
)
def test_rejects_unverifiable_labels(fault):
    decoded, field, raw = fixture()
    decoded = deepcopy(decoded)
    if fault == "date":
        field.loc[0, "race_date"] = "2024-10-20"
    elif fault == "missing_field":
        field = field.iloc[:-1]
    elif fault == "duplicate_number":
        field.loc[5, "horse_number"] = 5
    elif fault == "wrong_winners":
        decoded["place"][1]["horse_number"] = 3
    elif fault == "fractional_money":
        decoded["place"][1]["payout_yen"] = 120.5
    elif fault == "partial_place":
        decoded["place"] = decoded["place"][:1]
    elif fault == "raw_tie":
        raw.loc[5, "finish_order"] = 5
    elif fault == "raw_horse_id":
        raw.loc[5, "horse_id"] = "unmatched"
    elif fault == "bad_status":
        raw.loc[5, "result_status"] = "unknown"
    elif fault == "printed_order":
        decoded["field_horse_numbers"][:2] = [2, 1]
    elif fault == "lower_finished_order":
        decoded["field_horse_numbers"][3:5] = [5, 4]
    elif fault == "underround":
        field.loc[0, "price_consistent"] = False
    elif fault == "bad_header":
        decoded["race"] = 2
    with pytest.raises(ValueError):
        join.verify_race(decoded, field, raw)


def test_cancelled_raw_entry_never_added_to_started_field():
    decoded, field, raw = fixture()
    extra = raw.iloc[[0]].copy()
    extra["horse_number"] = 7
    extra["horse_id"] = "h7"
    extra["entry_status"] = "cancelled"
    raw = pd.concat([raw, extra], ignore_index=True)
    assert len(join.verify_race(decoded, field, raw)) == 6


def test_stopped_trailing_horse_is_in_field_without_fabricated_rank():
    decoded, field, raw = fixture()
    raw["finish_order"] = raw.finish_order.astype("Float64")
    raw.loc[5, "result_status"] = "stopped"
    raw.loc[5, "finish_order"] = pd.NA
    rows = join.verify_race(decoded, field, raw)
    assert len(rows) == 6
    assert rows[-1]["place_return_yen"] == 0
