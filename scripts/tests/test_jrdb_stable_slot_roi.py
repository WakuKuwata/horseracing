from dataclasses import replace

from scripts.jrdb_archive200 import stable_slot_roi as roi


def _payout_proof():
    return {
        "labels": [
            {
                "horse_id": "winner",
                "horse_number": 1,
                "result_status": "finished",
                "finish_order": 1,
            },
            {
                "horse_id": "placed",
                "horse_number": 2,
                "result_status": "finished",
                "finish_order": 2,
            },
            {
                "horse_id": "third",
                "horse_number": 3,
                "result_status": "finished",
                "finish_order": 3,
            },
            {
                "horse_id": "scratch",
                "horse_number": 4,
                "result_status": "excluded",
                "finish_order": None,
            },
        ],
        "source": {
            "official_receipts": [
                {
                    "kind": "payouts",
                    "payouts": {
                        "by_bet_type": {
                            "win": {
                                "state": "complete",
                                "lines": [{"numbers": [1], "payout_yen": 540}],
                                "refunds": [],
                            },
                            "place": {
                                "state": "complete",
                                "lines": [
                                    {"numbers": [1], "payout_yen": 180},
                                    {"numbers": [2], "payout_yen": 230},
                                    {"numbers": [3], "payout_yen": 290},
                                ],
                                "refunds": [],
                            },
                        }
                    },
                }
            ]
        },
    }


def test_matched_official_payouts_include_zero_for_losers_and_stake_for_a_postquote_scratch():
    proof = _payout_proof()
    prices = {(r["horse_id"], r["horse_number"]) for r in proof["labels"]}
    assert roi._market_payout(proof, prices, "win", 1) == {
        1: (540, False),
        2: (0, False),
        3: (0, False),
        4: (100, True),
    }
    assert roi._market_payout(proof, prices, "place", 3)[3] == (290, False)
    assert roi._market_payout(proof, prices, "place", None) is None
    assert roi._market_payout(proof, prices - {("placed", 2)}, "win", 1) is None
    proof["source"]["official_receipts"][0]["payouts"]["by_bet_type"]["win"][
        "state"
    ] = "not_published"
    assert roi._market_payout(proof, prices, "win", 1) is None


def test_payout_changes_never_affect_the_purchase_rule_and_boundary_is_strict():
    rule = {
        "market": "win",
        "expected_return_floor": 1.2,
        "portfolio": "ev_top1",
        "filter": "any",
    }
    a = roi.Ticket(1, "win", 0.1, 12, 12, 3000, False, 2, 3)
    b = roi.Ticket(2, "win", 0.13, 10, 10, 0, False, 1, 4)
    assert roi._selection(rule, (a, b)) == [b]
    assert (
        roi._selection(rule, (replace(a, payout=0), replace(b, payout=9000)))[0].number
        == 2
    )
    assert roi._baseline("t5", (a, b)) == [b]
    assert roi._baseline("ten_am", (a, replace(b, market_rank=10))) == []


def test_return_accounting_keeps_unbet_races_in_profit_denominator():
    race = roi.Race("2026-11-29", "race-1", (), {})
    returned = roi.Ticket(1, "win", 0.1, 13, 13, 100, True, 1, 1)
    win = replace(returned, number=2, payout=350, refunded=False)
    rows = [(race, [returned, win]), (replace(race, race_id="race-2"), [])]
    summary = roi._metrics(rows)
    assert summary["roi"] == 2.25 and summary["result_yen_per_eligible_race"] == 125
    assert summary["refunded_tickets"] == summary["hit_tickets"] == 1
    assert roi._metrics([(race, [])])["roi"] is None
