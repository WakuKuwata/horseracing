from dataclasses import replace

from scripts.jrdb_archive200 import stable_slot_roi_followup as study


def _win(number=1, *, price=6.0, payout=730):
    return study.roi.Ticket(number, "win", 0.25, price, price, payout, False, 1, 1)


def _race(slot, decision, *, post="15:00"):
    data = {
        "slot": slot,
        "nominal_at": "2026-11-30T13:30:00+09:00",
        "observed_at": "2026-11-30T13:31:00+09:00",
        "decision_at": f"2026-11-30T{decision}:00+09:00",
        "post_at": f"2026-11-30T{post}:00+09:00",
        "quote_path": f"{slot}/quote.json",
        "quote_file_sha256": "a" * 64,
    }
    return study.roi.Race("2026-11-30", "race", (_win(),), data)


def test_earlier_capture_must_precede_nominal_time_and_match_post():
    current = _race("t90", "13:33")
    valid = _race("ten_am", "10:02")
    later = _race("t60", "14:02")
    at_cutoff = _race("t90", "13:30")
    amended_post = _race("t60", "12:01", post="15:30")
    prices, proof = study._recent_prices(
        current, [current, valid, later, at_cutoff, amended_post], None
    )
    assert proof["slot"] == "ten_am" and prices == {(1, "win"): (6.0, 6.0)}
    assert study._recent_prices(
        current, [current, later, at_cutoff, amended_post], None
    ) == ({}, None)


def test_price_movement_is_scored_with_the_current_fixed_probability_and_no_payout():
    rule = {
        "family": "win_value_increase",
        "parameter": 0.05,
        "minimum_ev": 1.18,
        "portfolio": "top_one",
    }
    ticket = _win()
    data = {(1, "win"): (5.8, 5.8)}
    changed = replace(ticket, payout=0)
    assert study._pick_tickets(rule, study._score_table([ticket], data)) == [ticket]
    assert study._pick_tickets(rule, study._score_table([changed], data)) == [changed]
    assert not study._pick_tickets(rule, study._score_table([ticket], {}))
    assert not study._pick_tickets(
        rule, study._score_table([ticket], {(1, "win"): (5.9, 5.9)})
    )


def test_grid_has_a_thousand_distinct_rules():
    rules = study.proposals()
    assert len({item["rule_id"] for item in rules}) == 1000
    assert {
        family: sum(item["family"] == family for item in rules)
        for family in study.LEVELS
    } == {family: 100 for family in study.LEVELS}
