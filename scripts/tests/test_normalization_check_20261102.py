import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/normalization_check_20261102.py"
spec = importlib.util.spec_from_file_location("normalization_check", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def horse(rid, number, day, raw, norm, payout):
    return dict(race_id=rid, horse_number=number, race_date=day,
                post_time=day + "T12:00:00+09:00", raw_selected=raw,
                normalized_selected=norm, payout_yen=payout, raw_p=.1, normalized_p=.08)


def test_same_horse_stakes_and_accounting_attribution():
    hs = [horse("a", 1, "2026-10-31", True, False, 0),
          horse("a", 2, "2026-10-31", True, True, 1000),
          horse("b", 1, "2026-11-01", False, True, 600)]
    r = m.compare(hs)
    assert r["raw"]["profit_yen"] == 800
    assert r["normalized"]["profit_yen"] == 1400
    assert r["profit_difference_yen"] == 600
    assert r["attribution"]["removed"]["profit_difference_yen"] == 100
    assert r["attribution"]["added"]["profit_difference_yen"] == 500
    assert r["attribution"]["common"]["profit_difference_yen"] == 0
    assert r["paired"]["diff"] == pytest.approx(3)


def test_empty_or_only_one_arm_has_bets_is_undefined():
    assert m.compare([])["paired"]["diff"] is None
    r = m.compare([horse("a", 1, "2026-10-31", True, False, 0)])
    assert r["normalized"]["roi"] is None
    assert r["paired"]["diff"] is None
    assert r["profit_difference_yen"] == 100


def test_race_drawdown_includes_initial_loss_and_ignores_no_bet_races():
    hs = [horse("a", 1, "2026-10-31", True, True, 0),
          horse("b", 1, "2026-11-01", False, False, 0),
          horse("c", 1, "2026-11-01", True, True, 0)]
    r = m.compare(hs)
    assert r["raw"]["max_drawdown_yen"] == 200
    assert r["raw"]["max_consecutive_loss_bet_races"] == 2


def test_normalization_can_add_and_remove_at_fixed_threshold():
    # Denominator includes the unselected favourite. It is never a selected-horse denominator.
    assert m.dqs.normalize_148([.6, .1], [1.5, 10])[1] > 1.2
    assert m.dqs.normalize_148([.95, .15], [1.1, 8.5])[1] < 1.2
    assert m.dqs.normalize_148([.9, .1], [1.1, 12])[1] == pytest.approx(1.2)


def snapshot():
    day = "2026-11-01"
    rows = [dict(race_id="a", horse_id=str(i), horse_number=i, model_version="mev-ens15-v1",
                 win_prob=p, odds_used=o, expected_return=p * o, booster="ensemble_2026.json",
                 computed_at=day + "T08:00:00+09:00", odds_observed_at=day + "T07:59:00+09:00",
                 result_pending_at_compute=True, logic_version="v1;oddsobs=quote", run_id="r",
                 booster_sha256="sha") for i, p, o in [(1, .6, 1.5), (2, .1, 10)]]
    return dict(races=[dict(race_id="a", race_date=day, post_time=day + "T12:00:00+09:00",
                           track_type="芝")], predictions=rows,
                entries=[dict(race_id="a", horse_id=str(i), horse_number=i, entry_status="started")
                         for i in (1, 2)],
                results=[dict(race_id="a", horse_id=str(i), finish_order=i, result_status="finished")
                         for i in (1, 2)],
                payouts=[dict(race_id="a", horse_number=1, payout_yen=150)])


def test_fresh_quote_is_not_necessarily_near_post_and_all_field_is_used():
    report, ledger = m.analyze(snapshot())
    assert report["coverage"]["funnel"] == {"eligible": 1}
    assert report["cohorts"]["quote_age_le_30min"]["n_races"] == 1
    assert report["cohorts"]["decision_within_5min_to_post"]["n_races"] == 0
    assert report["cohorts"]["all_eligible"]["normalized"]["n_bets"] == 2
    assert len(ledger) == 2


@pytest.mark.parametrize("defect,reason", [("after_post", "computed_after_post"),
                                          ("field", "field_mismatch"),
                                          ("ev", "ev_inconsistent")])
def test_invalid_race_never_partially_enters_comparison(defect, reason):
    data = snapshot()
    if defect == "after_post":
        for row in data["predictions"]:
            row["computed_at"] = "2026-11-01T12:01:00+09:00"
    elif defect == "field":
        data["entries"].pop()
    else:
        data["predictions"][0]["expected_return"] = 4
    report, ledger = m.analyze(data)
    assert report["coverage"]["funnel"] == {reason: 1}
    assert ledger == []
