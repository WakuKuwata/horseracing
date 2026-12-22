import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179.ledger import economic_report, make_ledger


def prices():
    return pd.DataFrame(
        {
            "race_id": ["r1", "r1", "r2", "r2"],
            "horse_id": ["a", "b", "c", "d"],
            "horse_number": [1, 2, 1, 2],
            "race_date": ["2026-01-01"] * 2 + ["2026-01-02"] * 2,
            "p_raw": [0.2, 0.8, 0.1, 0.9],
            "odds": [8.0, 1.2, 2.0, 1.1],
            "won": [1, 0, 0, 1],
            "official_payout_yen": [800.0, None, None, 110.0],
        }
    )


def test_selection_uses_raw_and_zero_purchase_days_remain():
    ledger = make_ledger(prices())
    assert ledger.stake.sum() == 100
    report = economic_report(ledger)
    assert report["profit"] == 700
    assert report["roi"] == 8
    assert report["n_days"] == 2
    assert report["race_day_proxy_order"]
    zero = prices()
    zero["p_raw"] = 0.01
    assert economic_report(make_ledger(zero))["roi"] is None


def test_official_and_proxy_do_not_mix():
    rows = prices()
    rows.loc[0, "official_payout_yen"] = None
    official = economic_report(make_ledger(rows, settlement="official"))
    proxy = economic_report(make_ledger(rows, settlement="closing_proxy"))
    assert official["n_eligible_races"] == 1
    assert proxy["profit"] == 700
    assert proxy["settlement"] == "closing_proxy"


def test_paired_economic_ci_keeps_scheduled_zero_days_and_invalid_roi_replicates():
    from horseracing_training.jrdb_feature_cycle179.ledger import paired_economic_report

    source = prices()
    candidate = make_ledger(source)
    control_rows = source.copy()
    control_rows["p_raw"] = 0.01
    control = make_ledger(control_rows)
    report = paired_economic_report(
        candidate, control, b=100, scheduled_days=["2026-01-01", "2026-01-02", "2026-01-03"]
    )
    assert report["n_days"] == 3
    assert report["roi_difference_ci"] is None
    assert report["zero_stake_replicates"] == 100
    assert report["profit_difference_ci"] is not None
    assert report["delta_profit"] == 700
    changed_price = control.copy()
    changed_price.loc[0, "odds"] = 9.0
    with pytest.raises(ValueError, match="price"):
        paired_economic_report(candidate, changed_price, b=100)
    with pytest.raises(ValueError, match="field"):
        paired_economic_report(candidate.iloc[:1], control, b=100)


def test_paired_economic_daily_resampling_has_exact_two_day_extremes():
    from horseracing_training.jrdb_feature_cycle179.ledger import paired_economic_report

    source = prices()
    source.loc[1, "odds"] = 2.0
    source["p_raw"] = [0.2, 0.1, 0.8, 0.1]
    candidate = make_ledger(source)
    control_source = source.copy()
    # Keep probabilities valid and make exactly one losing purchase each day.
    control_source["p_raw"] = [0.01, 1.0, 0.7, 0.01]
    control = make_ledger(control_source)
    got = paired_economic_report(candidate, control, b=300)
    assert got["zero_stake_replicates"] == 0
    assert got["roi_difference_ci"] == {"low": 0.0, "high": 8.0}
    assert got["profit_difference_ci"] == {"low": 0.0, "high": 1600.0}
    assert got == paired_economic_report(candidate, control, b=300)


def test_incomplete_labels_do_not_create_economic_eligibility():
    for column in ("complete_results", "label_known"):
        source = prices()
        source[column] = [False, True, True, True]
        ledger = make_ledger(source)
        assert not ledger.loc[ledger.race_id.eq("r1"), "eligible"].any()
        assert ledger.loc[ledger.race_id.eq("r1"), "stake"].sum() == 0


def test_official_positive_payout_keys_must_exactly_match_all_winner_keys():
    source = prices()
    source.loc[1, "official_payout_yen"] = 200.0
    ledger = make_ledger(source)
    assert not ledger.loc[ledger.race_id.eq("r1"), "eligible"].any()
    tie = prices().iloc[:2].copy()
    tie["won"] = 1
    tie["official_payout_yen"] = [400.0, 150.0]
    assert make_ledger(tie).eligible.all()
    assert not make_ledger(tie, settlement="closing_proxy").eligible.any()


def test_economic_path_metrics_sort_chronologically_even_if_input_is_key_sorted():
    source = prices()
    source["p_raw"] = [0.2, 0.01, 0.8, 0.01]
    third = source.iloc[2:].assign(race_id="r3", horse_id=["e", "f"], race_date="2026-01-03")
    source = pd.concat([source, third], ignore_index=True)
    ledger = make_ledger(source)
    reverse = ledger.iloc[[2, 3, 0, 1, 4, 5]].reset_index(drop=True)
    assert economic_report(ledger) == economic_report(reverse)
