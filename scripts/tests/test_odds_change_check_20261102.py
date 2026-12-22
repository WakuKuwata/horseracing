import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/odds_change_check_20261102.py"
spec = importlib.util.spec_from_file_location("odds_change_check", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def training():
    rows = []
    for day in range(1, 8):
        for i in range(20):
            rows.append(dict(race_id=f"{day}-{i}", horse_id=str(i), horse_number=i,
                             race_date=f"2026-09-{day:02}", post_time=f"2026-09-{day:02}T12:00:00+09:00",
                             odds=2 + i, hours=.1 + i / 10, raw_ev=.5 + i / 30,
                             payout_yen=(2 + i) * 50))
    return pd.DataFrame(rows)


def test_constant_conditional_ratio_and_arithmetic_prediction():
    model = m.fit_past(training(), "2026-09-08")
    pred = m.predict(training(), model)
    np.testing.assert_allclose(pred.predicted_ratio, .5, atol=1e-12)
    assert model["smearing"] == pytest.approx(1)
    assert model["training_winners"] == 140


def test_same_and_future_day_labels_cannot_change_current_predictions():
    data = training()
    before, _ = m.walk_forward(data)
    changed = data.copy()
    changed.loc[changed.race_date.ge("2026-09-06"), "payout_yen"] *= 100
    after, _ = m.walk_forward(changed)
    np.testing.assert_array_equal(before.loc[before.race_date.eq("2026-09-06"), "predicted_ratio"],
                                  after.loc[after.race_date.eq("2026-09-06"), "predicted_ratio"])
    with pytest.raises(ValueError, match="strictly before"):
        m.fit_past(data, "2026-09-07")


def test_prediction_does_not_read_current_labels_or_closing_columns():
    model = m.fit_past(training(), "2026-09-08")
    data = training()
    expected = m.predict(data, model).predicted_ratio
    data["payout_yen"], data["O_F"], data["EVe_F"] = 9999999, 9999999, 9999999
    np.testing.assert_array_equal(expected, m.predict(data, model).predicted_ratio)


def test_positive_forecast_cannot_create_new_selections():
    data = training()
    data["payout_yen"] *= 4
    model = m.fit_past(data, "2026-09-08")
    probe = data.iloc[:2].copy()
    probe["raw_ev"] = [1.2, 1.3]
    p = m.predict(probe, model)
    assert p.candidate_selected.tolist() == [False, True]
    np.testing.assert_allclose(p.adjusted_score, probe.raw_ev)


def test_future_odds_age_is_an_explicit_feature_and_zero_is_invalid():
    data = training().iloc[:1].copy()
    short = m.feature_matrix(data)
    data["hours"] += 20
    assert m.feature_matrix(data)[0, 1] > short[0, 1]
    data["hours"] = 0
    with pytest.raises(ValueError, match="Invalid quote"):
        m.feature_matrix(data)


def test_zero_candidate_bets_has_null_roi_and_retained_loss_accounting():
    data = training().iloc[:2].copy()
    data["raw_ev"] = [1.3, 1.4]
    data["payout_yen"] = 0
    data["raw_selected"], data["candidate_selected"] = True, False
    data["predicted_ratio"], data["clipped_features"] = .5, False
    result = m.summarize(data)
    assert result["candidate"]["roi"] is None
    assert result["roi_difference"] is None
    assert result["profit_difference_yen"] == 200
    assert result["removed"]["saved_stake_yen"] == 200
