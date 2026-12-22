import math

import numpy as np
import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179.metrics import (
    ensemble_predictions,
    evaluate_predictions,
    paired_metrics,
)
from horseracing_training.jrdb_feature_cycle179.records import ContractError


def rows(prob=(0.3, 0.2), day="2026-01-01"):
    return pd.DataFrame(
        {
            "race_id": ["202601010101"] * 2,
            "horse_id": ["a", "b"],
            "horse_number": [1, 2],
            "race_date": [day] * 2,
            "p_raw": list(prob),
            "won": [1, 0],
        }
    )


def test_raw_and_normalized_have_different_meaning():
    got = evaluate_predictions(rows())
    assert got["winner_nll"] == pytest.approx(-math.log(0.6))
    assert got["logloss"] == pytest.approx((-math.log(0.3) - math.log(0.8)) / 2)
    assert got["mean_sum_p"] == 0.5
    assert evaluate_predictions(rows().iloc[:0])["ece"] is None
    with pytest.raises(ContractError):
        evaluate_predictions(rows((1.2, 0.1)))


def test_complete_results_cancelled_and_dead_heat():
    df = rows()
    df.loc[1, "won"] = np.nan
    assert evaluate_predictions(df)["n_races"] == 0
    tie = rows()
    tie["won"] = 1
    got = evaluate_predictions(tie)
    assert got["n_nll_races"] == 0
    assert got["n_horses"] == 2
    cancelled = rows()
    cancelled["entry_status"] = ["started", "cancelled"]
    assert evaluate_predictions(cancelled)["n_horses"] == 1


def test_seed_average_is_before_loss_and_full_field_is_required():
    a, b = rows((0.8, 0.2)), rows((0.2, 0.8))
    a["seed"], b["seed"] = 1, 2
    mean = ensemble_predictions(pd.concat([a, b]), seeds=[1, 2])
    assert list(mean.p_raw) == [0.5, 0.5]
    assert evaluate_predictions(mean)["winner_nll"] == pytest.approx(-math.log(0.5))
    with pytest.raises(ContractError):
        ensemble_predictions(pd.concat([a, b.iloc[:1]]), seeds=[1, 2])


def test_paired_identity_and_daily_ratio_bootstrap():
    control = pd.concat([rows(), rows(day="2026-01-02").assign(race_id="202601010102")])
    candidate = control.copy()
    candidate["p_raw"] = [0.4, 0.1, 0.4, 0.1]
    got = paired_metrics(candidate, control, b=100)
    assert got["delta_nll"] < 0 and got["ci_high"] < 0
    assert got["family_size"] == 5 and got["confidence"] == 0.99
    with pytest.raises(ContractError):
        paired_metrics(candidate.iloc[:1], control)


def test_fixed_diagnostics_use_full_field_normalization_and_market_is_separate():
    df = pd.concat(
        [
            rows(day="2025-01-01").assign(
                is_debut=[1, 0],
                days_since_last=[None, 70],
                track_type="芝",
                odds=[2.0, 4.0],
                popularity=[1, 2],
            ),
            rows(day="2026-01-01").assign(
                race_id="202601010102",
                is_debut=0,
                days_since_last=20,
                track_type="ダ",
                odds=[None, 3.0],
                popularity=[2, 1],
            ),
        ],
        ignore_index=True,
    )
    got = evaluate_predictions(df)
    diagnostic = got["diagnostics"]
    assert set(diagnostic["by_year"]) == {"2025", "2026"}
    debut = diagnostic["subgroups"]["experience"]["debut"]
    assert debut["winner_nll"] == pytest.approx(-math.log(0.6))
    assert debut["mean_sum_p"] is None  # a partial field has no model sum diagnostic
    assert diagnostic["subgroups"]["rest"]["unknown"]["n_horses"] == 1
    assert diagnostic["market"]["probability"]["n_races"] == 1
    assert diagnostic["market"]["probability"]["winner_nll"] == pytest.approx(-math.log(2 / 3))
    assert diagnostic["market"]["popularity"]["favorite_hit_rate"] == 0.5
    assert got["n_races"] == 2  # missing market prices do not remove accuracy races
    missing = evaluate_predictions(rows())["diagnostics"]
    assert missing["market"]["probability"] is None
    assert missing["subgroups"]["experience"] is None
