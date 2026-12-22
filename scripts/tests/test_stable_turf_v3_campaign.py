import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_turf_v3_campaign as campaign


def _mock_fields():
    n = 5
    dates = np.repeat(["2022-11-05", "2023-01-09"], n)
    positions = np.tile(np.arange(1, n + 1), 2)
    labels = pd.DataFrame(
        {
            "race_date": dates,
            "race_id": np.repeat(["a", "b"], n),
            "horse_number": positions,
            "horse_id": [f"h{i}" for i in range(2 * n)],
            "win": positions == 1,
            "top2": positions <= 2,
            "top3": positions <= 3,
            "place": positions <= 2,
            "place_training_eligible": True,
        }
    )
    cards = pd.DataFrame({name: positions.astype(float) for name in campaign.CARD})
    cards["field_size"] = n
    cards["distance"] = 1800
    base = np.tile(np.arange(1, 4) / n, (2 * n, 1))
    return campaign._panel(labels, base), cards


def test_campaign_compares_distinct_hypotheses():
    assert len(campaign.ROUNDS) == len(set(campaign.ROUNDS)) == 100


def test_admitted_vintage_replays_without_todays_odds():
    panel, cards = _mock_fields()
    group, method = campaign.ROUNDS[0]
    setup = (0.02, 1.0)
    x = campaign._signals(cards, panel, panel.p, group, method)
    moments = campaign._periods(panel, ("2023",))
    first = "2023-01-01"
    results, fits = campaign._fit_step(
        panel, x, method, (setup,), {first: moments[first]}
    )
    draw = moments[first][1]
    test = campaign.flat.p.Panel(panel.rows.loc[draw])
    layer = (group, method, setup, fits)
    dirty = cards.loc[draw].assign(
        jra_win_odds=900, jra_place_odds_low=500, jra_place_odds_high=600
    )
    forecast = campaign._replay_step(test, dirty, layer, first)
    np.testing.assert_array_equal(forecast, results[setup][draw])
    test.check(forecast)
