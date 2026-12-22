import itertools

import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import no_current_odds_search as search


def test_search_counts_only_distinct_whole_field_fits():
    reg = {
        "blocks": {
            key: {"label": label, "columns": list(columns)}
            for key, (label, columns) in search.BLOCKS.items()
        },
        "params": search.rank.PARAMS,
        "trees": 64,
        "recent_window": 5,
        "deployment_scope": {"all": "all", "middle": "unused"},
    }
    seen = set()
    results = []
    for wave in range(9):
        groups = search._group(wave, reg, results, seen)
        assert len(groups) == (10 if wave == 0 else 5)
        seen.update((blocks, market) for blocks, market, _ in groups)
        batch = [
            search._make_candidate(blocks, market, window, profile, reg, hypothesis)
            for blocks, market, hypothesis in groups
            for window, profile in itertools.product(search.WINDOWS, search.PROFILES)
        ]
        for trial in batch:
            config = trial["config"]
            assert config["scope"] == "all"
            numeric = search._numeric(config, reg)
            assert set(numeric).isdisjoint(search.odds.RAW_PRICES)
            for market, cols in search.MARKET.items():
                assert set(cols).issubset(numeric) == (market in config["market"])
            trial["metrics"] = {
                "winner_nll": 2 + int(trial["id"][:8], 16) / 2**32
            }
        results.extend(batch)
    assert len(seen) == 50
    assert len({r["id"] for r in results}) == len(results) == 300
    assert {market for _, market in seen} == {"HK", "H", "K", ""}


def test_search_scores_match_reference_and_use_hjc_two_or_three_slots():
    rank = search.rank
    rows = pd.DataFrame({
        "race_date": ["2025-01-05"] * 8,
        "race_id": ["race-one"] * 4 + ["race-two"] * 4,
        "horse_id": list("ABCDEFGH"),
        "horse_number": list(range(1, 5)) * 2,
        "finish_order": list(range(1, 5)) * 2,
        "training_eligible": [True] * 8,
        "place_training_eligible": [True] * 8,
        "win": [True, False, False, False] * 2,
        "top2": [True, True, False, False] * 2,
        "top3": [True, True, True, False] * 2,
        "place": [True, True, False, False, True, True, True, False],
    })
    layout = search._fast_layout(rows)
    probs = search.odds.marginals(np.array([0.1, 0.2, 0.3, 0.4] * 2), layout[0])
    expected = rank.evaluate(
        rows, pd.DataFrame(probs, columns=rank.PREDICTIONS), observed=False,
    )
    assert search._scores(probs, layout) == {
        "winner_nll": expected["winner_nll"],
        "top2_brier": expected["top2"]["brier"],
        "place_brier": expected["place"]["brier"],
    }
