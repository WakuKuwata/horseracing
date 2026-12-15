import pandas as pd
import pytest

from horseracing_training.source_exclusive180.schema import finalize_native_features


def sample():
    return pd.DataFrame(
        {
            "race_id": ["r"] * 3,
            "horse_id": ["a", "b", "c"],
            "horse_number": [1, 2, 3],
            "odds": [3.0, 2.0, 2.0],
            "odds_rank": [3.0, 1.0, 2.0],
            "field_size": [3] * 3,
            "popularity": [1.0, 2.0, 3.0],
            "prev_popularity": [4.0, 5.0, 6.0],
        }
    )


def test_shared_current_rank_does_not_modify_previous_popularity():
    original = sample()
    got = finalize_native_features(original.sample(frac=1, random_state=4)).sort_index()
    assert got.popularity.tolist() == [3.0, 1.0, 2.0]
    assert got.prev_popularity.tolist() == [4.0, 5.0, 6.0]
    assert original.popularity.tolist() == [1.0, 2.0, 3.0]


def test_cancelled_field_requires_rebuilt_market_structure():
    remaining = sample().iloc[1:].copy()
    with pytest.raises(ValueError, match="FIELD_INCOMPLETE"):
        finalize_native_features(remaining)
    remaining["field_size"] = 2
    assert finalize_native_features(remaining).popularity.tolist() == [1.0, 2.0]
    remaining.loc[2, "odds_rank"] = 3
    with pytest.raises(ValueError, match="PRICE_RANK_DIFFERS"):
        finalize_native_features(remaining)
