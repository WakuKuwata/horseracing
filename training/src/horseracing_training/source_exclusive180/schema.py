"""Final native feature semantics, shared by training and prediction."""

import numpy as np
import pandas as pd

from .contract import require

DEFINITION = {
    "version": "native180-feature-semantics-v1",
    "popularity": (
        "derived_price_rank_v1: odds ascending, horse_number ascending ties; active full field"
    ),
    "prev_popularity": "strictly-earlier JRDB result popularity; unchanged",
    "prev_beat_market": "strictly-earlier JRDB popularity minus finish; unchanged",
    "current_running_style": "not a model input; previous result style only",
}


def finalize_native_features(frame):
    """Never infer live popularity from an unavailable/legacy business-DB column."""
    required = {"race_id", "horse_id", "horse_number", "odds", "odds_rank", "field_size"}
    require(required <= set(frame), "NATIVE_FEATURE_KEYS_MISSING")
    require(
        not frame.duplicated(["race_id", "horse_id"]).any()
        and not frame.duplicated(["race_id", "horse_number"]).any(),
        "NATIVE_FEATURE_KEYS_AMBIGUOUS",
    )
    result = frame.copy()
    require(
        result.groupby("race_id").horse_id.transform("size").eq(result.field_size).all(),
        "NATIVE_FEATURE_FIELD_INCOMPLETE",
    )
    # Historical rows without a usable market remain NaN, as in the raw recipe.
    valid = result.odds.notna() & pd.to_numeric(result.odds, errors="raise").ge(1)
    ordered = result.loc[valid].sort_values(["race_id", "odds", "horse_number"])
    ranks = ordered.groupby("race_id", sort=False).cumcount().add(1)
    expected = pd.Series(np.nan, index=result.index)
    expected.loc[ordered.index] = ranks.to_numpy(float)
    # Existing market_struct must be the very same deterministic price ordering.
    require(
        np.array_equal(
            result.loc[valid, "odds_rank"].to_numpy(float), expected.loc[valid].to_numpy(float)
        ),
        "NATIVE_PRICE_RANK_DIFFERS",
    )
    result["popularity"] = expected
    return result
