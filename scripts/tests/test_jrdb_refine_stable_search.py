import json

import numpy as np
import pandas as pd
from horseracing_eval.stage_discount import StageDiscount, discounted_topk

from scripts.jrdb_archive200 import refine_stable_features as features
from scripts.jrdb_archive200 import refine_stable_search as search


def test_stage_calibration_preserves_true_inclusion_probabilities():
    sizes = np.array([5, 7, 5])
    scores = np.linspace(-3, 4, sizes.sum(), dtype=float)
    temperatures = [0.91, 1.18, 1.27]
    actual = search._marginals(scores, sizes, temperatures)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    assert np.allclose(np.add.reduceat(actual, starts, axis=0), [1, 2, 3])
    for i, size in zip(starts, sizes, strict=True):
        win = actual[i:i + size, 0]
        top2, top3 = discounted_topk(
            win.tolist(), StageDiscount(temperatures[0] / temperatures[1],
                                       temperatures[0] / temperatures[2]),
        )
        assert np.allclose(actual[i:i + size, 1:], np.column_stack((top2, top3)))


def test_pedigree_context_ignores_outcomes_until_the_seventh_day():
    rows = pd.DataFrame({
        "race_date": ["2025-01-01", "2025-01-07", "2025-01-08", "2025-01-13"],
        "sire_line": ["line"] * 4,
        "field_size": [10] * 4,
        "win": [True, False, True, False],
        "top3": [True, False, True, False],
    })
    facts = features._context_rate(rows, "sire", ["sire_line"])
    assert facts["sire_support"].iloc[:2].isna().all()
    assert (facts["sire_support"].iloc[2:] == 1).all()
    changed = features._context_rate(
        rows.assign(win=[True, True, False, True], top3=[True, True, False, True]),
        "sire", ["sire_line"],
    )
    pd.testing.assert_frame_equal(facts, changed)


def test_search_registers_300_distinct_new_settings_without_current_prices():
    baseline = ["idm", "ref_win", "past_final_win_last"]
    variants = {
        name: baseline + [f for group in names for f in features.BLOCKS[group]]
        for name, names in search.FEATURE_SETS.items()
    }
    trials = search._recipes(variants)
    assert len(trials) == len({t["id"] for t in trials}) == 300
    assert set(search.OBJECTIVES) == {t["config"]["objective"] for t in trials}
    encoded = json.dumps(variants)
    assert not any(f'"{price}"' in encoded for price in search.odds.RAW_PRICES)
