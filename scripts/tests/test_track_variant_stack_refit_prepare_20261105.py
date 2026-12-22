import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_stack_refit_20261105/prepare.py"
spec = importlib.util.spec_from_file_location("vstack_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def materials():
    frame = pd.DataFrame({"race_id": ["202601010101"]*3, "horse_id": ["a", "b", "c"],
        "race_date": ["2026-01-01"]*3, "horse_number": [1, 2, 3], "year": [2026]*3,
        "won": [True, False, False], "field_size": [3]*3,
        "p_pred_preweight": [.3, .2, .5], "p_pred_full": [.4, .25, .35]})
    variants = {}
    for regime in P.REGIMES:
        v = frame[P.KEYS+["race_date", "horse_number"]].copy()
        v["race_date"] = pd.to_datetime(v.race_date).dt.date
        v["control_p_win"] = frame[f"p_pred_{regime}"]
        v["candidate_p_win"] = [.2, .4, .4]
        v["eligible"], v["complete_results"] = True, True
        v["y_win"], v["y_top2"], v["y_top3"] = [1, 0, 0], [1, 1, 0], [1, 1, 1]
        variants[regime] = v.iloc[::-1].reset_index(drop=True)
    return frame, variants


def test_join_keeps_original_values_and_matches_dates_without_mutation():
    frame, variants = materials()
    before = {r: f.copy() for r, f in variants.items()}
    result = P.attach_variant(frame, variants)
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
    for regime in P.REGIMES:
        np.testing.assert_array_equal(result[f"p_variant_{regime}"], [.2, .4, .4])
        pd.testing.assert_frame_equal(variants[regime], before[regime], check_exact=True)


@pytest.mark.parametrize("change", ["partial", "extra_horse", "duplicate", "number", "date", "control", "label", "sum"])
def test_full_field_identity_original_probability_and_quality_guards(change):
    frame, variants = materials()
    v = variants["preweight"]
    if change == "partial":
        variants["preweight"] = v.iloc[:-1]
    elif change == "extra_horse":
        variants["preweight"] = pd.concat([v, v.iloc[:1].assign(horse_id="d")])
    elif change == "duplicate":
        variants["preweight"] = pd.concat([v, v.iloc[:1]])
    elif change == "number":
        v.loc[0, "horse_number"] = 9
    elif change == "date":
        v.loc[0, "race_date"] = pd.Timestamp("2026-01-02").date()
    elif change == "control":
        v.loc[0, "control_p_win"] += 1e-14
    elif change == "label":
        v.loc[0, "y_top2"] = 1-v.loc[0, "y_top2"]
    else:
        v.loc[0, "candidate_p_win"] += .1
    with pytest.raises((ValueError, AssertionError)):
        P.attach_variant(frame, variants)
