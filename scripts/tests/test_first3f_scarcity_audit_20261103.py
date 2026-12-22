from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).parents[1] / "roi_explore/first3f_scarcity_audit_20261103/run.py"
spec = importlib.util.spec_from_file_location("first3f_audit", PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def document():
    part = {"per_race": [{"race_id": "202605010101", "race_day": "2026-01-04", "diff": -.03},
                         {"race_id": "202605010102", "race_day": "2026-01-04", "diff": .01}],
            "winner_nll_diff": -.01, "control_winner_nll": 2., "candidate_winner_nll": 1.99,
            "n_races_where_arms_differ": 2}
    return {"year": 2026, "regimes": {"scarce": part, "natural": copy.deepcopy(part)}}


def test_rejects_duplicate_races():
    d = document()
    d["regimes"]["scarce"]["per_race"][1]["race_id"] = "202605010101"
    with pytest.raises(ValueError, match="duplicate"):
        audit.rows_of(d, "scarce")


def test_rejects_wrong_year_and_nonfinite():
    d = document()
    d["regimes"]["scarce"]["per_race"][0]["race_day"] = "2025-01-04"
    with pytest.raises(ValueError, match="year"):
        audit.rows_of(d, "scarce")
    d = document()
    d["regimes"]["scarce"]["per_race"][0]["diff"] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        audit.rows_of(d, "scarce")


def test_rejects_inconsistent_saved_absolute_mean():
    d = document()
    d["regimes"]["scarce"]["candidate_winner_nll"] = 2.1
    with pytest.raises(ValueError, match="means"):
        audit.rows_of(d, "scarce")


def test_equal_seed_loss_average_keeps_race_count():
    frames = {s: audit.rows_of(document(), "scarce") for s in audit.SEEDS}
    frames[43]["diff"] += .03
    out = audit.align_and_average(frames)
    assert len(out) == 2
    np.testing.assert_allclose(out["diff"], [-.02, .02], atol=1e-16)


def test_missing_seed_is_error():
    with pytest.raises(ValueError, match="seed"):
        audit.align_and_average({42: audit.rows_of(document(), "scarce")})


def test_conflicting_day_is_error():
    frames = {s: audit.rows_of(document(), "scarce") for s in audit.SEEDS}
    frames[44].loc[0, "race_day"] = "2026-01-05"
    with pytest.raises(ValueError, match="keys"):
        audit.align_and_average(frames)


def test_race_weighting_not_equal_day_weighting():
    frame = pd.DataFrame({"race_id": ["a", "b", "c"], "race_day": ["2026-01-01", "2026-01-02", "2026-01-02"],
                          "diff": [-.3, .3, .3]})
    result = audit.summary(frame)
    assert result["winner_nll_difference"] == pytest.approx(.1)
    assert result["n_days"] == 2 and result["n_races"] == 3


def test_unknown_guards_never_pass_full_gate():
    annual = {str(y): {"winner_nll_difference": -.003} for y in audit.YEARS}
    data = {"scarce": {"overall": {"winner_nll_difference": -.003, "ci9875": [-.004, -.001]}, "by_year": annual},
            "natural": {"overall": {"winner_nll_difference": .001}}}
    result = audit.partial_decision(data)
    assert result["available_nll_conditions_all_pass"]
    assert result["full_preregistered_decision"] == "NO_DECISION_MISSING_GUARDS"
    assert result["top2_logloss_guard"] is None and result["can_adopt"] is False
    data["scarce"]["overall"]["winner_nll_difference"] = -.001
    assert audit.partial_decision(data)["full_preregistered_decision"] == "STOP"
