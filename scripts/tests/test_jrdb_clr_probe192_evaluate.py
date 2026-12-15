"""Fixed current-CLR comparisons, family correction and all-arm continuation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_probe192 import evaluate as E


def examples(p=(0.5, 0.2), year=2021):
    return pd.DataFrame([
        {"race_id": f"{year}{r:08d}", "horse_id": f"202000000{n}",
         "horse_number": n, "race_date": pd.Timestamp(year, 1, 1) + pd.Timedelta(days=r),
         "won": int(n == 1), "finish_order": n, "result_status": "finished",
         "odds": 3., "field_size": 2, "p_raw": value}
        for r in range(100) for n, value in enumerate(p, 1)
    ])


def test_control_is_half_saved112_half_saved_CLR_with_raw_mass_preserved():
    value = E.weighted_raw({"native112": examples(), "CLR": examples((.6, .3))}, E.CONTROL_DEFINITION)
    np.testing.assert_allclose(value.p_raw.to_numpy().reshape(-1, 2), np.tile([.55, .25], (100, 1)))
    assert not np.isclose(value.groupby("race_id").p_raw.sum().iloc[0], 1)
    assert set(E.BLENDS) == {"RND146", "W", "OPP"}


@pytest.mark.parametrize("stage", ["screen", "confirm", "final"])
def test_all_three_fixed_hypotheses_continue_without_screen_selection(stage):
    assert E.selected_arms({}, stage) == ["RND146", "W", "OPP"]
    assert E.GATE["screen_used_for_selection"] is False


def test_incomplete_or_changed_current_field_cannot_be_blended():
    with pytest.raises(ValueError, match="BLEND_PARENT_FIELDS_DIFFER"):
        E.weighted_raw({"native112": examples(), "CLR": examples().iloc[:-2]}, E.CONTROL_DEFINITION)


def test_familywise_interval_is_wider_than_ordinary99_and_uses_three_tests():
    control = examples()
    candidate = control.copy()
    candidate["p_raw"] = np.tile([.51, .19], 100)
    value = E.compare(candidate, control, control)
    family = value["familywise_improvement_ci"]
    assert family["confidence"] == pytest.approx(1 - .01 / 3)
    assert family["family_hypotheses"] == 3
    assert family["ci_low"] <= value["ci_low"] + 1e-12
    assert family["ci_high"] >= value["ci_high"] - 1e-12
    assert value["improvement_supported"]


def test_ordinary99_improvement_cannot_override_familywise_failure(monkeypatch):
    def interval(*args, **kwargs):
        assert kwargs["alpha"] == .01 / 3
        return SimpleNamespace(row=lambda _: SimpleNamespace(ci_low=-.1, ci_high=.0001))
    monkeypatch.setattr(E, "race_block_ratio_bootstrap_ci_v1", interval)
    value = E.compare(examples((.51, .19)), examples(), examples())
    assert value["ordinary_99_improvement_supported"]
    assert value["improvement_supported"] is False
    assert value["noninferiority_pass"]


def test_original112_raw_quality_limit_cannot_ratchet_up(monkeypatch):
    def fake(candidate, control, *, bootstrap):
        return {"raw_quality_pass": bootstrap, "improvement_supported": True,
                "noninferiority_pass": True, "sufficient_population": False, "status": "FAKE"}
    monkeypatch.setattr(E.E185, "compare", fake)
    value = E.compare(examples(), examples(), examples())
    assert not value["raw_quality_pass"]
    assert not value["improvement_supported"]
    assert not value["noninferiority_pass"]
    assert value["status"] == "RAW_QUALITY_FAILED"
