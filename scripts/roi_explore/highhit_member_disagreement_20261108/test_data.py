"""Independent closed-form and boundary checks for the new information flow only."""

# ruff: noqa: E402 -- numerical thread limits precede numerical imports.
import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "disagreement_test_data", Path(__file__).with_name("data.py")
)
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)


def materials():
    raw, components = [], []
    joint = np.array([0.5, 0.3, 0.2])
    anchor = np.array([0.2, 0.3, 0.5])
    six = np.array([joint] * 3 + [anchor] * 3).T
    mean = six.mean(axis=1)
    for year in range(2022, 2027):
        for race in (1, 2):
            rid = f"{year}050101{race:02d}"
            for i in range(3):
                identity = {
                    "race_id": rid,
                    "race_date": f"{year}-01-{race + 1:02d}",
                    "horse_id": f"h{i}",
                    "horse_number": i + 1,
                }
                raw.append(
                    {
                        **identity,
                        "n": 3,
                        "year": year,
                        "q": 1 / 3,
                        "p_win": mean[i],
                        "p_top2": mean[i] * 2,
                        "p_top3": 1.0,
                        "closing_win_odds": 2.5,
                        "price_consistent": True,
                    }
                )
                components.append(
                    {
                        **identity,
                        **dict(zip(D.COMPONENTS, six[i], strict=True)),
                        "control_p_win": mean[i],
                        "control_p_top2": mean[i] * 2,
                        "control_p_top3": 1.0,
                    }
                )
    return pd.DataFrame(raw)[D.PREDICTORS], pd.DataFrame(components)[
        D.COMPONENT_PROJECTION
    ]


def test_descriptors_have_independent_closed_form_and_ignore_teacher():
    raw, component = materials()
    x = component.iloc[:3].copy()
    x["c"] = np.log(np.array([0.875, 1.5, 0.875]))
    expected_d = np.array([np.log(2.5), 0.0, -np.log(2.5)])
    expected_v = expected_d**2 / 4
    actual = D.descriptors(x)
    np.testing.assert_allclose(actual[0], expected_d, atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual[1], expected_v, atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual[2], expected_v * x.c, atol=1e-14, rtol=0)
    x["y_win"], x["return_yen"] = [1, 0, 0], [999999, 0, 0]
    for before, after in zip(actual, D.descriptors(x), strict=True):
        np.testing.assert_array_equal(before, after)


def test_predictor_projection_rejects_teacher_before_preparation():
    raw, component = materials()
    raw["y_win"] = 0
    with pytest.raises(ValueError, match="projection_contains_nonpredictors"):
        D.prepare_predictors(raw, component)


def test_missing_component_holds_entire_race_and_keeps_other_whole_fields():
    raw, component = materials()
    bad = raw.race_id.iloc[0]
    result, ledger = D.prepare_predictors(raw, component.drop(index=0))
    assert bad not in set(result.race_id) and len(result) == len(raw) - 3
    assert ledger.loc[ledger.race_id.eq(bad), "reason"].tolist() == [
        "HELD_COMPONENT_FIELD_OR_DOMAIN"
    ]
    assert result.groupby("race_id").size().eq(3).all()


def test_nonpositive_component_holds_whole_race_without_clipping():
    raw, component = materials()
    bad = raw.race_id.iloc[0]
    component.loc[0, D.COMPONENTS[0]] = 0
    result, ledger = D.prepare_predictors(raw, component)
    assert len(result) == len(raw) - 3 and bad not in set(result.race_id)
    assert not ledger.loc[ledger.race_id.eq(bad), "component_wholefield_valid"].item()


def test_model_boundary_rejects_current_year_teacher_columns_and_noncontiguous_race():
    raw, component = materials()
    ready, _ = D.prepare_predictors(raw, component)
    train = ready.loc[ready.year.lt(2024), D.MODEL_COLUMNS].copy()
    D.model_frame(train, [2022, 2023], 2024, True)
    with pytest.raises(ValueError, match="future_training_input"):
        D.model_frame(
            ready.loc[ready.year.le(2024), D.MODEL_COLUMNS],
            [2022, 2023, 2024],
            2024,
            True,
        )
    polluted = train.assign(y_win=0)
    with pytest.raises(ValueError, match="model_frame_has_nonpredictors"):
        D.model_frame(polluted, [2022, 2023], 2024, True)
    order = list(range(len(train)))
    order[1], order[4] = order[4], order[1]
    with pytest.raises(ValueError, match="contiguous"):
        D.model_frame(train.iloc[order], [2022, 2023], 2024, True)


def test_statistics_ddof0_zero_scale_and_future_year_rejection():
    raw, component = materials()
    ready, _ = D.prepare_predictors(raw, component)
    train = ready.loc[ready.year.lt(2024), D.MODEL_COLUMNS].copy()
    train["d"] = 0.0
    train["variance_times_c"] = 0.0
    stats = D.statistics(train, [2022, 2023], 2024)
    assert stats["std"][2:] == [1.0, 1.0] and stats["zero_std"][2:] == [True, True]
    assert stats["mean"][2:] == [0.0, 0.0] and stats["ddof"] == 0
    assert D.FEATURES["disagreement"][:2] == D.FEATURES["control"]
    np.testing.assert_allclose(
        stats["mean"][:2], train[["a", "c"]].to_numpy().mean(axis=0), atol=0, rtol=0
    )
    with pytest.raises(ValueError, match="future_training_input"):
        D.statistics(
            ready.loc[ready.year.le(2024), D.MODEL_COLUMNS], [2022, 2023, 2024], 2024
        )


def test_stage_cutoff_and_same_fixed_identity_display():
    rows = [
        {
            "year": y,
            "fallback": False,
            "fit_through": f"{y - 1}-12-31",
            "lambda2": 1.0,
            "lambda3": 1.0,
        }
        for y in D.YEARS
    ]
    parameters = D.stage_parameters(
        {"regimes": {"preweight": {"annual_stage_fits": rows}}}
    )
    raw, _ = materials()
    frame = raw.loc[raw.year.eq(2024)].copy()
    frame["p_test"] = 1 / 3
    top2, top3 = D.display_heads(frame, "p_test", parameters)
    np.testing.assert_allclose(top2, 2 / 3, atol=1e-14, rtol=0)
    np.testing.assert_allclose(top3, 1.0, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(frame.p_test, np.full(len(frame), 1 / 3))
    rows[0]["fit_through"] = "2024-01-01"
    with pytest.raises(ValueError, match="stage_not_fixed_prior"):
        D.stage_parameters({"regimes": {"preweight": {"annual_stage_fits": rows}}})


def test_outcome_loader_requires_durable_seal_before_any_target_read(tmp_path):
    seal = tmp_path / "not-sealed.json"
    seal.write_text(
        json.dumps({"all_prediction_and_selection_files_readback_exact": False})
    )
    with patch.object(
        D.pd, "read_parquet", side_effect=AssertionError("target read forbidden")
    ) as read:
        with pytest.raises(ValueError, match="missing_prediction_selection_seal"):
            D.read_settlement(pd.DataFrame(), seal)
        read.assert_not_called()
