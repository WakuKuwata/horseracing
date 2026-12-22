import copy
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tests._jrdb_shadow179_synth import base_rows, quote
from horseracing_live.jrdb_feature_shadow179 import (
    evaluate_shadow_quote,
    register_horizon,
    select_shadow_candidate,
)
from horseracing_training.jrdb_feature_cycle179.features import make_morning_freeze
from horseracing_training.jrdb_feature_cycle179.records import ContractError


def freeze():
    return make_morning_freeze(
        base_rows(),
        pd.DataFrame(),
        day="2026-11-08",
        groups=["E1"],
        started_at="2026-11-07T23:59:00Z",
        completed_at="2026-11-08T00:00:01Z",
    )


def metadata(fr):
    return {
        "candidate_id": "candidate",
        "schema_sha": fr.schema_sha,
        "baseline_feature_contract_sha": "base-contract",
        "groups": ["E1"],
        "formal_display_eligibility": False,
    }


def run(q=None, **overrides):
    fr = freeze()
    args = dict(
        quote=q or quote(),
        base_rows=base_rows(),
        addition=fr,
        candidate=metadata(fr),
        baseline_feature_contract_sha="base-contract",
        predict_v5=lambda _: np.array([0.6, 0.4]),
        predict_b179=lambda _: np.array([0.55, 0.45]),
        predict_candidate=lambda _: np.array([0.65, 0.35]),
        clock=lambda: dt.datetime(2026, 11, 8, 1, 57, 1, tzinfo=dt.UTC),
    )
    args.update(overrides)
    return evaluate_shadow_quote(**args)


def test_three_predictions_share_the_single_quote():
    q = quote()
    before = copy.deepcopy(q)
    got = run(q)
    assert got["eligible"] and got["status"] == "PREDICTED"
    assert got["formal_display_eligibility"] is False
    assert list(got["predictions"]) == ["v5", "b179", "candidate"]
    assert got["predictions"]["candidate"][0]["ev"] == pytest.approx(1.3)
    assert q == before


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"predict_v5": lambda _: np.array([0.5, 0.5])}, "REFUSED_REPLAY"),
        ({"baseline_feature_contract_sha": "different"}, "INCOMPATIBLE_BASE_FEATURES"),
        ({"clock": lambda: dt.datetime(2026, 11, 8, 1, 58, tzinfo=dt.UTC)}, "LATE_PREDICTION"),
        ({"predict_candidate": lambda _: np.array([1.3, 0.3])}, "INVALID_PREDICTION"),
    ],
)
def test_refusal_does_not_change_the_original_capture(overrides, reason):
    assert run(**overrides)["reason"] == reason


def test_field_mismatch_and_future_official_quote():
    q = quote()
    q["field"] = q["field"][:1]
    assert run(q)["reason"] == "FIELD_MISMATCH"
    q = quote()
    q["official_at"] = "2026-11-08T01:59:00Z"
    assert run(q)["reason"] == "INVALID_QUOTE"


def test_candidate_selection_is_explicit_and_horizon_never_extends():
    metrics = {
        "delta_nll": -0.01,
        "delta_logloss": -0.001,
        "delta_ece": 0.0,
        "delta_mean_sum_p": 0.0,
    }
    assert select_shadow_candidate({"M1": {**metrics, "support": True}}, None)["recipe"] == "M1"
    assert select_shadow_candidate({}, {**metrics, "support": False})["exploratory"]
    assert select_shadow_candidate({}, None)["reason"] == "NO_SHADOW_CANDIDATE"
    dates = [(dt.date(2026, 11, 12) + dt.timedelta(days=i)).isoformat() for i in range(12)]
    got = register_horizon({"candidate_id": "c"}, dates, registered_at="2026-11-11T00:00:00Z")
    assert got["horizon_dates"] == dates
    with pytest.raises(ContractError):
        register_horizon(got, dates[:-1], registered_at="2026-11-11T00:00:00Z")
