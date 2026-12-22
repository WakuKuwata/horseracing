"""Pure metadata/payload compatibility tests; no native model fits or inference."""
import importlib.util
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compat as C  # noqa: E402 -- test the isolated auxiliary module directly.


def saved():
    return {"learning_rate": .05000000074505806, "rsm": .800000011920929,
        "subsample": .800000011920929, "bayesian_matrix_reg": .10000000149011612,
        "depth": 6, "has_time": True, "class_names": [0, 1], "iterations": 300}


def loaded():
    values = saved()
    for key in C.ALLOW:
        values[key] = float(format(values[key], ".10g"))
    return values


def payload():
    return {"oblivious_trees": [{"leaf_values": [0., 1.], "splits": []}],
        "features_info": {"float_features": [{"borders": [.1, .2]}]}, "scale_and_bias": [1., [0.]],
        "model_info": {"model_guid": "not predictive"}}


def test_exact_values_and_observed_four_serialized_float_values_are_accepted():
    assert C.check_resolved(saved(), saved()) == {}
    assert set(C.check_resolved(saved(), loaded())) == C.ALLOW


@pytest.mark.parametrize("key", sorted(C.ALLOW))
def test_float32_equal_but_not_exactly_ten_significant_digit_value_rejected(key):
    actual = loaded()
    actual[key] += 1e-13
    with pytest.raises(ValueError, match="serialization equivalence"):
        C.check_resolved(saved(), actual)


@pytest.mark.parametrize("change", ["extra", "missing", "int", "bool", "nested", "float32different", "nonfinite"])
def test_key_type_nonfloat_and_unapproved_values_are_rejected(change):
    actual = loaded()
    if change == "extra":
        actual["extra"] = 0
    elif change == "missing":
        del actual["depth"]
    elif change == "int":
        actual["depth"] = 6.0
    elif change == "bool":
        actual["has_time"] = 1
    elif change == "nested":
        actual["class_names"] = [0, 2]
    elif change == "float32different":
        actual["learning_rate"] = .0501
    else:
        actual["rsm"] = float("inf")
    with pytest.raises(ValueError):
        C.check_resolved(saved(), actual)


def test_requested_parameters_and_spec_receipt_resolved_must_match_exactly():
    params = dict(C.T.M.CB_PARAMS, iterations=300, random_seed=1)
    receipt = {"rounds": 300, "seed": 1, "requested_params": params, "resolved_params": saved()}
    spec = {"params": params.copy(), "resolved_params": saved()}
    assert set(C.check_requested_and_resolved(receipt, spec, loaded())) == C.ALLOW
    spec["params"]["has_time"] = 1
    with pytest.raises(ValueError, match="Requested"):
        C.check_requested_and_resolved(receipt, spec, loaded())
    spec["params"] = params.copy()
    spec["resolved_params"] = loaded()
    with pytest.raises(ValueError, match="Spec/receipt"):
        C.check_requested_and_resolved(receipt, spec, loaded())


def test_payload_requires_exact_borders_scale_bias_and_trees_while_ignoring_guid():
    a, b = payload(), payload()
    b["model_info"]["model_guid"] = "changed"
    assert C.check_payload(a, b)
    for field, value in [("scale_and_bias", [1., [.0001]]),
                         ("features_info", {"float_features": [{"borders": [.2]}]}),
                         ("oblivious_trees", [{"leaf_values": [0., 2.], "splits": []}])]:
        b = payload()
        b[field] = value
        with pytest.raises(ValueError, match="payload"):
            C.check_payload(a, b)


def test_baseline_path_delegates_to_original_predict_without_compatibility_changes(monkeypatch):
    spec = importlib.util.spec_from_file_location("cb_recovery_unit", HERE / "replay_recovery.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    call = []
    marker = object()
    def original(*args):
        call.append(args)
        return marker
    monkeypatch.setattr(R, "_ORIGINAL_PREDICT", original)
    assert R.compatible_predict("frame", "folder", "baseline", 2026) is marker
    assert call == [("frame", "folder", "baseline", 2026)]


def test_prespecified_model_set_contains24_main_plus3_preflight_without_fitting():
    values = C.model_folders()
    assert len(values) == len(set(values)) == 27
    assert sum("/fits/" in str(p) for p in values) == 24
    assert sum("/smoke/" in str(p) for p in values) == 1
    assert sum("/repeat-aa/" in str(p) for p in values) == 2
