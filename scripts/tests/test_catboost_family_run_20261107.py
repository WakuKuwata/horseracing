"""No-fit contracts for native family audit and fixed arithmetic blending."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

PATH = Path(__file__).resolve().parents[1] / "roi_explore/catboost_family_20261107/run.py"
spec = importlib.util.spec_from_file_location("catboost_family_run_test", PATH)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def fields():
    return pd.DataFrame({"race_id": ["r", "r", "r"], "horse_id": ["a", "b", "c"],
        "horse_number": [1, 2, 3], "race_date": ["2026-01-01"] * 3, "year": [2026] * 3,
        "odds": [2., 3., 5.], "won": [False, False, False], "field_size": [3] * 3})


def payload(split="FloatFeature"):
    return {"oblivious_trees": [{"splits": [{"split_type": split}], "leaf_values": [0., 1.]}],
        "features_info": {"float_features": [{"borders": [0.5]}]}, "scale_and_bias": [1., [0.]],
        "model_info": {"ctr_defaults": "metadata may mention CTR without using it"}}


def test_fixed27_fit_recipe_and_native_role_names():
    assert len(T.NUM) == 73 and len(T.CAT) == 11 and len(T.FEATURES) == 84
    assert T.FEATURES == T.NUM + T.CAT
    assert T.CONFIG["new_fits"] == 24 and T.CONFIG["total_new_booster_fits"] == 27
    assert T.CONFIG["smoke_fits"] == 1 and T.CONFIG["repeat_aa_fits"] == 2 and T.CONFIG["repeat_aa_year"] == 2018
    assert T.CONFIG["new_features"] == T.CONFIG["new_calibrator_fits"] == 0
    assert T.CONFIG["bootstrap"]["seed"] == 20261107
    assert T.metrics.ARMS == ("baseline", "catboost", "hybrid")
    assert T.M.CB_PARAMS["one_hot_max_size"] == 255 and T.M.CB_PARAMS["boosting_type"] == "Plain"
    assert T.M.CB_PARAMS["grow_policy"] == "SymmetricTree" and T.M.CB_PARAMS["thread_count"] == 1
    assert T.M.CB_PARAMS["iterations"] == 300 and not T.M.CB_PARAMS["use_best_model"]
    assert "min_data_in_leaf" not in T.M.CB_PARAMS
    assert T.member_dir("baseline", 2, 2025).as_posix().endswith("track-variant-20261104/fits/year_2025/variant/seed_02")
    assert T.member_dir("catboost", 3, 2024).as_posix().endswith("catboost-family-20261107/fits/year_2024/catboost/seed_03")


def test_payload_includes_borders_and_scale_not_nonpredictive_metadata():
    source = payload()
    kept = T.model_payload(source)
    assert set(kept) == {"oblivious_trees", "features_info", "scale_and_bias"}
    changed = payload()
    changed["features_info"]["float_features"][0]["borders"] = [1.]
    assert T.canonical(T.model_payload(source)) != T.canonical(T.model_payload(changed))
    changed = payload()
    changed["scale_and_bias"] = [2., [0.]]
    assert T.canonical(kept) != T.canonical(T.model_payload(changed))
    source["model_info"] = {"model_guid": "different"}
    assert T.model_payload(source) == kept


@pytest.mark.parametrize("split", ["FloatFeature", "OneHotFeature"])
def test_actual_allowed_splits_not_metadata_strings_determine_no_ctr(split):
    audit = T.assert_no_ctr(payload(split), 1)
    assert audit["no_target_ctr"] and audit["split_types"] == {split: 1}


@pytest.mark.parametrize("corruption", ["split", "ctrs", "count", "missing"])
def test_ctr_and_incomplete_native_payload_fail_closed(corruption):
    p = payload()
    if corruption == "split":
        p["oblivious_trees"][0]["splits"][0]["split_type"] = "OnlineCtr"
    elif corruption == "ctrs":
        p["features_info"]["ctrs"] = [{"x": 1}]
    elif corruption == "count":
        p["oblivious_trees"] = []
    else:
        del p["scale_and_bias"]
    with pytest.raises(ValueError):
        T.assert_no_ctr(p, 1)


def test_exact_family_mean_and_hybrid_operation_before_normalization():
    frame = fields()
    b = np.array([[.8, .2, .1], [.4, .1, .2], [.6, .3, .3]])
    c = np.array([[.2, .5, .2], [.1, .2, .6], [.3, .4, .4]])
    result = T.ensemble_frame(frame, b, c)
    raw = .5 * (c.mean(axis=0) + b.mean(axis=0))
    np.testing.assert_array_equal(result.hybrid_p_raw, raw)
    np.testing.assert_array_equal(result.hybrid_p, T.metrics.normalize(raw, frame.race_id))
    wrong = .5 * (T.metrics.normalize(c.mean(axis=0), frame.race_id) + T.metrics.normalize(b.mean(axis=0), frame.race_id))
    assert not np.allclose(result.hybrid_p, wrong, atol=1e-15, rtol=0)
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)


def test_normalize_each_seed_then_average_is_a_distinct_recipe():
    frame = fields()
    vectors = np.array([[.8, .4, .1], [.1, .2, .2], [.3, .3, .5]])
    result = T.ensemble_frame(frame, vectors, vectors)
    expected = T.metrics.normalize(vectors.mean(axis=0), frame.race_id)
    wrong = np.mean([T.metrics.normalize(v, frame.race_id) for v in vectors], axis=0)
    np.testing.assert_array_equal(result.baseline_p, expected)
    assert not np.allclose(expected, wrong, atol=1e-15, rtol=0)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
def test_requires_three_vectors_of_exact_complete_field_length(shape):
    with pytest.raises(ValueError):
        T.ensemble_frame(fields(), np.ones(shape), np.ones(shape))


def test_whole_field_validation_does_not_use_placeholder_won():
    frame = fields()
    T.validate_whole_fields(frame)
    with pytest.raises(ValueError, match="incomplete"):
        T.validate_whole_fields(frame.iloc[:2])
    with pytest.raises(ValueError, match="horse number"):
        T.validate_whole_fields(frame.assign(horse_number=[1, 1, 3]))


def test_native_margins_and_sigmoid_are_saved_exactly_and_exclusively(tmp_path):
    raw = np.array([-0., -2., 3.])
    result = T.save_prediction(tmp_path, "prediction.parquet", fields(), raw)
    assert result.raw_score.to_numpy().tobytes() == raw.tobytes()
    np.testing.assert_array_equal(result.p, expit(raw))
    with pytest.raises(FileExistsError):
        T.save_prediction(tmp_path, "prediction.parquet", fields(), raw)


def test_hybrid_has_no_native_model_directory():
    with pytest.raises(ValueError):
        T.member_dir("hybrid", 1, 2026)
    with pytest.raises(ValueError):
        T.member_dir("catboost", 1, 2018)


def test_changed_native_runtime_rejected_before_model_use(monkeypatch):
    monkeypatch.setattr(T.cb, "__version__", "wrong")
    with pytest.raises(ValueError, match="runtimes"):
        T.assert_native()


def test_future_training_cutoff_rejected_before_native_loading(monkeypatch):
    spec = {"features": T.NUM, "cats": T.CAT, "feature_order": T.FEATURES, "objective": "binary",
        "trained_for_year": 2026, "train_through": 2025, "training_cutoff": "2026-01-01"}
    monkeypatch.setattr(T, "checked_member", lambda folder: ({}, spec))
    with pytest.raises(ValueError, match="cutoff"):
        T.predict_native(fields(), Path("unused"), "catboost")


def test_main_artifacts_before_freeze_rejected_without_reading_evidence(tmp_path):
    p = tmp_path / "fits/a"
    p.parent.mkdir()
    p.write_text("unfrozen")
    P = T.module("catboost_protocol_test", T.HERE / "protocol.py")
    with pytest.raises(ValueError, match="precede freeze"):
        P.freeze(tmp_path)
