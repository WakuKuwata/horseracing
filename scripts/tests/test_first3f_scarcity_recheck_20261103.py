import importlib.util
import json
import pickle
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/first3f_scarcity_recheck_20261103/run.py"
spec = importlib.util.spec_from_file_location("first3f_recheck_test_run", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

from horseracing_training.calibration import Calibrator
from horseracing_training.target_encoding import TargetEncoder
from horseracing_training.win_model import WinModel


def tiny_base():
    raw = pd.DataFrame({"n": np.arange(36, dtype=float), "category": pd.Categorical(["a", "b", "a"] * 12),
                        "jockey_id": ["j1", "j2", "j1"] * 12, "trainer_id": ["t1", "t2", "t1"] * 12})
    encoders = {"jockey_id": TargetEncoder("jockey_id", .5, {"j1": .2, "j2": .8}, 10.),
                "trainer_id": TargetEncoder("trainer_id", .5, {"t1": .3, "t2": .7}, 10.)}
    encoded = m.S.apply_encoded_columns(raw, {c: e.transform(raw[c]) for c, e in encoders.items()}, list(raw))
    labels = np.tile([1., 0., 0.], 12)
    win = WinModel(seed=42, params={"n_estimators": 2, "min_data_in_leaf": 1, "num_leaves": 3}, objective="pl_topk")
    win.fit(encoded, labels, categorical_cols=["category"], group_ids=np.repeat(np.arange(12), 3), ranks=np.tile([1, 2, 3], 12))
    info = {"feature_cols": list(raw), "categorical_cols": ["category"], "race_class_representation": "raw",
            "objective": "pl_topk", "postprocess": "group_softmax", "model_degenerate": False,
            "target_encode_cols": list(encoders)}
    base = SimpleNamespace(win_model_=win, fit_info_=info, feature_cols_=list(raw), te_cols_=tuple(encoders),
                           te_smoothing=10., encoders_=encoders,
                           calibrator_=Calibrator(method="identity", clip=1e-6, identity=True))
    return base, raw, encoded


def test_real_pl_serialization_target_encoding_category_and_thread_roundtrip(tmp_path):
    base, raw, encoded = tiny_base()
    output = tmp_path / "inner_01"
    m.S.save_fitted(base, output, {"role": "inner_01"}, "test-frozen")
    loaded = m.S.load_saved(output)
    assert loaded.booster.params["num_threads"] == 1
    rows = raw.iloc[:3].copy()
    rows["horse_id"] = ["h1", "h2", "h3"]
    context = SimpleNamespace(started_horses=[SimpleNamespace(horse_id=h) for h in rows.horse_id])
    p_raw, unscaled, heads = m.S.predict_loaded(loaded, context, rows)
    expected = base.win_model_.predict(encoded.iloc[:3], group_ids=["r"] * 3)
    np.testing.assert_array_equal(p_raw, expected)
    np.testing.assert_array_equal(unscaled, base.calibrator_.transform(expected))
    np.testing.assert_allclose(heads.sum(axis=0), [1, 2, 3], atol=1e-8)
    assert loaded.categorical_vocab["category"] == ["a", "b"]


def test_preprocessor_column_tamper_is_rejected(tmp_path):
    base, _, _ = tiny_base()
    output = tmp_path / "model"
    m.S.save_fitted(base, output, {"role": "inner_01"}, "test-frozen")
    path = output / "preprocessor.pkl"
    with path.open("rb") as handle:
        prep = pickle.load(handle)
    prep["feature_cols"] = list(reversed(prep["feature_cols"]))
    with path.open("wb") as handle:
        pickle.dump(prep, handle)
    with pytest.raises(ValueError, match="identity mismatch"):
        m.S.load_saved(output)


def test_actual_oof_partition_counts_seven_inner_strictly_prior(tmp_path):
    days = pd.date_range("2007-01-01", periods=80).date
    races = [SimpleNamespace(context=SimpleNamespace(race_id=str(i), race_date=d)) for i, d in enumerate(days)]
    shared = SimpleNamespace(frame=pd.DataFrame({"race_id": [str(i) for i in range(80)], "horse_id": "h"}))
    p = m.RecordingPredictor(None, m.original.recipe(), shared_data=shared, n_oof_blocks=8, method="isotonic")
    p.configure_recording(tmp_path, races, {}, "frozen", 900)
    assert len(p.expected) == 8
    for train, block in p.expected[1:]:
        assert max(r.race_date for r in train) < min(block)


def test_completed_artifact_hash_is_checked_before_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "OUT", tmp_path)
    (tmp_path / "protocol.json").write_text("protocol")
    output = tmp_path / "fit"
    output.mkdir()
    (output / "file.txt").write_text("saved")
    m.write(output / "receipt.json", {"protocol_sha256": m.sha(tmp_path / "protocol.json"),
                                     "hashes": {"file.txt": m.sha(output / "file.txt")}})
    assert m.check_completed(output)
    (output / "file.txt").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        m.check_completed(output)


def test_missing_completion_never_silently_resumes_partial_fit(tmp_path):
    with pytest.raises(ValueError, match="Partial output"):
        m.check_completed(tmp_path)


def test_prediction_head_contract_rejects_nonmonotone():
    p = SimpleNamespace(win=.6, top2=.4, top3=1.)
    with pytest.raises(ValueError, match="domain/order"):
        m.S.prediction_array(["a"], {"a": p})


def test_inner_projection_preserves_rows_dtype_and_does_not_hold_base_alive():
    from horseracing_training.dataset import TrainingMatrix

    class Dummy:
        def raw_win_probs(self, context):
            rows = self._data.frame.loc[self._data.frame.race_id.eq(context.race_id)]
            assert str(rows.cat.dtype) == "category"
            return rows.horse_id.tolist(), rows.x.to_numpy()

    frame = pd.DataFrame({"race_id": ["a", "a", "b"], "horse_id": ["x", "y", "z"],
                          "x": [.4, .6, 1.], "cat": pd.Categorical(["u", "v", "u"])})
    data = TrainingMatrix(frame, ["x", "cat"], ["cat"])
    base = Dummy()
    base._data = data
    raw, stats = m.projected_inner_raw(base, frame.groupby("race_id", sort=False).indices, True, "hash")
    base.raw_win_probs = raw
    ids, probabilities = raw(SimpleNamespace(race_id="a", started_horses=[SimpleNamespace(horse_id="x"), SimpleNamespace(horse_id="y")]))
    assert ids == ["x", "y"] and base._data is data
    np.testing.assert_array_equal(probabilities, [.4, .6])
    assert stats["n_full_bit_checks"] == 1
    reference = weakref.ref(base)
    del base
    assert reference() is None


def test_dependency_scope_contains_actual_fit_and_score_modules_not_all_packages():
    files = m.D.local_closure({"driver": PATH, "serializer": PATH.with_name("serialize.py"),
                               "score": PATH.with_name("score.py"), "first3f_scarcity_136": Path(m.original.__file__)})
    assert m.ROOT / "training/src/horseracing_training/calib_split.py" in files
    assert m.ROOT / "serving/src/horseracing_serving/model_loader.py" in files
    assert m.ROOT / "eval/src/horseracing_eval/bootstrap.py" in files
    assert len(files) < 200


def test_fixed_recipe_and_original_mask_identity():
    recipe = m.original.recipe()
    assert recipe.objective == "pl_topk" and dict(recipe.params) == {"n_estimators": 900}
    assert recipe.target_encode_cols == ("jockey_id", "trainer_id") and recipe.te_smoothing == 10.
    assert recipe.weight_mask_rate == .5 and len(recipe.drop_features) == 16
    assert m.CONFIG["nominal_booster_fits"] == 336
    source = json.loads((m.OLD / "full-2026-s42.json").read_text())
    assert source["provenance"]["snapshot_sha256"] == m.original.common.SNAPSHOT_SHA256
