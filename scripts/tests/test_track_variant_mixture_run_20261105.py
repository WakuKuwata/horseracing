"""Input routing and immutable original-TE/serialization contracts."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import pickle
from types import SimpleNamespace as NS

import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_mixture_20261105/run.py"
spec = importlib.util.spec_from_file_location("test_track_variant_mix_run", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


@dataclass
class Inputs:
    matrix: object
    races: list


def test_original_and_candidate_route_same_contexts_without_mutating_reference(monkeypatch):
    original, candidate = object(), object()
    source = Inputs(original, ["r"])
    fold = NS(valid_year=2026, train=["past"], valid=["target"])
    calls = []
    monkeypatch.setattr(M.B.common, "load_frozen_inputs", lambda: source)
    monkeypatch.setattr(M.R, "expanding_folds", lambda races, first: [fold])
    def replacement(matrix, zero=False):
        calls.append((matrix, zero))
        return original if zero else candidate
    monkeypatch.setattr(M.P, "load_candidate_matrix", replacement)
    neutral, train, valid = M.load_inputs(2026, "original")
    assert neutral is source and calls == [] and train == ["past"] and valid == ["target"]
    changed, train2, valid2 = M.load_inputs(2026, "candidate")
    assert source.matrix is original and changed.matrix is candidate and changed.races is source.races
    assert calls == [(original, False)] and train2 == train and valid2 == valid
    zero, train3, valid3 = M.load_inputs(2026, "zero")
    assert zero.matrix is original and calls[-1] == (original, True)
    assert train3 == train and valid3 == valid
    with pytest.raises(ValueError, match="Unknown feature mode"):
        M.load_inputs(2026, "other")


def test_serializer_context_keeps_original_te_and_restores_on_exception():
    previous, te = M.R.S, M.predictor_module.oof_target_encode
    with pytest.raises(RuntimeError, match="fixture"):
        with M.serializer_context():
            assert M.R.S is M.S and M.predictor_module.oof_target_encode is te
            raise RuntimeError("fixture")
    assert M.R.S is previous and M.predictor_module.oof_target_encode is te


def test_changed_original_training_te_binding_is_rejected_and_serializer_restored(monkeypatch):
    previous, te = M.R.S, M.predictor_module.oof_target_encode
    with pytest.raises(ValueError, match="TE binding changed"):
        with M.serializer_context():
            monkeypatch.setattr(M.predictor_module, "oof_target_encode", object())
    assert M.R.S is previous
    monkeypatch.setattr(M.predictor_module, "oof_target_encode", te)


def test_final_encoder_equality_includes_prior_and_mapping(tmp_path):
    from horseracing_training.target_encoding import TargetEncoder
    encoder = TargetEncoder("jockey_id", .5, {"a": .4}, 10.)
    with (tmp_path / "preprocessor.pkl").open("wb") as stream:
        pickle.dump({"encoders": {"jockey_id": encoder}}, stream)
    assert M.check_final_encoders(NS(encoders_={"jockey_id": encoder}), tmp_path, check_recipe=False)
    for changed in (TargetEncoder("jockey_id", .6, {"a": .4}, 10.),
                    TargetEncoder("jockey_id", .5, {"a": .41}, 10.)):
        with pytest.raises(ValueError, match="final TE"):
            M.check_final_encoders(NS(encoders_={"jockey_id": changed}), tmp_path, check_recipe=False)
