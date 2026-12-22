"""Research-only file serializers using the established training/serving artifact contract."""

# ruff: noqa: E402 -- repository runtime paths before package imports.
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for package in ("db", "features", "training", "eval", "probability", "serving"):
    sys.path.insert(0, str(ROOT / package / "src"))

import lightgbm as lgb
import numpy as np
from horseracing_serving.model_loader import ServingModel
from horseracing_training.artifacts import (
    _write_model,
    build_preprocessor,
    categorical_vocab_from_booster,
    feature_hash,
    vocab_hash,
)
from horseracing_training.predictor import assemble_predictions
from horseracing_training.target_encoding import apply_encoded_columns


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    return json.loads(json.dumps(value, default=str, allow_nan=False))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(clean(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prediction_array(ids, values):
    if tuple(values) != tuple(ids):
        raise ValueError("Prediction order/coverage differs")
    result = np.array(
        [[values[h].win, values[h].top2, values[h].top3] for h in ids], dtype=float
    )
    if (
        not np.isfinite(result).all()
        or (result < 0).any()
        or (result > 1 + 1e-10).any()
        or (np.diff(result, axis=1) < -1e-10).any()
        or not np.allclose(
            result.sum(axis=0), np.minimum([1, 2, 3], len(ids)), atol=1e-8, rtol=0
        )
    ):
        raise ValueError("Invalid probability domain/order/head sums")
    return result


def save_fitted(base, folder, identity, feature_version):
    """Never calls DB registration; inner identity calibration is deliberately permitted."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    info = clean(base.fit_info_)
    booster = base.win_model_.booster_
    if booster is None:
        raise ValueError("A degenerate booster cannot certify this reconstruction")
    _write_model(base, folder / "model.txt")
    prep = build_preprocessor(base, feature_version)
    prep["training_te_policy"] = identity["te_policy"]
    for filename, value in (
        ("preprocessor.pkl", prep),
        ("calibrator.pkl", base.calibrator_),
    ):
        with (folder / filename).open("xb") as stream:
            pickle.dump(value, stream, protocol=5)
    vocab = categorical_vocab_from_booster(
        booster, info["feature_cols"], info["categorical_cols"]
    )
    metadata = {
        "artifact_kind": "track_variant_mixture_predictor",
        "identity": identity,
        "training_te_policy": identity["te_policy"],
        "fit_info": info,
        "feature_cols": info["feature_cols"],
        "categorical_cols": info["categorical_cols"],
        "feature_hash": feature_hash(info["feature_cols"]),
        "feature_version": feature_version,
        "categorical_vocab": vocab,
        "categorical_vocab_hash": vocab_hash(vocab),
        "objective": info["objective"],
        "postprocess": info["postprocess"],
        "actual_rounds": int(booster.current_iteration()),
        "actual_trees": int(booster.num_trees()),
        "calibrator_params": base.calibrator_.params_dict(),
        "prediction_num_threads": 1,
        "can_adopt": False,
        "eligible_for_verdict": False,
        "db_registration": False,
    }
    write_json(folder / "metadata.json", metadata)
    return metadata


def load_saved(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    with (folder / "preprocessor.pkl").open("rb") as stream:
        prep = pickle.load(stream)
    with (folder / "calibrator.pkl").open("rb") as stream:
        calibrator = pickle.load(stream)
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    if "[num_threads: 1]" not in (folder / "model.txt").read_text():
        raise ValueError("Native model does not attest single-thread training")
    # Python prediction parameters only; never call native reset_parameter on a loaded model.
    booster.params["num_threads"] = 1
    if (
        metadata["objective"] != "pl_topk"
        or prep["objective"] != "pl_topk"
        or prep["postprocess"] != "group_softmax"
        or prep["feature_cols"] != metadata["feature_cols"]
        or booster.feature_name() != metadata["feature_cols"]
        or prep["feature_hash"] != feature_hash(metadata["feature_cols"])
        or prep["feature_version"] != metadata["feature_version"]
        or prep["categorical_cols"] != metadata["categorical_cols"]
        or booster.current_iteration() != metadata["actual_rounds"]
        or booster.num_trees() != metadata["actual_trees"]
        or prep["race_class_representation"] != "raw"
        or prep["te_smoothing"] != 10.0
        or set(prep["encoders"]) != {"jockey_id", "trainer_id"}
        or any(
            encoder.col != name or encoder.smoothing != 10.0
            for name, encoder in prep["encoders"].items()
        )
        or clean(calibrator.params_dict()) != metadata["calibrator_params"]
    ):
        raise ValueError("Saved model/preprocessor/calibrator identity mismatch")
    if (
        metadata["artifact_kind"] != "track_variant_mixture_predictor"
        or prep["training_te_policy"] != metadata["training_te_policy"]
    ):
        raise ValueError("Original TE training policy changed")
    vocab = categorical_vocab_from_booster(
        booster, metadata["feature_cols"], metadata["categorical_cols"]
    )
    if (
        vocab != metadata["categorical_vocab"]
        or vocab_hash(vocab) != metadata["categorical_vocab_hash"]
    ):
        raise ValueError("Saved categorical vocabulary changed")
    return ServingModel(
        str(folder),
        booster,
        0.0,
        calibrator,
        metadata["feature_cols"],
        metadata["categorical_cols"],
        encoders=prep["encoders"],
        feature_version=metadata["feature_version"],
        feature_hash=metadata["feature_hash"],
        race_class_representation="raw",
        categorical_vocab=vocab,
        objective="pl_topk",
        metadata=metadata,
    )


def predict_loaded(model, context, rows):
    ids = [h.horse_id for h in context.started_horses]
    if rows.horse_id.duplicated().any() or set(rows.horse_id) != set(ids):
        raise ValueError("Reload input does not contain exactly the started field")
    data = rows.set_index("horse_id").reindex(ids)
    x = data[model.feature_cols].copy()
    encoded = {
        col: encoder.transform(data[col]) for col, encoder in model.encoders.items()
    }
    x = apply_encoded_columns(x, encoded, model.feature_cols)
    raw = np.asarray(model.raw_predict(x), dtype=float)
    unscaled = np.asarray(model.calibrator.transform(raw), dtype=float)
    predictions = assemble_predictions(ids, unscaled, eps=1e-6, stage_discount=None)
    return raw, unscaled, prediction_array(ids, predictions)
