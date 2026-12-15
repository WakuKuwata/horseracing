"""Load and score the sealed 10:00-trained conditional S+K seed set."""

from __future__ import annotations

import hashlib

import numpy as np
from horseracing_eval import jrdb_production203 as release
from horseracing_eval.jrdb_production201 import regular
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.production import NativeSeed, require

from scripts.jrdb_production201.model import _native_profile, _race_softmax


def load_head(activation, *, booster_factory):
    promotion, reg = release.validate_promotion(activation)
    encoder = {name: reg[name] for name in ("numeric", "categorical", "cat_maps", "observed_categories")}
    seeds = []
    for item in promotion["models"]:
        raw = regular(item["model"]["path"]).read_bytes()
        model_sha = hashlib.sha256(raw).hexdigest()
        require(model_sha == item["model"]["file_sha"], "SK10AM_NATIVE_BYTES_CHANGED")
        manifest = {
            **encoder,
            "head": release.HEAD,
            "features": reg["numeric"] + reg["categorical"],
            "seed": item["seed"],
            "model_sha": model_sha,
            "training_years": reg["training_years"],
            "source_contract_sha": release.CONTRACT_SHA,
        }
        manifest["manifest_sha"] = identity_sha(manifest)
        booster = booster_factory(raw)
        _native_profile(booster, raw, manifest)
        seeds.append(NativeSeed(manifest, booster, item["completion"]["file_sha"]))
    return tuple(seeds)


def mean_prediction(seeds, rows):
    matrix = design_matrix(rows, seeds[0].manifest)
    ids = rows.race_id.astype(str).to_numpy()
    values = []
    for item in seeds:
        scores = np.asarray(
            item.booster.predict(matrix, raw_score=True, num_iteration=300, num_threads=1), dtype=float,
        )
        require(scores.shape == (len(rows),) and np.isfinite(scores).all(), "SK10AM_RAW_SCORES_INVALID")
        values.append(_race_softmax(scores, ids))
    return np.mean(values, axis=0)
