"""Frozen V84 materials and target-free CatBoost input conversion."""
# ruff: noqa: E402 -- fix thread limits and isolated import path first.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
V = ROOT / "artifacts/track-variant-20261104"
OUT = ROOT / "artifacts/catboost-family-20261107"
QA = ROOT / "artifacts/catboost-family-independent-20261107"
RUNTIME = ROOT / "artifacts/catboost-runtime-20261107"
PLAN = ROOT / "docs/plan/catboost-family-20261107.md"
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
KEYS = ["race_id", "horse_id"]
COHORTS = {"long": ("prepared-input.parquet", 918187, 64701),
    "judged389": ("replay-judged389.parquet", 5254, 389), "nearpost21": ("replay-nearpost21.parquet", 265, 21)}
sys.path.insert(0, str(RUNTIME / "site"))
import catboost as CB
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


models143 = module("catboost_family_models143", ROOT / "scripts/roi_explore/roi_improvement_143/models.py")
base = models143.base
NUM = base.NUM + [f"variant_spdfig_{s}" for s in ("avg", "best", "recent3", "last", "count", "sample_sd", "age_days")]
CAT = base.CAT
FEATURES = NUM + CAT
CB_NATIVE_SHA = "5b0fffd2f3fd9aa3f9bfbf3b1c7e28bd067c475dd8247adce5cfdc50be60b6ec"
LGB_NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
CB_PARAMS = dict(iterations=300, learning_rate=.05, depth=6, l2_leaf_reg=10.,
    loss_function="Logloss", eval_metric="Logloss", grow_policy="SymmetricTree", boosting_type="Plain",
    bootstrap_type="Bernoulli", subsample=.8, rsm=.8, random_strength=1., sampling_frequency="PerTreeLevel",
    sampling_unit="Object", one_hot_max_size=255, has_time=True, border_count=254, nan_mode="Min",
    leaf_estimation_method="Newton", leaf_estimation_iterations=10, score_function="Cosine",
    boost_from_average=False, thread_count=1, task_type="CPU", use_best_model=False,
    allow_writing_files=False, verbose=False)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=str)
        stream.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def verify_mapping(mapping, root=ROOT):
    for name, digest in mapping.items():
        path = (Path(root) / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Source/input changed: {path}")


def assert_native():
    if (CB.__version__ != "1.2.10" or sha(CB._catboost.__file__) != CB_NATIVE_SHA
            or lgb.__version__ != "4.6.0" or sha(lgb.basic._LIB._name) != LGB_NATIVE_SHA
            or os.environ.get("HORSERACING_QUERY_BAGGING_LIB")):
        raise ValueError("Pinned original CatBoost/LightGBM native libraries required")


def base_distributions_unchanged():
    before = read(RUNTIME / "base-distributions-before.json")
    path = ROOT / "training/.venv/lib/python3.12/site-packages"
    actual = {d.metadata["Name"]: d.version for d in md.distributions(path=[str(path)])}
    if before != actual:
        raise ValueError("Original environment distributions changed")
    return True


def runtime():
    assert_native()
    return {"python": platform.python_version(), "catboost": CB.__version__, "lightgbm": lgb.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "catboost_native_path": str(Path(CB._catboost.__file__).resolve()), "catboost_native_sha256": CB_NATIVE_SHA,
        "lightgbm_native_path": str(Path(lgb.basic._LIB._name).resolve()), "lightgbm_native_sha256": LGB_NATIVE_SHA,
        "workers": 2, "threads_each": 1, "isolated_site": str(RUNTIME / "site"),
        "base_distributions_unchanged": base_distributions_unchanged()}


def baseline_dir(year, seed):
    if year not in YEARS or seed not in SEEDS:
        raise ValueError("Unregistered annual baseline member")
    return V / "fits" / f"year_{year}" / "variant" / f"seed_{seed:02}"


def train_slice(frame, year):
    if year not in (2018, *YEARS):
        raise ValueError("Unregistered training year")
    days = pd.to_datetime(frame.race_date, errors="raise")
    if days.isna().any() or not days.eq(days.dt.normalize()).all():
        raise ValueError("Complete calendar dates required")
    return frame.loc[days.lt(pd.Timestamp(f"{year}-01-01"))].reset_index(drop=True)


def select_weights(train, oof):
    if train[KEYS].isna().any().any() or train.duplicated(KEYS).any():
        raise ValueError("Invalid training keys")
    keep = pd.MultiIndex.from_frame(oof[KEYS]).isin(pd.MultiIndex.from_frame(train[KEYS]))
    selected = oof.loc[keep].copy()
    return models143.training_weights(train, selected)


def catboost_matrix(frame, maps):
    if set(maps) != set(CAT) or any(len(maps[c]) + 1 > 255 for c in CAT):
        raise ValueError("All categorical vocabularies plus missing must fit one_hot_max_size255")
    data = frame[NUM].astype(np.float32).reset_index(drop=True)
    if np.isinf(data.to_numpy()).any():
        raise ValueError("Infinite numeric inputs")
    for col in CAT:
        values = frame[col].astype("string").map(maps[col])
        data[col] = ["M" if pd.isna(v) else f"C{int(v)}" for v in values]
    return data[FEATURES]


def read_prepared(out=OUT):
    frame = pd.read_parquet(Path(out) / "prepared-input.parquet")
    if len(frame) != 918187 or frame.race_id.nunique() != 64701:
        raise ValueError("Fixed prepared population differs")
    return frame


def key_sha(frame):
    return hashlib.sha256(frame[KEYS].to_csv(index=False).encode()).hexdigest()
