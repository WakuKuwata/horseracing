"""Exact saved 179 models for an explicitly registered forward inference interval.

The research model's 2026-11-08 input cutoff remains unchanged. This separate
adapter reuses its native booster and each seed's own category vocabulary while
validating the forward contract. It does not collect, authorize, or fabricate
JRDB inputs: callers must establish the morning input seal independently.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .jrdb_feature_cycle179.features import CATEGORICAL_FEATURES, GROUP_FEATURES
from .jrdb_feature_cycle179.model import (
    BASELINE_CAT,
    BASELINE_NUM,
    ROUNDS,
    design_matrix,
    load_model,
)
from .jrdb_feature_cycle179.registration import registration_identity

FORWARD_FROM = dt.date(2026, 11, 9)
FORWARD_THROUGH = dt.date(2026, 12, 31)
SEEDS = tuple(range(1, 16))
RECIPES = {"B179": (), "union-T2-M1": ("T2", "M1")}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _safe_directory(path):
    path = Path(path).absolute()
    _require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "NATIVE_MODEL_SYMLINK_REFUSED",
    )
    return path.resolve(strict=True)


class NativeEnsemble179:
    """A 15-seed saved ensemble, with no training or implicit year fallback.

    ``allow_historical`` exists solely for same-model historical parity checks.
    The default permits only 2026-11-09..2026-12-31. ``expected_files`` should be
    the pinned runtime's model_files mapping and binds the initial file bytes;
    all loaded file bytes are checked again before each prediction.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        year: int,
        training_registration_sha: str,
        recipe: str,
        allow_historical: bool = False,
        expected_files: Mapping[str, str] | None = None,
    ):
        _require(year == 2026, "NATIVE_FORWARD_YEAR_NOT_REGISTERED")
        _require(recipe in RECIPES, "NATIVE_RECIPE_NOT_REGISTERED")
        _require(
            isinstance(training_registration_sha, str)
            and re.fullmatch(r"[0-9a-f]{64}", training_registration_sha) is not None,
            "NATIVE_TRAINING_REGISTRATION_REQUIRED",
        )
        _require(type(allow_historical) is bool, "NATIVE_INFERENCE_SCOPE_INVALID")
        _require(len(paths) == len(SEEDS), "NATIVE_EXACT_FIFTEEN_SEEDS_REQUIRED")
        directories = [_safe_directory(p) for p in paths]
        _require(len(set(directories)) == len(SEEDS), "NATIVE_DUPLICATE_MODEL_DIRECTORY")
        extras = [name for group in RECIPES[recipe] for name in GROUP_FEATURES[group]]
        expected_numeric = list(BASELINE_NUM) + [
            name for name in extras if name not in CATEGORICAL_FEATURES
        ]
        expected_categorical = list(BASELINE_CAT) + [
            name for name in extras if name in CATEGORICAL_FEATURES
        ]
        self.year = year
        self.recipe = recipe
        self.training_registration_sha = training_registration_sha
        self.allow_historical = allow_historical
        self.from_date = dt.date(year, 1, 1) if allow_historical else FORWARD_FROM
        self.through_date = FORWARD_THROUGH
        self._files: dict[str, str] = {}
        self.models = []
        common_identity = None
        for seed, directory in zip(SEEDS, directories, strict=True):
            for name in ("manifest.json", "model.txt"):
                path = directory / name
                _require(not path.is_symlink(), "NATIVE_MODEL_SYMLINK_REFUSED")
                digest = _file_sha(path)
                if expected_files is not None:
                    _require(
                        expected_files.get(str(path)) == digest,
                        "NATIVE_PINNED_MODEL_FILE_CHANGED",
                    )
                self._files[str(path)] = digest
            model = load_model(directory, year=year)
            manifest = model.manifest
            identity = manifest.get("identity", {})
            _require(
                identity.get("registration_sha") == training_registration_sha
                and registration_identity(identity) == training_registration_sha,
                "NATIVE_TRAINING_IDENTITY_DIFFERS",
            )
            if common_identity is None:
                common_identity = identity
            _require(identity == common_identity, "NATIVE_TRAINING_IDENTITIES_DIFFER")
            _require(
                manifest.get("recipe") == recipe
                and manifest.get("seed") == seed
                and manifest.get("year") == year
                and year in identity.get("years", []),
                "NATIVE_EXACT_YEAR_RECIPE_OR_SEEDS_DIFFER",
            )
            _require(
                manifest.get("numeric") == expected_numeric
                and manifest.get("categorical") == expected_categorical
                and manifest.get("feature_order") == expected_numeric + expected_categorical,
                "NATIVE_FEATURE_ORDER_DIFFERS",
            )
            cutoff = dt.date.fromisoformat(manifest["training_cutoff"])
            _require(cutoff < dt.date(year, 1, 1), "NATIVE_FUTURE_TRAINING_CUTOFF")
            _require(
                manifest.get("smoke") is False
                and manifest.get("actual_iterations") == ROUNDS
                and model.booster.current_iteration() == ROUNDS
                and model.booster.num_feature() == len(manifest["feature_order"]),
                "NATIVE_MODEL_PROFILE_DIFFERS",
            )
            self.models.append(model)

    def _validate_rows(self, rows: pd.DataFrame) -> None:
        keys = ["race_id", "horse_id", "horse_number", "race_date", "field_size"]
        _require(not rows.empty and set(keys).issubset(rows), "NATIVE_INPUT_KEYS_MISSING")
        _require(
            not rows[keys].isna().any().any()
            and not rows.duplicated(["race_id", "horse_id"]).any()
            and not rows.duplicated(["race_id", "horse_number"]).any()
            and rows.race_id.astype(str).str.fullmatch(r"2026\d{8}").all()
            and rows.horse_id.astype(str).str.strip().ne("").all(),
            "NATIVE_INPUT_KEYS_INVALID",
        )
        dates = pd.to_datetime(rows.race_date, errors="raise")
        _require(
            dates.notna().all()
            and dates.dt.year.eq(self.year).all()
            and dates.dt.date.ge(self.from_date).all()
            and dates.dt.date.le(self.through_date).all(),
            "NATIVE_INPUT_OUTSIDE_REGISTERED_INTERVAL",
        )
        if "year" in rows:
            _require(
                np.array_equal(dates.dt.year.to_numpy(), rows.year.to_numpy()),
                "NATIVE_INPUT_YEAR_DATE_DIFFERS",
            )
        numbers = pd.to_numeric(rows.horse_number, errors="raise").to_numpy(float)
        _require(
            np.isfinite(numbers).all()
            and np.equal(numbers, np.floor(numbers)).all()
            and ((numbers >= 1) & (numbers <= 18)).all(),
            "NATIVE_HORSE_NUMBER_INVALID",
        )
        counts = rows.groupby("race_id").horse_id.transform("size").to_numpy()
        size = pd.to_numeric(rows.field_size, errors="raise").to_numpy(float)
        _require(
            np.array_equal(size, counts)
            and (counts >= 2).all()
            and rows.assign(_day=dates.dt.date).groupby("race_id")._day.nunique().eq(1).all(),
            "NATIVE_INPUT_INCOMPLETE_FIELD",
        )

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        self._validate_rows(rows)
        for path, digest in self._files.items():
            _require(_file_sha(path) == digest, "NATIVE_MODEL_FILE_CHANGED")
        predictions = []
        for model in self.models:
            values = np.asarray(
                model.booster.predict(design_matrix(rows, model.manifest), num_threads=1),
                dtype=float,
            )
            _require(
                values.shape == (len(rows),)
                and np.isfinite(values).all()
                and ((values >= 0) & (values <= 1)).all(),
                "NATIVE_INVALID_BINARY_PREDICTION",
            )
            predictions.append(values)
        return np.mean(np.vstack(predictions), axis=0)
