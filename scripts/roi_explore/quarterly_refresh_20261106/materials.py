"""Immutable V84 inputs and calendar-quarter selection for the refresh study."""
# ruff: noqa: E402 -- constrain native libraries before numerical imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import importlib.util
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
V = ROOT / "artifacts/track-variant-20261104"
OUT = ROOT / "artifacts/quarterly-refresh-20261106"
QA = ROOT / "artifacts/quarterly-refresh-independent-20261106"
PLAN = ROOT / "docs/plan/quarterly-refresh-20261106.md"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
KEYS = ["race_id", "horse_id"]
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
MAIN_CUTOFFS = tuple(f"{year}-{month:02d}-01" for year in range(2019, 2026) for month in (4, 7, 10)) + ("2026-04-01",)
REPLAY_CUTOFF = "2026-07-01"
CUTOFFS = MAIN_CUTOFFS + (REPLAY_CUTOFF,)
ANNUAL_CUTOFFS = tuple(f"{year}-01-01" for year in YEARS)
COHORTS = {"long": ("prepared-input.parquet", 918187, 64701),
           "judged389": ("replay-judged389.parquet", 5254, 389),
           "nearpost21": ("replay-nearpost21.parquet", 265, 21)}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


models143 = module("quarterly_refresh_models143", ROOT / "scripts/roi_explore/roi_improvement_143/models.py")
base = models143.base
import pandas as pd

EXTRA = [f"variant_spdfig_{suffix}" for suffix in ("avg", "best", "recent3", "last", "count", "sample_sd", "age_days")]
NUM, CAT = base.NUM + EXTRA, base.CAT
FEATURES = NUM + CAT
NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
CONFIG = {
    "candidate": "quarterly-refresh-v84", "features": FEATURES, "extra_features": EXTRA,
    "years": list(YEARS), "seeds": list(SEEDS), "main_cutoffs": list(MAIN_CUTOFFS),
    "replay_cutoff": REPLAY_CUTOFF, "rounds": 300, "base_params": base.BASE_PARAMS,
    "weight_recipe": models143.WEIGHT_RECIPE, "native_sha256": NATIVE_SHA,
    "new_fits": 69, "main_fits": 66, "replay_fits": 3, "smoke_fits": 1, "aa_fits": 1,
    "total_boosters": 71, "calibration_fits": 0, "workers": 2, "threads_each": 1,
    "training": "all original eligible whole-field rows from 2007 with calendar date strictly before cutoff",
    "target": "each main model predicts only its own quarter; Q1 reuses old annual V bodies",
    "replay": "July2026 frozen diagnostic; actual training end2026-06-21; October update unverified",
    "oof": "fixed143 2019..2025 OOF teacher year-1; 2026 added training rows neutral1; informative subset renormalized per cutoff",
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False,
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def verify_mapping(values, base=ROOT):
    for name, expected in values.items():
        path = (Path(base) / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Parent/source/input SHA changed: {path}")


def _date(value):
    return date.fromisoformat(str(value)[:10])


def quarter_start(value):
    value = _date(value)
    return date(value.year, 1 + 3 * ((value.month - 1) // 3), 1).isoformat()


def next_quarter(value):
    value = _date(quarter_start(value))
    return date(value.year + (value.month == 10), 1 if value.month == 10 else value.month + 3, 1).isoformat()


def validate_cutoff(cutoff, *, annual=True):
    if cutoff not in CUTOFFS + (ANNUAL_CUTOFFS if annual else ()):
        raise ValueError("Unregistered calendar cutoff")
    return cutoff


def dates(frame):
    values = pd.to_datetime(frame.race_date, errors="raise")
    if values.isna().any():
        raise ValueError("Missing race calendar date")
    return values.dt.normalize()


def train_slice(frame, cutoff):
    validate_cutoff(cutoff)
    return frame.loc[dates(frame).lt(pd.Timestamp(cutoff))].reset_index(drop=True)


def quarter_slice(frame, cutoff):
    validate_cutoff(cutoff)
    values = dates(frame)
    return frame.loc[values.ge(pd.Timestamp(cutoff)) & values.lt(pd.Timestamp(next_quarter(cutoff)))].reset_index(drop=True)


def key_sha(frame):
    return hashlib.sha256(frame[KEYS].to_csv(index=False).encode()).hexdigest()


def select_weights(train, oof):
    """Discard unrelated OOF rows before validating or calculating any inputs."""
    if train[KEYS].isna().any().any() or train.duplicated(KEYS).any():
        raise ValueError("Invalid training keys")
    required = KEYS + ["p_oof", "oof_train_through"]
    if any(column not in oof for column in required):
        raise ValueError("Invalid OOF columns")
    # An unrelated future row, even with bad labels/categories/provenance, cannot
    # affect an earlier cutoff's weight inputs or availability validation.
    selected = oof.loc[pd.MultiIndex.from_frame(oof[KEYS]).isin(pd.MultiIndex.from_frame(train[KEYS])), required].copy()
    matched = selected.merge(train[KEYS + ["year"]], on=KEYS, how="left", sort=False, validate="many_to_one")
    present = matched.p_oof.notna()
    if ((~matched.loc[present, "year"].between(2019, 2025)).any()
            or not matched.loc[present, "oof_train_through"].eq(matched.loc[present, "year"] - 1).all()):
        raise ValueError("Fixed OOF must use registered2019..2025 year-1 teachers")
    return models143.training_weights(train, selected)


training_weights = select_weights


def annual_member_dir(year, seed):
    if year not in YEARS or seed not in SEEDS:
        raise ValueError("Unregistered annual member")
    return V / "fits" / f"year_{year}" / "variant" / f"seed_{seed:02}"


def assert_original_unchanged(original, result):
    pd.testing.assert_frame_equal(original.reset_index(drop=True), result.reset_index(drop=True), check_exact=True)
    for column in original:
        a, b = original[column].to_numpy(), result[column].to_numpy()
        if a.dtype.kind in "fc" and a.tobytes() != b.tobytes():
            raise ValueError(f"Original numeric bits changed: {column}")


def read_prepared(out=OUT):
    path = Path(out) / COHORTS["long"][0]
    if sha(path) != sha(V / path.name):
        raise ValueError("Prepared V84 bytes changed")
    frame = pd.read_parquet(path)
    original = pd.read_parquet(V / path.name)
    assert_original_unchanged(original, frame)
    if len(frame) != 918187 or frame.race_id.nunique() != 64701 or len(FEATURES) != 84:
        raise ValueError("Prepared V84 population/schema changed")
    base.validate_races(frame)
    if not dates(frame).dt.year.eq(frame.year).all():
        raise ValueError("Calendar date/year mismatch")
    return frame
