"""Independent calendar splits, observed-category maps and prior-only OOF weights."""
from __future__ import annotations

import hashlib
from datetime import date

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
YEARS = tuple(range(2019, 2027))
SEEDS = (1, 2, 3)
MAIN = tuple(f"{y}-{m:02d}-01" for y in range(2019, 2026) for m in (4, 7, 10)) + ("2026-04-01",)
JULY = "2026-07-01"
ANNUAL = tuple(f"{y}-01-01" for y in YEARS)
STATIC = ["variant_spdfig_" + s for s in ("avg", "best", "recent3", "last", "count", "sample_sd", "age_days")]


def calendar(frame):
    assert not frame.columns.duplicated().any()
    values = pd.to_datetime(frame.race_date, errors="raise")
    assert values.notna().all() and values.dt.tz is None
    assert values.eq(values.dt.normalize()).all()
    return values


def registered(cutoff):
    assert cutoff in MAIN + (JULY,) + ANNUAL, cutoff
    return pd.Timestamp(cutoff)


def quarter_start(value):
    day = pd.Timestamp(value)
    return date(day.year, (day.month - 1)//3*3 + 1, 1).isoformat()


def next_quarter(value):
    start = pd.Timestamp(quarter_start(value))
    return date(start.year + int(start.month == 10), 1 if start.month == 10 else start.month + 3, 1).isoformat()


def train_slice(frame, cutoff):
    before = registered(cutoff)
    return frame.loc[calendar(frame) < before].reset_index(drop=True)


def target_slice(frame, cutoff):
    after = registered(cutoff)
    days = calendar(frame)
    return frame.loc[(days >= after) & (days < pd.Timestamp(next_quarter(cutoff)))].reset_index(drop=True)


def key_sha(frame):
    return hashlib.sha256(frame[KEYS].to_csv(index=False).encode()).hexdigest()


def category_maps(train, columns):
    result = {}
    for column in columns:
        observed = {}
        for value in train[column]:
            if not pd.isna(value):
                value = str(value)
                if value not in observed:
                    observed[value] = len(observed)
        result[column] = observed
    return result


def weight_vector(train, oof):
    required = KEYS + ["p_oof", "oof_train_through"]
    assert set(required).issubset(oof)
    assert not train[KEYS].isna().any().any() and not train.duplicated(KEYS).any()
    # Filter unused rows before reading their probability/provenance values.
    keys = set(map(tuple, train[KEYS].to_numpy(object)))
    keep = np.fromiter((tuple(row) in keys for row in oof[KEYS].to_numpy(object)), dtype=bool, count=len(oof))
    selected = oof.loc[keep, required]
    assert not selected[KEYS].isna().any().any() and not selected.duplicated(KEYS).any()
    merged = train[KEYS + ["year", "odds"]].merge(selected, on=KEYS, how="left", sort=False, validate="one_to_one")
    pd.testing.assert_frame_equal(merged[KEYS], train[KEYS].reset_index(drop=True), check_exact=True)
    present = merged.p_oof.notna()
    assert present.equals(merged.oof_train_through.notna())
    probability = merged.loc[present, "p_oof"].to_numpy(float)
    teacher = merged.loc[present, "oof_train_through"].to_numpy(float)
    year = merged.loc[present, "year"].to_numpy(int)
    assert np.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all()
    assert np.isfinite(teacher).all() and np.equal(teacher, np.floor(teacher)).all()
    assert np.isin(year, range(2019, 2026)).all() and np.equal(teacher, year-1).all()
    informative = present.groupby(merged.race_id, sort=False).transform("all").to_numpy(bool)
    answer = np.ones(len(train), dtype=np.float64)
    ev = merged.loc[informative, "p_oof"].to_numpy(float)*merged.loc[informative, "odds"].to_numpy(float)
    answer[informative] += np.exp(-.5*((ev-1.2)/.2)**2)
    raw_mean = float(answer[informative].mean()) if informative.any() else 1.
    answer[informative] /= raw_mean
    info = {
        "recipe": {"center": 1.2, "width": .2, "amplitude": 1., "unavailable": 1., "normalization": "informative_complete_races_mean_one_neutral_exact_one"},
        "available": int(present.sum()), "unavailable": int((~present).sum()),
        "informative_rows": int(informative.sum()), "informative_races": int(merged.loc[informative, "race_id"].nunique()),
        "neutral_rows": int((~informative).sum()), "neutral_races": int(merged.loc[~informative, "race_id"].nunique()),
        "raw_mean": raw_mean, "mean": float(answer.mean()), "minimum": float(answer.min()), "maximum": float(answer.max()),
        "vector_sha256": hashlib.sha256(answer.tobytes()).hexdigest(),
    }
    return answer, info


def route(frame, *, replay=False):
    result = frame[KEYS + ["race_date", "year"]].reset_index(drop=True).copy()
    cutoff = [JULY]*len(frame) if replay else [quarter_start(v) for v in frame.race_date]
    result["model_cutoff"] = cutoff
    result["reuse_annual"] = [False]*len(frame) if replay else [v.endswith("-01-01") for v in cutoff]
    result["schedule_role"] = ["frozen_july_diagnostic"]*len(frame) if replay else ["annual_reuse" if v.endswith("-01-01") else "quarterly_expanding" for v in cutoff]
    assert all(v in MAIN + ANNUAL + (JULY,) for v in cutoff)
    return result


def input_signature(frame, oof, cutoff, categorical):
    train = train_slice(frame, cutoff)
    weights, info = weight_vector(train, oof)
    return {"key_sha256": key_sha(train), "maps": category_maps(train, categorical), "weights": info, "weight_bytes": weights.tobytes()}
