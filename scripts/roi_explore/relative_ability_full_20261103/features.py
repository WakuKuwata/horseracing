"""Original Feature-059 axes and thirteen transforms from frozen historical tables."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _package in ("features", "db"):
    sys.path.insert(0, str(ROOT / _package / "src"))

from horseracing_features import extra_features as extra
from horseracing_features import history
from horseracing_features import human_form as human
from horseracing_features import lowcost_features as lowcost
from horseracing_features import pace_features as pace
from horseracing_features import pace_scenario_features as scenario
from horseracing_features import relative_ability_features as original
from horseracing_features.loader import Frames

KEYS = ["race_id", "horse_id"]
AXES = ["win_rate", "recent_win_rate", "place_rate", "show_rate", "dist_band_win_rate",
        "surface_win_rate", "rel_time_avg", "rel_last3f_avg", "finish_diff_best",
        "jockey_win_rate", "trainer_win_rate"]
EXTRA = list(original.RELATIVE_ABILITY_COLUMNS)
assert AXES == original._DEV_INPUTS and len(EXTRA) == 13
DATA = ROOT / "artifacts/143-existing-feature-roi/data"
LOWER, UPPER = "2007-01-01", "2026-06-26"
EXCLUDED = {"202504040406", "202504040407"}


def source_files():
    return [Path(__file__), *[Path(m.__file__) for m in (history, extra, lowcost, pace, human, original, scenario)],
            ROOT / "features/src/horseracing_features/loader.py", ROOT / "db/src/horseracing_db/enums.py"]


def validate_keys(frame, name):
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{name}: missing/duplicate starter key")


def key_index(frame):
    return pd.MultiIndex.from_frame(frame[KEYS])


def load_history(directory=DATA):
    """Read only the three frozen 143 tables, immediately bound dates, discard horses."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in ("races", "race_horses", "race_results"):
        with (directory / f"{name}.parquet").open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != manifest["files"][name]["sha256"]:
            raise ValueError("frozen 143 history table hash mismatch")
    races = pd.read_parquet(directory / "races.parquet")
    dates = pd.to_datetime(races.race_date, errors="raise").dt.normalize()
    races = races.loc[dates.between(LOWER, UPPER) & ~races.race_id.isin(EXCLUDED)].copy()
    races["race_date"] = dates.loc[races.index]
    if races.empty or races.race_id.isna().any() or races.race_id.duplicated().any():
        raise ValueError("invalid bounded history race population")
    ids = frozenset(races.race_id)
    rh = pd.read_parquet(directory / "race_horses.parquet")
    rh = rh.loc[rh.race_id.isin(ids)].copy()
    rr = pd.read_parquet(directory / "race_results.parquet")
    rr = rr.loc[rr.race_id.isin(ids)].copy()
    validate_keys(rh, "history entries")
    validate_keys(rr, "history results")
    if rh.horse_number.isna().any() or rh.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("ambiguous history horse number")
    if not key_index(rr).isin(key_index(rh)).all():
        raise ValueError("unmatched history result")
    appearances = rh.merge(races[["race_id", "race_date"]], on="race_id", validate="many_to_one")
    if appearances.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("ambiguous multiple horse appearances on a day")
    rr["corner_orders"] = rr.corner_orders.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    return Frames(races=races.reset_index(drop=True), race_horses=rh.reset_index(drop=True),
                  race_results=rr.reset_index(drop=True))


def validate_complete_field(reference):
    validate_keys(reference, "reference")
    if reference.empty or reference.horse_number.isna().any() or reference.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("duplicate/empty reference horse numbers")
    sizes = reference.groupby("race_id", sort=False).race_id.transform("size")
    if (sizes < 2).any() or not np.array_equal(sizes.to_numpy(), reference.field_size.to_numpy()):
        raise ValueError("complete started fields required")


def validate_reference(frames, reference):
    validate_complete_field(reference)
    rh, races = frames.race_horses, frames.races
    validate_keys(rh, "history entries")
    if not key_index(reference).isin(key_index(rh)).all():
        raise ValueError("reference key missing from history; aliases forbidden")
    meta = reference[KEYS + ["race_date", "horse_number"]].merge(
        rh[KEYS + ["horse_number"]].merge(races[["race_id", "race_date"]], on="race_id", validate="many_to_one"),
        on=KEYS, suffixes=("_target", "_source"), validate="one_to_one")
    if not (pd.to_datetime(meta.race_date_target).dt.normalize() == pd.to_datetime(meta.race_date_source).dt.normalize()).all():
        raise ValueError("reference/history date differs")
    if not meta.horse_number_target.eq(meta.horse_number_source).all():
        raise ValueError("reference/history horse number differs")
    started = rh.loc[rh.race_id.isin(reference.race_id) & rh.entry_status.eq("started")]
    if len(started) != len(reference) or not key_index(started).isin(key_index(reference)).all():
        raise ValueError("reference differs from full started history field")


def build_axes(frames: Frames, reference: pd.DataFrame) -> pd.DataFrame:
    """Return same-order keys+eleven original as-of axes for complete target fields.

    Caller bounds source dates. Target races/entries must occur in frames, while their
    results may be missing/placeholders. Existing builders exclude all same-day results.
    No mutable Horse table or current odds are used to derive these eleven axes.
    """
    validate_reference(frames, reference)
    targets = frozenset(reference.race_id)
    out = reference[KEYS].reset_index(drop=True).copy()
    for builder, columns in [
        (history.build_history_features, ["win_rate"]),
        (extra.build_extra_features, ["recent_win_rate", "dist_band_win_rate", "surface_win_rate"]),
        (lowcost.build_lowcost_features, ["place_rate", "show_rate"]),
        (pace.build_pace_features, ["rel_time_avg", "rel_last3f_avg", "finish_diff_best"]),
        (human.build_human_form_features, ["jockey_win_rate", "trainer_win_rate"]),
    ]:
        part = builder(frames, target_race_ids=targets)[KEYS + columns]
        validate_keys(part, "axis builder")
        if not key_index(reference).isin(key_index(part)).all():
            raise ValueError("axis builder lost target key")
        out = out.merge(part, on=KEYS, how="left", sort=False, validate="one_to_one")
        del part
    if np.isinf(out[AXES].to_numpy(float)).any():
        raise ValueError("infinite raw ability axis")
    assert out[KEYS].equals(reference[KEYS].reset_index(drop=True))
    return out[KEYS + AXES]


def relative_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Call original 059 on complete started fields; emit same-order keys+13 columns.

    Both ranks retain original pandas ascending average-percentile definition; a
    lower rel_time (faster) gets a lower percentile. No sign reversal is applied.
    """
    validate_complete_field(frame)
    if np.isinf(frame[AXES].to_numpy(float)).any():
        raise ValueError("infinite raw ability axis")
    entries = frame[KEYS].assign(entry_status="started")
    empty = pd.DataFrame()
    frames = Frames(races=empty, race_horses=entries, race_results=empty)
    transformed = original.build_relative_ability_features(frames, ability_frame=frame[KEYS + AXES])
    out = frame[KEYS].merge(transformed, on=KEYS, how="left", sort=False, validate="one_to_one")
    assert out[KEYS].equals(frame[KEYS].reset_index(drop=True))
    return out[KEYS + EXTRA]
