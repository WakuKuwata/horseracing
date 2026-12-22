"""Fixed retrospective, leave-one-race-out clock residual correction.

The regression removes measured prior ability and class composition. Its residual
is a track-variant proxy, not an identified physical track effect.
"""
# ruff: noqa: E402 -- numerical threads must be fixed before importing NumPy.
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import unicodedata

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "track_variant_original_static", HERE.parent / "speed_state_20261104/features.py"
)
STATIC_BUILDER = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STATIC_BUILDER)
KEYS = ["race_id", "horse_id"]
CLASSES = ("debut", "maiden", "C1", "C2", "C3", "OP", "L", "G1", "G2", "G3")
SURFACES = ("turf", "dirt")
EXTRA = [c.replace("asof_", "variant_") for c in STATIC_BUILDER.STATIC]
RIDGE, MIN_GLOBAL, MIN_CLASS = 20., 100, 10
MIN_PAST, MIN_MEMBERS, MIN_OTHER = 3, 3, 3
SHRINK_RACES, VARIANT_CLIP = 3., 2.
DIM = len(CLASSES) + 1
PRIOR = np.r_[np.zeros(len(CLASSES)), 1.]
CONFIG = {
    "features": EXTRA, "original_pool": "all original061 valid clipped z observations",
    "past_ability": "same horse/surface; strictly prior calendar days; latest3 valid z mean, require3",
    "race_xy": "median prior3 mean and median original z on the SAME eligible finished subset; require3",
    "classes": list(CLASSES), "ridge": RIDGE, "ridge_prior": PRIOR.tolist(),
    "ridge_features": "class onehot10 plus prior ability; no global intercept; separate turf/dirt",
    "update_order": "predict ALL races of day, then update once per valid known-class race in stable race_id order",
    "donor_min_previous_races": MIN_GLOBAL, "donor_min_previous_class_races": MIN_CLASS,
    "residual": "(y-yhat)*original_cell_std*1000/distance; positive means unexpectedly fast",
    "variant_group": ["race_date", "venue_code", "surface", "going"],
    "variant": "eligible OTHER races only; median; min3; n/(n+3); clip+-2 seconds/km; otherwise0",
    "adjusted_time": "original_time + variant_fast_seconds_per_km*distance/1000",
    "zero": "bit-copy original z when variant is exactly0; no inverse reconstruction",
    "unsupported": "unknown class cannot donate; flat unknown class may receive; nonflat always0",
    "time_rule": "retrospective whole prior day; final horse feature excludes target calendar day",
    "fit_boosters": 0,
}


def _norm(value):
    return unicodedata.normalize("NFKC", value).strip() if isinstance(value, str) else None


def surface(value):
    return {"turf": "turf", "芝": "turf", "dirt": "dirt", "ダ": "dirt", "ダート": "dirt"}.get(_norm(value))


def canonical_class(race_class, grade=None):
    """Exact aliases only; a known grade overrides the coarse raw class."""
    gr = _norm(grade)
    graded = {"A": "G1", "B": "G2", "C": "G3", "G1": "G1", "G2": "G2", "G3": "G3", "L": "L"}
    if gr in graded:
        return graded[gr]
    raw = _norm(race_class)
    aliases = {
        "新馬": "debut", "未出走": "debut", "未勝利": "maiden",
        "オープン": "OP", "OP": "OP", "OP(L)": "L", "L": "L", "リステッド": "L",
        "G1": "G1", "GI": "G1", "G2": "G2", "GII": "G2", "G3": "G3", "GIII": "G3",
    }
    for rank, amounts in [(1, [300, 400, 500]), (2, [600, 700, 800, 900, 1000]), (3, [1400, 1500, 1600])]:
        aliases[f"{rank}勝"] = aliases[f"{rank}勝クラス"] = f"C{rank}"
        for amount in amounts:
            aliases[f"{amount}万"] = aliases[f"{amount}万下"] = f"C{rank}"
    return aliases.get(raw)


def _calendar(values):
    return STATIC_BUILDER.calendar(values)


def validate_history(races, entries=None):
    if races.race_id.isna().any() or races.race_id.duplicated().any():
        raise ValueError("Ambiguous history race identity")
    days = _calendar(races.race_date)
    if entries is not None:
        if entries[KEYS].isna().any().any() or entries.duplicated(KEYS).any():
            raise ValueError("Ambiguous history entry identity")
        if not entries.race_id.isin(races.race_id).all():
            raise ValueError("Entry without a history race")
        if "horse_number" in entries and (
            entries.horse_number.isna().any() or entries.duplicated(["race_id", "horse_number"]).any()
        ):
            raise ValueError("Ambiguous history horse number")
        appearances = entries[KEYS].merge(
            races[["race_id"]].assign(race_date=days.to_numpy()), on="race_id", validate="many_to_one"
        )
        if appearances.duplicated(["horse_id", "race_date"]).any():
            raise ValueError("Same horse/day before observation exclusions")


def _prior_ability(runs):
    runs = runs.copy()
    runs["prior3_mean"] = np.nan
    runs["prior_count"] = 0
    runs["max_prior_day"] = pd.NaT
    selected = runs.loc[runs.surface.isin(SURFACES)].sort_values(
        ["horse_id", "surface", "race_date", "race_id"], kind="stable"
    )
    for _, group in selected.groupby(["horse_id", "surface"], sort=False):
        ix = group.index.to_numpy()
        z = group.spdfig_z.to_numpy(float)
        runs.loc[ix, "prior_count"] = np.arange(len(ix))
        if len(ix) > 1:
            runs.loc[ix[1:], "max_prior_day"] = group.race_date.to_numpy()[:-1]
        if len(ix) > MIN_PAST:
            triples = np.column_stack([z[:-3], z[1:-2], z[2:-1]])
            runs.loc[ix[MIN_PAST:], "prior3_mean"] = triples.mean(axis=1)
    return runs


def _race_statistics(runs, races):
    output = races.copy()
    output["x"] = output["y"] = np.nan
    output["n_xy"] = 0
    output["cell_std"] = np.nan
    good = runs.loc[runs.prior3_mean.notna()]
    grouped = good.groupby("race_id", sort=False).agg(
        x=("prior3_mean", "median"), y=("spdfig_z", "median"), n_xy=("horse_id", "size")
    )
    std = runs.groupby("race_id", sort=False).cell_std_before.agg(["first", "nunique"])
    if std["nunique"].gt(1).any():
        raise ValueError("Original cell standard deviation differs within race")
    ix = output.index
    lookup = output.race_id
    output.loc[ix, "cell_std"] = lookup.map(std["first"]).to_numpy()
    for col in ["x", "y", "n_xy"]:
        values = lookup.map(grouped[col])
        output[col] = values.fillna(0).astype(int) if col == "n_xy" else values
    insufficient = output.n_xy.lt(MIN_MEMBERS)
    output.loc[insufficient, ["x", "y"]] = np.nan
    return output


def _fit_races(races):
    """The prescribed finite-precision recurrence, including day-batched updates."""
    races = races.sort_values(["race_date", "race_id"], kind="stable").reset_index(drop=True).copy()
    races["yhat"] = races["residual_fast_sec_per_km"] = np.nan
    races["donor_eligible"] = False
    races["n_global_before"] = races["n_class_before"] = 0
    races["max_train_day"] = pd.NaT
    beta_names = [f"beta_{c}" for c in CLASSES] + ["beta_prior3"]
    for col in beta_names:
        races[col] = np.nan
    state = {s: [np.zeros((DIM, DIM)), np.zeros(DIM), 0, np.zeros(len(CLASSES), dtype=int), pd.NaT] for s in SURFACES}
    coefficients = []
    for day, block in races.groupby("race_date", sort=True):
        betas = {}
        for s in SURFACES:
            a, b, count, class_counts, through = state[s]
            beta = PRIOR + np.linalg.solve(a + RIDGE * np.eye(DIM), b - a @ PRIOR)
            betas[s] = beta
            coefficients.append({
                "race_date": day, "surface": s, "n_global_before": count, "max_train_day": through,
                **dict(zip(beta_names, beta, strict=True)),
                **{f"n_{c}_before": int(class_counts[j]) for j, c in enumerate(CLASSES)},
            })
        # This entire loop precedes ANY update from this calendar day.
        for i, row in block.iterrows():
            s, cls = row.surface, row.canonical_class
            if s not in SURFACES:
                continue
            _, _, count, class_counts, through = state[s]
            beta = betas[s]
            races.loc[i, beta_names] = beta
            races.loc[i, "n_global_before"] = count
            races.loc[i, "max_train_day"] = through
            if cls not in CLASSES:
                continue
            k = CLASSES.index(cls)
            races.loc[i, "n_class_before"] = int(class_counts[k])
            if pd.isna(row.x) or pd.isna(row.y):
                continue
            vector = np.r_[np.eye(len(CLASSES))[k], float(row.x)]
            yhat = float(vector @ beta)
            races.loc[i, "yhat"] = yhat
            residual = (float(row.y) - yhat) * float(row.cell_std) * 1000. / float(row.distance)
            races.loc[i, "residual_fast_sec_per_km"] = residual
            races.loc[i, "donor_eligible"] = count >= MIN_GLOBAL and class_counts[k] >= MIN_CLASS
        # Stable race-id order and one-race-at-a-time outer product/add are intentional.
        for _, row in block.iterrows():
            if row.surface not in SURFACES or row.canonical_class not in CLASSES or pd.isna(row.x) or pd.isna(row.y):
                continue
            a, b, count, class_counts, _ = state[row.surface]
            k = CLASSES.index(row.canonical_class)
            vector = np.r_[np.eye(len(CLASSES))[k], float(row.x)]
            a += np.outer(vector, vector)
            b += vector * float(row.y)
            class_counts[k] += 1
            state[row.surface] = [a, b, count + 1, class_counts, day]
    return races, pd.DataFrame(coefficients)


def _leave_race_out(races):
    races = races.copy()
    races["other_races"] = 0
    races["other_median_fast_sec_per_km"] = np.nan
    races["shrink"] = races["variant_fast_sec_per_km"] = 0.
    races["variant_source_day"] = pd.NaT
    flat = races.loc[races.surface.isin(SURFACES) & races.going.notna()]
    for _, block in flat.groupby(["race_date", "venue_code", "surface", "going"], sort=False):
        donors = block.loc[block.donor_eligible]
        for i, row in block.iterrows():
            others = donors.loc[donors.race_id.ne(row.race_id), "residual_fast_sec_per_km"].to_numpy(float)
            n = len(others)
            races.loc[i, "other_races"] = n
            if n < MIN_OTHER:
                continue
            median = float(np.median(others))
            shrink = n / (n + SHRINK_RACES)
            races.loc[i, "other_median_fast_sec_per_km"] = median
            races.loc[i, "shrink"] = shrink
            races.loc[i, "variant_fast_sec_per_km"] = np.clip(median * shrink, -VARIANT_CLIP, VARIANT_CLIP)
            races.loc[i, "variant_source_day"] = row.race_date
    return races


def build_variant(observations, races, entries=None):
    """Return corrected observations, full run audit, race audit, daily coefficients.

    ``observations`` must retain the original061 time/mean/std alongside its z.
    No observation is created or dropped, including unsupported surfaces.
    """
    validate_history(races, entries)
    meta = races.copy().reset_index(drop=True)
    meta["race_date"] = _calendar(meta.race_date)
    meta["surface"] = meta.track_type.map(surface)
    meta["canonical_class"] = [canonical_class(c, g) for c, g in zip(meta.race_class, meta.grade, strict=True)]
    distances = meta.loc[meta.surface.isin(SURFACES), "distance"].to_numpy(float)
    if not np.isfinite(distances).all() or (distances <= 0).any():
        raise ValueError("Positive flat race distance required")
    obs = observations.copy().reset_index(drop=True)
    if obs[KEYS].isna().any().any() or obs.duplicated(KEYS).any():
        raise ValueError("Ambiguous original observation key")
    obs["race_date"] = _calendar(obs.race_date)
    if obs.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Same horse/day in observation pool")
    if "result_status" in obs and not obs.result_status.eq("finished").all():
        raise ValueError("Original observation pool must contain FINISHED rows only")
    numeric = obs[["spdfig_z", "time_s", "cell_mean_before", "cell_std_before"]].to_numpy(float)
    if not np.isfinite(numeric).all() or obs.spdfig_z.abs().gt(5).any() or obs.cell_std_before.le(0).any():
        raise ValueError("Finite original061 observations and positive cell SD required")
    obs["_row"] = np.arange(len(obs))
    runs = obs.merge(meta.drop(columns="race_date"), on="race_id", how="left", validate="many_to_one", indicator=True)
    if not runs._merge.eq("both").all():
        raise ValueError("Observation without history race")
    expected_day = meta.set_index("race_id").race_date.reindex(runs.race_id).to_numpy()
    if not np.array_equal(runs.race_date.to_numpy(), expected_day):
        raise ValueError("Observation/race day mismatch")
    runs = _prior_ability(runs.drop(columns="_merge"))
    stats, coefficients = _fit_races(_race_statistics(runs, meta))
    stats = _leave_race_out(stats)
    runs = runs.merge(stats[["race_id", "variant_fast_sec_per_km", "other_races", "variant_source_day"]], on="race_id", validate="many_to_one")
    runs = runs.sort_values("_row", kind="stable").reset_index(drop=True)
    runs["original_spdfig_z"] = runs.spdfig_z
    runs["adjusted_time_s"] = runs.time_s + runs.variant_fast_sec_per_km * runs.distance / 1000.
    changed = runs.variant_fast_sec_per_km.ne(0)
    runs.loc[changed, "spdfig_z"] = np.clip(
        (runs.loc[changed, "cell_mean_before"] - runs.loc[changed, "adjusted_time_s"]) / runs.loc[changed, "cell_std_before"], -5, 5
    )
    if not np.isfinite(runs.spdfig_z).all() or runs.spdfig_z.abs().gt(5).any():
        raise ValueError("Invalid corrected observation")
    corrected = observations.reset_index(drop=True).copy()
    corrected["spdfig_z"] = runs.spdfig_z.to_numpy(float)
    pd.testing.assert_frame_equal(corrected.drop(columns="spdfig_z"), observations.reset_index(drop=True).drop(columns="spdfig_z"), check_exact=True)
    np.testing.assert_array_equal(corrected.loc[~changed, "spdfig_z"], runs.loc[~changed, "original_spdfig_z"])
    return corrected, runs.drop(columns="_row"), stats, coefficients


def history_features(corrected_observations, targets):
    old = STATIC_BUILDER.history_features(corrected_observations, targets)
    return old[KEYS + STATIC_BUILDER.STATIC + ["speed_last_observation_date"]].rename(
        columns={**dict(zip(STATIC_BUILDER.STATIC, EXTRA, strict=True)), "speed_last_observation_date": "variant_last_observation_date"}
    )
