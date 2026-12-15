"""Frozen research-only binary fits; no production loader or database writes.

Unlike the historical exploration CLI, every category map is fitted on the
annual training partition. Receipts bind row *order*, values, schema, runtime,
seed and model bytes before a successful fit can be reused.
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .records import canonical_frame_sha, identity_sha, require_sha, sha256_bytes
from .store import ArtifactStore

BASELINE_NUM = (
    "odds",
    "q",
    "popularity",
    "odds_rank",
    "q_share_of_fav",
    "fav_q",
    "fav_odds",
    "second_odds",
    "odds_gap12",
    "q_entropy_norm",
    "n_fav_under_2",
    "n_odds_under_10",
    "field_size",
    "distance",
    "race_number",
    "month",
    "dow",
    "prize_money",
    "is_graded",
    "is_last_race",
    "is_first_race",
    "age",
    "frame",
    "horse_number",
    "jockey_weight",
    "is_debut",
    "career_starts",
    "career_wins",
    "career_win_rate",
    "career_top3_rate",
    "prev_finish",
    "prev2_finish",
    "prev3_finish",
    "avg_last3_finish",
    "best_finish_last5",
    "wins_last5",
    "top3_last5",
    "prev_popularity",
    "prev_odds",
    "prev_q",
    "prev_finish_pct",
    "prev_beat_market",
    "prev_field_size",
    "prev_distance",
    "dist_change",
    "class_change",
    "days_since_last",
    "tataki_2",
    "prev_weight",
    "prev_last3f_rank",
    "prev_margin_sec",
    "last_won",
    "jockey_change",
    "jockey_win_rate_365",
    "jockey_starts_365",
    "jockey_win_rate_all",
    "jockey_starts_all",
    "trainer_win_rate_365",
    "trainer_starts_365",
    "trainer_win_rate_all",
    "combo_starts_all",
    "combo_win_rate_all",
    "jockey_excess_365",
    "trainer_excess_365",
    "jockey_excess_all",
    "trainer_excess_all",
)
BASELINE_CAT = (
    "venue_code",
    "track_type",
    "going",
    "weather",
    "race_class_canon",
    "dist_band",
    "sex",
    "prev_running_style",
    "prev_class_canon",
    "prev_track_type",
    "sire_line",
)
BASELINE_FEATURES = BASELINE_NUM + BASELINE_CAT
FIXED_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 1000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "max_bin": 255,
    "num_threads": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
ROUNDS = 300
KEYS = ["race_id", "horse_id"]


def runtime_identity():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lgb.__version__,
    }


def _ordered_sha(frame):
    # canonical_frame_sha deliberately sorts keys; an extra position column
    # binds the actual training/target order used by LightGBM as well.
    data = frame.copy()
    if "race_date" in data:
        data["race_date"] = pd.to_datetime(data.race_date).dt.strftime("%Y-%m-%d")
    data["__training_position179"] = np.arange(len(data), dtype=int)
    return canonical_frame_sha(data)


def _validate_frame(frame, *, year, training):
    if frame.empty or any(c not in frame for c in [*KEYS, "race_date"]):
        raise ValueError("empty or unkeyed training/target frame")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("duplicate/missing training/target keys")
    if not frame.race_id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("race_id must have twelve digits")
    if "horse_number" in frame and frame.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("duplicate horse number")
    dates = pd.to_datetime(frame.race_date, errors="raise")
    if training:
        if dates.dt.year.ge(year).any() or dates.dt.year.lt(2007).any():
            raise ValueError("training must precede the exact target year and start in 2007")
        if "won" not in frame or not frame.won.isin([0, 1]).all():
            raise ValueError("complete binary training labels required")
        totals = frame.won.groupby(frame.race_id).sum()
        if not totals.eq(1).all():
            raise ValueError("training requires complete non-dead-heat races")
        if "complete_results" in frame and not frame.complete_results.eq(True).all():
            raise ValueError("incomplete training results")
    elif not dates.dt.year.eq(year).all():
        raise ValueError("target rows must belong to the exact year")
    if dates.gt(pd.Timestamp("2026-11-08")).any():
        raise ValueError("input exceeds registered upper cutoff")
    if "year" in frame and not np.array_equal(dates.dt.year.to_numpy(), frame.year.to_numpy()):
        raise ValueError("row year/date mismatch")
    if "field_size" in frame:
        expected = frame.groupby("race_id").horse_id.transform("size").to_numpy()
        if not np.array_equal(frame.field_size.to_numpy(), expected):
            raise ValueError("incomplete race field")


def category_maps(train, categorical):
    maps, observed = {}, {}
    for col in categorical:
        raw = train[col].astype("string")
        values = list(pd.unique(raw.dropna()))
        if col.startswith("jrdb179_") and col.endswith("facility_name"):
            counts = raw.value_counts()
            common = [str(x) for x in values if counts[x] >= 50]
            rare = [str(x) for x in values if counts[x] < 50]
            if "__RARE__" in values:
                raise ValueError("reserved rare category token in input")
            vocabulary = common + (["__RARE__"] if rare else [])
            observed[col] = {str(x): str(x) if str(x) in common else "__RARE__" for x in values}
        else:
            vocabulary = [str(x) for x in values]
            observed[col] = {x: x for x in vocabulary}
        maps[col] = {x: i for i, x in enumerate(vocabulary)}
    return maps, observed


def design_matrix(rows, manifest):
    numeric, cats = manifest["numeric"], manifest["categorical"]
    missing = set(numeric + cats) - set(rows.columns)
    if missing:
        raise ValueError(f"model feature columns absent: {sorted(missing)}")
    numbers = (
        rows[numeric]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(dtype=np.float32, na_value=np.nan)
    )
    if np.isinf(numbers).any():
        raise ValueError("infinite numeric model input")
    arrays = [numbers]
    for col in cats:
        tokens = rows[col].astype("string")
        # Only values actually present in the training vocabulary are mapped;
        # unknown test facilities do not inherit the training rare bucket.
        observed = manifest["observed_categories"][col]
        tokens = tokens.map(observed)
        arrays.append(
            tokens.map(manifest["cat_maps"][col]).to_numpy(dtype=np.float32, na_value=np.nan)[
                :, None
            ]
        )
    return np.column_stack(arrays)


@dataclass
class ResearchModel:
    booster: object
    manifest: dict

    def predict(self, rows):
        _validate_frame(rows, year=self.manifest["year"], training=False)
        p = np.asarray(
            self.booster.predict(design_matrix(rows, self.manifest), num_threads=1), float
        )
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("invalid binary model prediction")
        return p


@dataclass
class FitResult:
    predictions: pd.DataFrame
    manifest: dict
    reused: bool = False


def _input_identity(train, target, *, recipe, year, seed, numeric, categorical, identity, smoke):
    return {
        "schema_version": "179-v1",
        "recipe": recipe,
        "year": int(year),
        "seed": int(seed),
        "numeric": list(numeric),
        "categorical": list(categorical),
        "train_sha": _ordered_sha(train),
        "target_sha": _ordered_sha(target),
        "train_keys_sha": _ordered_sha(train[KEYS]),
        "target_keys_sha": _ordered_sha(target[KEYS]),
        "training_cutoff": f"{year - 1}-12-31",
        "params": {**FIXED_PARAMS, "seed": seed},
        "rounds": ROUNDS,
        "runtime": runtime_identity(),
        "model_source_sha": sha256_bytes(Path(__file__).read_bytes()),
        "identity": identity,
        "research_only": True,
        "smoke": smoke,
        "formal_display_eligibility": False,
    }


def fit_model(
    train,
    target,
    *,
    recipe,
    year,
    seed,
    output,
    identity,
    extra_numeric=(),
    extra_categorical=(),
    smoke=False,
):
    """Fit once or verify/reuse exactly matching successful output.

    A smoke uses the same 300-round recipe and an explicit small synthetic data
    flag; it never relaxes chronology, categories or artifact integrity.
    """
    if isinstance(seed, bool) or seed not in range(1, 16):
        raise ValueError("registered seed must be in 1..15")
    if not isinstance(year, int) or year not in range(2019, 2027):
        raise ValueError("registered target year must be 2019..2026")
    _validate_frame(train, year=year, training=True)
    _validate_frame(target, year=year, training=False)
    if not smoke and len(train) < 50000:
        raise ValueError("training requires at least 50,000 starters")
    baseline_contract = identity.get("baseline_feature_contract_sha") or identity.get(
        "metadata", {}
    ).get("baseline_feature_contract_sha")
    if baseline_contract is not None:
        require_sha(baseline_contract)
    elif not smoke:
        raise ValueError("baseline feature contract identity required")
    extras = list(extra_numeric) + list(extra_categorical)
    if len(set(extras)) != len(extras) or any(not c.startswith("jrdb179_") for c in extras):
        raise ValueError("new model columns require the explicit jrdb179_ allowlist")
    numeric, cats = (
        list(BASELINE_NUM) + list(extra_numeric),
        list(BASELINE_CAT) + list(extra_categorical),
    )
    if recipe == "B179" and extras:
        raise ValueError("B179 cannot contain additional groups")
    if recipe != "B179":
        from .features import CATEGORICAL_FEATURES, GROUP_FEATURES

        groups = tuple(recipe.removeprefix("union-").split("-"))
        if (
            any(g not in GROUP_FEATURES for g in groups)
            or len(set(groups)) != len(groups)
            or len(groups) > 2
            or (len(groups) == 2) != recipe.startswith("union-")
        ):
            raise ValueError("recipe outside the fixed five groups/selected union")
        expected = [c for g in groups for c in GROUP_FEATURES[g]]
        if list(extra_numeric) != [c for c in expected if c not in CATEGORICAL_FEATURES] or list(
            extra_categorical
        ) != [c for c in expected if c in CATEGORICAL_FEATURES]:
            raise ValueError("model feature order differs from the registered group recipe")
    bound = _input_identity(
        train,
        target,
        recipe=recipe,
        year=year,
        seed=seed,
        numeric=numeric,
        categorical=cats,
        identity=identity,
        smoke=smoke,
    )
    root = Path(output).resolve()
    store = ArtifactStore(root)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = store.read_json("manifest.json")
        if manifest.get("input_identity_sha") != identity_sha(bound):
            raise ValueError("cached fit identity differs")
        loaded = load_model(root, year=year)
        predictions = store.read_parquet("predictions.parquet")
        if canonical_frame_sha(predictions) != manifest["predictions_sha"]:
            raise ValueError("cached prediction integrity mismatch")
        got = loaded.predict(target)
        if len(got) != len(predictions) or not np.allclose(
            got, predictions.p_raw, atol=1e-12, rtol=0
        ):
            raise ValueError("cached model prediction roundtrip mismatch")
        return FitResult(predictions, manifest, True)
    if any(root.iterdir()):
        raise ValueError("incomplete fit output; explicit failed-attempt namespace required")
    maps, observed = category_maps(train, cats)
    manifest = {
        **bound,
        "cat_maps": maps,
        "observed_categories": observed,
        "input_identity_sha": identity_sha(bound),
        "feature_order": numeric + cats,
        "baseline_feature_contract_sha": baseline_contract,
    }
    x_train, x_target = design_matrix(train, manifest), design_matrix(target, manifest)
    started = time.monotonic()
    data = lgb.Dataset(
        x_train,
        label=train.won.to_numpy(float),
        categorical_feature=list(range(len(numeric), len(numeric) + len(cats))),
        free_raw_data=True,
    )
    booster = lgb.train(manifest["params"], data, num_boost_round=ROUNDS)
    p = np.asarray(booster.predict(x_target, num_threads=1), float)
    raw = booster.model_to_string().encode()
    store.write_bytes("model.txt", raw)
    loaded = lgb.Booster(model_str=raw.decode())
    p_again = np.asarray(loaded.predict(x_target, num_threads=1), float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("invalid trained probabilities")
    difference = float(np.max(np.abs(p_again - p)))
    if difference > 1e-12:
        raise ValueError("saved booster roundtrip mismatch")
    predictions = (
        target[
            [c for c in ("race_id", "horse_id", "horse_number", "race_date", "year") if c in target]
        ]
        .reset_index(drop=True)
        .copy()
    )
    predictions["p_raw"] = p
    manifest.update(
        model_sha=sha256_bytes(raw),
        predictions_sha=canonical_frame_sha(predictions),
        elapsed_s=time.monotonic() - started,
        actual_iterations=booster.current_iteration(),
        roundtrip_max_abs_difference=difference,
    )
    store.write_parquet("predictions.parquet", predictions)
    store.write_json("manifest.json", manifest)
    return FitResult(predictions, manifest)


def load_model(output, *, year):
    path = Path(output).resolve()
    if not path.is_dir() or not (path / "manifest.json").is_file():
        raise ValueError("no exact-year research model")
    store = ArtifactStore(path)
    manifest = store.read_json("manifest.json")
    if manifest.get("schema_version") != "179-v1" or manifest.get("year") != year:
        raise ValueError("no exact-year research model")
    if manifest.get("runtime") != runtime_identity() or manifest.get(
        "model_source_sha"
    ) != sha256_bytes(Path(__file__).read_bytes()):
        raise ValueError("research model code/runtime identity differs")
    if (
        manifest.get("params") != {**FIXED_PARAMS, "seed": manifest.get("seed")}
        or manifest.get("rounds") != ROUNDS
        or manifest.get("feature_order")
        != manifest.get("numeric", []) + manifest.get("categorical", [])
    ):
        raise ValueError("research model recipe differs")
    raw = store.read_bytes("model.txt", expected_sha=manifest["model_sha"])
    return ResearchModel(lgb.Booster(model_str=raw.decode()), manifest)


def verify_v5(
    rows, saved_predictions, *, ensemble_dir, year, version="mev-ens15-jrdb-v5", tolerance=1e-12
):
    """Read a V5 artifact and reproduce its saved rows, without fitting anything."""
    from horseracing_training.market_ev import EnsembleMarketEvModel

    if tolerance != 1e-12:
        raise ValueError("V5 parity tolerance is frozen")
    if rows.empty:
        raise ValueError("no V5 rows to verify")
    for frame in (rows, saved_predictions):
        if frame.duplicated(KEYS).any():
            raise ValueError("duplicate V5 parity keys")
    if not rows[KEYS].reset_index(drop=True).equals(saved_predictions[KEYS].reset_index(drop=True)):
        raise ValueError("V5 parity population/order differs")
    ensemble = EnsembleMarketEvModel.load(ensemble_dir, version)
    path = Path(ensemble_dir) / f"ensemble_{year}.json"
    if not path.is_file():
        raise ValueError("no exact-year V5 artifact")
    members, sha = ensemble.load_members(path)
    matrix = ensemble.design_matrix(rows)
    got = np.mean([b.predict(matrix, num_threads=1) for b in members], axis=0)
    column = next((c for c in ("p_raw", "p_ens", "win_prob") if c in saved_predictions), None)
    if column is None:
        raise ValueError("saved V5 probabilities absent")
    want = saved_predictions[column].to_numpy(float)
    if not np.isfinite(want).all() or not np.isfinite(got).all():
        raise ValueError("non-finite V5 probabilities")
    diff = float(np.max(np.abs(got - want))) if len(want) else float("inf")
    return {
        "reproducible": diff <= tolerance,
        "max_abs_difference": diff,
        "manifest_sha": sha,
        "year": year,
        "new_fits": 0,
    }
