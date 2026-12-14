"""Frozen native-source inference. No DB, HTTP, fit, or legacy-model fallback."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import head_display210
from horseracing_training.jrdb_feature_cycle179.features import (
    GROUP_FEATURES,
    validate_morning_freeze,
)
from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES, design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.market_ev import build_features

from . import runner
from .contract import CONTRACT_SHA, VERSION, require_model_contract
from .dataset import native_frame_sha
from .schema import finalize_native_features

SEEDS = {"win77": 15, "win100": 15, "top2": 3, "top3": 3}
SERVING_FROM, SERVING_THROUGH = dt.date(2026, 11, 9), dt.date(2026, 12, 31)
SHA = re.compile(r"[a-f0-9]{64}")
KEYS = ["race_id", "horse_id", "horse_number"]
SK_TIME_BLEND_POLICY = {
    "version": "sk201-by-scheduled-post-v1",
    "early_threshold_seconds": 3600,
    "early_conditional_weight": 0.648,
    "default_conditional_weight": 0.5,
}


class NativeUnavailable(ValueError):
    """A fixed unavailable reason, with no fallback to another source contract."""


def require(value, reason):
    if not value:
        raise NativeUnavailable(reason)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path, expected=None):
    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)) and path.is_file(),
        "FROZEN_FILE_REQUIRED",
    )
    raw = path.read_bytes()
    require(expected is None or hashlib.sha256(raw).hexdigest() == expected, "FROZEN_FILE_CHANGED")
    try:
        value = json.loads(raw)
    except ValueError:
        raise NativeUnavailable("FROZEN_JSON_INVALID") from None
    require(isinstance(value, dict), "FROZEN_JSON_OBJECT_REQUIRED")
    return value


def _semantic(value, key, reason):
    require(value.get(key) == identity_sha({k: v for k, v in value.items() if k != key}), reason)


def _contract(value):
    try:
        require_model_contract(value)
    except ValueError:
        raise NativeUnavailable("NATIVE_SOURCE_CONTRACT_REQUIRED") from None


@dataclass(frozen=True)
class NativeSeed:
    manifest: dict
    booster: object
    completed_receipt_sha: str


@dataclass(frozen=True)
class NativeProduction:
    registration: dict
    quality: dict
    activation: dict
    heads: dict[str, tuple[NativeSeed, ...]]
    binding: dict


@dataclass(frozen=True)
class NativePrediction:
    frame: pd.DataFrame
    audit: dict
    clr_snapshot: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None


def required_code_paths():
    """Exact inference implementation files to pin in the activation artifact."""
    from horseracing_live import jrdb_shadow_index179 as index
    from horseracing_live import source_exclusive180 as live
    from horseracing_live import source_exclusive180_seal as seal
    from horseracing_training import market_ev
    from horseracing_training.jrdb_feature_cycle179 import availability, binding, features, model

    from . import dataset, schema

    return {
        str(Path(p).resolve())
        for p in (
            __file__,
            live.__file__,
            seal.__file__,
            dataset.__file__,
            market_ev.__file__,
            runner.__file__,
            model.__file__,
            features.__file__,
            availability.__file__,
            binding.__file__,
            index.__file__,
            schema.__file__,
        )
    }


def _code_pins(activation):
    pins = activation.get("code_hashes", {})
    required = required_code_paths()
    if activation.get("jrdb112_adoption") is not None:
        from horseracing_eval import jrdb_production183
        from scripts.jrdb_production183 import model, morning

        required.update(
            str(Path(m.__file__).resolve()) for m in (model, morning, jrdb_production183)
        )
    if activation.get("jrdb_b50_adoption") is not None:
        from horseracing_eval import jrdb_production187
        from scripts.jrdb_production187 import model as blend_model
        from scripts.jrdb_production187 import past

        required.update(
            str(Path(m.__file__).resolve()) for m in (blend_model, past, jrdb_production187)
        )
        required.update(past.required_code_paths())
    if activation.get("jrdb_clr_adoption") is not None:
        from horseracing_eval import jrdb_production191
        from scripts.jrdb_production191 import model as clr_model, relative

        required.update(
            str(Path(m.__file__).resolve()) for m in (clr_model, relative, jrdb_production191)
        )
        required.update(relative.required_code_paths())
    if activation.get("jrdb_sk_adoption") is not None:
        from horseracing_eval import jrdb_production201
        from scripts.jrdb_loop_probe197 import common, features_k, features_s
        from scripts.jrdb_production201 import features, model, sources

        required.update(str(Path(module.__file__).resolve()) for module in
                        (jrdb_production201, common, features_k, features_s, features, model, sources))
    if activation.get("jrdb_sk10am_adoption") is not None:
        from horseracing_eval import jrdb_production203
        from scripts.jrdb_production203 import model as early_model

        required.update(str(Path(m.__file__).resolve()) for m in (jrdb_production203, early_model))
    if activation.get("jrdb_sk_market_adoption") is not None:
        from horseracing_eval import jrdb_production204
        from scripts.jrdb_production204 import model as market_model
        from scripts.jrdb_race_probe190 import objective

        required.update(
            str(Path(m.__file__).resolve()) for m in (jrdb_production204, market_model, objective)
        )
    if activation.get(head_display210.KEY) is not None:
        required.add(str(Path(head_display210.__file__).resolve()))
    require(
        isinstance(pins, dict) and required <= set(pins), "NATIVE_INFERENCE_SOURCE_PINS_MISSING"
    )
    for path, digest in pins.items():
        require(
            SHA.fullmatch(str(digest)) is not None and file_sha(path) == digest,
            "NATIVE_INFERENCE_SOURCE_CHANGED",
        )


def load_native_production(
    registration_path,
    *,
    expected_registration_file_sha,
    quality_path,
    expected_quality_file_sha,
    activation,
    expected_activation_sha,
    booster_factory=None,
):
    """Load exact 2026 completed jobs and their own train-only categorical maps."""
    for digest in (
        expected_registration_file_sha,
        expected_quality_file_sha,
        expected_activation_sha,
    ):
        require(SHA.fullmatch(str(digest)) is not None, "EXPLICIT_PRODUCTION_PIN_REQUIRED")
    require(identity_sha(activation) == expected_activation_sha, "ACTIVATION_CHANGED")
    _contract(activation)
    require(
        activation.get("status") == "ACTIVE"
        and activation.get("model_year") == 2026
        and activation.get("serving_from") == SERVING_FROM.isoformat()
        and activation.get("serving_through") == SERVING_THROUGH.isoformat()
        and activation.get("legacy_model_fallback_allowed") is False,
        "NATIVE_ACTIVATION_NOT_COMPATIBLE",
    )
    _code_pins(activation)
    _read(registration_path, expected_registration_file_sha)
    try:
        reg = runner.validate_registration(registration_path)
    except (ValueError, KeyError, OSError):
        raise NativeUnavailable("TRAINING_REGISTRATION_NOT_VALID") from None
    quality = _read(quality_path, expected_quality_file_sha)
    _contract(quality)
    require(
        quality.get("status") == "PASS"
        and quality.get("registration_sha") == reg["registration_sha"]
        and activation.get("registration_sha") == reg["registration_sha"]
        and activation.get("quality_file_sha") == expected_quality_file_sha,
        "NATIVE_QUALITY_OR_ACTIVATION_DIFFERS",
    )
    passes = quality.get("heads", {})
    require(
        set(passes) == set(SEEDS)
        and all(v in {"PASS", "FAIL", "INSUFFICIENT"} for v in passes.values())
        and any(passes[h] == "PASS" for h in ("win77", "win100")),
        "NO_QUALIFIED_NATIVE_WIN_HEAD",
    )
    pins = activation.get("completed_receipt_shas", {})
    require(
        set(pins) == set(SEEDS)
        and all(
            isinstance(pins[h], list)
            and len(pins[h]) == count
            and len(set(pins[h])) == count
            and all(SHA.fullmatch(str(s)) for s in pins[h])
            for h, count in SEEDS.items()
        ),
        "ACTIVATION_SEED_RECEIPTS_INCOMPLETE",
    )
    root = Path(reg["artifact_root"]).absolute()
    factory = booster_factory or (lambda raw: lgb.Booster(model_str=raw.decode("utf-8")))
    heads = {}
    for head, count in SEEDS.items():
        seeds = []
        for seed in range(1, count + 1):
            job = {"year": 2026, "head": head, "seed": seed}
            done = _read(root / "completed" / f"{head}/year=2026/seed={seed}.json")
            _semantic(done, "receipt_sha", "COMPLETED_RECEIPT_CHANGED")
            require(
                done.get("status") == "COMPLETED"
                and done.get("job") == job
                and done.get("registration_sha") == reg["registration_sha"]
                and done["receipt_sha"] == pins[head][seed - 1],
                "COMPLETED_SEED_BINDING_DIFFERS",
            )
            output = Path(done.get("output", ""))
            require(
                not output.is_absolute()
                and len(output.parts) == 3
                and output.parts[0] == "attempts"
                and output.parts[1].isdigit()
                and output.parts[2] == "fit",
                "COMPLETED_PATH_NOT_REGISTERED",
            )
            require(
                set(done.get("files", {})) == {str(output / name) for name in runner.FIT_FILES},
                "COMPLETED_FILE_SET_DIFFERS",
            )
            for name, digest in done["files"].items():
                path = root / name
                require(
                    not any(p.is_symlink() for p in (path, *path.parents))
                    and path.is_file()
                    and file_sha(path) == digest,
                    "COMPLETED_ARTIFACT_CHANGED",
                )
            manifest = _read(root / output / "manifest.json")
            _semantic(manifest, "manifest_sha", "MODEL_MANIFEST_CHANGED")
            _contract(manifest)
            numeric, categorical = runner.features_for(head)
            features = numeric + categorical
            require(
                manifest.get("job") == job
                and manifest.get("schema_version") == "source-exclusive180-model-v1"
                and manifest.get("head") == head
                and manifest.get("year") == 2026
                and manifest.get("seed") == seed
                and manifest.get("registration_sha") == reg["registration_sha"]
                and manifest.get("features") == features
                and manifest.get("numeric") == numeric
                and manifest.get("categorical") == categorical
                and manifest.get("training_cutoff") == "2025-12-31"
                and manifest.get("rounds") == 300
                and manifest.get("smoke") is False
                and type(manifest.get("training_rows")) is int
                and manifest["training_rows"] >= 50000
                and type(manifest.get("target_rows")) is int
                and manifest["target_rows"] > 0
                and isinstance(manifest.get("native_roundtrip_max_abs_diff"), (int, float))
                and 0 <= manifest["native_roundtrip_max_abs_diff"] <= 1e-12
                and manifest.get("runtime") == reg["runtime"]
                and manifest.get("params") == {**runner.FIXED_PARAMS, "seed": seed},
                "NATIVE_SEED_PROFILE_DIFFERS",
            )
            bound = {
                "job": job,
                "registration_sha": reg["registration_sha"],
                "source_contract_sha": CONTRACT_SHA,
                "rows_file_sha": reg["rows_file_sha"],
                "smoke": False,
            }
            require(
                manifest.get("fit_identity") == identity_sha(bound), "NATIVE_FIT_IDENTITY_DIFFERS"
            )
            require(
                manifest.get("model_sha")
                == done.get("model_sha")
                == done["files"][str(output / "model.txt")]
                and manifest.get("feature_spec_sha")
                == done["files"][str(output / "feature_spec.json")]
                and manifest.get("prediction_file_sha")
                == done["files"][str(output / "predictions.parquet")],
                "NATIVE_ARTIFACT_HASH_BINDING_DIFFERS",
            )
            require(
                done.get("manifest_sha") == done["files"][str(output / "manifest.json")],
                "COMPLETED_MANIFEST_FILE_BINDING_DIFFERS",
            )
            spec = _read(root / output / "feature_spec.json")
            require(
                spec
                == {
                    "features": features,
                    "cat_maps": manifest.get("cat_maps"),
                    "head": head,
                    "year": 2026,
                    "seed": seed,
                    "training_cutoff": "2025-12-31",
                    "source_contract_sha": CONTRACT_SHA,
                },
                "NATIVE_FEATURE_SPEC_DIFFERS",
            )
            require(
                set(manifest.get("cat_maps", {})) == set(categorical)
                and set(manifest.get("observed_categories", {})) == set(categorical),
                "TRAIN_ONLY_CATEGORY_MAPS_REQUIRED",
            )
            for column in categorical:
                mapping, observed = (
                    manifest["cat_maps"][column],
                    manifest["observed_categories"][column],
                )
                require(
                    isinstance(mapping, dict)
                    and isinstance(observed, dict)
                    and set(observed.values()) <= set(mapping)
                    and sorted(mapping.values()) == list(range(len(mapping))),
                    "NATIVE_CATEGORY_MAP_INVALID",
                )
            raw = (root / output / "model.txt").read_bytes()
            require(
                hashlib.sha256(raw).hexdigest() == manifest["model_sha"],
                "NATIVE_MODEL_BYTES_CHANGED",
            )
            booster = factory(raw)
            require(
                booster.feature_name() == features
                and booster.num_feature() == len(features)
                and booster.current_iteration() == manifest.get("actual_iterations")
                and 1 <= booster.current_iteration() <= 300,
                "NATIVE_BOOSTER_PROFILE_DIFFERS",
            )
            seeds.append(NativeSeed(manifest, booster, done["receipt_sha"]))
        heads[head] = tuple(seeds)
    pins = dict(pins)
    if activation.get("jrdb112_adoption") is not None:
        from scripts.jrdb_production183.model import load_head

        heads["win112"] = load_head(activation["jrdb112_adoption"], booster_factory=factory)
        pins["win112"] = [s.completed_receipt_sha for s in heads["win112"]]
    if activation.get("jrdb_b50_adoption") is not None:
        from scripts.jrdb_production187.model import load_head as load_past_head

        heads["win128"] = load_past_head(activation["jrdb_b50_adoption"], booster_factory=factory)
        pins["win128"] = [s.completed_receipt_sha for s in heads["win128"]]
    if activation.get("jrdb_clr_adoption") is not None:
        from scripts.jrdb_production191.model import load_head as load_clr_head

        heads["winCLR"] = load_clr_head(activation["jrdb_clr_adoption"], booster_factory=factory)
        pins["winCLR"] = [s.completed_receipt_sha for s in heads["winCLR"]]
    if activation.get("jrdb_sk_adoption") is not None:
        from scripts.jrdb_production201.model import load_head as load_sk_head

        heads["winSK"] = load_sk_head(activation["jrdb_sk_adoption"], booster_factory=factory)
        pins["winSK"] = [s.completed_receipt_sha for s in heads["winSK"]]
    if activation.get("jrdb_sk10am_adoption") is not None:
        from scripts.jrdb_production203.model import load_head as load_early_sk_head

        heads["winSK10"] = load_early_sk_head(activation, booster_factory=factory)
        pins["winSK10"] = [s.completed_receipt_sha for s in heads["winSK10"]]
    if activation.get("jrdb_sk_market_adoption") is not None:
        from scripts.jrdb_production204.model import load_heads as load_market_heads

        market_heads = load_market_heads(activation, booster_factory=factory)
        heads.update(market_heads)
        pins.update({h: [s.completed_receipt_sha for s in seeds] for h, seeds in market_heads.items()})
    binding = {
        "source_contract_sha": CONTRACT_SHA,
        "registration_file_sha": expected_registration_file_sha,
        "registration_sha": reg["registration_sha"],
        "quality_file_sha": expected_quality_file_sha,
        "quality_semantic_sha": identity_sha(quality),
        "activation_sha": expected_activation_sha,
        "completed_receipt_shas": pins,
        "model_manifest_shas": {
            h: [x.manifest["manifest_sha"] for x in ss] for h, ss in heads.items()
        },
        "model_shas": {h: [x.manifest["model_sha"] for x in ss] for h, ss in heads.items()},
    }
    binding["binding_sha"] = identity_sha(binding)
    return NativeProduction(reg, quality, activation, heads, binding)


def build_native_live_features(projection):
    """Use the native dataset numerical recipe and exactly its missing-person mask."""
    from horseracing_live.source_exclusive180 import validate_native_live_projection

    try:
        validate_native_live_projection(projection)
    except ValueError:
        raise NativeUnavailable("NATIVE_LIVE_PROJECTION_NOT_VERIFIED") from None
    full = build_features(projection.raw_rows.copy(deep=True))
    for kind in ("jockey", "trainer"):
        columns = [
            c for c in BASELINE_FEATURES if c.startswith(kind + "_") and c != "jockey_weight"
        ]
        full.loc[full[kind + "_id"].isna(), columns] = np.nan
    full.loc[
        full.jockey_id.isna() | full.trainer_id.isna(),
        [c for c in BASELINE_FEATURES if c.startswith("combo_")],
    ] = np.nan
    keys = projection.current_rows[KEYS]
    current = keys.merge(full, on=KEYS, how="left", validate="one_to_one", indicator=True)
    require(
        current._merge.eq("both").all()
        and len(current) == len(keys)
        and set(BASELINE_FEATURES) <= set(current),
        "NATIVE_LIVE_FEATURE_FIELD_DIFFERS",
    )
    current = (
        current.drop(columns="_merge")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    return finalize_native_features(current)


def _additions(projection, additions, activation):
    """The strict 09:00 source audit seal is required for native 100 features."""
    if additions is None:
        return None, "NO_VERIFIED_T2M1_MORNING_SEAL"
    try:
        from horseracing_live.jrdb_shadow_index179 import strict_morning_seal

        freeze = additions["freeze"]
        validate_morning_freeze(freeze)
        require(
            freeze.eligible
            and freeze.mode == "point_in_time"
            and freeze.day.isoformat() == projection.audit["day"]
            and freeze.completed_at <= dt.datetime.fromisoformat(projection.audit["cutoff"])
            and freeze.schema_sha == activation.get("additional_schema_sha")
            and freeze.builder_sha == activation.get("additional_builder_sha"),
            "T2M1_FREEZE_NOT_REGISTERED",
        )
        extra = [c for g in ("T2", "M1") for c in GROUP_FEATURES[g]]
        require(set(extra) <= set(freeze.frame), "T2M1_GROUPS_INCOMPLETE")
        decisions = additions["authorization_decisions"]
        expected_review = activation.get("trusted_t2_review_sha")
        require(SHA.fullmatch(str(expected_review)) is not None, "T2_REVIEW_NOT_REGISTERED")
        result = strict_morning_seal(
            day=freeze.day,
            started_at=freeze.started_at,
            completed_at=freeze.completed_at,
            frame_sha=native_frame_sha(freeze.frame),
            trusted_review_sha=expected_review,
            authorization_decisions=decisions,
            existing_seal=additions["seal"],
        )
        require(result.status == "SEALED", "T2M1_STRICT_SEAL_NOT_VALID")
        expected = set(map(tuple, projection.current_rows[KEYS].itertuples(index=False, name=None)))
        frame = freeze.frame
        require(not frame.duplicated(KEYS).any(), "T2M1_DUPLICATE_FIELD")
        got = set(map(tuple, frame[KEYS].itertuples(index=False, name=None)))
        require(expected <= got, "T2M1_CURRENT_FIELD_MISSING")
        auth = {
            (x.observation["race_id"], x.observation["horse_id"], x.observation["horse_number"])
            for x in decisions
        }
        require(expected <= auth, "T2M1_AUTHORIZED_FIELD_MISSING")
        for x in decisions:
            require(
                x.observation.get("selected_kyi_member_sha") is not None
                and x.observation["selected_kyi_member_sha"]
                in projection.audit.get("entry_raw_sha256", {}).values(),
                "T2M1_KYI_SOURCE_DIFFERS",
            )
        return frame[KEYS + extra], "VERIFIED_T2M1"
    except (ValueError, TypeError, KeyError, AttributeError):
        return None, "NO_VERIFIED_T2M1_MORNING_SEAL"


def _mean(seeds, rows):
    values = []
    for item in seeds:
        _semantic(item.manifest, "manifest_sha", "LOADED_NATIVE_MANIFEST_CHANGED")
        prediction = np.asarray(
            item.booster.predict(design_matrix(rows, item.manifest), num_threads=1), float
        )
        require(
            prediction.shape == (len(rows),)
            and np.isfinite(prediction).all()
            and ((prediction >= 0) & (prediction <= 1)).all(),
            "NATIVE_PROBABILITY_INVALID",
        )
        values.append(prediction)
    return np.mean(values, axis=0)


def _live_clock(projection, clock):
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None and now.utcoffset() is not None,
        "NATIVE_PREDICTION_CLOCK_INVALID",
    )
    captured = dt.datetime.fromisoformat(projection.audit["cutoff"])
    posts = projection.audit.get("post_times", {})
    require(
        posts and set(posts) == set(projection.audit["race_ids"]),
        "NATIVE_POST_TIME_BINDING_MISSING",
    )
    require(
        captured <= now and all(now < dt.datetime.fromisoformat(p) for p in posts.values()),
        "NATIVE_PREDICTION_OUTSIDE_RACE_WINDOW",
    )
    observations = pd.to_datetime(projection.current_rows.horse_row_updated_at, utc=True)
    require(
        observations.notna().all()
        and ((pd.Timestamp(now) - observations).dt.total_seconds() <= 30).all(),
        "NATIVE_LIVE_QUOTE_EXPIRED",
    )
    return now


def _sk_blend(activation, output, parent112, parent_sk, post_times, computed_at):
    """Select the blend per race at the same timestamp stored on the receipt."""
    policy = activation.get("sk_time_blend_policy")
    half_weights = {"win112": 0.5, "winSK": 0.5}
    if policy is None:
        return 0.5 * parent112 + 0.5 * parent_sk, {"weights": half_weights}
    require(policy == SK_TIME_BLEND_POLICY, "SK_TIME_BLEND_POLICY_INVALID")
    threshold = dt.timedelta(seconds=policy["early_threshold_seconds"])
    rate_by_race = {}
    details = {}
    for race_id in output.race_id.unique():
        post = dt.datetime.fromisoformat(post_times[race_id])
        remaining = post - computed_at
        rate = policy["early_conditional_weight"] if remaining > threshold else policy["default_conditional_weight"]
        rate_by_race[race_id] = rate
        details[race_id] = {
            "scheduled_post_at": post.isoformat(),
            "seconds_to_post": remaining.total_seconds(),
            "weights": {"win112": 1.0 - rate, "winSK": rate},
        }
    rates = output.race_id.map(rate_by_race).to_numpy(float)
    uniform_weights = next(iter(details.values()))["weights"] if len(set(rate_by_race.values())) == 1 else None
    return (1.0 - rates) * parent112 + rates * parent_sk, {
        "weights": uniform_weights,
        "time_policy": policy.copy(),
        "computed_at": computed_at.isoformat(),
        "by_race": details,
    }


def _sk_early_races(post_times, at):
    threshold = SK_TIME_BLEND_POLICY["early_threshold_seconds"]
    return {rid for rid, post in post_times.items() if (dt.datetime.fromisoformat(post) - at).total_seconds() > threshold}


def predict_native(
    production, projection, *, additions=None, capture_clr=False, clock=lambda: dt.datetime.now(dt.UTC)
):
    """Return unnormalized native win/place probabilities, hiding inconsistent heads."""
    from horseracing_eval import jrdb_production204

    require(isinstance(production, NativeProduction), "NATIVE_PRODUCTION_REQUIRED")
    require(
        identity_sha(production.activation) == production.binding.get("activation_sha"),
        "LOADED_ACTIVATION_CHANGED",
    )
    _semantic(production.binding, "binding_sha", "LOADED_MODEL_BINDING_CHANGED")
    _semantic(production.registration, "registration_sha", "LOADED_REGISTRATION_CHANGED")
    require(
        identity_sha(production.quality) == production.binding.get("quality_semantic_sha"),
        "LOADED_QUALITY_CHANGED",
    )
    expected_seeds = dict(SEEDS)
    if production.activation.get("jrdb112_adoption") is not None:
        expected_seeds["win112"] = 15
    if production.activation.get("jrdb_b50_adoption") is not None:
        expected_seeds["win128"] = 15
    if production.activation.get("jrdb_clr_adoption") is not None:
        expected_seeds["winCLR"] = 15
    if production.activation.get("jrdb_sk_adoption") is not None:
        expected_seeds["winSK"] = 15
    if production.activation.get("jrdb_sk10am_adoption") is not None:
        expected_seeds["winSK10"] = 15
    if production.activation.get("jrdb_sk_market_adoption") is not None:
        expected_seeds.update(winSK204=15, marketSK204=3)
    if production.activation.get(jrdb_production204.ANNUAL_KEY) is not None:
        expected_seeds[jrdb_production204.ANNUAL_HEAD] = 15
    require(set(production.heads) == set(expected_seeds), "LOADED_NATIVE_HEAD_SET_CHANGED")
    for head, count in expected_seeds.items():
        seeds = production.heads[head]
        require(
            len(seeds) == count
            and [s.manifest.get("manifest_sha") for s in seeds]
            == production.binding["model_manifest_shas"][head]
            and [s.completed_receipt_sha for s in seeds]
            == production.binding["completed_receipt_shas"][head]
            and [s.manifest.get("model_sha") for s in seeds]
            == production.binding["model_shas"][head],
            "LOADED_NATIVE_SEEDS_CHANGED",
        )
        for item in seeds:
            _semantic(item.manifest, "manifest_sha", "LOADED_NATIVE_MANIFEST_CHANGED")
    if production.activation.get("jrdb_clr_adoption") is not None:
        require(
            production.quality.get("blended_heads") == {"winB50": "PASS", "winCLR": "PASS"},
            "CLR_QUALITY_NOT_PASS",
        )
    _code_pins(production.activation)
    day = dt.date.fromisoformat(projection.audit["day"])
    early_head = jrdb_production204.active_early_head(production.activation, day)
    use_annual = jrdb_production204.annual_winner_applies(production.activation, day)

    require(SERVING_FROM <= day <= SERVING_THROUGH, "NATIVE_SERVING_DATE_NOT_REGISTERED")
    require(
        projection.audit.get("history_raw_rows_sha")
        == production.activation.get("history_raw_rows_sha"),
        "NATIVE_HISTORY_ACTIVATION_DIFFERS",
    )
    from horseracing_live.source_exclusive180 import validate_native_live_projection

    try:
        validate_native_live_projection(projection)
    except ValueError:
        raise NativeUnavailable("NATIVE_LIVE_PROJECTION_NOT_VERIFIED") from None
    started = _live_clock(projection, clock)
    full = build_native_live_features(projection)
    require(full.race_ok.fillna(False).astype(bool).all(), "NATIVE_CURRENT_FIELD_NOT_QUALIFIED")
    extra, extra_reason = _additions(projection, additions, production.activation)
    quality = production.quality["heads"]
    if extra is not None and quality["win100"] == "PASS":
        rows = full.merge(extra, on=KEYS, how="left", validate="one_to_one")
        head = "win100"
        if production.activation.get("jrdb112_adoption") is not None:
            from horseracing_eval.jrdb_production183 import head_quality
            from scripts.jrdb_production183.morning import validate_workout

            try:
                workout = validate_workout(
                    projection, additions.get("workout"), production.activation
                )
                require(
                    head_quality(production.quality, "win112") == "PASS", "JRDB112_QUALITY_NOT_PASS"
                )
                require(not workout.duplicated(KEYS).any(), "JRDB112_DUPLICATE_FIELD")
                expected = set(map(tuple, rows[KEYS].itertuples(index=False, name=None)))
                require(
                    expected <= set(map(tuple, workout[KEYS].itertuples(index=False, name=None))),
                    "JRDB112_FIELD_INCOMPLETE",
                )
                rows = rows.merge(
                    workout[KEYS + list(GROUP_FEATURES["T1"])],
                    on=KEYS,
                    how="left",
                    validate="one_to_one",
                )
                head, extra_reason = "win112", "VERIFIED_T2M1_T1"
            except (ValueError, TypeError, KeyError, AttributeError):
                extra_reason = "VERIFIED_T2M1_NO_VERIFIED_T1"
    else:
        require(quality["win77"] == "PASS", "NO_AVAILABLE_QUALIFIED_NATIVE_WIN_HEAD")
        rows, head = full, "win77"
    output = rows[KEYS + ["race_date", "odds"]].copy()
    output["p_raw"] = _mean(production.heads[head], rows)
    blend_audit = None
    relative_audit = None
    sk_audit = None
    clr_snapshot = None
    if head == "win112" and production.activation.get("jrdb_b50_adoption") is not None:
        from horseracing_eval.jrdb_production187 import head_quality as blend_quality
        from scripts.jrdb_production187.past import validate_past

        # Only input availability may select the unchanged112 fallback. An invalid
        # promoted model or probability is a global refusal, outside this catch.
        try:
            past_frame = validate_past(projection, additions.get("past"), production.activation)
            require(not past_frame.duplicated(KEYS).any(), "B50_PAST_FIELD_DUPLICATE")
            expected = set(map(tuple, rows[KEYS].itertuples(index=False, name=None)))
            require(
                expected <= set(map(tuple, past_frame[KEYS].itertuples(index=False, name=None))),
                "B50_PAST_FIELD_INCOMPLETE",
            )
            from scripts.jrdb_production187.past import P_FEATURES

            blended_rows = rows.merge(
                past_frame[KEYS + list(P_FEATURES)], on=KEYS, how="left", validate="one_to_one"
            )
        except (ValueError, TypeError, KeyError, AttributeError):
            extra_reason = "VERIFIED_T2M1_T1_NO_VERIFIED_PAST"
            blend_audit = {"status": "UNAVAILABLE", "reason": "NO_VERIFIED_PAST_INPUTS"}
        else:
            require(
                blend_quality(production.quality, "winB50") == "PASS",
                "B50_QUALITY_NOT_PASS",
            )
            parent112 = output.p_raw.to_numpy(float).copy()
            parent128 = _mean(production.heads["win128"], blended_rows)
            output["p_raw"] = 0.5 * parent112 + 0.5 * parent128
            blend_audit = {
                "status": "BLENDED",
                "weights": {"win112": 0.5, "win128": 0.5},
                "parent112_features_sha": native_frame_sha(rows),
                "parent112_probability_sha": hashlib.sha256(
                    parent112.astype("<f8").tobytes()
                ).hexdigest(),
                "parent128_probability_sha": hashlib.sha256(
                    parent128.astype("<f8").tobytes()
                ).hexdigest(),
                "past_input_audit": additions["past"].get("audit", {}),
            }
            rows, head, extra_reason = blended_rows, "winB50", "VERIFIED_T2M1_T1_PAST_B50"
    if head == "winB50" and production.activation.get("jrdb_clr_adoption") is not None:
        from horseracing_eval.jrdb_production191 import head_quality as clr_quality
        from scripts.jrdb_production191.model import mean_prediction
        from scripts.jrdb_production191.relative import R_FEATURES, validate_relative

        # Missing or unprovable inputs retain the exact B50 calculation above.
        # Native model/profile failures remain global refusals outside this catch.
        try:
            relative_frame = validate_relative(
                projection, additions.get("relative"), production.activation
            )
            require(not relative_frame.duplicated(KEYS).any(), "CLR_RELATIVE_FIELD_DUPLICATE")
            expected = set(map(tuple, rows[KEYS].itertuples(index=False, name=None)))
            require(
                expected <= set(map(tuple, relative_frame[KEYS].itertuples(index=False, name=None))),
                "CLR_RELATIVE_FIELD_INCOMPLETE",
            )
            clr_rows = rows.merge(
                relative_frame[KEYS + list(R_FEATURES)],
                on=KEYS,
                how="left",
                validate="one_to_one",
            )
        except (ValueError, TypeError, KeyError, AttributeError):
            extra_reason = "VERIFIED_B50_NO_VERIFIED_RELATIVE"
            relative_audit = {"status": "UNAVAILABLE", "reason": "NO_VERIFIED_RELATIVE_INPUTS"}
        else:
            require(clr_quality(production.quality, "winCLR") == "PASS", "CLR_QUALITY_NOT_PASS")
            parent_clr = mean_prediction(production.heads["winCLR"], clr_rows)
            output["p_raw"] = 0.5 * parent112 + 0.5 * parent_clr
            relative_audit = {
                "status": "BLENDED",
                "weights": {"win112": 0.5, "winCLR": 0.5},
                "conditional_link": "per_seed_raw_score_race_softmax_then_mean15",
                "parent112_probability_sha": hashlib.sha256(
                    parent112.astype("<f8").tobytes()
                ).hexdigest(),
                "parentCLR_probability_sha": hashlib.sha256(
                    parent_clr.astype("<f8").tobytes()
                ).hexdigest(),
                "prediction_universe_sha": native_frame_sha(rows[KEYS]),
                "relative_input_audit": additions["relative"].get("audit", {}),
            }
            rows, head, extra_reason = clr_rows, "winCLR", "VERIFIED_T2M1_T1_PAST_RELATIVE_CLR"
            if capture_clr:
                clr_snapshot = (clr_rows, parent112, parent_clr)
    parent_early_sk = None
    market_adjustment = {}
    if head == "winCLR" and "winSK" in production.heads:
        from scripts.jrdb_production201.features import build_features
        from scripts.jrdb_production201.model import mean_prediction as mean_sk

        inputs = additions.get("sk")
        if inputs is not None:
            try:
                sk_rows, feature_audit = build_features(
                    rows,
                    kyi_rows=inputs["kyi_rows"],
                    sed_rows=inputs["sed_rows"],
                    source_base=inputs["source_base"],
                    day=inputs["day"],
                )
                require(sk_rows[list(rows)].reset_index(drop=True).equals(rows.reset_index(drop=True)),
                        "SK_ACTIVE_FIELD_DIFFERS")
            except (ValueError, TypeError, KeyError, AttributeError):
                sk_audit = {"status": "UNAVAILABLE", "reason": "SK_FEATURE_REPLAY_UNAVAILABLE"}
            else:
                parent_sk = mean_sk(production.heads["winSK"], sk_rows)
                if early_head is not None:
                    early = sk_rows.race_id.isin(_sk_early_races(projection.audit["post_times"], started))
                    if early.any():
                        early_rows = sk_rows.loc[early]
                        winner_head = early_head
                        if early_head == "winSK204":
                            from scripts.jrdb_production204.model import predict_live as predict_market

                            if use_annual:
                                winner_head = jrdb_production204.ANNUAL_HEAD
                            forecast, market_adjustment = predict_market(
                                production.heads[winner_head], production.heads["marketSK204"], early_rows, projection,
                            )
                        else:
                            from scripts.jrdb_production203.model import mean_prediction as mean_sk10

                            forecast = mean_sk10(production.heads[winner_head], early_rows)
                        parent_early_sk = parent_sk.copy()
                        parent_early_sk[early] = forecast
                sk_audit = {
                    "status": "BLENDED",
                    "parent112_probability_sha": relative_audit["parent112_probability_sha"],
                    "input_proof": inputs["proof"],
                    "feature_audit": feature_audit,
                }
                relative_audit["reference_only"] = True
                rows, head, extra_reason = sk_rows, "winSK", "VERIFIED_FORMAL_SED_KYI_SK"
        else:
            sk_audit = {"status": "UNAVAILABLE", "reason": "NO_VERIFIED_SK_INPUTS"}
    hidden = {}
    for name in ("top2", "top3"):
        if quality[name] == "PASS":
            output[f"p_{name}_raw"] = _mean(production.heads[name], rows)
        else:
            output[f"p_{name}_raw"] = np.nan
            hidden[name] = "QUALITY_NOT_PASS"
    audit = {
        "status": "PREDICTED",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "binding_sha": production.binding["binding_sha"],
        "projection_sha": projection.audit["projection_sha"],
        "native_features_sha": native_frame_sha(rows),
        "head": head,
        "additional_input": extra_reason,
        "hidden_heads": hidden,
        "model_shas": production.binding["model_shas"],
        "probabilities_normalized": False,
        "legacy_model_fallback": False,
        "requests_sent": 0,
        "business_rows_written": 0,
        "new_fits": 0,
    }
    if blend_audit is not None:
        audit["blend"] = blend_audit
    if relative_audit is not None:
        audit["clr_blend"] = relative_audit
    if sk_audit is not None:
        audit["sk_blend"] = sk_audit
        if head == "winSK":
            audit["clr_reference_features_sha"] = native_frame_sha(clr_rows)
    completed = _live_clock(projection, clock)
    require(completed >= started, "NATIVE_PREDICTION_CLOCK_INVALID")
    if head == "winSK":
        if early_head is not None:
            early_races = _sk_early_races(projection.audit["post_times"], completed)
            conditional_heads = {
                rid: early_head if rid in early_races else "winSK" for rid in output.race_id.unique()
            }
            used = set(conditional_heads.values())
            sk_audit["conditional_heads_by_race"] = conditional_heads
            if early_head in used:
                require(parent_early_sk is not None, "SK_REQUIRED_EARLY_HEAD_UNAVAILABLE")
                parent_sk = np.where(output.race_id.isin(early_races), parent_early_sk, parent_sk)
                audit["head"] = early_head if len(used) == 1 else "mixedSK"
                if early_head == "winSK204":
                    audit["additional_input"] = "VERIFIED_FORMAL_SED_KYI_SK204"
                    sk_audit["market_adjustment_by_race"] = {
                        rid: market_adjustment[rid] for rid, head in conditional_heads.items()
                        if head == early_head
                    }
                    if use_annual:
                        annual_head = jrdb_production204.ANNUAL_HEAD
                        audit["model_shas"] = {
                            **audit["model_shas"], early_head: audit["model_shas"][annual_head],
                        }
                        sk_audit["annual_winner_promotion_sha"] = (
                            production.heads[annual_head][0].manifest["promotion_sha"]
                        )
                else:
                    audit["additional_input"] = "VERIFIED_FORMAL_SED_KYI_SK10AM"
        output["p_raw"], weight_receipt = _sk_blend(
            production.activation, output, parent112, parent_sk,
            projection.audit["post_times"], completed,
        )
        sk_audit.update(weight_receipt)
        sk_audit.update(
            parentSK_probability_sha=hashlib.sha256(parent_sk.astype("<f8").tobytes()).hexdigest(),
            parentSK_probabilities=parent_sk.tolist(),
        )
        calibration = jrdb_production204.active_calibration(production.activation, day)
        if calibration is not None and "market_adjustment_by_race" in sk_audit:
            calibration_audit = {}
            for rid in sk_audit["market_adjustment_by_race"]:
                race_rows = output.race_id.eq(rid)
                original = output.loc[race_rows, "p_raw"].tolist()
                adjusted, applied = jrdb_production204.calibrate_win(original, calibration["exponent"])
                output.loc[race_rows, "p_raw"] = adjusted
                calibration_audit[rid] = {
                    "policy_sha": jrdb_production204.digest(calibration),
                    "exponent": calibration["exponent"],
                    "pre_calibration_probabilities": original,
                    "applied": applied,
                }
            sk_audit["win_calibration_by_race"] = calibration_audit
    require(output.groupby("race_id").p_raw.sum().gt(0).all(), "NATIVE_WIN_FIELD_ZERO_MASS")
    # 210: a head shown by user authorization is computed only here, after the last clock read
    # and after the win value is final, so it can never move a time-dependent win choice.
    authorized = {}
    for name in tuple(hidden):
        shown, record = head_display210.head_state(
            production.activation, production.quality, name, day=day
        )
        if shown and record is not None:
            output[f"p_{name}_raw"] = _mean(production.heads[name], rows)
            del hidden[name]
            authorized[name] = record
    if authorized:
        audit[head_display210.AUDIT_KEY] = authorized
    for rid, group in output.groupby("race_id"):
        a, b, c = (group[col] for col in ("p_raw", "p_top2_raw", "p_top3_raw"))
        invalid = (b.notna() & b.lt(a)) | (c.notna() & c.lt(a)) | (b.notna() & c.notna() & c.lt(b))
        if invalid.any() and head_display210.HEAD in authorized and not (c.notna() & c.lt(a)).any():
            # 210: the order holds without the authorized head, so only that head is withheld.
            # An authorization never costs a head that passed its gate the value it showed before.
            output.loc[group.index, f"p_{head_display210.HEAD}_raw"] = np.nan
            hidden[str(rid)] = head_display210.ORDER_HIDDEN
        elif invalid.any():
            output.loc[group.index, ["p_top2_raw", "p_top3_raw"]] = np.nan
            hidden[str(rid)] = "RAW_HEAD_ORDER_INVALID"
    audit.update(started_at=started.isoformat(), completed_at=completed.isoformat())
    audit["prediction_rows_sha"] = native_frame_sha(output)
    return NativePrediction(output, audit, clr_snapshot)
