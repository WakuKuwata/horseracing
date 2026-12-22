"""Pre-result, create-once shadow pairs from the actual production CLR frame."""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
from pathlib import Path
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.dataset import native_frame_sha
from scripts.jrdb_race_probe190 import objective as O

from . import build as B

JST = dt.timezone(dt.timedelta(hours=9))
KEYS = ["race_id", "horse_id", "horse_number"]
_MODELS = {}
SK_VERSION = "mev-ens15-native201-sk-v1"
SK_PAIR_SCHEMA = "jrdb-clr-shadow199-pair-v2-sk-source"
REFERENCE_ROLE = "FROZEN_CLR191_REFERENCE_NOT_DISPLAYED"


def aware(value):
    value = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    B.require(
        isinstance(value, dt.datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None,
        "SHADOW_AWARE_CLOCK_REQUIRED",
    )
    return value


def vector_sha(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _event(config, day, race_id, output):
    B.require(
        type(day) is dt.date
        and isinstance(race_id, str)
        and re.fullmatch(r"[0-9]{12}", race_id)
        and race_id.startswith(str(day.year)),
        "SHADOW_DAY_OR_RACE_INVALID",
    )
    output = Path(output).absolute()
    base = Path(config["service_artifact_root"]) / day.isoformat() / "automatic184"
    B.require(
        output.parent == base
        and re.fullmatch(rf"prediction-{race_id}-[0-9a-f]{{10}}-5", output.name)
        and not any(p.is_symlink() for p in (output, *output.parents)),
        "SHADOW_AUTOMATIC_T5_REQUIRED",
    )
    return output


def select(day, race_id, output):
    """Only the existing automatic184 T-5 event is eligible; never fetch or read DB."""
    config = B.load_config()
    if type(day) is not dt.date:
        return False
    if config.get("enabled") is not True or not (
        config["effective_from"] <= day.isoformat() <= config["effective_through"]
    ):
        return False
    try:
        _event(config, day, race_id, output)
    except (ValueError, TypeError):
        return False
    return True


def _small(config, rows):
    """Pin each model and apply one race softmax per seed before the mean."""
    values = []
    sizes = O.sizes_from_ids(rows.race_id.astype(str).to_numpy())
    for item in config["models"]:
        m = B.read(
            item["manifest"]["path"], item["manifest"]["file_sha"], "manifest_sha"
        )
        B.require(
            B.sha(item["model"]["path"]) == item["model"]["file_sha"] == m["model_sha"]
            and m["features"] == config["feature_names"]
            and m["objective_profile"] == config["objective_profile"]
            and m["seed"] == item["seed"]
            and m["training_cutoff"] == "2025-12-31"
            and m["actual_iterations"] == m["rounds"] == 300,
            "SHADOW_MODEL_PROFILE_CHANGED",
        )
        key = (item["model"]["path"], item["model"]["file_sha"])
        if key not in _MODELS:
            model = lgb.Booster(model_file=key[0])
            B.require(
                model.current_iteration() == 300
                and model.feature_name() == config["feature_names"],
                "SHADOW_NATIVE_PROFILE_CHANGED",
            )
            _MODELS[key] = model
        scores = _MODELS[key].predict(
            design_matrix(rows, m), raw_score=True, num_threads=1, num_iteration=300
        )
        values.append(O.probabilities(scores, sizes))
    B.require(len(values) == 15, "SHADOW_SEED_SET_INCOMPLETE")
    return np.mean(values, axis=0)


def _vectors(prediction, receipt, config, race_id, day):
    if prediction.audit.get("head") == "winSK":
        return _sk_vectors(prediction, receipt, config, race_id, day)
    B.require(
        prediction.audit.get("head") == "winCLR"
        and receipt.get("model_version") == config["production_model_version"],
        "SHADOW_PRODUCTION_CLR_REQUIRED",
    )
    snap = getattr(prediction, "clr_snapshot", None)
    B.require(isinstance(snap, tuple) and len(snap) == 3, "SHADOW_SNAPSHOT_UNAVAILABLE")
    rows, p112, pclr = snap
    B.require(
        isinstance(rows, pd.DataFrame)
        and len(rows) > 1
        and set(config["feature_names"]) <= set(rows)
        and not rows.duplicated(KEYS).any()
        and rows.race_id.eq(race_id).all()
        and pd.to_datetime(rows.race_date).dt.date.eq(day).all(),
        "SHADOW_FEATURE_FIELD_INVALID",
    )
    B.require(
        native_frame_sha(rows) == prediction.audit.get("native_features_sha"),
        "SHADOW_FEATURE_FRAME_CHANGED",
    )
    frame = prediction.frame
    B.require(
        native_frame_sha(frame) == prediction.audit.get("prediction_rows_sha"),
        "SHADOW_PRODUCTION_FRAME_CHANGED",
    )
    B.require(
        rows[KEYS].reset_index(drop=True).equals(frame[KEYS].reset_index(drop=True))
        and rows.field_size.eq(len(rows)).all()
        and np.array_equal(rows.odds.to_numpy(float), frame.odds.to_numpy(float)),
        "SHADOW_PREDICTION_FIELD_DIFFERS",
    )
    p112, pclr, control = (
        np.asarray(x, dtype=float) for x in (p112, pclr, frame.p_raw)
    )
    for x in (p112, pclr, control):
        B.require(
            x.shape == (len(rows),)
            and np.isfinite(x).all()
            and ((x > 0) & (x < 1)).all(),
            "SHADOW_PARENT_PROBABILITY_INVALID",
        )
    audit = prediction.audit["clr_blend"]
    B.require(
        vector_sha(p112) == audit["parent112_probability_sha"]
        and vector_sha(pclr) == audit["parentCLR_probability_sha"]
        and np.max(np.abs(control - (0.5 * p112 + 0.5 * pclr))) <= 1e-12
        and abs(pclr.sum() - 1) <= 1e-12,
        "SHADOW_PRODUCTION_PARENT_CHANGED",
    )
    B.require(
        all(
            prediction.audit["model_shas"][k] == v
            for k, v in config["production_model_shas"].items()
        ),
        "SHADOW_PRODUCTION_MODEL_FINGERPRINT_CHANGED",
    )
    return rows.copy(deep=True), p112.copy(), pclr.copy(), control.copy()


def _sk_vectors(prediction, receipt, config, race_id, day):
    """Keep the original199 experiment fixed after the displayed model changes."""
    B.require(receipt.get("model_version") == SK_VERSION, "SHADOW_SK_VERSION_REQUIRED")
    snap = getattr(prediction, "clr_snapshot", None)
    B.require(isinstance(snap, tuple) and len(snap) == 3, "SHADOW_SNAPSHOT_UNAVAILABLE")
    rows, p112, pclr = snap
    B.require(
        isinstance(rows, pd.DataFrame)
        and len(rows) > 1
        and set(config["feature_names"]) <= set(rows)
        and not rows.duplicated(KEYS).any()
        and rows.race_id.eq(race_id).all()
        and pd.to_datetime(rows.race_date).dt.date.eq(day).all(),
        "SHADOW_FEATURE_FIELD_INVALID",
    )
    audit = prediction.audit
    B.require(
        native_frame_sha(rows) == audit.get("clr_reference_features_sha"),
        "SHADOW_REFERENCE_FEATURE_FRAME_CHANGED",
    )
    frame = prediction.frame
    B.require(
        native_frame_sha(frame) == audit.get("prediction_rows_sha"),
        "SHADOW_PRODUCTION_FRAME_CHANGED",
    )
    B.require(
        rows[KEYS].reset_index(drop=True).equals(frame[KEYS].reset_index(drop=True))
        and rows.field_size.eq(len(rows)).all()
        and np.array_equal(rows.odds.to_numpy(float), frame.odds.to_numpy(float)),
        "SHADOW_PREDICTION_FIELD_DIFFERS",
    )
    sk = audit.get("sk_blend", {})
    p112, pclr, psk, displayed = (
        np.asarray(x, dtype=float)
        for x in (p112, pclr, sk.get("parentSK_probabilities"), frame.p_raw)
    )
    for values in (p112, pclr, psk, displayed):
        B.require(
            values.shape == (len(rows),)
            and np.isfinite(values).all()
            and ((values > 0) & (values < 1)).all(),
            "SHADOW_PARENT_PROBABILITY_INVALID",
        )
    clr = audit.get("clr_blend", {})
    B.require(
        clr.get("reference_only") is True
        and vector_sha(p112) == clr.get("parent112_probability_sha")
        and vector_sha(pclr) == clr.get("parentCLR_probability_sha")
        and sk.get("weights") == {"win112": 0.5, "winSK": 0.5}
        and vector_sha(p112) == sk.get("parent112_probability_sha")
        and vector_sha(psk) == sk.get("parentSK_probability_sha")
        and np.max(np.abs(displayed - (0.5 * p112 + 0.5 * psk))) <= 1e-12
        and abs(pclr.sum() - 1) <= 1e-12
        and abs(psk.sum() - 1) <= 1e-12,
        "SHADOW_SK_OR_REFERENCE_PARENT_CHANGED",
    )
    B.require(
        all(
            audit["model_shas"][k] == v
            for k, v in config["production_model_shas"].items()
        ),
        "SHADOW_PRODUCTION_MODEL_FINGERPRINT_CHANGED",
    )
    actual = {(r["horse_id"], r["horse_number"]): r for r in receipt["predictions"]}
    expected = list(zip(rows.horse_id, rows.horse_number))
    B.require(
        len(actual) == len(rows)
        and set(actual) == set(expected)
        and all(
            abs(float(actual[k]["p_raw"]) - displayed[i]) <= 1e-12
            for i, k in enumerate(expected)
        ),
        "SHADOW_DISPLAYED_RECEIPT_DIFFERS",
    )
    # The old CLR control is counterfactual here, never the committed/displayed SK probability.
    control = 0.5 * p112 + 0.5 * pclr
    return rows.copy(deep=True), p112.copy(), pclr.copy(), control


def _sk_source(receipt, audit, config):
    path = B.regular(receipt["model_config_snapshot_path"])
    activation = B.read(path, receipt["model_config_file_sha"], "activation_sha")
    descriptor = activation.get("jrdb_sk_adoption")
    B.require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "SHADOW_SK_PROMOTION_REQUIRED",
    )
    promotion = B.read(
        descriptor["promotion_path"], descriptor["promotion_file_sha"], "promotion_sha"
    )
    shas = audit.get("model_shas", {}).get("winSK")
    B.require(
        promotion.get("schema_version") == "jrdb-sk-promotion201-v1"
        and promotion.get("status") == "PROMOTED"
        and promotion.get("head") == "winSK"
        and promotion.get("model_version") == SK_VERSION
        and promotion.get("weights") == {"win112": 0.5, "winSK": 0.5}
        and promotion.get("parent112_model_shas")
        == config["production_model_shas"]["win112"]
        and isinstance(shas, list)
        and len(shas) == len(set(shas)) == 15
        and all(re.fullmatch("[a-f0-9]{64}", str(h)) for h in shas)
        and promotion.get("model_shas") == shas
        and activation.get("jrdb_clr_adoption")
        == config["production_promotions"]["jrdb_clr_adoption"],
        "SHADOW_SK_PROMOTION_BINDING_CHANGED",
    )
    refs = {
        str(path): B.sha(path),
        descriptor["promotion_path"]: descriptor["promotion_file_sha"],
    }
    for filename, digest in promotion.get("physical_references", {}).items():
        B.require(B.sha(filename) == digest, "SHADOW_SK_PROMOTION_REFERENCE_CHANGED")
        refs[filename] = digest
    return {
        "model_version": SK_VERSION,
        "promotion": descriptor,
        "model_shas": shas,
        "activation_snapshot": B.descriptor(path),
    }, refs


def record(day, race_id, output, receipt, receipt_path, marker_path, prediction, clock):
    """Called only after business commit; shadow failure cannot modify production."""
    start = time.monotonic()
    config = B.load_config()
    if not select(day, race_id, output):
        return {"status": "SHADOW_NOT_SELECTED", "race_id": race_id}
    output = _event(config, day, race_id, output)
    root = Path(config["artifact_root"]) / day.isoformat()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    B.require(
        not any(p.is_symlink() for p in (root, *root.parents)), "SHADOW_OUTPUT_SYMLINK"
    )
    with (root / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pair_path = root / "pairs" / f"{race_id}.json"
        if pair_path.exists():
            old = B.read(pair_path, seal="pair_sha")
            B.require(
                old["day"] == day.isoformat() and old["race_id"] == race_id,
                "SHADOW_EXISTING_PAIR_CHANGED",
            )
            publication_path = root / "pair-publications" / f"{race_id}.json"
            if not publication_path.exists():
                return {
                    "status": "SHADOW_INCOMPLETE_PUBLICATION",
                    "pair_path": str(pair_path),
                }
            publication = B.read(publication_path, seal="publication_sha")
            B.require(
                publication["pair_file_sha"] == B.sha(pair_path),
                "SHADOW_PUBLICATION_CHANGED",
            )
            return {
                "status": "ALREADY_CAPTURED"
                if publication["status"] == "ON_TIME"
                else "SHADOW_LATE_PUBLICATION",
                "pair_path": str(pair_path),
                "pair_file_sha": B.sha(pair_path),
            }
        try:
            receipt_path, marker_path = B.regular(receipt_path), B.regular(marker_path)
            B.require(
                receipt_path.parent == output and marker_path.parent == output,
                "SHADOW_SOURCE_OUTPUT_DIFFERS",
            )
            disk = B.read(receipt_path, seal="receipt_sha")
            marker = B.read(marker_path, seal="commit_sha")
            B.require(
                identity_sha(disk) == identity_sha(receipt)
                and receipt["status"] == "PREPARED"
                and marker["status"] == "COMMITTED"
                and marker["receipt_path"] == str(receipt_path)
                and marker["receipt_file_sha"] == B.sha(receipt_path)
                and marker["receipt_sha"] == receipt["receipt_sha"]
                and marker["run_id"] == receipt["run_id"]
                and marker["race_id"] == race_id
                and marker["model_version"] == receipt["model_version"]
                and receipt["prediction_audit"] == prediction.audit,
                "SHADOW_COMMIT_PROOF_CHANGED",
            )
            now = aware(clock())
            projection = receipt["projection_audit"]
            cutoff, post = (
                aware(projection["cutoff"]),
                aware(projection["post_times"][race_id]),
            )
            produced, committed = (
                aware(prediction.audit["completed_at"]),
                aware(marker["committed_at"]),
            )
            B.require(
                projection["day"] == day.isoformat()
                and projection["race_ids"] == [race_id]
                and post.astimezone(JST).date() == day
                and now.astimezone(JST).date() == day
                and cutoff
                <= aware(prediction.audit["started_at"])
                <= produced
                <= committed
                <= now
                < post,
                "SHADOW_CAPTURE_AFTER_POST_OR_CLOCK_INVALID",
            )
            B.require(
                0 < (post - cutoff).total_seconds() <= 300,
                "SHADOW_NOT_ACTUAL_T5_WINDOW",
            )
            rows, p112, pclr, control = _vectors(
                prediction, receipt, config, race_id, day
            )
            is_sk = prediction.audit.get("head") == "winSK"
            sk_binding, sk_refs = (
                _sk_source(receipt, prediction.audit, config) if is_sk else (None, {})
            )
            reference_features_sha = (
                prediction.audit["clr_reference_features_sha"]
                if is_sk
                else prediction.audit["native_features_sha"]
            )
            small = np.asarray(_small(config, rows), dtype=float)
            B.require(
                small.shape == control.shape
                and np.isfinite(small).all()
                and ((small > 0) & (small < 1)).all()
                and abs(small.sum() - 1) <= 1e-12,
                "SHADOW_SMALL_PROBABILITY_INVALID",
            )
            shadow = 0.75 * control + 0.25 * (0.5 * p112 + 0.5 * small)
            B.require(
                np.max(np.abs(shadow - (0.5 * p112 + 0.375 * pclr + 0.125 * small)))
                <= 1e-12,
                "SHADOW_FIXED_MIX_CHANGED",
            )
            completed = aware(clock())
            B.require(
                now <= completed < post
                and time.monotonic() - start <= config["max_capture_seconds"],
                "SHADOW_SCORING_EXPIRED",
            )
            store = ArtifactStore(root)
            relative = f"features/{race_id}.parquet"
            path = store.write_parquet(relative, rows)
            restored = store.read_parquet(relative)
            B.require(
                list(restored.columns) == list(rows.columns)
                and [str(x) for x in restored.dtypes] == [str(x) for x in rows.dtypes]
                and native_frame_sha(restored) == reference_features_sha,
                "SHADOW_SNAPSHOT_ROUNDTRIP_CHANGED",
            )
            recorded = aware(clock())
            B.require(completed <= recorded < post, "SHADOW_PERSIST_AFTER_POST")
            keys = rows[KEYS].itertuples(index=False, name=None)
            ordered = [[str(r), str(h), int(n)] for r, h, n in keys]

            def values(p):
                return [
                    {"horse_id": k[1], "horse_number": k[2], "p_raw": float(x)}
                    for k, x in zip(ordered, p)
                ]

            refs = {
                str(receipt_path): B.sha(receipt_path),
                str(marker_path): B.sha(marker_path),
                str(path): B.sha(path),
                str(B.CONFIG): B.sha(B.CONFIG),
                config["model_registration"]["path"]: config["model_registration"][
                    "file_sha"
                ],
            }
            config_snapshot = B.regular(receipt["model_config_snapshot_path"])
            B.require(
                B.sha(config_snapshot) == receipt["model_config_file_sha"],
                "SHADOW_ACTIVATION_SNAPSHOT_CHANGED",
            )
            refs[str(config_snapshot)] = B.sha(config_snapshot)
            refs.update(sk_refs)
            for item in config["models"]:
                for key in ("manifest", "model"):
                    refs[item[key]["path"]] = item[key]["file_sha"]
            pair = {
                "schema_version": SK_PAIR_SCHEMA
                if is_sk
                else "jrdb-clr-shadow199-pair-v1",
                "status": "CAPTURED",
                "day": day.isoformat(),
                "race_id": race_id,
                "condition": "YEAR_END_RATE25",
                "post_time": post.isoformat(),
                "cutoff": cutoff.isoformat(),
                "capture_time": recorded.isoformat(),
                "recorded_at": recorded.isoformat(),
                "completed_at": completed.isoformat(),
                "production_completed_at": produced.isoformat(),
                "committed_at": committed.isoformat(),
                "source": {
                    "receipt": {
                        **B.descriptor(receipt_path),
                        "receipt_sha": receipt["receipt_sha"],
                    },
                    "commit_marker": {
                        **B.descriptor(marker_path),
                        "commit_sha": marker["commit_sha"],
                    },
                },
                "config": {
                    **B.descriptor(B.CONFIG),
                    "config_sha": config["config_sha"],
                },
                "projection_sha": prediction.audit["projection_sha"],
                "production_prediction_audit": prediction.audit,
                "feature_snapshot": {
                    **B.descriptor(path),
                    "native_features_sha": reference_features_sha,
                    "columns": list(rows.columns),
                    "dtypes": [str(d) for d in rows.dtypes],
                },
                "ordered_horse_keys": ordered,
                "field": [
                    {"horse_id": k[1], "horse_number": k[2], "odds": float(o)}
                    for k, o in zip(ordered, rows.odds)
                ],
                "predictions": {"control": values(control), "shadow": values(shadow)},
                "parent_probabilities": {
                    "win112": p112.tolist(),
                    "winCLR": pclr.tolist(),
                    "yearend_small": small.tolist(),
                },
                "post_blend_normalization": False,
                "automatic_adoption": False,
                "new_fits": 0,
                "elapsed_seconds": time.monotonic() - start,
                "physical_references": refs,
            }
            if is_sk:
                pair.update(
                    control_role=REFERENCE_ROLE,
                    displayed_role="REAL_COMMITTED_SK",
                    reference_control_model_version=config["production_model_version"],
                    actual_production_binding=sk_binding,
                    actual_production_native_features_sha=prediction.audit[
                        "native_features_sha"
                    ],
                )
                pair["predictions"]["displayed"] = values(
                    prediction.frame.p_raw.to_numpy(float)
                )
                pair["parent_probabilities"]["winSK"] = list(
                    prediction.audit["sk_blend"]["parentSK_probabilities"]
                )
            pair["pair_sha"] = identity_sha(pair)
            store.write_json(f"pairs/{race_id}.json", pair)
            published = aware(clock())
            publication = {
                "status": "ON_TIME" if recorded <= published < post else "LATE",
                "day": day.isoformat(),
                "race_id": race_id,
                "pair_path": str(pair_path),
                "pair_file_sha": B.sha(pair_path),
                "pair_sha": pair["pair_sha"],
                "published_at": published.isoformat(),
                "post_time": post.isoformat(),
            }
            publication["publication_sha"] = identity_sha(publication)
            publication_path = store.write_json(
                f"pair-publications/{race_id}.json", publication
            )
            return {
                "status": "CAPTURED"
                if publication["status"] == "ON_TIME"
                else "SHADOW_LATE_PUBLICATION",
                "pair_path": str(pair_path),
                "pair_file_sha": B.sha(pair_path),
                "pair_sha": pair["pair_sha"],
                "publication_path": str(publication_path),
                "publication_file_sha": B.sha(publication_path),
            }
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
            status = {
                "status": "SHADOW_UNAVAILABLE",
                "day": day.isoformat(),
                "race_id": race_id,
                "event": output.name,
                "reason": str(error)
                if isinstance(error, ValueError)
                else type(error).__name__,
                "observed_at": aware(clock()).isoformat(),
                "new_fits": 0,
                "production_mutated": False,
            }
            status["attempt_sha"] = identity_sha(status)
            ArtifactStore(root).write_json(
                f"attempts/{race_id}/{output.name}.json", status
            )
            return status
