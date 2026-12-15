"""Register and load the saved197 S+K234 head; never fit or mutate old artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production201 as authorization
from horseracing_training.jrdb_feature_cycle179 import model as encoder
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.production import (
    NativeSeed,
    NativeUnavailable,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/source-adoption201"
MODEL_VERSION = authorization.MODEL_VERSION
AUTHORIZATION = authorization.AUTHORIZATION
WEIGHTS = authorization.WEIGHTS
KEYS = ["race_id", "horse_id"]


def require(value, reason):
    if not value:
        raise NativeUnavailable(reason)


def sha(path):
    return authorization.file_sha(authorization.regular(path))


def ref(path):
    return {"path": str(Path(path).absolute()), "file_sha": sha(path)}


def seal(value, key):
    body = {k: v for k, v in value.items() if k != key}
    return {**body, key: authorization.digest(body)}


def required_code_paths():
    return {
        str(Path(p).resolve())
        for p in (__file__, authorization.__file__, encoder.__file__)
    }


def _verify_refs(references):
    for path, expected in references.items():
        require(sha(path) == expected, "SK_SOURCE_ARTIFACT_CHANGED")


def _keys_sha(rows):
    return authorization.digest(rows[KEYS].astype(str).to_dict("split"))


def _research_frame(index):
    # Lazy: the serving loader never imports the fitting harness or reads its data.
    from scripts.jrdb_loop_probe197 import fit

    numeric, categorical = fit.schema("S+K")
    require(
        numeric == index["numeric"] and categorical == index["categorical"],
        "SK_RECONSTRUCTED_SCHEMA_CHANGED",
    )
    frame = fit.load("S+K")
    years = pd.to_datetime(frame.race_date).dt.year
    train = frame.loc[years.between(2007, 2025)]
    target = frame.loc[years.eq(2026)].reset_index(drop=True)
    require(
        len(train) == 857267
        and len(target) == 38248
        and target.race_id.nunique() == 2783,
        "SK_RESEARCH_POPULATION_CHANGED",
    )
    require(
        pd.to_datetime(train.race_date).max() <= pd.Timestamp("2025-12-31")
        and pd.to_datetime(target.race_date).max() == pd.Timestamp("2026-11-08"),
        "SK_TRAINING_BOUNDARY_CHANGED",
    )
    return train, target


def _completion_evidence(index, seed):
    path = ROOT / "artifacts/jrdb-loop-probe197/ledger.jsonl"
    events = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    matches = [
        e
        for e in events
        if e.get("arm") == "S+K" and e.get("year") == 2026 and e.get("seed") == seed
    ]
    require(
        [e["event"] for e in matches] == ["start", "done"],
        "SK_SOURCE_FIT_NOT_COMPLETED_ONCE",
    )
    source = index["models"][seed - 1]
    body = {
        "kind": "DERIVED_197_LEDGER_AND_PREDICTION_COMPLETION_MARKER",
        "original_fit_receipt_created": False,
        "ledger": ref(path),
        "events": matches,
        "source_manifest": source["source_manifest"],
        "source_predictions": source["source_predictions"],
    }
    return {**body, "evidence_sha": authorization.digest(body)}


def create_descriptor(
    out=None,
    *,
    effective_from=dt.date(2026, 11, 21),
    clock=lambda: dt.datetime.now(dt.UTC),
):
    out = Path(out or BASE / "release-v1").absolute()
    require(
        out.is_relative_to(BASE) and not (out / "promotion.json").exists(),
        "SK_NEW_OWNED_RELEASE_REQUIRED",
    )
    index = authorization.source_index()
    _verify_refs(index["physical_references"])
    cycle = authorization.read_ref(index["cycle2"])
    # 197 uses its original, non-compact JSON seal; do not silently reseal it.
    old_body = {k: v for k, v in cycle.items() if k != "manifest_sha"}
    old_sha = hashlib.sha256(
        json.dumps(old_body, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    require(
        cycle["manifest_sha"] == old_sha == index["research_manifest_sha"],
        "SK_RESEARCH_REGISTRATION_SEAL_CHANGED",
    )
    train, target = _research_frame(index)
    numeric, categorical = index["numeric"], index["categorical"]
    maps, observed = encoder.category_maps(train, categorical)
    output = ArtifactStore(out, owner_root=BASE)
    map_doc = seal(
        {
            "schema_version": "jrdb-sk-train-maps201-v1",
            "train_from": "2007-01-01",
            "training_cutoff": "2025-12-31",
            "training_rows": len(train),
            "training_keys_sha": _keys_sha(train),
            "numeric": numeric,
            "categorical": categorical,
            "cat_maps": maps,
            "observed_categories": observed,
            "source_index_sha": authorization.SOURCE_INDEX_SHA,
            "reconstructed_from_training_only": True,
        },
        "maps_sha",
    )
    map_path = output.write_json("category-maps.json", map_doc)
    target_path = output.write_parquet("archived-target2026.parquet", target)
    del train
    manifests, models = [], []
    for source in index["models"]:
        seed = source["seed"]
        old = authorization.read_ref(source["source_manifest"])
        require(
            old["arm"] == "S+K"
            and old["year"] == 2026
            and old["seed"] == seed
            and old["rounds"] == 300
            and old["n_numeric"] == 208
            and old["features"] == numeric + categorical
            and old["train_rows"] == 857267
            and old["target_rows"] == 38248,
            "SK_SAVED_PARENT_PROFILE_CHANGED",
        )
        completion = _completion_evidence(index, seed)
        manifest = seal(
            {
                "schema_version": "jrdb-sk-model201-v1",
                "head": "winSK",
                "arm": "S+K",
                "year": 2026,
                "seed": seed,
                "rounds": 300,
                "actual_iterations": 300,
                "model_sha": source["model"]["file_sha"],
                "numeric": numeric,
                "categorical": categorical,
                "features": numeric + categorical,
                "cat_maps": maps,
                "observed_categories": observed,
                "maps_sha": map_doc["maps_sha"],
                "category_maps": ref(map_path),
                "train_from": "2007-01-01",
                "training_cutoff": "2025-12-31",
                "training_rows": 857267,
                "target_rows": 38248,
                "objective": "conditional_winner_nll_raw_score_then_one_race_softmax",
                "training_weights": "uniform",
                "source_completion_evidence": completion,
                "completion_evidence_sha": completion["evidence_sha"],
                "source_model": source["model"],
                "source_manifest": source["source_manifest"],
                "source_predictions": source["source_predictions"],
                "new_fits": 0,
            },
            "manifest_sha",
        )
        path = output.write_json(f"models/seed={seed}.json", manifest)
        models.append(
            {
                **source,
                "manifest": ref(path),
                "completion_evidence_sha": completion["evidence_sha"],
            }
        )
        manifests.append(manifest["manifest_sha"])
    evidence = {
        key: authorization.read_ref(value) for key, value in index["evidence"].items()
    }
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None,
        "SK_AWARE_CLOCK_REQUIRED",
    )
    authorized = now.astimezone(dt.timezone(dt.timedelta(hours=9))).date()
    require(
        type(effective_from) is dt.date
        and dt.date(2026, 11, 19)
        <= authorized
        <= effective_from
        <= dt.date(2026, 12, 31),
        "SK_EFFECTIVE_DATE_INVALID",
    )
    references = {
        **index["physical_references"],
        str(authorization.SOURCE_INDEX_PATH): authorization.SOURCE_INDEX_SHA,
        str(map_path): sha(map_path),
        str(target_path): sha(target_path),
    }
    references.update(
        {m["manifest"]["path"]: m["manifest"]["file_sha"] for m in models}
    )
    p = seal(
        {
            "schema_version": "jrdb-sk-promotion201-v1",
            "status": "PROMOTED",
            "head": "winSK",
            "model_version": MODEL_VERSION,
            "user_authorization": AUTHORIZATION,
            "effective_from": effective_from.isoformat(),
            "effective_through": "2026-12-31",
            "authorized_jst_date": authorized.isoformat(),
            "source_contract_sha": authorization.CONTRACT_SHA,
            "source_contract_version": authorization.VERSION,
            "baseline_registration_sha": index["baseline_registration_sha"],
            "parent112_adoption": index["parent112_adoption"],
            "parent112_model_shas": index["parent112_model_shas"],
            "weights": WEIGHTS,
            "feature_numeric": numeric,
            "feature_categorical": categorical,
            "features": numeric + categorical,
            "model_schema_sha": authorization.digest(
                {"numeric": numeric, "categorical": categorical}
            ),
            "models": models,
            "model_shas": [m["model"]["file_sha"] for m in models],
            "model_manifest_shas": manifests,
            "category_maps": ref(map_path),
            "maps_sha": map_doc["maps_sha"],
            "archived_target": ref(target_path),
            "archived_target_keys_sha": _keys_sha(target),
            "source_index": {
                "path": str(authorization.SOURCE_INDEX_PATH),
                "file_sha": authorization.SOURCE_INDEX_SHA,
            },
            "research_manifest_sha": index["research_manifest_sha"],
            "evidence": index["evidence"],
            "historical_quality": {
                "status": "PASS_RETROSPECTIVE",
                "all_periods_previously_read": True,
                "multiplicity_adjusted": False,
                "archived_input_odds": "FINAL_MARKET_ODDS",
                "confirm": evidence["confirm-S+K.json"]["arms"]["S+K"]["pooled"],
                "final": evidence["final-S+K.json"]["arms"]["S+K"]["pooled"],
            },
            "physical_references": references,
            "code_hashes": {p: sha(p) for p in sorted(required_code_paths())},
            "historical_point_in_time_proven": False,
            "prospective_improvement_proven": False,
            "statistical_superiority_claimed": False,
            "probability_renormalization": False,
            "automatic_adoption": False,
            "new_fits": 0,
            "research_artifacts_modified": False,
        },
        "promotion_sha",
    )
    path = output.write_json("promotion.json", p)
    descriptor = {"promotion_path": str(path), "promotion_file_sha": sha(path)}
    validate_descriptor(descriptor)
    _verify_refs(index["physical_references"])
    return descriptor


def validate_descriptor(descriptor, expected_file_sha=None):
    if isinstance(descriptor, (str, Path)):
        require(expected_file_sha is not None, "SK_PROMOTION_FILE_SHA_REQUIRED")
        descriptor = {
            "promotion_path": str(Path(descriptor).absolute()),
            "promotion_file_sha": expected_file_sha,
        }
    p = authorization.validate_promotion(descriptor)
    require(
        set(p["code_hashes"]) == required_code_paths(), "SK_RUNTIME_PIN_SET_CHANGED"
    )
    _verify_refs(p["code_hashes"])
    return p


def _native_profile(booster, raw, manifest):
    require(
        booster.num_feature() == 234
        and booster.feature_name() == manifest["features"]
        and booster.current_iteration() == 300,
        "SK_NATIVE_PROFILE_CHANGED",
    )
    params = dict(
        re.findall(
            r"^\[([^:\]]+): ([^\]]*)\]$", raw.decode().split("parameters:", 1)[-1], re.M
        )
    )
    wanted = {
        "num_leaves": "63",
        "min_data_in_leaf": "1000",
        "lambda_l2": "10",
        "num_threads": "1",
    }
    require(
        all(params.get(k) == v for k, v in wanted.items()), "SK_NATIVE_CAPACITY_CHANGED"
    )


def load_head(descriptor, booster_factory=None):
    """Load only small derived manifests/maps and the15 pinned native weights."""
    p = validate_descriptor(descriptor)
    maps = authorization.read_ref(p["category_maps"], "maps_sha")
    factory = booster_factory or (
        lambda raw: lgb.Booster(model_str=raw.decode("utf-8"))
    )
    seeds = []
    for item in p["models"]:
        for key in ("model", "source_manifest"):
            require(
                sha(item[key]["path"]) == item[key]["file_sha"],
                "SK_NATIVE_SOURCE_CHANGED",
            )
        manifest = authorization.read_ref(item["manifest"], "manifest_sha")
        raw = authorization.regular(item["model"]["path"]).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == manifest["model_sha"],
            "SK_NATIVE_MODEL_CHANGED",
        )
        booster = factory(raw)
        _native_profile(booster, raw, manifest)
        require(
            manifest["cat_maps"] == maps["cat_maps"]
            and manifest["observed_categories"] == maps["observed_categories"],
            "SK_INLINE_MAP_BINDING_CHANGED",
        )
        seeds.append(NativeSeed(manifest, booster, manifest["completion_evidence_sha"]))
    return tuple(seeds)


def _race_softmax(scores, ids):
    order = np.argsort(ids, kind="stable")
    boundaries = np.r_[
        0, np.flatnonzero(ids[order][1:] != ids[order][:-1]) + 1, len(ids)
    ]
    out = np.empty(len(ids), dtype=float)
    for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        require(end - begin >= 2, "SK_COMPLETE_RACE_REQUIRED")
        loc = order[begin:end]
        values = np.exp(scores[loc] - scores[loc].max())
        out[loc] = values / values.sum()
    return out


def mean_prediction(seeds, rows):
    require(
        len(seeds) == 15
        and len(rows) > 0
        and [s.manifest.get("seed") for s in seeds] == list(range(1, 16)),
        "SK_COMPLETE_SEEDS_REQUIRED",
    )
    require(
        not rows[KEYS].isna().any().any() and not rows.duplicated(KEYS).any(),
        "SK_HORSE_KEYS_INVALID",
    )
    ids = rows.race_id.astype(str).to_numpy()
    counts = rows.groupby("race_id", sort=False).horse_id.transform("size").to_numpy()
    if "field_size" in rows:
        require(
            np.array_equal(counts, rows.field_size.to_numpy()),
            "SK_COMPLETE_FIELD_REQUIRED",
        )
    values = []
    for item in seeds:
        manifest = item.manifest
        require(
            manifest.get("manifest_sha")
            == seal(manifest, "manifest_sha")["manifest_sha"]
            and manifest.get("head") == "winSK"
            and len(manifest["features"]) == 234,
            "SK_LOADED_MANIFEST_CHANGED",
        )
        scores = np.asarray(
            item.booster.predict(
                encoder.design_matrix(rows, manifest),
                raw_score=True,
                num_iteration=300,
                num_threads=1,
            ),
            dtype=float,
        )
        require(
            scores.shape == (len(rows),) and np.isfinite(scores).all(),
            "SK_RAW_SCORES_INVALID",
        )
        values.append(_race_softmax(scores, ids))
    return np.mean(values, axis=0)


def replay_archived(descriptor, *, out=None):
    p = validate_descriptor(descriptor)
    index = authorization.source_index()
    _verify_refs(index["physical_references"])
    rows = pd.read_parquet(p["archived_target"]["path"])
    require(
        sha(p["archived_target"]["path"]) == p["archived_target"]["file_sha"]
        and _keys_sha(rows) == p["archived_target_keys_sha"],
        "SK_ARCHIVED_TARGET_CHANGED",
    )
    seeds = load_head(descriptor)
    parent = mean_prediction(seeds, rows)
    saved_parent, old112, worst = [], [], 0.0
    for item, seed, fixed in zip(
        p["models"], seeds, index["parent112_models"], strict=True
    ):
        saved = pd.read_parquet(item["source_predictions"]["path"])
        require(
            saved[KEYS]
            .reset_index(drop=True)
            .equals(rows[KEYS].reset_index(drop=True)),
            "SK_REPLAY_KEYS_CHANGED",
        )
        one = _race_softmax(
            np.asarray(
                seed.booster.predict(
                    encoder.design_matrix(rows, seed.manifest),
                    raw_score=True,
                    num_iteration=300,
                    num_threads=1,
                ),
                float,
            ),
            rows.race_id.to_numpy(),
        )
        worst = max(worst, float(np.abs(one - saved.p_raw.to_numpy(float)).max()))
        saved_parent.append(saved.p_raw.to_numpy(float))
        spec = authorization.read_ref(fixed["feature_spec"])
        b = lgb.Booster(model_file=fixed["model"]["path"])
        probability = np.asarray(
            b.predict(
                encoder.design_matrix(rows, spec), num_iteration=300, num_threads=1
            ),
            float,
        )
        expected = pd.read_parquet(fixed["predictions"]["path"])
        require(
            expected[KEYS]
            .reset_index(drop=True)
            .equals(rows[KEYS].reset_index(drop=True)),
            "SK_FIXED112_REPLAY_KEYS_CHANGED",
        )
        worst = max(
            worst, float(np.abs(probability - expected.p_raw.to_numpy(float)).max())
        )
        old112.append(probability)
    blended = 0.5 * np.mean(old112, axis=0) + 0.5 * parent
    expected_blended = 0.5 * np.mean(old112, axis=0) + 0.5 * np.mean(
        saved_parent, axis=0
    )
    worst = max(worst, float(np.abs(blended - expected_blended).max()))
    require(worst <= 1e-12, "SK_ARCHIVED_NATIVE_REPLAY_DIFFERS")
    mass = (
        pd.Series(blended).groupby(rows.race_id.to_numpy()).transform("sum").to_numpy()
    )
    nll = float(
        -np.log(
            np.clip((blended / mass)[rows.won.to_numpy(bool)], 1e-15, 1 - 1e-15)
        ).mean()
    )
    require(
        abs(nll - p["historical_quality"]["final"]["nll"]) <= 1e-12,
        "SK_ARCHIVED_NLL_CHANGED",
    )
    store = ArtifactStore(Path(out or BASE / "release-v1/replay"), owner_root=BASE)
    frame = rows[[*KEYS, "race_date", "horse_number", "won", "odds"]].copy()
    frame["p_parent_sk"], frame["p_native112"], frame["p_raw"] = (
        parent,
        np.mean(old112, axis=0),
        blended,
    )
    prediction_path = store.write_parquet("archived2026.parquet", frame)
    result = seal(
        {
            "status": "SK201_ARCHIVED_NATIVE_REPLAY_PASS",
            "model_version": MODEL_VERSION,
            "new_fits": 0,
            "native_sk_models": 15,
            "fixed_native112_models": 15,
            "rows": len(rows),
            "races": int(rows.race_id.nunique()),
            "through": str(rows.race_date.max()),
            "max_abs_diff": worst,
            "winner_nll": nll,
            "prediction": ref(prediction_path),
            "promotion": {
                "path": descriptor["promotion_path"],
                "file_sha": descriptor["promotion_file_sha"],
            },
            "source_index": p["source_index"],
            "historical_point_in_time_proven": False,
            "actual_future_prediction_observed": False,
            "source_inputs_before_after_unchanged": True,
        },
        "replay_sha",
    )
    _verify_refs(index["physical_references"])
    path = store.write_json("replay.json", result)
    return {**result, "proof": ref(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "release-v1")
    parser.add_argument(
        "--effective-from", type=dt.date.fromisoformat, default=dt.date(2026, 11, 21)
    )
    args = parser.parse_args()
    descriptor = create_descriptor(args.out, effective_from=args.effective_from)
    replay = replay_archived(descriptor, out=args.out / "replay")
    print(
        json.dumps(
            {
                "descriptor": descriptor,
                "replay": replay["proof"],
                "max_abs_diff": replay["max_abs_diff"],
                "rows": replay["rows"],
                "races": replay["races"],
            }
        )
    )


if __name__ == "__main__":
    main()
