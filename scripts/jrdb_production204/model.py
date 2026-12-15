"""Load the approved 204 weights and predict relative market movement."""

from __future__ import annotations

import datetime as dt
import hashlib

import numpy as np
from horseracing_eval import jrdb_production204 as R
from horseracing_eval.jrdb_production201 import regular
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.production import KEYS, NativeSeed, require
from scripts.jrdb_production201.model import _native_profile
from scripts.jrdb_race_probe190 import objective as O


def load_heads(activation, *, booster_factory):
    promotion, reg = R.validate_promotion(activation)
    encoder = {
        "cat_maps": reg["long_category_maps"],
        "observed_categories": reg["long_observed_categories"],
        "categorical": reg["categorical"],
    }
    heads = {}
    for head, items in promotion["models"].items():
        is_market = head == R.MARKET_HEAD
        numeric = reg["numeric"] + (["lead_minutes"] if is_market else [])
        rounds = R.MARKET_ROUNDS if is_market else 300
        base = {**encoder, "numeric": numeric, "features": numeric + reg["categorical"],
                "head": head, "rounds": rounds, "training_years": reg["long_training_years"]}
        heads[head] = _load_seeds(items, base, booster_factory=booster_factory)
    annual = R.validate_annual_winner(activation)
    if annual is not None:
        release, spec, years = annual
        require(
            spec["numeric"] == reg["numeric"] and spec["categorical"] == reg["categorical"],
            "SK204_ANNUAL_FEATURES_DIFFER",
        )
        base = {
            **spec, "features": spec["numeric"] + spec["categorical"],
            "head": R.ANNUAL_HEAD, "rounds": 300, "training_years": list(range(years[0], years[1] + 1)),
            "promotion_sha": release["promotion_sha"],
        }
        heads[R.ANNUAL_HEAD] = _load_seeds(release["models"], base, booster_factory=booster_factory)
    return heads


def _load_seeds(items, base, *, booster_factory):
    seeds = []
    for item in items:
        raw = regular(item["model"]["path"]).read_bytes()
        model_sha = hashlib.sha256(raw).hexdigest()
        require(model_sha == item["model"]["file_sha"], "SK204_NATIVE_BYTES_CHANGED")
        booster = booster_factory(raw)
        manifest = {**base, "seed": item["seed"], "model_sha": model_sha,
                    "source_contract_sha": R.CONTRACT_SHA}
        manifest["manifest_sha"] = identity_sha(manifest)
        require(
            booster.feature_name() == base["features"]
            and booster.num_feature() == len(base["features"])
            and booster.current_iteration() == base["rounds"],
            "SK204_MODEL_PROFILE_DIFFERS",
        )
        if base["head"] != R.MARKET_HEAD:
            _native_profile(booster, raw, manifest)
        seeds.append(NativeSeed(manifest, booster, item["completion"]["file_sha"]))
    return tuple(seeds)


def _raw_scores(seeds, rows):
    matrix = design_matrix(rows, seeds[0].manifest)
    scores = [
        item.booster.predict(
            matrix, raw_score=True, num_iteration=item.manifest["rounds"], num_threads=1,
        )
        for item in seeds
    ]
    require(all(s.shape == (len(rows),) and np.isfinite(s).all() for s in scores),
            "SK204_RAW_SCORES_INVALID")
    return scores


def predict(winner, market, rows):
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    q = rows.q.to_numpy(float)
    require(
        len(winner) == 15 and len(market) == 3
        and np.isfinite(q).all() and (q > 0).all()
        and np.allclose(np.add.reduceat(q, starts), 1.0, rtol=0, atol=1e-12),
        "SK204_INVALID_WHOLE_FIELD",
    )
    parent = np.mean([O.probabilities(s, sizes) for s in _raw_scores(winner, rows)], axis=0)
    log_q = np.log(q)
    final_hat = O.probabilities(log_q + np.mean(_raw_scores(market, rows), axis=0), sizes)
    adjustment = (np.log(final_hat) - log_q).clip(-R.MARKET_LOG_CHANGE_CAP, R.MARKET_LOG_CHANGE_CAP)
    return O.probabilities(np.log(parent) + R.CORRECTION_WEIGHT * adjustment, sizes)


def predict_live(winner, market, rows, projection):
    proof = projection.field_evidence
    quotes = proof.loc[
        proof.column.eq("odds") & proof.source.eq("jra_official") & proof.provided,
        KEYS + ["official_at", "receipt_sha"],
    ]
    scope = rows[KEYS].merge(quotes, on=KEYS, how="left", validate="one_to_one")
    require(scope[["official_at", "receipt_sha"]].notna().all().all(), "SK204_QUOTE_PROOF_MISSING")
    audit = {}
    cutoff = dt.datetime.fromisoformat(projection.audit["cutoff"])
    for rid, field in scope.groupby("race_id", sort=False):
        require(
            field.official_at.nunique() == field.receipt_sha.nunique() == 1,
            "SK204_MULTIPLE_FIELD_QUOTES",
        )
        post = dt.datetime.fromisoformat(projection.audit["post_times"][rid])
        stamp = field.official_at.iloc[0]
        require(stamp <= cutoff, "SK204_QUOTE_TIME_INVALID")
        minutes = R.lead_minutes(post, stamp)
        audit[rid] = {
            "official_quote_at": stamp.isoformat(),
            "quote_receipt_sha": field.receipt_sha.iloc[0],
            "quote_lead_minutes": minutes,
            "model_lead_minutes": max(minutes, R.MIN_LEAD_MINUTES),
            "correction_weight": R.CORRECTION_WEIGHT,
            "log_change_cap": R.MARKET_LOG_CHANGE_CAP,
        }
    lead = rows.race_id.map({rid: item["model_lead_minutes"] for rid, item in audit.items()})
    return predict(winner, market, rows.assign(lead_minutes=lead)), audit
