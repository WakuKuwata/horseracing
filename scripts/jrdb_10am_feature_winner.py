"""Build and serve the adopted 10:00 winner adjustment using official win odds."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.market_ev import market_structure
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts.jrdb_morning184 import common as C


ROUND = 204
STRENGTH = 2 / 3
YEAR = 2026
RESEARCH = C.ROOT / "artifacts/sk-10am-feature-search-500-20261127"
MANIFEST = C.ROOT / "artifacts/sk-10am-purchase-live/winner-round-204-2026/manifest.json"
DERIVED = {"log_market_probability", "morning_rank", "incumbent_log_share_vs_market", "incumbent_log_band_share_vs_market"}


def ref(path):
    path = Path(path).resolve()
    C.require(path.is_relative_to(C.ROOT), "TEN_AM_WINNER_PIN_OUTSIDE_REPOSITORY")
    return {"path": str(path), "sha256": C.file_sha(path)}


def verified(reference):
    path = Path(reference["path"])
    C.require(path.is_absolute() and ref(path) == reference, "TEN_AM_WINNER_PIN_CHANGED")
    return path


def matrix(prediction, inputs, columns):
    C.require(set(KEYS + ["odds", "p_raw"]) <= set(prediction)
              and (set(columns) - DERIVED) | set(KEYS + ["odds"]) <= set(inputs), "TEN_AM_WINNER_COLUMNS_MISSING")
    p = prediction.reset_index(drop=True)
    sk = inputs.reset_index(drop=True)
    C.require(len(p) >= 2 and p[KEYS].equals(sk[KEYS]) and not p.duplicated(KEYS[:2]).any()
              and np.array_equal(p.odds, sk.odds), "TEN_AM_WINNER_FIELD_DIFFERS")
    C.require(np.isfinite(p.p_raw).all() and p.p_raw.between(0, 1, inclusive="right").all()
              and np.isfinite(p.odds).all() and p.odds.ge(1).all(), "TEN_AM_WINNER_INPUT_INVALID")
    price = market_structure(sk[KEYS + ["odds"]])
    C.require(price.field_size.ge(2).all()
              and np.array_equal(price.field_size, sk.field_size)
              and np.allclose(price.q_entropy_norm, sk.q_entropy_norm, rtol=0, atol=1e-12),
              "TEN_AM_WINNER_MARKET_STRUCTURE_DIFFERS")
    race = p.race_id
    q = price.q
    log_q = np.log(q)
    morning_rank = p.odds.groupby(race, sort=False).rank(method="min")
    band = np.searchsorted([3, 9], morning_rank, side="left")
    keys = [race, band]
    score = p.p_raw
    derived = {
        "log_market_probability": log_q,
        "morning_rank": morning_rank,
        "incumbent_log_share_vs_market": np.log(score / score.groupby(race).transform("sum")) - log_q,
        "incumbent_log_band_share_vs_market": np.log(score / score.groupby(keys).transform("sum"))
        - np.log(np.exp(log_q) / np.exp(log_q).groupby(keys).transform("sum")),
    }
    result = sk.assign(**derived)[list(columns)]
    C.require(not np.isinf(result.to_numpy(dtype=float)).any(), "TEN_AM_WINNER_FEATURE_INVALID")
    return result


def adjust(prediction, raw_adjustment, strength):
    base = prediction.p_raw.to_numpy(dtype=float)
    race = prediction.race_id.factorize(sort=False)[0]
    scores = np.exp(np.log(base) + strength * raw_adjustment)
    base_mass = np.bincount(race, weights=base)[race]
    corrected = base_mass * scores / np.bincount(race, weights=scores)[race]
    C.require(np.isfinite(corrected).all() and (corrected > 0).all(), "TEN_AM_WINNER_OUTPUT_INVALID")
    fallback = np.isin(race, race[corrected > 1])
    final = np.where(fallback, base, corrected)
    C.require(np.allclose(np.bincount(race, weights=final)[race], base_mass, atol=1e-12, rtol=0),
              "TEN_AM_WINNER_MASS_CHANGED")
    return final, fallback


@dataclass(frozen=True)
class Winner:
    manifest: dict
    booster: lgb.Booster

    def predict(self, prediction, inputs):
        features = matrix(prediction, inputs, self.manifest["columns"])
        raw = self.booster.predict(features.to_numpy(dtype=float), raw_score=True, num_threads=1)
        probability, fallback = adjust(prediction, raw, self.manifest["strength"])
        corrected = prediction.assign(p_raw=probability)
        audit = {"manifest_sha": self.manifest["manifest_sha"], "model": self.manifest["model"],
                 "selected_round": ROUND, "strength": self.manifest["strength"], "features_sha": native_frame_sha(features),
                 "baseline_prediction_sha": native_frame_sha(prediction), "adjusted_prediction_sha": native_frame_sha(corrected),
                 "fallback_race_ids": sorted(prediction.loc[fallback, "race_id"].unique().tolist())}
        return corrected, audit


def load(manifest_path, *, year):
    manifest = C.sealed(C.read(manifest_path), "manifest_sha")
    C.require(manifest["year"] == year == YEAR and manifest["round"] == ROUND and manifest["strength"] == STRENGTH
              and manifest["implementation"] == ref(__file__) and manifest["train_last"] < f"{year}-01-01"
              and manifest["replay"]["exact_match"] is True, "TEN_AM_WINNER_RELEASE_DIFFERS")
    booster = lgb.Booster(model_file=str(verified(manifest["model"])))
    C.require(booster.feature_name() == manifest["columns"] and booster.current_iteration() == 48, "TEN_AM_WINNER_SCHEMA_DIFFERS")
    return Winner(manifest, booster)


def prepare(output=MANIFEST):
    """Verify the native 2026 fold and replay the full saved race set before release."""
    from horseracing_training.jrdb_feature_cycle179 import runner
    from scripts.jrdb_production201.features import FEATURES as sk_features

    report_path = RESEARCH / "report.json"
    report = C.sealed(C.read(report_path), "report_sha")
    registration_path = RESEARCH / "registration.json"
    registration = C.sealed(C.read(registration_path), "registration_sha")
    C.require(report["state"] == "COMPLETED" and report["registration_sha"] == registration["registration_sha"]
              and ROUND in report["eligible"] and registration["control"]["strength"] == STRENGTH, "TEN_AM_WINNER_NOT_QUALIFIED")
    selection = next(row for row in report["confirmed"] if row["round"] == ROUND)
    score, target = selection["confirmation"], registration["target"]
    C.require(selection["passes"] and score["delta_nll"] <= target["delta_nll_max_inclusive"]
              and selection["upper_95_simultaneous_nll"] < target["upper_95_bound_max_exclusive"]
              and selection["vs_frozen_features_nll"] < 0, "TEN_AM_WINNER_NOT_QUALIFIED")
    columns = selection["features"]
    C.require(set(columns) - set(registration["control"]["columns"]) <= set(sk_features), "TEN_AM_WINNER_ADDED_INPUT_UNAVAILABLE")
    year_forecast = verified(selection["forecast_refs"][-1])
    job_root = RESEARCH / "jobs" / "confirmation" / str(ROUND)
    job_ref = job_root / "completed" / selection["id"] / f"year={YEAR}" / "seed=1.json"
    completed = C.read(job_ref)
    fit_root = job_root / completed["output"]
    C.require(fit_root / "forecast.parquet" == year_forecast, "TEN_AM_WINNER_FIT_DIFFERS")
    for artifact in completed["artifacts"]:
        C.require(C.file_sha(job_root / artifact["path"]) == artifact["sha256"], "TEN_AM_WINNER_FIT_CHANGED")
    fit = C.read(fit_root.with_name("result.json"))
    C.require(runner.identity_sha(fit) == completed["result_sha"] and fit["trial"] == selection["id"]
              and fit["year"] == YEAR and fit["train_last"] < fit["test_first"] and fit["train_last"][:4] == str(YEAR - 1),
              "TEN_AM_WINNER_FIT_DIFFERS")
    model_path = fit_root / "model.txt"
    booster = lgb.Booster(model_file=str(model_path))
    C.require(booster.feature_name() == columns, "TEN_AM_WINNER_SCHEMA_DIFFERS")
    forecast = pd.read_parquet(year_forecast)
    metadata = [*KEYS, "odds", "race_date", "year"]
    data_path = verified(registration["sources"]["features"])
    source = pd.read_parquet(data_path, columns=list(dict.fromkeys([*metadata, *(x for x in columns if x not in DERIVED)])),
                             filters=[("year", "==", YEAR)])
    pd.testing.assert_frame_equal(source[metadata], forecast[metadata], check_exact=True, check_dtype=False)
    prediction = forecast[KEYS + ["odds"]].assign(p_raw=forecast.current)
    engine = Winner({"columns": columns, "strength": STRENGTH, "model": ref(model_path), "manifest_sha": "historical-replay"}, booster)
    replay, replay_audit = engine.predict(prediction, source)
    np.testing.assert_array_equal(replay.p_raw, forecast.candidate)
    body = {"year": YEAR, "round": ROUND, "strength": STRENGTH, "columns": columns, "train_first": fit["train_first"],
            "train_last": fit["train_last"], "model": ref(model_path), "training_job": ref(job_ref), "training_result": ref(fit_root.with_name("result.json")),
            "implementation": ref(__file__), "historical_report": ref(report_path), "historical_registration": ref(registration_path),
            "historical_nll_delta": score["delta_nll"], "upper_95_simultaneous_nll": selection["upper_95_simultaneous_nll"],
            "replay": {"exact_match": True, "races": int(forecast.race_id.nunique()), "starters": len(forecast),
                       "forecast": ref(year_forecast), "computed_rows_sha": replay_audit["adjusted_prediction_sha"]}}
    return C.write(output, C.seal(body, "manifest_sha"), immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.parse_args()
    print(prepare())
