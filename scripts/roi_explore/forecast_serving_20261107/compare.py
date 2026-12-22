"""Compare native F/U packages on the fixed, already inspected owned-135 input window.

freeze/predict never read the recent outcomes. score requires sealed predictions.
Already target-encoded IDs stay numeric; no guessed raw IDs are reconstructed.
"""
# ruff: noqa: E402 -- set thread limits and repository imports before numerical libraries.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import pickle
import resource
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
for _package in ("db", "eval", "features", "probability", "training", "serving"):
    sys.path.insert(0, str(ROOT/_package/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
import accuracy_batch_common as common
import mixture_recent_check_135 as recent
from horseracing_eval.dataset import population_masks
from horseracing_eval.predictor import HorseEntry, RaceContext
from horseracing_serving import mixture_correction as correction
from horseracing_serving.mixture_model import average_for_profile, predict_base
from horseracing_serving.mixture_serving import load_mixture_serving_model
from horseracing_training.target_encoding import apply_encoded_columns

OWNED = ROOT/"artifacts/135-mixture-reproducibility/recent-owned-54586a4bf86c"
OUTPUT = ROOT/"artifacts/forecast-serving-candidate-20261107"
PACKAGES = {
    "control": ROOT/"artifacts/model_versions/mix-129-nj6",
    "candidate": ROOT/"artifacts/model_versions/mix-136-u12-20261107",
}
MODEL_VERSIONS = {"control": "mix-129-nj6", "candidate": "mix-136-u12-20261107"}
REGIMES = ("preweight", "full")
BASELINE_BUNDLE_SHA = "28f39715a9c1dba13755ee44f3a439099d5aaffd94685ac11e4d23166b388471"
CONFIG = {
    "period": ["2026-08-29", "2026-09-06"], "train_through": "2026-08-23",
    "primary_regime": "preweight", "secondary_regime": "full",
    "expected_target_races": 144, "expected_included_races": 123,
    "expected_included_horses": 1633, "expected_input_excluded_races": 21,
    "input_adapter": "owned135 exact target-encoded rows; no encoder transformation on historical rows",
    "display": "native corrected WIN mean, then identical frozen owned135 stage lambdas and eps0",
    "primary_statistic": "candidate minus control winner NLL; existing single-winner complete population",
    "bootstrap": {"replicates": 4000, "seed": 20261107, "alpha": .05, "unit": "race_day"},
    "ranking": "saved win descending; horse number missing last; horse ID ascending; descriptive only",
    "all_days_reported": True, "new_fits_by_comparison": 0, "db_access": False,
    "untouched_holdout": False, "prospective": False, "can_adopt": False,
    "eligible_for_verdict": False,
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        handle.write("\n")


def load_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def package_models():
    loaded = {}
    for arm, path in PACKAGES.items():
        metadata = read_json(path/"metadata.json")
        loaded[arm] = load_mixture_serving_model(MODEL_VERSIONS[arm], path, metadata)
        if str(metadata["train_through"]) != CONFIG["train_through"]:
            raise ValueError("Package training cutoff differs")
        if arm == "control" and sha(path/"bundle.json") != BASELINE_BUNDLE_SHA:
            raise ValueError("Active control bundle no longer matches original 129")
    baseline, candidate = loaded["control"].bundle, loaded["candidate"].bundle
    if len(baseline.members) != 6 or len(candidate.members) != 12:
        raise ValueError("Expected fixed six-versus-twelve member packages")
    # The reused six members must be byte-identical, including all preprocessing/calibration.
    for old, new in zip(baseline.manifest["members"], candidate.manifest["members"][:6], strict=True):
        if old["id"] != new["id"]:
            raise ValueError("Reused member order differs")
        for name in ("model.txt", "preprocessor.pkl", "calibrator.pkl", "metadata.json"):
            old_path = PACKAGES["control"]/"members"/old["id"]/name
            new_path = PACKAGES["candidate"]/"members"/new["id"]/name
            if sha(old_path) != sha(new_path):
                raise ValueError("Reused native member bytes differ")
    recent.assert_same_encoders([member.model.encoders for member in candidate.members])
    return loaded


def encoded_base(model, rows):
    """Identical to 135's already-encoded adapter, without decoding or re-encoding IDs."""
    day = rows.race_date.iloc[0]
    context = RaceContext(str(rows.race_id.iloc[0]), day, tuple(HorseEntry(h) for h in rows.horse_id))
    features = recent.encoded_frame(rows, model.feature_cols, model.categorical_cols)
    return recent.predict_serving_encoded(model, context, features)


def synthetic_rows(model):
    """Known, unknown and null TE IDs; categorical values come only from saved vocab metadata."""
    rows = pd.DataFrame([{name: 0. for name in model.feature_cols} for _ in range(4)])
    for name in model.categorical_cols:
        vocab = model.categorical_vocab.get(name, [])
        rows[name] = [vocab[0] if vocab else "__synthetic__"]*4
    for name, encoder in model.encoders.items():
        keys = list(encoder.mapping)
        if not keys:
            raise ValueError("Real candidate encoder has no known category")
        unknown = "__forecast_adapter_unknown__"
        if unknown in encoder.mapping:
            raise ValueError("Synthetic unknown category is not unknown")
        rows[name] = [keys[0], unknown, None, keys[-1]]
    rows["race_id"] = "202608290101"
    rows["race_date"] = dt.date(2026, 8, 29)
    rows["horse_id"] = [f"synthetic-{index}" for index in range(4)]
    return rows


def adapter_parity(models):
    parity = {}
    for member in models["candidate"].bundle.members:
        raw_rows = synthetic_rows(member.model)
        for regime in REGIMES:
            rows = recent.regime_rows(raw_rows, regime)
            ordinary, ordinary_features = predict_base(member.model, rows)
            encoded = apply_encoded_columns(rows[member.model.feature_cols].copy(),
                {col: encoder.transform(rows[col]) for col, encoder in member.model.encoders.items()},
                member.model.feature_cols)
            encoded["race_id"] = rows.race_id
            encoded["race_date"] = rows.race_date
            encoded["horse_id"] = rows.horse_id
            prepared = recent.encoded_frame(encoded, member.model.feature_cols, member.model.categorical_cols)
            pd.testing.assert_frame_equal(prepared.reset_index(drop=True), ordinary_features.reset_index(drop=True), check_exact=True)
            expected = recent.prediction_array(ordinary, rows.horse_id)
            actual = encoded_base(member.model, encoded)
            if not np.array_equal(expected, actual):
                raise ValueError(f"Native raw/encoded adapter parity failed for {member.id}/{regime}")
            parity[f"{member.id}/{regime}"] = {"max_abs_difference": float(np.abs(actual-expected).max()),
                "known_unknown_null_ids": True, "rows": len(rows)}
    return parity


def input_paths():
    return [OWNED/name for name in ("inputs.pkl", "input-receipt.json", "metadata-selection.json",
        "outcomes.pkl", "predictions.pkl")]+[common.SNAPSHOT, common.SNAPSHOT.with_suffix(".json")]


def source_paths(plan):
    paths = [Path(__file__), Path(__file__).with_name("test_compare.py"),
        Path(__file__).with_name("__init__.py"), Path(common.__file__), Path(recent.__file__),
        ROOT/"scripts/mixture_recent_owned_135_54586a4bf86c.py", Path(plan)]
    for package in ("db", "eval", "features", "probability", "training", "serving"):
        paths.extend((ROOT/package/"src").rglob("*.py"))
    return sorted(set(path.resolve() for path in paths))


def freeze(plan):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT/"protocol.json").exists():
        raise FileExistsError("Preserve original protocol; no implicit retry or overwrite")
    package_models()
    receipt = read_json(OWNED/"input-receipt.json")
    for key, expected in (("n_target_races", 144), ("n_included_races", 123), ("n_included_horses", 1633)):
        if receipt[key] != expected:
            raise ValueError("Owned135 fixed input population differs")
    if len(receipt["excluded"]) != 21 or receipt["train_through"] != CONFIG["train_through"]:
        raise ValueError("Owned135 exclusions/training cutoff differ")
    for name in ("inputs.pkl", "raw-inputs.pkl"):
        path = OWNED/name
        if receipt["files"].get(str(path)) != sha(path):
            raise ValueError("Owned135 frozen input binding differs")
    paths = input_paths()+source_paths(plan)
    for package in PACKAGES.values():
        paths.extend(path for path in package.rglob("*") if path.is_file())
    if any(path.is_symlink() for path in paths):
        raise ValueError("Symlink input/package is not accepted")
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(paths))}
    write_json(OUTPUT/"protocol.json", {"config": CONFIG, "input_source_package_sha256": bindings,
        "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "outcome_phase": "Outcome bytes hashed only; semantic labels read by score after prediction seal",
        "limitations": ["Four previously inspected days; not untouched holdout or prospective evidence",
            "Preserved snapshot times do not prove all original feature information provenance",
            "Native bodies are newly constructed serving candidates, not recovered historical annual bodies"]})


def verify_protocol():
    protocol = read_json(OUTPUT/"protocol.json")
    if protocol["config"] != CONFIG:
        raise ValueError("Comparison conditions changed after freeze")
    for name, expected in protocol["input_source_package_sha256"].items():
        path = ROOT/name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError("Frozen source/input/package changed: "+name)
    return protocol


def frozen_inputs():
    data = load_pickle(OWNED/"inputs.pkl")
    if len(data["rows"]) != 123 or sum(map(len, data["rows"].values())) != 1633:
        raise ValueError("Included input population differs")
    if sha(common.SNAPSHOT) != common.SNAPSHOT_SHA256:
        raise ValueError("Frozen111 snapshot identity differs")
    matrix, _unused_historical_labels = load_pickle(common.SNAPSHOT)
    historical = matrix.frame[correction.KEYS].copy()
    del matrix, _unused_historical_labels
    historical["race_date"] = pd.to_datetime(historical.race_date).dt.date
    if historical.race_date.max() != dt.date(2026, 8, 23):
        raise ValueError("Historical input extends past trained cutoff")
    history = pd.concat([historical, data["appearances"]], ignore_index=True)
    if history.duplicated(correction.KEYS[:2]).any():
        raise ValueError("Frozen started history has duplicate identities")
    for rid, rows in data["rows"].items():
        if rows.empty or rows.horse_id.duplicated().any() or set(rows.race_id) != {rid} or rows.race_date.nunique() != 1:
            raise ValueError("Ambiguous input whole field")
        recent.validate_day(rows.race_date.iloc[0])
    return data, history


def infer_encoded(bundle, rows, history, stage):
    ids = rows.horse_id.tolist()
    inputs = correction.build_correction_inputs(rows, history.loc[history.horse_id.isin(ids)])
    corrected = []
    for member in bundle.members:
        base = encoded_base(member.model, rows)
        corrected.append(correction.correct_member_predictions(ids, base[:, 0], inputs,
            member.terms, member.coefficients))
    weights = [float(item["weight"]) for item in bundle.manifest["members"]]
    combined = average_for_profile(bundle.manifest["profile"], corrected, weights)
    return common.heads_from_win(np.asarray([combined[hid].win for hid in ids]),
        lambda2=stage["lambda2"], lambda3=stage["lambda3"])


def predict():
    verify_protocol()
    if (OUTPUT/"execution.json").exists() or (OUTPUT/"predictions.parquet").exists():
        raise FileExistsError("Native comparison already attempted")
    start = time.perf_counter()
    models = package_models()
    with threadpool_limits(limits=1):
        parity = adapter_parity(models)
        data, history = frozen_inputs()
        old_prediction = load_pickle(OWNED/"predictions.pkl")
        rows_out, timing = [], {f"{arm}/{regime}": 0. for arm in PACKAGES for regime in REGIMES}
        prior_parity = 0.
        for rid, original in data["rows"].items():
            for regime in REGIMES:
                rows = recent.regime_rows(original, regime)
                for arm, model in models.items():
                    before = time.perf_counter()
                    heads = infer_encoded(model.bundle, rows, history, data["lambdas"][regime])
                    timing[f"{arm}/{regime}"] += time.perf_counter()-before
                    if arm == "control":
                        old = old_prediction["predictions"][regime]["baseline"][rid]
                        prior_parity = max(prior_parity, float(np.max(np.abs(heads-old))))
                    for index, row in enumerate(rows.itertuples()):
                        rows_out.append({"race_id": rid, "race_date": row.race_date, "horse_id": row.horse_id,
                            "horse_number": row.horse_number, "regime": regime, "arm": arm,
                            **{f"p_{head}": float(heads[index, j]) for j, head in enumerate(common.HEADS)}})
    if prior_parity > 1e-12:
        raise ValueError("Native active control differs from the frozen135 replay")
    predictions = pd.DataFrame(rows_out)
    if predictions.duplicated(["race_id", "horse_id", "regime", "arm"]).any() or len(predictions) != 6532:
        raise ValueError("Prediction population differs")
    verify_protocol()
    with (OUTPUT/"predictions.parquet").open("xb") as handle:
        predictions.to_parquet(handle, index=False)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(OUTPUT/"execution.json", {"status": "PREDICTIONS_FROZEN_BEFORE_RECENT_OUTCOMES",
        "protocol_sha256": sha(OUTPUT/"protocol.json"), "predictions_sha256": sha(OUTPUT/"predictions.parquet"),
        "adapter_parity": parity, "active_vs_frozen135_max_abs": prior_parity,
        "native_inference_seconds": timing, "elapsed_seconds": time.perf_counter()-start,
        "peak_memory_bytes": int(peak if sys.platform == "darwin" else peak*1024),
        "n_races": 123, "n_horses": 1633, "no_recent_outcome_labels_read": True,
        "new_fits": 0, "db_access": False, "can_adopt": False})


def score_records(records, predictions):
    expected_ids = {record.race_id: record.ids for record in records}
    if set(expected_ids) != set(predictions.race_id) or len(expected_ids) != len(records):
        raise ValueError("Outcome and prediction race populations differ")
    summaries, ranking_rows, winner_rows = {}, [], []
    for regime in REGIMES:
        arm_predictions = {}
        for arm in PACKAGES:
            selected = predictions.loc[predictions.regime.eq(regime)&predictions.arm.eq(arm)]
            arm_predictions[arm] = {}
            for record in records:
                frame = selected.loc[selected.race_id.eq(record.race_id)].copy()
                if (frame.horse_id.duplicated().any() or set(frame.horse_id) != set(record.ids)
                        or not pd.to_datetime(frame.race_date).dt.date.eq(record.race_date).all()):
                    raise ValueError("Outcome and prediction whole fields differ")
                frame = frame.set_index("horse_id").loc[list(record.ids)].reset_index()
                heads = common.validate_heads(frame[[f"p_{head}" for head in common.HEADS]].to_numpy(float))
                arm_predictions[arm][record.race_id] = heads
                pop = population_masks(record.er)
                if pop.eligible:
                    ranking = frame.sort_values(["p_win", "horse_number", "horse_id"],
                        ascending=[False, True, True], na_position="last", kind="stable")
                    first = ranking.horse_id.iloc[0]
                    ranking_rows.append({"regime": regime, "arm": arm, "race_id": record.race_id,
                        "race_date": record.race_date, "top1_horse_id": first,
                        "top1_win": pop.started_win[first], "top1_top3": pop.started_top3[first],
                        "top3_winner_capture": int(pop.winner_horse_id in ranking.horse_id.iloc[:3].tolist())})
                    winner_rows.append({"regime": regime, "arm": arm, "race_id": record.race_id,
                        "race_date": record.race_date,
                        "winner_nll": -float(np.log(heads[list(record.ids).index(pop.winner_horse_id), 0]))})
            summaries.setdefault(regime, {})[arm] = common.summarize_predictions(records, arm_predictions[arm])
        if regime == "preweight":
            summaries[regime]["primary_paired_nll"] = common.paired_metrics(records,
                arm_predictions["control"], arm_predictions["candidate"], b=4000, seed=20261107,
                alpha=.05)["winner_nll"]
    ranking = pd.DataFrame(ranking_rows)
    winners = pd.DataFrame(winner_rows)
    for regime in REGIMES:
        for arm in PACKAGES:
            subset = ranking.loc[ranking.regime.eq(regime)&ranking.arm.eq(arm)]
            summaries[regime][arm]["ranking_descriptive"] = {metric: float(subset[metric].mean())
                for metric in ("top1_win", "top1_top3", "top3_winner_capture")}
    day_reports = []
    for (regime, arm, day), subset in ranking.groupby(["regime", "arm", "race_date"]):
        losses = winners.loc[winners.regime.eq(regime)&winners.arm.eq(arm)&winners.race_date.eq(day)]
        day_reports.append({"regime": regime, "arm": arm, "race_date": day,
            "n_eligible_races": len(subset), "winner_nll": float(losses.winner_nll.mean()),
            **{metric: float(subset[metric].mean()) for metric in ("top1_win", "top1_top3", "top3_winner_capture")}})
    return summaries, ranking, pd.DataFrame(day_reports)


def score():
    verify_protocol()
    execution = read_json(OUTPUT/"execution.json")
    if (execution["status"] != "PREDICTIONS_FROZEN_BEFORE_RECENT_OUTCOMES"
        or execution["protocol_sha256"] != sha(OUTPUT/"protocol.json")
        or execution["predictions_sha256"] != sha(OUTPUT/"predictions.parquet")):
        raise ValueError("Predictions were not sealed before recent outcomes")
    if (OUTPUT/"summary.json").exists():
        raise FileExistsError("Native outcome scoring already attempted")
    # This is the first semantic access to the fixed recent outcome labels.
    records = load_pickle(OWNED/"outcomes.pkl")["records"]
    predictions = pd.read_parquet(OUTPUT/"predictions.parquet")
    summaries, ranking, days = score_records(records, predictions)
    verify_protocol()
    write_json(OUTPUT/"summary.json", {"status": "NATIVE_BODY_COMPARISON_COMPLETE", "config": CONFIG,
        "reports": summaries, "all_day_results": days.to_dict("records"),
        "input_coverage": {"target_races": 144, "included_races": 123, "included_horses": 1633,
            "excluded_races": read_json(OWNED/"input-receipt.json")["excluded"]},
        "execution_sha256": sha(OUTPUT/"execution.json"),
        "historical_labels_already_seen": True, "can_adopt": False, "prospective": False})
    with (OUTPUT/"ranking-outcomes.parquet").open("xb") as handle:
        ranking.to_parquet(handle, index=False)
    write_json(OUTPUT/"completion.json", {"status": "PASS", "summary_sha256": sha(OUTPUT/"summary.json"),
        "execution_sha256": sha(OUTPUT/"execution.json"), "new_fits": 0,
        "database_writes": 0, "can_adopt": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "predict", "score"))
    parser.add_argument("--plan", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "freeze":
        if arguments.plan is None:
            parser.error("freeze requires --plan")
        freeze(arguments.plan.resolve())
    elif arguments.command == "predict":
        predict()
    else:
        score()
