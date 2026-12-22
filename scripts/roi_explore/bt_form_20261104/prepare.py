"""Prepare immutable BT-form inputs from existing local snapshots; no DB calls."""
# ruff: noqa: E402 -- model helper constrains numerical threads before imports.
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


old = module("bt_prepare_models143", ROOT / "scripts/roi_explore/roi_improvement_143/models.py")
features = module("bt_prepare_features", HERE / "features.py")
import numpy as np
import pandas as pd

OUT = ROOT / "artifacts/bt-form-20261104"
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
DELTA = ROOT / "artifacts/relative-ability-full-replay-20261103/delta"
PRICES = ROOT / "artifacts/157-verified-roi-comparison/snapshot-v2"
JUDGED = ROOT / "artifacts/pl-top3-judged-replay-20261102"
NEARPOST = ROOT / "artifacts/pl-top3-nearpost-20261102"
PLAN = ROOT / "docs/plan/bt-form-validation-20261104.md"
KEYS = features.KEYS
RAW_COLUMNS = KEYS + ["race_date", "horse_number", "field_size", "odds", "result_status", "finish_order", "track_type"]
FLAT_TYPES = ("芝", "ダ", "ダート", "turf", "dirt")
CONFIG = {"features": features.CONFIG, "history_from": "2007-01-01", "base_through": "2026-06-26",
          "delta_from": "2026-06-27", "delta_through": "2026-10-30",
          "new_external_requests": 0, "database_calls": 0,
          "price_provenance": "saved DB snapshot values, not certified final or historical capture timestamps",
          "labels": "separate from features; official payout winner for replays; nearpost top2/3 unknown"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        f.write("\n")


def save(path, frame):
    with Path(path).open("xb") as f:
        frame.to_parquet(f, index=False)


def source_paths():
    return [Path(__file__), HERE / "features.py", Path(old.__file__), Path(old.base.__file__),
            Path(old.base.legacy.__file__), PLAN, ROOT / "scripts/tests/test_bt_form_features_20261104.py",
            ROOT / "scripts/tests/test_bt_form_prepare_20261104.py"]


def input_paths():
    return [ROWS, PRICES / "raw.parquet", PRICES / "manifest.json", DELTA / "manifest.json",
            *[DELTA / f"{n}.parquet" for n in ("races", "race_horses", "race_results")],
            JUDGED / "judged.parquet", JUDGED / "parity.json", JUDGED / "prepare-protocol.json",
            NEARPOST / "predictions.parquet", NEARPOST / "parity.json", NEARPOST / "protocol.json"]


def read_saved_prices(path):
    """date32 comparisons require calendar-date operands, not string scalars."""
    prices = pd.read_parquet(path, columns=KEYS + ["race_date", "horse_number", "odds", "odds_observed_fallback"],
                             filters=[("race_date", ">=", date(2026, 6, 27)),
                                      ("race_date", "<=", date(2026, 10, 30))])
    days = pd.to_datetime(prices.race_date, errors="raise")
    if not days.between("2026-06-27", "2026-10-30").all():
        raise ValueError("Price pushdown exceeded fixed calendar scope")
    return prices


def flat_mask(values):
    return values.isin(FLAT_TYPES)


def price_delta():
    manifest = read(DELTA / "manifest.json")
    if manifest["start"] != "2026-06-27" or manifest["end"] != "2026-10-30":
        raise ValueError("Bounded history delta differs")
    if manifest["settings"]["read_only"] != "on" or manifest["settings"]["isolation"] != "repeatable read":
        raise ValueError("Delta was not a read-only repeatable-read snapshot")
    for name, value in manifest["tables"].items():
        if sha(DELTA / f"{name}.parquet") != value["sha256"]:
            raise ValueError("Historical result delta changed")
    pm = read(PRICES / "manifest.json")
    if sha(PRICES / "raw.parquet") != pm["tables"]["raw"]["sha256"]:
        raise ValueError("Saved historical price snapshot changed")
    if pm["settings"]["read_only"] != "on" or pm["settings"]["isolation"] != "repeatable read":
        raise ValueError("Price snapshot provenance differs")
    races = pd.read_parquet(DELTA / "races.parquet", columns=["race_id", "race_date", "track_type"])
    races["race_date"] = pd.to_datetime(races.race_date).dt.normalize()
    races = races.loc[races.race_date.between("2026-06-27", "2026-10-30") & flat_mask(races.track_type)].copy()
    entries = pd.read_parquet(DELTA / "race_horses.parquet", columns=KEYS + ["horse_number", "entry_status"])
    entries = entries.loc[entries.race_id.isin(races.race_id) & entries.entry_status.eq("started")].copy()
    if len(races) != 1184 or len(entries) != 15623:
        raise ValueError("Bounded flat delta lost a declared surface/started field")
    results = pd.read_parquet(DELTA / "race_results.parquet", columns=KEYS + ["finish_order", "result_status"])
    results = results.loc[results.race_id.isin(races.race_id)]
    prices = read_saved_prices(PRICES / "raw.parquet")
    prices = prices.loc[prices.race_id.isin(races.race_id)].copy()
    if entries.duplicated(KEYS).any() or prices.duplicated(KEYS).any() or results.duplicated(KEYS).any():
        raise ValueError("Ambiguous historical delta identity")
    left, right = pd.MultiIndex.from_frame(entries[KEYS]), pd.MultiIndex.from_frame(prices[KEYS])
    if len(left) != len(right) or set(left) != set(right):
        raise ValueError("Historical price delta must cover the exact full started fields")
    joined = entries.merge(races, on="race_id", validate="many_to_one").merge(
        prices, on=KEYS, suffixes=("", "_price"), validate="one_to_one")
    if (not joined.horse_number.eq(joined.horse_number_price).all()
            or not joined.race_date.eq(pd.to_datetime(joined.race_date_price)).all()):
        raise ValueError("Historical price identity date/number differs")
    joined = joined.merge(results, on=KEYS, how="left", validate="one_to_one")
    joined["field_size"] = joined.groupby("race_id").race_id.transform("size")
    summary = {"races": int(joined.race_id.nunique()), "rows": len(joined),
               "from": str(joined.race_date.min()), "through": str(joined.race_date.max()),
               "missing_prices": int(joined.odds.isna().sum()),
               "price_timestamp_fallback_counts": joined.odds_observed_fallback.value_counts(dropna=False).to_dict(),
               "exact_started_keys_dates_numbers": True}
    # JSON keys are text; provenance flags never enter the feature model.
    summary["price_timestamp_fallback_counts"] = {str(k): int(v) for k, v in summary["price_timestamp_fallback_counts"].items()}
    return joined[RAW_COLUMNS], results, summary


def add_features(observations, original):
    additions = features.history_features(observations, original)
    if set(features.EXTRA + ["bt_last_observation_date"]) & set(original):
        raise ValueError("Feature addition would overwrite an original column")
    result = original.reset_index(drop=True).copy()
    for col in features.EXTRA + ["bt_last_observation_date"]:
        result[col] = additions[col].to_numpy()
    pd.testing.assert_frame_equal(original.reset_index(drop=True), result[original.columns], check_exact=True)
    return result


def add_labels(frame, results, *, official=False, unavailable=False):
    out = frame.copy()
    if set(["y_win", "y_top2", "y_top3", "complete_results"]) & set(out):
        raise ValueError("Scoring label columns already present")
    out["y_win"] = out.payout_yen.gt(0).astype(int) if official else out.won.astype(int)
    if unavailable:
        out["y_top2"], out["y_top3"], out["complete_results"] = np.nan, np.nan, False
        return out
    scores = frame[KEYS].merge(results[KEYS + ["finish_order", "result_status"]], on=KEYS, how="left", validate="one_to_one")
    finished = scores.result_status.eq("finished").fillna(False)
    position = pd.to_numeric(scores.finish_order, errors="coerce")
    valid = scores.result_status.isin(features.KNOWN_RESULTS) & (~finished | (position.notna() & position.ge(1) & position.mod(1).eq(0)))
    complete = valid.groupby(frame.race_id.to_numpy()).transform("all")
    observed_win = finished & position.eq(1)
    if not observed_win.to_numpy().astype(int)[complete].tolist() == out.y_win.to_numpy()[complete].tolist():
        raise ValueError("Complete result winner disagrees with official or original source")
    out["y_top2"] = (finished & position.le(2)).astype(int).where(complete, np.nan).to_numpy()
    out["y_top3"] = (finished & position.le(3)).astype(int).where(complete, np.nan).to_numpy()
    out["complete_results"] = complete.to_numpy(bool)
    return out


def prepare(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    paths = source_paths() + input_paths()
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    raw = pd.read_parquet(ROWS, columns=RAW_COLUMNS)
    dates = pd.to_datetime(raw.race_date)
    raw = raw.loc[dates.between("2007-01-01", "2026-06-26") & flat_mask(raw.track_type)].copy()
    if len(raw) != 919434:
        raise ValueError("Frozen base flat history size differs; surface aliases must preserve all919434 rows")
    raw["race_date"] = pd.to_datetime(raw.race_date)
    delta, delta_results, delta_summary = price_delta()
    history = pd.concat([raw, delta], ignore_index=True)
    save(out / "history-input.parquet", history)
    observations, exclusions = features.build_observations(history)
    save(out / "observations.parquet", observations)
    save(out / "history-field-ledger.parquet", exclusions)
    target = old.base.read_rows(ROWS)
    prepared = add_features(observations, target)
    prepared = add_labels(prepared, raw)
    save(out / "prepared-input.parquet", prepared)
    result = {"config": CONFIG, "delta": delta_summary, "history_rows": len(history), "observations": len(observations),
              "field_reasons": {str(k): int(v) for k, v in exclusions.reason.value_counts().items()},
              "literal_cap999_9": int(exclusions.n_literal_cap999_9.sum()), "cohorts": {}}
    for cohort, source in (("judged389", JUDGED / "judged.parquet"), ("nearpost21", NEARPOST / "predictions.parquet")):
        original = pd.read_parquet(source)
        replay = add_features(observations, original)
        replay = add_labels(replay, delta_results, official=True, unavailable=cohort == "nearpost21")
        save(out / f"replay-{cohort}.parquet", replay)
        result["cohorts"][cohort] = {"races": int(replay.race_id.nunique()), "rows": len(replay),
            "complete_topk_races": int(replay.loc[replay.complete_results].race_id.nunique()),
            "available_prior_histories": int(replay[features.EXTRA[-1]].gt(0).sum())}
    result["target"] = {"rows": len(prepared), "original_columns_bit_unchanged": True,
                         "feature_nonmissing": {c: int(prepared[c].notna().sum()) for c in features.EXTRA}}
    for name, expected in bindings.items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Preparation input/source changed: {name}")
    result["prepared_sha256"] = {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}
    write(out / "input-summary.json", result)
    print(json.dumps({"status": "PREPARED", "target_rows": len(prepared), "observations": len(observations), "cohorts": result["cohorts"]}), flush=True)


def freeze(out):
    out = Path(out).resolve()
    train = module("bt_freeze_training", HERE / "run.py")
    replay = module("bt_freeze_replay", HERE / "replay.py")
    train.assert_native()
    original = read(out / "prepare-protocol.json")
    for name, expected in original["input_and_source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Preparation source changed before full freeze: {name}")
    summary = read(out / "input-summary.json")
    for name, expected in summary["prepared_sha256"].items():
        if sha(out / name) != expected:
            raise ValueError("Prepared input changed")
    paths = sorted(set(source_paths() + input_paths() + train.source_paths() + train.input_paths()
                       + replay.source_paths() + replay.input_paths() + [out / "prepare-protocol.json", out / "input-summary.json"]
                       + [out / name for name in summary["prepared_sha256"]]))
    document = {"config": {"preparation": CONFIG, "training": train.CONFIG, "replay": replay.CONFIG},
                "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths},
                "runtime": train.runtime(), "can_adopt": False, "eligible_for_verdict": False}
    write(out / "protocol.json", document)
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    print(f"Frozen {len(paths)} input/source files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "freeze"))
    parser.add_argument("--out", type=Path, default=OUT)
    arguments = parser.parse_args()
    (prepare if arguments.command == "prepare" else freeze)(arguments.out)
