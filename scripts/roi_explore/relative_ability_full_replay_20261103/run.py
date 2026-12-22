"""Per-day original 059 reconstruction and fixed full13 candidate price replay."""
from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


FEATURE_SOURCE = ROOT / "scripts/roi_explore/relative_ability_full_20261103/features.py"
features = module("full13_replay_axes", FEATURE_SOURCE)
EXPORT_SOURCE = Path(__file__).with_name("export.py")
exporter = module("full13_replay_export", EXPORT_SOURCE)
METRIC_SOURCE = ROOT / "scripts/roi_explore/race_bagging_replay_20261103.py"
metrics = module("full13_replay_metrics", METRIC_SOURCE)
SIX_SOURCE = ROOT / "scripts/roi_explore/relative_ability_screen_20261103/features.py"
six = module("full13_replay_six", SIX_SOURCE)
OUT = ROOT / "artifacts/relative-ability-full-replay-20261103"
PLAN = ROOT / "docs/plan/relative-ability-full-replay-20261103.md"
TRAIN = ROOT / "artifacts/relative-ability-full-20261103"
SIX_TRAIN = ROOT / "artifacts/relative-ability-screen-20261103"
ROW = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
OLD_REPLAY = ROOT / "artifacts/relative-ability-replay-20261103"
SOURCES = {"judged389": metrics.JUDGED / "judged.parquet",
           "nearpost21": metrics.NEARPOST / "predictions.parquet"}
KEYS = ["race_id", "horse_id"]
ARMS = ["relative13_normalized", "weighted3_normalized", "relative6_normalized",
        "weighted15_normalized", "current_ens15_raw"]
CONFIG = {
    "candidate": "original059-full13-plus-roi77-replay-v1", "seeds": [1, 2, 3],
    "extra_features": features.EXTRA, "raw_axes": features.AXES, "arms": ARMS,
    "date_rule": "for each target day, only raw history strictly before day plus result-free synthetic targets",
    "history_from": "2007-01-01", "frozen_base_through": "2026-06-26",
    "delta_from": "2026-06-27", "delta_through": "2026-10-30",
    "keys": "exact IDs only; missing values remain NaN; invalid target metadata excludes whole race",
    "synthetic_target_results": "all missing, including clock and last3f; target price not read by axes",
    "original_columns": "all original saved columns unchanged; append only 13 relative columns",
    "new_features_retrospectively_reconstructed": True,
    "normalization": "mean3 raw binary p, then full started field normalization",
    "primary_policy": "flat100", "secondary_policy": "budget1000", "threshold_strict_gt": 1.2,
    "contrasts": ["relative13-minus-weighted3", "relative13-minus-relative6"],
    "bootstrap": {"b": 20000, "seed": 20261103, "family": 4,
                  "block": "all common eligible race days; single-day CI null"},
    "outcomes_previously_seen": True, "can_adopt": False, "eligible_for_verdict": False,
}
sha, write = exporter.sha, exporter.write


def normalize_frames(frames):
    races, rh, rr = (x.copy() for x in (frames.races, frames.race_horses, frames.race_results))
    races["race_date"] = pd.to_datetime(races.race_date).dt.normalize()
    for col in ["finish_order", "last_3f", "first_3f"]:
        if col in rr:
            rr[col] = pd.to_numeric(rr[col], errors="raise").astype("float64")
    for col in ("finish_time", "finish_time_diff"):
        rr[col] = pd.to_timedelta(rr[col]).astype("timedelta64[us]")
    rr["corner_orders"] = rr.corner_orders.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    return features.Frames(races=races, race_horses=rh, race_results=rr)


def load_combined(out):
    delta = out / "delta"
    manifest = json.loads((delta / "manifest.json").read_text())
    assert manifest["start"] == "2026-06-27" and manifest["end"] == "2026-10-30"
    assert manifest["settings"]["read_only"] == "on" and manifest["settings"]["isolation"] == "repeatable read"
    for name, info in manifest["tables"].items():
        assert sha(delta / (name + ".parquet")) == info["sha256"]
    base = features.load_history()
    dr, dh, dx = [pd.read_parquet(delta / (name + ".parquet"))
                  for name in ("races", "race_horses", "race_results")]
    dr["race_date"] = pd.to_datetime(dr.race_date).dt.normalize()
    assert dr.race_date.between("2026-06-27", "2026-10-30").all()
    assert not set(base.races.race_id).intersection(dr.race_id)
    return normalize_frames(features.Frames(
        races=pd.concat([base.races, dr], ignore_index=True, sort=False),
        race_horses=pd.concat([base.race_horses, dh], ignore_index=True, sort=False),
        race_results=pd.concat([base.race_results, dx], ignore_index=True, sort=False)))


def target_coverage(frame):
    """A missing axis value is allowed; unalignable field/date/distance/surface keys are not."""
    retained, ledger = [], []
    required = KEYS + ["race_date", "horse_number", "field_size", "distance", "track_type", "venue_code",
                       "jockey_id", "trainer_id", "race_class"]
    ambiguous = (set(frame.loc[frame.duplicated(["horse_id", "race_date"], keep=False), "race_id"])
                 if {"horse_id", "race_date"} <= set(frame.columns) else set())
    for rid, group in frame.groupby("race_id", sort=False):
        reason = "eligible"
        if not set(required) <= set(group.columns):
            reason = "missing_metadata_column"
        elif group[KEYS + ["horse_number", "race_date", "distance", "track_type", "venue_code"]].isna().any().any():
            reason = "missing_target_key_or_race_metadata"
        elif group.duplicated(KEYS).any() or group.horse_number.duplicated().any():
            reason = "duplicate_target_starter"
        elif rid in ambiguous:
            reason = "ambiguous_multiple_target_appearances_on_day"
        elif not group.field_size.eq(len(group)).all() or len(group) < 2:
            reason = "incomplete_started_field"
        elif any(group[c].nunique(dropna=False) != 1 for c in ["race_date", "distance", "track_type", "venue_code", "race_class"]):
            reason = "mixed_race_metadata"
        if reason == "eligible":
            retained.append(group)
        ledger.append({"race_id": str(rid), "n_horses": len(group), "reason": reason})
    result = pd.concat(retained, ignore_index=True) if retained else frame.iloc[:0].copy()
    return result, ledger


def day_frames(history, targets):
    """Strict past history + one result-free synthetic complete field per target race."""
    day_values = pd.to_datetime(targets.race_date).dt.normalize().unique()
    if len(day_values) != 1:
        raise ValueError("Exactly one target day required")
    day = pd.Timestamp(day_values[0])
    races = history.races.loc[pd.to_datetime(history.races.race_date).lt(day)].copy()
    ids = set(races.race_id)
    rh = history.race_horses.loc[history.race_horses.race_id.isin(ids)].copy()
    rr = history.race_results.loc[history.race_results.race_id.isin(ids)].copy()
    # Quarantine an ambiguous whole history race; never infer aliases or delete one duplicate horse.
    invalid = set(rh.loc[rh[KEYS + ["horse_number"]].isna().any(axis=1) |
                         rh.duplicated(KEYS, keep=False) |
                         rh.duplicated(["race_id", "horse_number"], keep=False), "race_id"])
    appearances = rh.merge(races[["race_id", "race_date"]], on="race_id", how="left", validate="many_to_one")
    invalid.update(appearances.loc[appearances.duplicated(["horse_id", "race_date"], keep=False), "race_id"])
    if invalid:
        races = races.loc[~races.race_id.isin(invalid)]
        rh = rh.loc[~rh.race_id.isin(invalid)]
        rr = rr.loc[~rr.race_id.isin(invalid)]
    if set(targets.race_id).intersection(races.race_id):
        raise ValueError("Target ID exists in strict past history")
    race_cols = ["race_id", "race_date", "venue_code", "distance", "track_type", "race_class"]
    tr = targets[race_cols].drop_duplicates("race_id").copy()
    tr["race_date"] = pd.to_datetime(tr.race_date).dt.normalize()
    th = pd.DataFrame({c: targets[c].to_numpy() for c in KEYS + ["horse_number", "jockey_id", "trainer_id"]})
    th["entry_status"] = "started"
    th["running_style"] = np.nan
    th["jockey_weight"] = np.nan
    tx = targets[KEYS].copy()
    for col in rr.columns:
        if col not in KEYS:
            tx[col] = pd.NaT if col in ["finish_time", "finish_time_diff"] else None
    result = normalize_frames(features.Frames(
        races=pd.concat([races, tr], ignore_index=True, sort=False),
        race_horses=pd.concat([rh, th], ignore_index=True, sort=False),
        race_results=pd.concat([rr, tx], ignore_index=True, sort=False)))
    return result, sorted(str(x) for x in invalid)


def add_features(history, original, *, day_callback=None):
    retained, coverage = target_coverage(original)
    if retained.empty:
        raise ValueError("No complete eligible target fields")
    raw_parts, histories = [], []
    dates = pd.to_datetime(retained.race_date).dt.strftime("%Y-%m-%d")
    for day in sorted(dates.unique()):
        target = retained.loc[dates.eq(day)].copy().reset_index(drop=True)
        frames, excluded = day_frames(history, target)
        reference = target[KEYS + ["race_date", "horse_number", "field_size"]]
        axes = features.build_axes(frames, reference)
        raw_parts.append(axes)
        histories.append({"target_day": day, "target_races": int(target.race_id.nunique()),
                          "history_races": int(frames.races.race_id.nunique() - target.race_id.nunique()),
                          "history_excluded_races": excluded,
                          "max_real_history_day": str(pd.to_datetime(frames.races.loc[~frames.races.race_id.isin(target.race_id), "race_date"]).max().date())})
        if day_callback:
            day_callback(day, len(target))
        del frames
    raw = pd.concat(raw_parts, ignore_index=True)
    if raw.duplicated(KEYS).any():
        raise ValueError("Duplicate derived target axes")
    aligned = retained[KEYS].merge(raw, on=KEYS, how="left", sort=False, validate="one_to_one")
    if len(aligned) != len(retained) or not aligned[KEYS].equals(retained[KEYS]):
        raise ValueError("Derived axis row coverage differs")
    reference = retained[KEYS + ["horse_number", "field_size"]].copy()
    reference[features.AXES] = aligned[features.AXES]
    extra = features.relative_features(reference)
    if set(features.EXTRA).intersection(retained.columns):
        raise ValueError("Would overwrite an existing relative column")
    prepared = retained.copy()
    prepared[features.EXTRA] = extra[features.EXTRA]
    pd.testing.assert_frame_equal(prepared[retained.columns], retained, check_exact=True)
    # Match original key order, even though per-day computation was grouped chronologically.
    kept_keys = set(map(tuple, prepared[KEYS].to_numpy()))
    expected = original.loc[[tuple(x) in kept_keys for x in original[KEYS].to_numpy()]].reset_index(drop=True)
    prepared = expected.merge(prepared[KEYS + features.EXTRA], on=KEYS, how="left", sort=False, validate="one_to_one")
    pd.testing.assert_frame_equal(prepared[expected.columns], expected, check_exact=True)
    return prepared, aligned, {"coverage": coverage, "days": histories}


def source_paths():
    return [Path(__file__), EXPORT_SOURCE, FEATURE_SOURCE, METRIC_SOURCE, SIX_SOURCE, metrics.HELPER,
            metrics.helper.BASE_PATH, PLAN,
            ROOT / "scripts/tests/test_relative_ability_full_replay_20261103.py", *features.source_files()]


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    history = load_combined(out)
    paths = [*source_paths(), *(features.DATA / f"{n}.parquet" for n in ["races", "race_horses", "race_results"]),
             features.DATA / "manifest.json", out / "delta/manifest.json", out / "delta/export-protocol.json",
             *(out / "delta" / f"{n}.parquet" for n in ["races", "race_horses", "race_results"]),
             *SOURCES.values()]
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    reports = {}
    for cohort, path in SOURCES.items():
        original = pd.read_parquet(path).reset_index(drop=True)
        prepared, axes, coverage = add_features(history, original,
            day_callback=lambda day, n: print(f"{cohort} axes day={day} rows={n}", flush=True))
        for suffix, frame in [("prepared", prepared), ("axes", axes)]:
            with (out / f"{cohort}-{suffix}.parquet").open("xb") as f:
                frame.to_parquet(f, index=False)
        reports[cohort] = {"original_races": int(original.race_id.nunique()), "original_rows": len(original),
                           "prepared_races": int(prepared.race_id.nunique()), "prepared_rows": len(prepared),
                           "extra_nonmissing": {c: int(prepared[c].notna().sum()) for c in features.EXTRA}, **coverage}
    protocol = json.loads((out / "prepare-protocol.json").read_text())
    for path, digest in protocol["input_and_source_sha256"].items():
        assert sha(ROOT / path) == digest, path
    write(out / "prepare-report.json", {"config": CONFIG, "cohorts": reports, "candidate_predictions": 0})
    write(out / "prepared-sha256.json", {p.name: sha(p) for p in out.iterdir()
          if p.is_file() and not p.name.endswith(".log") and p.name != "prepared-sha256.json"})


def folders():
    return {ARMS[0]: [TRAIN / "fits/year_2026" / f"seed_{s:02}" for s in [1, 2, 3]],
            ARMS[1]: [ROW / f"seed_{s:02}/year_2026/weighted_baseline" for s in [1, 2, 3]],
            ARMS[2]: [SIX_TRAIN / "fits/year_2026" / f"seed_{s:02}" for s in [1, 2, 3]]}


def freeze(out):
    assert sha(TRAIN / "protocol.json") == json.loads((TRAIN / "protocol-sha256.json").read_text())["sha256"]
    training = json.loads((TRAIN / "protocol.json").read_text())
    for path, digest in training["input_and_source_sha256"].items():
        assert sha(ROOT / path) == digest, path
    for name, digest in json.loads((out / "prepared-sha256.json").read_text()).items():
        assert sha(out / name) == digest, name
    assert sha(OLD_REPLAY / "protocol.json") == json.loads((OLD_REPLAY / "protocol-sha256.json").read_text())["sha256"]
    for path, digest in json.loads((OLD_REPLAY / "protocol.json").read_text())["input_source_model_sha256"].items():
        assert sha(ROOT / path) == digest, path
    for name, digest in json.loads((OLD_REPLAY / "output-sha256.json").read_text()).items():
        assert sha(OLD_REPLAY / name) == digest, name
    paths = [*source_paths(), out / "prepare-protocol.json", out / "prepare-report.json", out / "prepared-sha256.json",
             TRAIN / "protocol.json", TRAIN / "protocol-sha256.json",
             OLD_REPLAY / "protocol.json", OLD_REPLAY / "protocol-sha256.json",
             OLD_REPLAY / "output-sha256.json", OLD_REPLAY / "independent-audit.json",
             *(out / f"{name}-prepared.parquet" for name in SOURCES),
             *(OLD_REPLAY / f"{name}.parquet" for name in SOURCES)]
    p = json.loads((out / "prepare-protocol.json").read_text())
    for name, digest in p["input_and_source_sha256"].items():
        assert sha(ROOT / name) == digest, name
    for arm, fs_list in folders().items():
        for f in fs_list:
            receipt = json.loads((f / "receipt.json").read_text())
            spec = json.loads((f / "feature_spec.json").read_text())
            assert spec["training_cutoff"] < "2026-01-01"
            for name in ["model.txt", "feature_spec.json"]:
                assert sha(f / name) == receipt["hashes"][name]
            if arm == ARMS[0]:
                assert spec["features"][-13:] == features.EXTRA
            paths.extend(f / name for name in ["model.txt", "feature_spec.json", "receipt.json"])
    write(out / "score-protocol.json", {"config": CONFIG,
          "input_source_model_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(out / "score-protocol-sha256.json", {"sha256": sha(out / "score-protocol.json")})


def summary(frame, policy):
    days = sorted(frame.race_date.unique())
    stats, daily = {}, {}
    for arm in ARMS:
        amounts = metrics.stakes(frame, arm + "_ev", policy)
        returns = amounts / 100 * frame.payout_yen.to_numpy(float)
        table = frame[["race_id", "race_date", "post_time"]].copy()
        table["stake"], table["returned"] = amounts, returns
        daily[arm] = table.groupby("race_date")[["stake", "returned"]].sum().reindex(days, fill_value=0)
        race = table.groupby(["post_time", "race_id"])[["stake", "returned"]].sum().sort_index()
        cum = np.r_[0., np.cumsum(race.returned - race.stake)]
        p = metrics.full_field_normalize(frame[arm + "_p"].to_numpy(float), frame.race_id)
        winner = frame.payout_yen.gt(0).to_numpy()
        invested, returned = int(amounts.sum()), int(round(returns.sum()))
        stats[arm] = {"n_bets": int((amounts > 0).sum()), "n_hits": int(((amounts > 0) & winner).sum()),
                      "stake_yen": invested, "return_yen": returned, "profit_yen": returned - invested,
                      "roi": returned / invested if invested else None,
                      "max_drawdown_yen": int(np.max(np.maximum.accumulate(cum) - cum)),
                      "profit_with_top5_returns_zero_yen": returned - invested - int(np.sort(returns)[-5:].sum()),
                      "winner_nll": float(-np.log(p[winner]).mean())}
        frame[arm + "_" + policy + "_stake"] = amounts
    contrasts = {}
    count = None
    if len(days) >= 2:
        count = np.random.default_rng(20261103).multinomial(len(days), np.full(len(days), 1 / len(days)), size=20000)
    races_per_day = frame.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
    for control in ARMS[1:3]:
        result = {"roi_difference": stats[ARMS[0]]["roi"] - stats[control]["roi"]
                  if stats[ARMS[0]]["roi"] is not None and stats[control]["roi"] is not None else None,
                  "profit_difference_yen": stats[ARMS[0]]["profit_yen"] - stats[control]["profit_yen"],
                  "roi_ci95": None, "roi_family95_ci": None, "undefined_roi_replicates": None,
                  "profit_per_race_ci95": None, "profit_per_race_family95_ci": None}
        if count is not None:
            a, b = daily[ARMS[0]], daily[control]
            an, ad = count @ a.returned.to_numpy(), count @ a.stake.to_numpy()
            bn, bd = count @ b.returned.to_numpy(), count @ b.stake.to_numpy()
            delta = np.divide(an, ad, out=np.full(20000, np.nan), where=ad > 0) - np.divide(bn, bd, out=np.full(20000, np.nan), where=bd > 0)
            finite = np.isfinite(delta)
            result["undefined_roi_replicates"] = int((~finite).sum())
            if finite.any():
                result["roi_ci95"] = np.percentile(delta[finite], [2.5, 97.5]).tolist()
                result["roi_family95_ci"] = np.percentile(delta[finite], [.625, 99.375]).tolist()
            profit = ((an - ad) - (bn - bd)) / (count @ races_per_day)
            result["profit_per_race_ci95"] = np.percentile(profit, [2.5, 97.5]).tolist()
            result["profit_per_race_family95_ci"] = np.percentile(profit, [.625, 99.375]).tolist()
        contrasts[control] = result
    return {"n_races": int(frame.race_id.nunique()), "n_days": len(days), "arms": stats,
            "candidate_minus_controls": contrasts}


def score(out):
    assert sha(out / "score-protocol.json") == json.loads((out / "score-protocol-sha256.json").read_text())["sha256"]
    protocol = json.loads((out / "score-protocol.json").read_text())
    assert json.dumps(protocol["config"], sort_keys=True) == json.dumps(CONFIG, sort_keys=True)
    for path, digest in protocol["input_source_model_sha256"].items():
        assert sha(ROOT / path) == digest, path
    reports = {}
    for cohort in SOURCES:
        frame = pd.read_parquet(out / f"{cohort}-prepared.parquet").reset_index(drop=True)
        original = pd.read_parquet(SOURCES[cohort]).reset_index(drop=True)
        old = pd.read_parquet(OLD_REPLAY / f"{cohort}.parquet").reset_index(drop=True)
        old = frame[KEYS].merge(old, on=KEYS, how="left", sort=False, validate="one_to_one")
        assert old[KEYS].equals(frame[KEYS])
        expected = frame[KEYS].merge(original, on=KEYS, how="left", sort=False, validate="one_to_one")
        pd.testing.assert_frame_equal(frame[original.columns], expected[original.columns], check_exact=True)
        extra6 = six.relative_features(frame)
        for col in six.EXTRA:
            if col not in frame.columns:
                frame[col] = extra6[col]
        for arm, fs_list in folders().items():
            raw = np.mean(np.vstack([metrics.helper.model_predict(frame, f, "binary") for f in fs_list]), axis=0)
            frame[arm + "_p"] = metrics.full_field_normalize(raw, frame.race_id)
            frame[arm + "_ev"] = frame[arm + "_p"] * frame.odds
        frame[ARMS[3] + "_p"] = old.weighted15_normalized_p.to_numpy()
        frame[ARMS[3] + "_ev"] = frame[ARMS[3] + "_p"] * frame.odds
        frame[ARMS[4] + "_p"] = frame.current_ens15.to_numpy()
        frame[ARMS[4] + "_ev"] = frame.current_ens15 * frame.odds
        frame["race_date"] = frame.race_date.astype(str)
        reports[cohort] = {policy: summary(frame, policy) for policy in ["flat100", "budget1000"]}
        with (out / f"{cohort}-predictions.parquet").open("xb") as handle:
            frame.to_parquet(handle, index=False)
    write(out / "report.json", {"config": CONFIG, "cohorts": reports})
    write(out / "output-sha256.json", {p.name: sha(p) for p in out.iterdir()
          if p.is_file() and p.name != "output-sha256.json" and not p.name.endswith(".log")})
    print(json.dumps(reports, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "freeze", "score"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    {"prepare": prepare, "freeze": freeze, "score": score}[args.action](args.out.resolve())
