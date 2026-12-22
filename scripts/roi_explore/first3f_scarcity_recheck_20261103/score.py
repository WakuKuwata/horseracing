"""Fixed 136C replay metrics. Reads saved full-head predictions; performs no fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval/src"))
from horseracing_eval.bootstrap import race_day_cluster_bootstrap_ci_v1  # noqa: E402
from horseracing_eval.metrics import ece_equal_mass  # noqa: E402

OUT = ROOT / "artifacts/first3f-scarcity-recheck-20261103"
YEARS = tuple(range(2020, 2027))
SEEDS = (42, 43, 44)
HEADS = ("win", "top2", "top3")
KEYS = ["race_id", "race_date", "horse_id"]
META = KEYS + ["horse_number", "eligible", "complete_results"] + ["y_" + h for h in HEADS]
CONFIG = {"years": list(YEARS), "seeds": list(SEEDS), "primary_regime": "scarce", "guard_regime": "natural",
          "nll": "equal eligible-race seed loss difference, then all races pooled",
          "head_logloss": "all complete-results STARTED rows, clip1e-15, seed-specific seven-year pooled loss difference averaged across three seeds",
          "ece": "ece_equal_mass,bins10,tie-safe; seed-specific seven-year complete STARTED pooled ECE difference then seed mean",
          "bootstrap": {"b": 4000, "seed": 20260907, "alpha": .0125},
          "head_guards_use_point_estimates": True, "can_adopt": False, "eligible_for_verdict": False}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def validate(frame):
    required = META + ["p_" + h for h in HEADS]
    if not set(required).issubset(frame.columns) or frame.empty:
        raise ValueError("Missing prediction columns or empty frame")
    frame = frame.sort_values(KEYS, kind="stable").reset_index(drop=True)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate prediction identities")
    if not frame.race_id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("Invalid race ID")
    dates = pd.to_datetime(frame.race_date, errors="raise")
    if dates.min() < pd.Timestamp("2020-01-01") or dates.max() > pd.Timestamp("2026-08-23"):
        raise ValueError("Prediction date outside fixed evaluation window")
    for c in ["eligible", "complete_results"]:
        if frame[c].isna().any() or not frame[c].isin([True, False]).all():
            raise ValueError("Invalid population flag")
        frame[c] = frame[c].astype(bool)
    if (frame.eligible & ~frame.complete_results).any():
        raise ValueError("Incomplete race marked NLL eligible")
    y = frame[["y_" + h for h in HEADS]].to_numpy(float)
    p = frame[["p_" + h for h in HEADS]].to_numpy(float)
    if not np.isin(y, [0, 1]).all() or (np.diff(y, axis=1) < 0).any():
        raise ValueError("Invalid started labels")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1 + 1e-10).any() or (p[:, 0] <= 0).any() or (np.diff(p, axis=1) < -1e-10).any():
        raise ValueError("Invalid probability heads")
    g = frame.groupby("race_id", sort=True)
    if (g[["race_date", "eligible", "complete_results"]].nunique() != 1).any().any():
        raise ValueError("Conflicting race population metadata")
    sums = g[["p_" + h for h in HEADS]].sum().to_numpy()
    expected = np.minimum(g.size().to_numpy()[:, None], [1, 2, 3])
    if not np.allclose(sums, expected, rtol=0, atol=1e-8):
        raise ValueError("Head sums do not equal min(1,2,3,field_size)")
    winners = g.y_win.sum()
    eligible = g.eligible.first()
    if not eligible.equals(g.complete_results.first() & winners.eq(1)):
        raise ValueError("NLL eligibility does not match unique winner and complete results")
    frame["race_date"] = dates.dt.strftime("%Y-%m-%d")
    return frame


def require_same_population(frame, expected):
    if not frame[META].equals(expected):
        raise ValueError("Full started population differs across seed/arm/regime")


def metrics(frame):
    frame = validate(frame)
    complete = frame.loc[frame.complete_results].copy()
    if complete.empty:
        raise ValueError("No complete results for head quality metrics")
    p = complete[["p_" + h for h in HEADS]].to_numpy(float)
    y = complete[["y_" + h for h in HEADS]].to_numpy(float)
    q = np.clip(p, 1e-15, 1 - 1e-15)
    losses = -(y * np.log(q) + (1-y) * np.log1p(-q))
    winners = frame.loc[frame.eligible & frame.y_win.eq(1), ["race_id", "race_date", "p_win"]].copy()
    if winners.empty:
        raise ValueError("No eligible winner NLL sample")
    winners["loss"] = -np.log(winners.p_win.to_numpy(float))
    return {"n_valid_races": frame.race_id.nunique(), "n_started_rows": len(frame),
            "n_complete_races": complete.race_id.nunique(), "n_complete_rows": len(complete),
            "n_eligible_races": len(winners), "n_eligible_days": winners.race_date.nunique(),
            "winner_nll": float(winners.loss.mean()),
            "heads": {h: {"logloss": float(losses[:, j].mean()),
                          "ece": ece_equal_mass(p[:, j], y[:, j], bins=10),
                          "brier": float(np.mean((p[:, j]-y[:, j])**2))} for j, h in enumerate(HEADS)}}, winners


def paired(control, candidate):
    control, candidate = validate(control), validate(candidate)
    if not control[META].equals(candidate[META]):
        raise ValueError("Paired started population/labels differ")
    c, cr = metrics(control)
    a, ar = metrics(candidate)
    if not cr[["race_id", "race_date"]].equals(ar[["race_id", "race_date"]]):
        raise ValueError("Paired winner population differs")
    delta = cr[["race_id", "race_date"]].copy()
    delta["diff"] = ar.loss.to_numpy()-cr.loss.to_numpy()
    result = {"control": c, "candidate": a,
              "winner_nll_difference": a["winner_nll"]-c["winner_nll"],
              "top2_logloss_difference": a["heads"]["top2"]["logloss"]-c["heads"]["top2"]["logloss"],
              "top3_logloss_difference": a["heads"]["top3"]["logloss"]-c["heads"]["top3"]["logloss"],
              "win_ece_difference": a["heads"]["win"]["ece"]["ece"]-c["heads"]["win"]["ece"]["ece"]}
    return result, delta


def loss_summary(frame):
    by_day = {d: t["diff"].to_numpy(float) for d, t in frame.groupby("race_date", sort=True)}
    ci = race_day_cluster_bootstrap_ci_v1(by_day, **CONFIG["bootstrap"])
    return {"n_races": len(frame), "n_days": len(by_day), "difference": ci.point,
            "ci9875": [ci.ci_low, ci.ci_high]}


def mean_seed_diffs(frames):
    if set(frames) != set(SEEDS):
        raise ValueError("Incomplete seed grid")
    first = frames[42][["race_id", "race_date"]]
    if any(not first.equals(frames[s][["race_id", "race_date"]]) for s in SEEDS):
        raise ValueError("Seed winner populations differ")
    result = first.copy()
    result["diff"] = np.mean([frames[s]["diff"].to_numpy(float) for s in SEEDS], axis=0)
    return result


def decision(results):
    p, n = results["scarce"], results["natural"]
    conditions = {"primary_nll_difference_le_minus_002": p["nll"]["difference"] <= -.002,
                  "primary_nll_ci_high_negative": p["nll"]["ci9875"][1] < 0,
                  "natural_nll_difference_le_plus_002": n["nll"]["difference"] <= .002,
                  "top2_logloss_difference_le_plus_0005": p["mean_seed_quality"]["top2_logloss_difference"] <= .0005,
                  "top3_logloss_difference_le_plus_0005": p["mean_seed_quality"]["top3_logloss_difference"] <= .0005,
                  "win_ece_difference_le_plus_001": p["mean_seed_quality"]["win_ece_difference"] <= .001,
                  "2026_primary_nll_negative": p["by_year"]["2026"]["nll"]["difference"] < 0,
                  "at_least_five_negative_years": sum(t["nll"]["difference"] < 0 for t in p["by_year"].values()) >= 5}
    return {"conditions": conditions, "research_continuation": "CONTINUE_CANDIDATE" if all(conditions.values()) else "STOP",
            "all_conditions_pass": all(conditions.values()), "can_adopt": False, "eligible_for_verdict": False,
            "scope": "reconstructed standalone joint-branch experiment; reused development data; not production mixture or ROI"}


def score(out):
    # Train runner owns protocol verification. Verify every completed receipt again before scoring.
    sources, pairs, raw, years = {}, {}, {}, {}
    expected_population = {}
    for regime in ["scarce", "natural"]:
        pairs[regime], raw[regime], years[regime] = {}, {}, {}
        for s in SEEDS:
            controls, candidates = [], []
            for y in YEARS:
                loaded = {}
                for arm in ["control", "candidate"]:
                    folder = out / "fits" / f"year_{y}" / f"seed_{s:02d}" / arm
                    receipt_path = folder / "receipt.json"
                    receipt = read(receipt_path)
                    for name, digest in receipt["hashes"].items():
                        if sha(folder/name) != digest:
                            raise ValueError(f"Artifact receipt mismatch: {folder/name}")
                    path = folder / f"predictions-{regime}.parquet"
                    sources[str(path.relative_to(ROOT))] = sha(path)
                    sources[str(receipt_path.relative_to(ROOT))] = sha(receipt_path)
                    loaded[arm] = validate(pd.read_parquet(path))
                    if y not in expected_population:
                        expected_population[y] = loaded[arm][META].copy()
                    require_same_population(loaded[arm], expected_population[y])
                    if not pd.to_datetime(loaded[arm].race_date).dt.year.eq(y).all():
                        raise ValueError("Folder/year mismatch")
                annual, _ = paired(loaded["control"], loaded["candidate"])
                years[regime][y, s] = annual
                controls.append(loaded["control"])
                candidates.append(loaded["candidate"])
            pairs[regime][s], raw[regime][s] = paired(pd.concat(controls, ignore_index=True), pd.concat(candidates, ignore_index=True))
    results, race_tables = {}, []
    for regime in ["scarce", "natural"]:
        d = mean_seed_diffs(raw[regime])
        quality_names = ["top2_logloss_difference", "top3_logloss_difference", "win_ece_difference"]
        mean_quality = {k: float(np.mean([pairs[regime][s][k] for s in SEEDS])) for k in quality_names}
        annuals = {}
        for y in YEARS:
            take = d.loc[pd.to_datetime(d.race_date).dt.year.eq(y)]
            annuals[str(y)] = {"nll": loss_summary(take),
                               "mean_seed_quality": {k: float(np.mean([years[regime][y, s][k] for s in SEEDS])) for k in quality_names},
                               "by_seed": {str(s): years[regime][y, s] for s in SEEDS}}
        results[regime] = {"nll": loss_summary(d), "mean_seed_quality": mean_quality,
                           "by_seed": {str(s): dict(pairs[regime][s], nll_ci=loss_summary(raw[regime][s])) for s in SEEDS},
                           "by_year": annuals}
        race_tables.append(d.assign(regime=regime))
    report = {"config": CONFIG, "results": results, "decision": decision(results), "prediction_and_receipt_sha256": sources}
    write(out/"score-report.json", report)
    with (out/"score-race-loss-differences.parquet").open("xb") as handle:
        pd.concat(race_tables, ignore_index=True).to_parquet(handle, index=False)
    write(out/"score-output-sha256.json", {p.name: sha(p) for p in [out/"score-report.json", out/"score-race-loss-differences.parquet"]})
    print(json.dumps({"decision": report["decision"], "nll": {r: results[r]["nll"] for r in results},
                      "quality": {r: results[r]["mean_seed_quality"] for r in results}}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    score(args.out.resolve())
