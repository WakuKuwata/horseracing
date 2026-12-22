"""Read-only aggregation of the frozen 136C saved losses; never fits or predicts."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval/src"))
from horseracing_eval.bootstrap import race_day_cluster_bootstrap_ci_v1  # noqa: E402

OLD = ROOT / "artifacts/136-first3f-scarcity"
PREREG = ROOT / "specs/136-eight-model-candidate/research-c-extension-preregistration.json"
DRIVER = ROOT / "scripts/first3f_scarcity_136.py"
PLAN = ROOT / "docs/plan/first3f-scarcity-audit-20261103.md"
OUT = ROOT / "artifacts/first3f-scarcity-audit-20261103/primary"
YEARS = tuple(range(2020, 2027))
SEEDS = (42, 43, 44)
CONFIG = {"years": list(YEARS), "seeds": list(SEEDS), "primary": "scarce", "guard": "natural",
          "aggregation": "equal-seed per-race loss difference then equal-race mean; no probability ensemble",
          "bootstrap": {"b": 4000, "seed": 20260907, "alpha": 0.0125, "function": "race_day_cluster_bootstrap_ci_v1"},
          "new_fits": 0, "new_predictions": 0, "can_adopt": False, "untouched_holdout": False}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def close(a, b):
    if not np.isfinite([a, b]).all() or not np.isclose(a, b, atol=1e-12, rtol=0):
        raise ValueError(f"Inconsistent saved means: {a}, {b}")


def rows_of(doc, regime):
    table = pd.DataFrame(doc["regimes"][regime]["per_race"])
    if list(table.columns) != ["diff", "race_day", "race_id"]:
        if set(table.columns) != {"diff", "race_day", "race_id"}:
            raise ValueError("Unexpected loss columns")
    if table.empty or table.race_id.duplicated().any():
        raise ValueError("Empty or duplicate race keys")
    if not table.race_id.str.fullmatch(r"\d{12}").all() or not table.race_day.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Invalid race/day identity")
    dates = pd.to_datetime(table.race_day, errors="raise")
    if not dates.dt.year.eq(doc["year"]).all() or dates.max() > pd.Timestamp("2026-08-23"):
        raise ValueError("Loss date outside frozen evaluation year")
    if not np.isfinite(table["diff"].to_numpy(float)).all():
        raise ValueError("Nonfinite saved loss")
    table = table.sort_values("race_id").reset_index(drop=True)
    part = doc["regimes"][regime]
    close(table["diff"].mean(), part["winner_nll_diff"])
    close(part["candidate_winner_nll"] - part["control_winner_nll"], part["winner_nll_diff"])
    if min(part["candidate_winner_nll"], part["control_winner_nll"]) < 0:
        raise ValueError("Negative absolute NLL")
    if int(table["diff"].ne(0).sum()) != part["n_races_where_arms_differ"]:
        raise ValueError("Different-loss count mismatch")
    return table


def validate_doc(doc, year, seed, prereg_hash, driver_hash, snapshot_hash):
    if (doc["year"], doc["seed"], doc["smoke"]) != (year, seed, False):
        raise ValueError("Run identity mismatch")
    if doc["can_adopt"] is not False or doc["eligible_for_verdict"] is not False:
        raise ValueError("Old result unexpectedly adoptable")
    if doc["preregistration_sha256"] != prereg_hash or doc["provenance"]["driver_sha256"] != driver_hash:
        raise ValueError("Source or registration hash mismatch")
    if doc["provenance"]["snapshot_sha256"] != snapshot_hash:
        raise ValueError("Snapshot declaration mismatch")
    p = doc["provenance"]
    if p["years_registered"] != list(YEARS) or p["seeds_registered"] != list(SEEDS):
        raise ValueError("Registered grid differs")
    recipe = p["recipe"]
    if (recipe["seed"] != seed or recipe["objective"] != "pl_topk"
            or recipe["params"] != [["n_estimators", 900]] or recipe["weight_mask_rate"] != .5
            or recipe["weight_mask_seed"] != 20260810 or recipe["te_smoothing"] != 10.):
        raise ValueError("Saved recipe differs")
    if doc["primary_regime"] != "scarce" or doc["guard_regime"] != "natural" or set(doc["regimes"]) != {"scarce", "natural"}:
        raise ValueError("Evaluation regimes differ")
    m = doc["mask"]
    if m["target_rate"] != .417283 or m["mask_seed"] != 20260922:
        raise ValueError("Mask configuration differs")
    out = {s: rows_of(doc, s) for s in ("scarce", "natural")}
    if not out["scarce"][["race_id", "race_day"]].equals(out["natural"][["race_id", "race_day"]]):
        raise ValueError("Regime keys differ")
    if doc["per_race"] != doc["regimes"]["scarce"]["per_race"] or len(out["scarce"]) != doc["n_eligible_races"]:
        raise ValueError("Primary loss mirror or count differs")
    for k in ["winner_nll_diff", "control_winner_nll", "candidate_winner_nll", "n_races_where_arms_differ"]:
        close(doc[k], doc["regimes"]["scarce"][k])
    if year == 2026 and (m["by_year"]["2026"]["n_masked"] != 0 or not out["scarce"].equals(out["natural"])):
        raise ValueError("Unmasked 2026 regimes differ")
    return out


def align_and_average(frames):
    if set(frames) != set(SEEDS):
        raise ValueError("Missing or extra seed")
    first = frames[SEEDS[0]][["race_id", "race_day"]]
    if any(not first.equals(frames[s][["race_id", "race_day"]]) for s in SEEDS):
        raise ValueError("Seed race/day keys differ")
    result = first.copy()
    result["diff"] = np.mean([frames[s]["diff"].to_numpy(float) for s in SEEDS], axis=0)
    return result


def summary(table):
    by_day = {day: g["diff"].to_numpy(float) for day, g in table.groupby("race_day", sort=True)}
    ci = race_day_cluster_bootstrap_ci_v1(by_day, **{k: CONFIG["bootstrap"][k] for k in ("b", "seed", "alpha")})
    return {"n_races": len(table), "n_days": len(by_day), "winner_nll_difference": ci.point,
            "ci9875": [ci.ci_low, ci.ci_high], "date_from": table.race_day.min(), "date_through": table.race_day.max()}


def partial_decision(results):
    primary, guard = results["scarce"], results["natural"]
    numeric = {"primary_point_le_minus_0002": primary["overall"]["winner_nll_difference"] <= -.002,
               "primary_ci_upper_negative": primary["overall"]["ci9875"][1] < 0,
               "natural_point_le_plus_0002": guard["overall"]["winner_nll_difference"] <= .002,
               "2026_primary_negative": primary["by_year"]["2026"]["winner_nll_difference"] < 0,
               "at_least_5_negative_years": sum(x["winner_nll_difference"] < 0 for x in primary["by_year"].values()) >= 5}
    return {"available_nll_conditions": numeric, "available_nll_conditions_all_pass": all(numeric.values()),
            "top2_logloss_guard": None, "top3_logloss_guard": None, "win_ece_guard": None,
            "full_preregistered_decision": "STOP" if not all(numeric.values()) else "NO_DECISION_MISSING_GUARDS",
            "can_adopt": False, "eligible_for_verdict": False}


def source_paths():
    return [Path(__file__), PLAN, ROOT / "scripts/tests/test_first3f_scarcity_audit_20261103.py", PREREG, DRIVER,
            ROOT / "scripts/accuracy_batch_common.py", ROOT / "eval/src/horseracing_eval/bootstrap.py",
            ROOT / "artifacts/111-ability-observation/snapshot.json",
            ROOT / "artifacts/130-mixture-preweight-walkforward/run-freeze.json",
            *(OLD / f"full-{y}-s{s}.json" for y in YEARS for s in SEEDS),
            *(OLD / "logs" / f"{y}-s{s}.log" for y in YEARS for s in SEEDS)]


def verify(out):
    protocol = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"] or protocol["config"] != CONFIG:
        raise ValueError("Protocol changed")
    for p, digest in protocol["input_source_sha256"].items():
        if sha(ROOT / p) != digest:
            raise ValueError(f"Frozen dependency changed: {p}")
    return protocol


def freeze(out):
    write(out / "protocol.json", {"config": CONFIG, "input_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()},
                                  "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}})
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})


def score(out):
    verify(out)
    docs, rows = {}, {}
    snap = read(ROOT / "artifacts/111-ability-observation/snapshot.json")["snapshot_sha256"]
    template_recipe = template_mask = None
    for year in YEARS:
        for seed in SEEDS:
            d = read(OLD / f"full-{year}-s{seed}.json")
            rows[year, seed] = validate_doc(d, year, seed, sha(PREREG), sha(DRIVER), snap)
            normalized = dict(d["provenance"]["recipe"], seed=None)
            if template_recipe is None:
                template_recipe, template_mask = normalized, d["mask"]
            elif normalized != template_recipe or template_mask != d["mask"]:
                raise ValueError("Recipe/mask changes across saved runs")
            docs[year, seed] = d
    results, combined = {}, []
    for regime in ["scarce", "natural"]:
        annual = [align_and_average({s: rows[y, s][regime] for s in SEEDS}).assign(year=y) for y in YEARS]
        all_rows = pd.concat(annual, ignore_index=True)
        if all_rows.race_id.duplicated().any():
            raise ValueError("Cross-year duplicate race")
        detail = {"overall": summary(all_rows), "by_year": {str(y): summary(t) for y, t in zip(YEARS, annual, strict=True)},
                  "by_seed": {str(s): summary(pd.concat([rows[y, s][regime] for y in YEARS], ignore_index=True)) for s in SEEDS},
                  "annual_seed_points": {str(y): {str(s): docs[y, s]["regimes"][regime]["winner_nll_diff"] for s in SEEDS} for y in YEARS}}
        n = len(all_rows)
        for arm in ["control", "candidate"]:
            detail["overall"][arm + "_winner_nll"] = sum(len(rows[y, s][regime]) * docs[y, s]["regimes"][regime][arm + "_winner_nll"] for y in YEARS for s in SEEDS) / (n * len(SEEDS))
        close(detail["overall"]["candidate_winner_nll"]-detail["overall"]["control_winner_nll"], detail["overall"]["winner_nll_difference"])
        detail["negative_years"] = sum(x["winner_nll_difference"] < 0 for x in detail["by_year"].values())
        results[regime] = detail
        combined.append(all_rows.assign(regime=regime))
    report = {"config": CONFIG, "saved_files": len(docs), "saved_outer_fit_conditions": 2 * len(docs),
              "model_bodies_replayed": 0, "results": results, "partial_decision": partial_decision(results),
              "limits": ["Absolute NLL recovered from saved per-run means; only paired loss differences retained per race.",
                         "No full per-horse probabilities or saved predictors in these JSON files; no original-prediction re-score.",
                         "Unknown quality guards are not passes; this is neither a current production mixture nor ROI evaluation.",
                         "All development data, fixed saved seeds; synthetic scarcity before 2026; rate match does not preserve missingness pattern."]}
    verify(out)
    with (out / "race-loss-differences.parquet").open("xb") as handle:
        pd.concat(combined, ignore_index=True).to_parquet(handle, index=False)
    write(out / "report.json", report)
    write(out / "output-sha256.json", {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "output-sha256.json"})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["freeze", "score"])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    {"freeze": freeze, "score": score}[args.action](args.out.resolve())
