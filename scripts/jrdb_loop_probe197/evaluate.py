"""197: candidate (0.5 x saved 112 + 0.5 x new parent) versus the saved production-recipe CLR control.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.evaluate --stage screen --arms S,K,B

Metrics, bootstrap and gates are the existing 181/182/185 functions; nothing is re-implemented here.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from scripts.jrdb_clr_probe192.evaluate import weighted_raw
from scripts.jrdb_feature_probe181.evaluate import ensemble
from scripts.jrdb_feature_probe185 import evaluate as E185

from . import common as C
from .fit import out_dir

STAGES = {
    "screen": {"years": [2021, 2022, 2023], "seeds": 3},
    "confirm": {"years": [2024, 2025], "seeds": 3},
    "final": {"years": [2026], "seeds": 15},
}
HALF = {"native112": 0.5, "parent": 0.5}


def _completed(root, arm, year, seed):
    base = C.ROOT / "artifacts" / root / "training"
    done = json.loads((base / f"completed/{arm}/year={year}/seed={seed}.json").read_text())
    return pd.read_parquet(base / done["output"] / "predictions.parquet")


def native112(year, seed):
    return _completed("jrdb-feature-probe182", "C112", year, seed)


def saved_clr_parent(year, seed):
    return _completed("jrdb-race-probe190", "CLR", year, seed)


def control(year, seed):
    path = C.ROOT / f"artifacts/jrdb-clr-probe192/training/virtual/CONTROL_CLR/year={year}/seed={seed}"
    return pd.read_parquet(path / "predictions.parquet")


def candidate(arm, year, seed):
    parent = pd.read_parquet(out_dir(arm, year, seed) / "predictions.parquet")
    return weighted_raw({"native112": native112(year, seed), "parent": parent}, HALF)


def year_frames(arm, year, seeds):
    ids = list(range(1, seeds + 1))
    return (
        ensemble([candidate(arm, year, s) for s in ids], ids),
        ensemble([control(year, s) for s in ids], ids),
        ensemble([native112(year, s) for s in ids], ids),
    )


def _row(cand, ctrl, n112, *, bootstrap):
    main = E185.compare(cand, ctrl, bootstrap=bootstrap)
    orig = E185.compare(cand, n112, bootstrap=False)
    return {
        "nll": main["candidate"]["winner_nll"],
        "control_nll": main["control"]["winner_nll"],
        "delta_nll": main["delta_nll"],
        "ci99": [main["ci_low"], main["ci_high"]],
        "raw_pass_vs_clr": main["raw_quality_pass"],
        "raw_pass_vs_112": orig["raw_quality_pass"],
        "noninferior": bool(main["noninferiority_pass"] and orig["raw_quality_pass"]),
        "improvement_supported": bool(main["improvement_supported"] and orig["raw_quality_pass"]),
        "logloss": main["candidate"]["logloss"], "control_logloss": main["control"]["logloss"],
        "brier": main["candidate"]["brier"], "control_brier": main["control"]["brier"],
        "ece": main["candidate"]["ece"], "control_ece": main["control"]["ece"],
        "top1": E185.top1(cand)["correct"], "control_top1": E185.top1(ctrl)["correct"],
        "races": main["candidate"]["n_races"],
    }


def evaluate(stage, arms):
    spec = STAGES[stage]
    report = {"stage": stage, "seeds": spec["seeds"], "arms": {}}
    for arm in arms:
        parts = {y: year_frames(arm, y, spec["seeds"]) for y in spec["years"]}
        by_year = {str(y): _row(*parts[y], bootstrap=False) for y in spec["years"]}
        pooled = _row(*(pd.concat([parts[y][i] for y in spec["years"]]) for i in range(3)), bootstrap=True)
        negative = sum(r["delta_nll"] < 0 for r in by_year.values())
        raw_ok = all(r["raw_pass_vs_clr"] and r["raw_pass_vs_112"] for r in [*by_year.values(), pooled])
        report["arms"][arm] = {
            "by_year": by_year,
            "pooled": pooled,
            "negative_years": negative,
            "eligible": bool(pooled["delta_nll"] < 0 and negative >= min(2, len(by_year)) and raw_ok),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=list(STAGES))
    parser.add_argument("--arms", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--cycle", type=int, required=True)
    args = parser.parse_args(argv)
    from . import register  # lazy: register imports STAGES from this module

    sealed = register.verify(args.cycle, args.arms.split(","))
    report = evaluate(args.stage, args.arms.split(","))
    report["cycle"], report["manifest_sha"] = args.cycle, sealed
    out = C.ART / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.stage}{'-' + args.tag if args.tag else ''}.json"
    (out / name).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for arm, r in report["arms"].items():
        p = r["pooled"]
        years = " ".join(f"{y}:{v['delta_nll']:+.6f}" for y, v in r["by_year"].items())
        print(
            f"{arm:8s} pooled {p['delta_nll']:+.6f} ci99 [{p['ci99'][0]:+.6f},{p['ci99'][1]:+.6f}] "
            f"top1 {p['top1']} vs {p['control_top1']} / {p['races']} | {years} | eligible={r['eligible']} "
            f"raw(clr/112)={p['raw_pass_vs_clr']}/{p['raw_pass_vs_112']}"
        )


if __name__ == "__main__":
    main()
