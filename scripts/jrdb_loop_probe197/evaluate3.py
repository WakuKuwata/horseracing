"""197 cycle 3: blends whose binary half may be a new parent, against the same saved CLR control.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.evaluate3 --stage screen --cycle 3

Blend names (fixed in results.md before fitting):
  D1   = 0.5 x BIN_S+K + 0.5 x conditional S+K        (both halves new)
  D2   = 0.5 x BIN_S+K + 0.5 x saved CLR146 parent    (only the binary half new)
  S+K  = 0.5 x saved native112 + 0.5 x conditional S+K (cycle 2 candidate; reference for the increment)
  S+KX = 0.5 x saved native112 + 0.5 x conditional S+KX
Metrics and gates are the sealed evaluate.py / 185 functions.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from scripts.jrdb_clr_probe192.evaluate import weighted_raw
from scripts.jrdb_feature_probe181.evaluate import ensemble
from scripts.jrdb_feature_probe185 import evaluate as E185

from . import common as C
from . import evaluate as E
from .fit import out_dir

HALF = {"binary": 0.5, "parent": 0.5}


def _fit(arm, year, seed):
    return pd.read_parquet(out_dir(arm, year, seed) / "predictions.parquet")


BLENDS = {
    "D1": lambda y, s: weighted_raw({"binary": _fit("BIN_S+K", y, s), "parent": _fit("S+K", y, s)}, HALF),
    "D2": lambda y, s: weighted_raw({"binary": _fit("BIN_S+K", y, s), "parent": E.saved_clr_parent(y, s)}, HALF),
    "S+K": lambda y, s: E.candidate("S+K", y, s),
    "S+KX": lambda y, s: E.candidate("S+KX", y, s),
}
FIT_ARMS = {"D1": ["BIN_S+K", "S+K"], "D2": ["BIN_S+K"], "S+K": ["S+K"], "S+KX": ["S+KX"]}


def frames(blend, years, seeds):
    ids = list(range(1, seeds + 1))
    return {y: ensemble([BLENDS[blend](y, s) for s in ids], ids) for y in years}


def references(years, seeds):
    ids = list(range(1, seeds + 1))
    return (
        {y: ensemble([E.control(y, s) for s in ids], ids) for y in years},
        {y: ensemble([E.native112(y, s) for s in ids], ids) for y in years},
    )


def evaluate(stage, blends):
    spec = E.STAGES[stage]
    years = spec["years"]
    control, n112 = references(years, spec["seeds"])
    pool = lambda d: pd.concat([d[y] for y in years])  # noqa: E731
    report = {"stage": stage, "seeds": spec["seeds"], "blends": {}}
    cache = {b: frames(b, years, spec["seeds"]) for b in blends}
    for blend, cand in cache.items():
        by_year = {str(y): E._row(cand[y], control[y], n112[y], bootstrap=False) for y in years}
        pooled = E._row(pool(cand), pool(control), pool(n112), bootstrap=True)
        negative = sum(r["delta_nll"] < 0 for r in by_year.values())
        raw_ok = all(r["raw_pass_vs_clr"] and r["raw_pass_vs_112"] for r in [*by_year.values(), pooled])
        report["blends"][blend] = {
            "by_year": by_year,
            "pooled": pooled,
            "negative_years": negative,
            "eligible": bool(pooled["delta_nll"] < 0 and negative >= min(2, len(by_year)) and raw_ok),
        }
    if "D1" in cache and "S+K" in cache:  # increment of renewing the binary half, same days paired
        inc = E185.compare(pool(cache["D1"]), pool(cache["S+K"]), bootstrap=True)
        report["D1_minus_S+K"] = {
            "delta_nll": inc["delta_nll"], "ci99": [inc["ci_low"], inc["ci_high"]],
            "by_year": {
                str(y): E185.compare(cache["D1"][y], cache["S+K"][y], bootstrap=False)["delta_nll"] for y in years
            },
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=list(E.STAGES))
    parser.add_argument("--blends", default="D1,D2,S+K,S+KX")
    parser.add_argument("--cycle", type=int, required=True)
    args = parser.parse_args(argv)
    from . import register

    blends = args.blends.split(",")
    arms = sorted({arm for b in blends for arm in FIT_ARMS[b]})
    sealed = register.verify(args.cycle, arms)
    report = evaluate(args.stage, blends)
    report["cycle"], report["manifest_sha"] = args.cycle, sealed
    (C.ART / "evaluation").mkdir(parents=True, exist_ok=True)
    (C.ART / f"evaluation/{args.stage}-c{args.cycle}-blends.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for blend, r in report["blends"].items():
        p = r["pooled"]
        years = " ".join(f"{y}:{v['delta_nll']:+.6f}" for y, v in r["by_year"].items())
        print(
            f"{blend:6s} pooled {p['delta_nll']:+.6f} ci99 [{p['ci99'][0]:+.6f},{p['ci99'][1]:+.6f}] "
            f"top1 {p['top1']} vs {p['control_top1']} / {p['races']} | {years} | eligible={r['eligible']} "
            f"raw(clr/112)={p['raw_pass_vs_clr']}/{p['raw_pass_vs_112']} ece {p['ece']:.5f}/{p['control_ece']:.5f}"
        )
    if "D1_minus_S+K" in report:
        i = report["D1_minus_S+K"]
        print(f"D1 - S+K: {i['delta_nll']:+.6f} ci99 [{i['ci99'][0]:+.6f},{i['ci99'][1]:+.6f}] by year {i['by_year']}")


if __name__ == "__main__":
    main()
