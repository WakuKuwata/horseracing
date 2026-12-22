"""197 cycle 4: a conditional candidate versus the CLR control, plus its increment over an earlier candidate.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.evaluate4 --stage screen --cycle 4

Both candidates are 0.5 x saved native112 + 0.5 x conditional parent (sealed evaluate.py);
the increment is a day-paired comparison of the two seed-mean blends on the same fields.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from scripts.jrdb_feature_probe185 import evaluate as E185

from . import common as C
from . import evaluate as E


def evaluate(stage, arm, reference):
    spec = E.STAGES[stage]
    years = spec["years"]
    report = E.evaluate(stage, [arm, reference])
    cand = {y: E.year_frames(arm, y, spec["seeds"])[0] for y in years}
    ref = {y: E.year_frames(reference, y, spec["seeds"])[0] for y in years}
    pooled = E185.compare(pd.concat(cand.values()), pd.concat(ref.values()), bootstrap=True)
    by_year = {str(y): E185.compare(cand[y], ref[y], bootstrap=False) for y in years}
    report["increment"] = {
        "candidate": arm,
        "reference": reference,
        "delta_nll": pooled["delta_nll"],
        "ci99": [pooled["ci_low"], pooled["ci_high"]],
        "by_year": {y: r["delta_nll"] for y, r in by_year.items()},
        "negative_years": sum(r["delta_nll"] < 0 for r in by_year.values()),
        "raw_pass_vs_reference": bool(pooled["raw_quality_pass"] and all(r["raw_quality_pass"] for r in by_year.values())),
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=list(E.STAGES))
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--arm", default="S+K+SR")
    parser.add_argument("--reference", default="S+K")
    args = parser.parse_args(argv)
    from . import register

    sealed = register.verify(args.cycle, [args.arm, args.reference])
    report = evaluate(args.stage, args.arm, args.reference)
    report["cycle"], report["manifest_sha"] = args.cycle, sealed
    (C.ART / f"evaluation/{args.stage}-c{args.cycle}-{args.arm}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for arm, r in report["arms"].items():
        p = r["pooled"]
        years = " ".join(f"{y}:{v['delta_nll']:+.6f}" for y, v in r["by_year"].items())
        print(
            f"{arm:8s} pooled {p['delta_nll']:+.6f} ci99 [{p['ci99'][0]:+.6f},{p['ci99'][1]:+.6f}] "
            f"top1 {p['top1']} vs {p['control_top1']} / {p['races']} | {years} | eligible={r['eligible']} ece {p['ece']:.5f}/{p['control_ece']:.5f}"
        )
    i = report["increment"]
    print(
        f"{i['candidate']} - {i['reference']}: {i['delta_nll']:+.6f} ci99 [{i['ci99'][0]:+.6f},{i['ci99'][1]:+.6f}] "
        f"by year {i['by_year']} negative_years={i['negative_years']} raw_vs_reference={i['raw_pass_vs_reference']}"
    )


if __name__ == "__main__":
    main()
