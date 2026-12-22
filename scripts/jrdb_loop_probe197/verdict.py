"""197: the combined confirm + final verdict of the single candidate that proceeds (rule fixed in plan.md)."""

from __future__ import annotations

import argparse
import json

from . import common as C


def verdict(arm):
    reports = {s: json.loads((C.ART / f"evaluation/{s}-{arm}.json").read_text())["arms"][arm] for s in ("confirm", "final")}
    rows = [reports["confirm"]["pooled"], reports["final"]["pooled"]]
    yearly = [*reports["confirm"]["by_year"].values(), *reports["final"]["by_year"].values()]
    raw = all(r["raw_pass_vs_clr"] and r["raw_pass_vs_112"] for r in [*rows, *yearly])
    upper = [r["ci99"][1] for r in rows]
    if raw and all(u < -1e-12 for u in upper):
        status = "IMPROVEMENT_CONFIRMED"
    elif raw and all(u < 0.002 - 1e-12 for u in upper):
        status = "NONINFERIOR"
    else:
        status = "NOT_CONFIRMED"
    return {
        "arm": arm,
        "status": status,
        "raw_quality_all_years": raw,
        "confirm": {k: rows[0][k] for k in ("delta_nll", "ci99", "top1", "control_top1", "races")},
        "final": {k: rows[1][k] for k in ("delta_nll", "ci99", "top1", "control_top1", "races")},
        "note": "ordinary 99% day-paired intervals; all periods previously read; not corrected for the search",
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    args = parser.parse_args(argv)
    result = verdict(args.arm)
    (C.ART / f"evaluation/verdict-{args.arm}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
