"""Test fixed base ensembles of the strict half-year flat model and direct heads."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_direct_heads_walkforward as full

c, flat, p = full.c, full.flat, full.p
OUT = flat.production.ROOT / "stable-flat-direct-heads-blends-20261203-v1"
ARMS = {
    f"{mode}_{share}": (mode, share / 100)
    for mode in ("ordinal_cal", "cumulative_cal")
    for share in (25, 50, 75)
}


def _register(store):
    source = Path(__file__).resolve()
    registered = c.seal(
        {
            "arms": ARMS,
            "same_day_jra_odds_in_input": False,
            "paired_base": "halfyear_pl",
            "selection": "All three 2024–25 point metrics improve independently on turf and dirt. Then inspect 2026 and signed mornings.",
            "source_sha": c.file_sha(source),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    return registered


def _events_for(reference, population):
    panel = p.Panel(reference)
    columns = [
        f"{prefix}_{head}"
        for prefix in ("halfyear_pl", "ordinal_cal", "cumulative_cal")
        for head in full.HEADS
    ]
    paired = flat._join(panel.rows[full.KEYS], population, columns)
    table = {
        name: paired[[f"{name}_{head}" for head in full.HEADS]].to_numpy(float)
        for name in ("halfyear_pl", "ordinal_cal", "cumulative_cal")
    }
    base = table["halfyear_pl"]
    primary = flat.comparison._vector_scores(panel, base)
    results = {}
    for name, (model, share) in ARMS.items():
        mixture = (1 - share) * base + share * table[model]
        panel.check(mixture)
        results[name] = (
            panel.base,
            primary,
            flat.comparison._vector_scores(panel, mixture),
            panel.days,
        )
    return results


@threadpool_limits.wrap(limits=1)
def run(output, direct, *, register_only=False):
    store = ArtifactStore(output.resolve())
    registration = _register(store)
    if register_only:
        return store.root / "registration.json"
    pins = {}
    result = flat.production._doc(direct / "report.json", "report_sha", pins)
    direct_registration = flat.production._doc(
        direct / "registration.json", "registration_sha", pins
    )
    path = flat._checked_file(
        direct / "predictions.parquet", result["prediction_sha"], pins
    )
    values = pd.read_parquet(path)
    active, controls = flat.production.load(pins)
    c.require(
        result["registration_sha"] == direct_registration["registration_sha"]
        and result["same_day_jra_odds_in_input"] is False
        and direct_registration["production"] == active,
        "DIRECT_BASE_BLEND_SOURCE",
    )
    all_results = {}
    for surface, (historical, morning) in controls.items():
        cohorts = {
            year: historical.loc[historical.race_date.str.startswith(year)]
            for year in full.YEARS
        }
        cohorts["morning"] = morning
        results = {}
        for cohort, reference in cohorts.items():
            population = (
                values.loc[values.group.eq("morning")]
                if cohort == "morning"
                else values.loc[
                    values.group.eq("archive") & values.race_date.str.startswith(cohort)
                ]
            )
            results[cohort] = _events_for(reference, population)
        splits = {
            "archive": list(full.YEARS),
            "2024-25": list(full.YEARS[:2]),
            "2026": ["2026"],
            "morning": ["morning"],
        }
        all_results[surface] = {
            name: {
                cohort: {
                    baseline: flat.comparison._summary(
                        {
                            year: (events[name][i], events[name][2], events[name][3])
                            for year, events in results.items()
                        },
                        blocks,
                    )
                    for baseline, i in (("vs_v16", 0), ("vs_halfyear_pl", 1))
                }
                for cohort, blocks in splits.items()
            }
            for name in ARMS
        }
    development = [
        name
        for name in ARMS
        if all(
            results[name]["2024-25"]["vs_halfyear_pl"]["all_three_improved"]
            for results in all_results.values()
        )
    ]
    confirmed = [
        name
        for name in development
        if all(
            results[name][cohort]["vs_halfyear_pl"]["all_three_improved"]
            for results in all_results.values()
            for cohort in ("2026", "morning")
        )
    ]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "direct_report_sha": result["report_sha"],
                "same_day_jra_odds_in_input": False,
                "controls": pins,
                "development_supported": development,
                "confirmed": confirmed,
                "results": all_results,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--direct", type=Path, default=full.OUT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, args.direct, register_only=args.register_only), flush=True)


if __name__ == "__main__":
    main()
