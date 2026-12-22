"""Replay 2024-selected turf proposals per context after the family screen."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import stable_turf_form_quality as quality

fit, c, common = quality.fit, quality.c, quality.common
q, lite, refine = quality.ensemble, quality.lite, quality.refine
GATES = ("turf_middle", "turf_long", "mixed_history", "partial_workouts")


def run(previous, output):
    store = fit.ArtifactStore(output.resolve())
    parent = c._sealed(previous / "report.json", "report_sha")
    reg = c._sealed(previous / "registration.json", "registration_sha")
    selection = c._sealed(previous / "selection.json", "selection_sha")
    batch = "2024/results.json"
    c.REQUIRE(
        parent["registration_sha"] == reg["registration_sha"]
        and parent["selection_sha"] == selection["selection_sha"]
        and parent["outputs"][batch] == common.file_sha(previous / batch)
        and reg["source_pins"][str(Path(quality.__file__))]
        == common.file_sha(Path(quality.__file__)),
        "TURF_FORM_GATE_SOURCE_CHANGED",
    )
    inquiry = common.read(previous / batch)
    trial_map = {t["id"]: t for t in reg["trials"]}
    chosen, excluded = [], []
    for gate in GATES:
        pool = [
            t
            for t in inquiry["trials"]
            if t["gate"] == gate
            and t["applied_races"] >= 100
            and t["applied_days"] >= 20
        ]
        if not pool:
            excluded.append(gate)
            continue
        best = min(
            pool,
            key=lambda t: (
                max(t["delta"][m] / inquiry["baseline"][m] for m in quality.metrics),
                t["id"],
            ),
        )
        chosen.append(trial_map[best["id"]])
    initial = common.seal(
        {
            "parent_report_sha": parent["report_sha"],
            "candidates": chosen,
            "insufficient_2024_support": excluded,
            "selection": "Follow-up to a family screen. Every gate's candidate selected exclusively on 2024."
            " 2025, 2026 and saved morning data were already used in the wider study.",
            "code_sha": common.file_sha(Path(__file__)),
        },
        "selection_sha",
    )
    store.write_json("selection.json", initial)
    axes, native, path, _, refs, snapshots, prior_selection, prior = q._load_history()
    original = next(
        t for t in prior_selection["candidates"] if t["id"] == quality.ANCHOR
    )
    decorated, groups = quality._features(axes)
    years = axes.race_date.str[:4].astype(int)
    results = {}
    for year in (2025, 2026):
        is_train = years.between(2016, year - 2)
        train = axes.loc[is_train].reset_index(drop=True)
        test = axes.loc[years.eq(year)].reset_index(drop=True)
        sizes = refine.prev._fast_layout(test)[0]
        base, stages = snapshots[year]
        forecasts = q._trained(
            year,
            train,
            test,
            native,
            [original],
            base,
            stages,
            sizes,
            lite._masks(test, sizes),
            1,
            prior,
        )
        rows, projection = fit._slice(
            decorated.loc[years.eq(year)].reset_index(drop=True), forecasts
        )
        train = decorated.loc[is_train & decorated.track_code.eq(1)].reset_index(
            drop=True
        )
        specialists = {}
        for key, trees in quality._rounds(chosen).items():
            recipe = reg["designs"][key]
            spec = {**native, "numeric": native["numeric"] + groups[recipe["panel"]]}
            specialists[key], _ = fit._fit(
                train,
                rows,
                spec,
                recipe,
                year,
                trees,
                store.root / "2026/models" if year == 2026 else None,
            )
            print(year, key, flush=True)
        stamp = str(year)
        results[stamp] = quality._score(
            rows, projection, specialists, chosen, stamp=stamp, store=store
        )
    rows, forecasts, evidence = q._morning(path, [original], prior)
    rows, projection = fit._slice(rows, forecasts)
    rows, _ = quality._features(rows)
    specialists = {
        key: quality._project(rows, store.root / "2026/models" / key, trees)
        for key, trees in quality._rounds(chosen).items()
    }
    results["morning"] = quality._score(
        rows, projection, specialists, chosen, stamp="saved_morning", store=store
    )
    all_three = set.intersection(
        *[
            {t["id"] for t in p["trials"] if max(t["delta"].values()) < 0}
            for p in results.values()
        ]
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "selection_sha": initial["selection_sha"],
                "parent_report_sha": parent["report_sha"],
                "results": results,
                "morning_input": evidence,
                "sources": refs,
                "all_three_every_cohort": sorted(all_three),
                "fresh_future_holdout": False,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.previous, args.output), flush=True)
