"""Replay race-wise turf adjustments against the adopted JRDB probability model."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_probability_ensemble_search as ensemble

a, c, common, lite = ensemble.a, ensemble.c, ensemble.common, ensemble.lite
METRICS = ensemble.OBJECTIVES
ANCHOR = "8ac22c4dc0988f576330d804ddc38a6a2da4ba52e4184195256ecd35b630f1f9"
SIGNALS = ("pace_and_draw", "late_under_pressure", "course_experience", "layoff_form")
GATES = (
    "always",
    "fast_pace",
    "slow_pace",
    "unknown_pace",
    "surface_novices",
    "surface_experienced",
    "returns_from_break",
    "young_field",
    "short",
    "middle",
    "long",
    "venues_05_09",
    "other_venues",
    "wide_field",
)
WEIGHTS = (0.125, 0.25, 0.50)


def _proposals():
    variants = [
        {"family": "specialist_share", "gate": gate, "weight": weight}
        for gate, weight in product(GATES, (0.10, 0.20, 0.30, 0.50, 0.60, 0.80))
    ]
    variants += [
        {
            "family": "rank_spread",
            "gate": gate,
            "weight": weight,
            "power": power,
            "stages": stages,
        }
        for gate, weight, power, stages in product(
            GATES, WEIGHTS, (0.80, 1.0, 1.20), ("even", "wider_place")
        )
    ]
    variants += [
        {"family": key, "gate": gate, "weight": weight, "effect": effect}
        for key, gate, weight, effect in product(
            SIGNALS, GATES, WEIGHTS, (-0.20, -0.10, 0.10, 0.20)
        )
    ]
    return [{**p, "id": common.digest(p)} for p in variants]


def _context(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    race = rows.race_id
    early = rows.form_early_pos_frac_mean3.astype(float)
    late = rows.form_last3f_frac_mean3.astype(float)
    clock = rows.form_time_gap_km_mean3.astype(float)
    rest = rows.previous_days_ago.astype(float)
    count = early.notna().groupby(race).transform("sum")
    early_share = early.le(0.25).groupby(race).transform("sum") / count.where(
        count.ge(5)
    )
    distance = rows.distance.iloc[starts].to_numpy(dtype=int)
    venue = rows.venue_code.iloc[starts].astype("string").str.zfill(2)

    def share(values):
        return np.add.reduceat(np.asarray(values, dtype=float), starts) / sizes

    same_surface = rows.form_last_same_surface.astype(float)
    surface_starts = rows.form_surface_starts.astype(float)
    gates = dict(
        zip(
            GATES,
            (
                np.ones(len(sizes), bool),
                early_share.to_numpy()[starts] >= 0.40,
                early_share.to_numpy()[starts] <= 0.25,
                count.to_numpy()[starts] < 5,
                share(surface_starts.notna()) >= 0.50,
                share(surface_starts.ge(3)) >= 0.60,
                share(rest.ge(84)) >= 0.25,
                share(rows.age.astype(float).le(2)) >= 0.75,
                distance <= 1400,
                (distance > 1400) & (distance <= 2000),
                distance > 2000,
                venue.isin(("05", "09")).to_numpy(dtype=bool),
                venue.notna().to_numpy(dtype=bool)
                & ~venue.isin(("05", "09")).to_numpy(dtype=bool),
                sizes >= 15,
            ),
            strict=True,
        )
    )
    # A runner with no observed surface history needs a confirmed past start to
    # distinguish a surface novice from a card with incomplete JRDB history.
    gates["surface_novices"] &= (
        share(
            surface_starts.between(0, 2)
            | (surface_starts.isna() & rest.notna() & same_surface.eq(0))
        )
        >= 0.35
    )
    z = c._normal
    draw = (rows.horse_number.astype(float) - 1) / (np.repeat(sizes, sizes) - 1)
    pace = ((early_share.fillna(1 / 3) - 1 / 3) * 3).clip(-1, 1)
    signals = {
        "pace_and_draw": -z(early, race) * (0.5 - draw),
        "late_under_pressure": -z(late, race) * pace,
        "course_experience": 0.5 * z(np.log1p(surface_starts), race)
        + 0.5 * z(same_surface, race),
        "layoff_form": -z(clock, race) * (rest.between(7, 42).astype(float) - 0.5),
    }
    return gates, {k: np.asarray(v, dtype=float) for k, v in signals.items()}


def _predict(trial, anchor, production, sizes, gates, signals, cache):
    family = trial["family"]
    weight = trial["weight"]
    gate = gates[trial["gate"]]
    if family == "specialist_share":
        # p_anchor = .60 * p_production + .40 * p_specialist.
        alternative = production + (weight / 0.40) * (anchor - production)
    else:
        power = trial.get("power", 1.0)
        stages = trial.get("stages", "wider_place")
        effect = trial.get("effect", 0.0)
        key = family, power, stages, effect
        if key not in cache:
            raw = np.log(np.maximum(anchor[:, 0], 1e-15)) * power
            if effect:
                raw += signals[family] * effect
            temps = (1.0, 1.0, 1.0) if stages == "even" else (1.0, 1.18, 1.35)
            cache[key] = c._marginals((raw, raw, raw), sizes, temps)
        alternative = (1 - weight) * anchor + weight * cache[key]
    output = anchor.copy()
    output[np.repeat(gate, sizes)] = alternative[np.repeat(gate, sizes)]
    return output


def _evaluate(rows, projections, grid, store, stamp):
    label = lite.refine.prev._fast_layout(rows)
    turf = np.repeat(lite._masks(rows, label[0])["all_turf"], label[0])
    rows = rows.loc[turf].reset_index(drop=True)
    labels = lite.refine.prev._fast_layout(rows)
    sizes = labels[0]
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    base = projections["production"][turf]
    anchor = projections[ANCHOR][turf]
    ensemble._probability_contract(anchor, sizes)
    reference = ensemble._metrics(anchor, labels)
    baseline = a._summarize(reference)
    gates, signals = _context(rows, sizes)
    board, cached = [], {}
    for trial in grid:
        values = _predict(trial, anchor, base, sizes, gates, signals, cached)
        ensemble._probability_contract(values, sizes)
        active = np.any(np.abs(values - anchor) > 1e-13, axis=1)
        races = np.logical_or.reduceat(active, np.r_[0, sizes.cumsum()[:-1]])
        errors = ensemble._metrics(values, labels)
        metrics = a._summarize(errors)
        row = {
            **trial,
            "affected_races": int(races.sum()),
            "affected_days": len(set(days[races])),
            "metrics": metrics,
            "delta": {m: metrics[m] - baseline[m] for m in METRICS},
            "forecast_sha": c._hash(values),
        }
        if stamp != "2024":
            row["paired_day95"] = ensemble._day_interval(errors, reference, days)
        if stamp in {"2026", "saved_morning"}:
            file = store.write_parquet(
                f"{stamp}/predictions/{trial['id']}.parquet",
                rows[c.KEYS].assign(
                    **dict(zip(lite.rank.PREDICTIONS, values.T, strict=True))
                ),
            )
            row["forecast_file_sha"] = common.file_sha(file)
        board.append(row)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "baseline": baseline,
        "trials": board,
    }


def _select(result):
    groups = {}
    baseline = result["baseline"]
    support = [
        row
        for row in result["trials"]
        if row["affected_races"] >= 100 and row["affected_days"] >= 20
    ]
    selected = {}
    for family in ("global", "specialist_share", "rank_spread", *SIGNALS):
        pool = (
            support
            if family == "global"
            else [r for r in support if r["family"] == family]
        )
        group = {}
        for goal in ("balanced", *METRICS) if family == "global" else ("balanced",):

            def key(r):
                if goal == "balanced":
                    return max(r["delta"][m] / baseline[m] for m in METRICS), r["id"]
                return r["delta"][goal], r["id"]

            best = min(pool, key=key)
            group[goal] = best["id"]
            selected[best["id"]] = {
                k: v
                for k, v in best.items()
                if k
                not in {
                    "affected_races",
                    "affected_days",
                    "metrics",
                    "delta",
                    "forecast_sha",
                }
            }
        groups[family] = group
    return groups, list(selected.values())


def run(output):
    store = ArtifactStore(output.resolve())
    axes, spec, path, release, refs, snapshots, prior_selection, prior = (
        ensemble._load_history()
    )
    active = serving.surface_activation(ensemble.ROOT, now=datetime.now(timezone.utc))
    apex = ensemble.c._sealed(serving.turf_release_path(ensemble.ROOT), "release_sha")
    c.REQUIRE(
        active["turf_release_sha"] == apex["release_sha"]
        and apex["base_release_sha"] == release["release_sha"]
        and apex["recipe"] == ANCHOR
        and apex["weight"] == 0.40,
        "TURF_RACE_CONTEXT_ACTIVE_DIFFERS",
    )
    anchor_row = next(t for t in prior_selection["candidates"] if t["id"] == ANCHOR)
    grid = _proposals()
    refs[str(Path(__file__))] = common.file_sha(Path(__file__))
    for file in (c.MORNING, c.REPLAY, c.RESULT_EVIDENCE):
        refs[str(file)] = common.file_sha(file)
    registration = common.seal(
        {
            "method": "change all-runner specialist share, or mix a coherent ranking forecast using a fixed race-context adjustment",
            "cutoff": "same JRDB morning features as adopted model, no same-race market odds; 2024 only for choosing candidates",
            "anchor": ANCHOR,
            "active_release_sha": active["release_sha"],
            "source_pins": refs,
            "proposals": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    year_rows = axes.race_date.str[:4].astype(int)
    all_trials = grid
    for year in (2024, 2025, 2026):
        stamp = str(year)
        train = axes.loc[year_rows.between(2016, year - 2)].reset_index(drop=True)
        rows = axes.loc[year_rows.eq(year)].reset_index(drop=True)
        sizes = lite.refine.prev._fast_layout(rows)[0]
        base, stages = snapshots[year]
        projected = ensemble._trained(
            year,
            train,
            rows,
            spec,
            [anchor_row],
            base,
            stages,
            sizes,
            lite._masks(rows, sizes),
            1,
            prior,
        )
        summary = _evaluate(rows, projected, all_trials, store, stamp)
        store.write_json(f"{stamp}/results.json", summary)
        results[stamp] = summary
        if year == 2024:
            groups, all_trials = _select(summary)
            selection = common.seal(
                {"groups": groups, "trials": all_trials}, "selection_sha"
            )
            store.write_json("selection.json", selection)
        print(year, summary["races"], len(summary["trials"]), flush=True)
    rows, projected, support = ensemble._morning(path, [anchor_row], prior)
    morning = _evaluate(rows, projected, all_trials, store, "saved_morning")
    store.write_json("saved_morning/results.json", morning)
    qualifying = [
        t["id"]
        for t in all_trials
        if all(
            all(
                v < 0
                for v in next(x for x in period["trials"] if x["id"] == t["id"])[
                    "delta"
                ].values()
            )
            for period in (results["2025"], results["2026"], morning)
        )
    ]
    result = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "candidate_count": len(grid),
            "distinct_development_outputs": len(
                {x["forecast_sha"] for x in results["2024"]["trials"]}
            ),
            "replays": {k: results[k] for k in ("2025", "2026")},
            "saved_morning": morning,
            "saved_morning_input_evidence": support,
            "all_three_all_cohorts": qualifying,
            "prospective_data_used": False,
            "output_pins": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
