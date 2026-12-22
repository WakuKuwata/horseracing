"""Cross-check convex ensembles of existing morning-ready JRDB forecasts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_lite_probability_search as lite

c, a, s, rank, refine, common = (
    lite.c,
    lite.a,
    lite.s,
    lite.rank,
    lite.refine,
    lite.common,
)
ROOT = a.ROOT
PRIOR = c.PRIOR.parent / "stable-lite-probability240-20261201-v1"
BANDS = ("turf_short", "turf_middle", "turf_long")
OBJECTIVES = lite.METRICS
BLEND = (0.125, 0.25, 0.50, 0.75)
GATED_BLEND = (0.125, 0.25, 0.50)
GATE_NAMES = (
    "small_field",
    "large_field",
    "debut",
    "experienced",
    "limited_history",
    "close_favorite",
    "clear_favorite",
    "close_to_anchor",
    "far_from_anchor",
    "baseline_unconcentrated",
    "baseline_concentrated",
)


def _triad(selection, target):
    return tuple(selection["recommendations"][band][target] for band in BANDS)


def proposal_book(selection):
    choices = selection["candidates"]
    global_candidates = [t["id"] for t in choices if t["scope"] == "all_turf"]
    anchor = selection["recommendations"]["all_turf"]["place_brier"]
    per_band = [[t["id"] for t in choices if t["scope"] == band] for band in BANDS]
    structures = [
        ("two_all_turf", (key,) * 3) for key in global_candidates if key != anchor
    ]
    structures += [
        ("one_distance", tuple(alt if i == j else anchor for i in range(3)))
        for j, group in enumerate(per_band)
        for alt in group
    ]
    for omit in range(3):
        options = [
            ((anchor,) if i == omit else group) for i, group in enumerate(per_band)
        ]
        structures += [("two_distances", key) for key in itertools.product(*options)]
    structures += [("three_distances", key) for key in itertools.product(*per_band)]
    gates = [
        (("fixed_" + target), _triad(selection, target))
        for target in (*OBJECTIVES, "balanced")
    ]
    gates += [
        (("gated_all_turf"), key) for kind, key in structures if kind == "two_all_turf"
    ]
    gates += [("return_to_production", ("production",) * 3)]
    trials = []
    for family, panels in structures:
        trials.extend(_proposal(family, panels, "always", w) for w in BLEND)
    for family, panels in gates:
        trials.extend(
            _proposal(family, panels, g, w)
            for g, w in itertools.product(GATE_NAMES, GATED_BLEND)
        )
    return anchor, trials


def _proposal(family, panels, gate, weight):
    content = {"family": family, "components": panels, "gate": gate, "weight": weight}
    return {**content, "id": common.digest(content)}


def _load_history():
    report = c._sealed(PRIOR / "report.json", "report_sha")
    protocol = c._sealed(PRIOR / "registration.json", "registration_sha")
    selection = c._sealed(PRIOR / "selection.json", "selection_sha")
    c.REQUIRE(
        report["registration_sha"] == protocol["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"],
        "ENSEMBLE_PRIOR_SELECTION_CHANGED",
    )
    for p in (
        "2024/results.json",
        "2025/results.json",
        "2026/results.json",
        "morning.json",
    ):
        c.REQUIRE(
            common.file_sha(PRIOR / p) == report["outputs"][p],
            "ENSEMBLE_PRIOR_REPORT_CHANGED",
        )
    axes, _, spec, path, release, refs = a._read_inputs()
    c.REQUIRE(
        release["release_sha"] == protocol["release_sha"], "ENSEMBLE_PRODUCTION_CHANGED"
    )
    cols = list(
        dict.fromkeys(c.KEYS + c.LABELS + spec["numeric"] + spec["categorical"])
    )
    axes = axes[cols]
    snapshots = {}
    for year, b in c.historic_batches(path, release, refs):
        selected = axes.loc[axes.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        c.REQUIRE(selected[c.KEYS].equals(b.rows[c.KEYS]), "ENSEMBLE_FIELDS_CHANGED")
        snapshots[year] = b.base, tuple(b.scores / temp for temp in b.temps)
    for p in (
        Path(__file__),
        Path(lite.__file__),
        PRIOR / "report.json",
        PRIOR / "registration.json",
        PRIOR / "selection.json",
    ):
        refs[str(p)] = common.file_sha(p)
    return axes, spec, path, release, refs, snapshots, selection, report


def _trained(
    year, train, test, spec, choices, base, stages, sizes, buckets, workers, report
):
    grouped = defaultdict(set)
    for trial in choices:
        grouped[lite._key(trial)].add(trial["trees"])
    fits = {}
    if year in (2024, 2025):
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=lite._prepare,
            initargs=(train, test, spec, year),
        ) as pool:
            futures = {
                key: pool.submit(lite._fit, key, rounds, None)
                for key, rounds in grouped.items()
            }
            for key, job in futures.items():
                scores, _ = job.result()
                fits[key] = scores
    else:
        for key, rounds in grouped.items():
            root = Path("2026/models") / Path(*key)
            for name in ("model.txt", "inputs.json"):
                relative = str(root / name)
                c.REQUIRE(
                    common.file_sha(PRIOR / relative) == report["outputs"][relative],
                    "ENSEMBLE_MODEL_BYTES_CHANGED",
                )
            saved = common.read(PRIOR / root / "inputs.json")
            booster = lgb.Booster(model_file=str(PRIOR / root / "model.txt"))
            c.REQUIRE(
                booster.feature_name() == saved["numeric"] + saved["categorical"],
                "ENSEMBLE_COLUMN_ORDER_DIFFERS",
            )
            x = a.design_matrix(test, saved)
            offset = refine._offset(test)
            fits[key] = {
                n: booster.predict(x, raw_score=True, num_iteration=n, num_threads=1)
                + offset
                for n in rounds
            }
    native = {}
    result = {"production": base}
    for trial in choices:
        key = lite._key(trial)
        n = trial["trees"]
        if (key, n) not in native:
            native[key, n] = s._compose("joint", fits[key][n], stages, sizes)
        scope = trial["scope"]
        p = s._mix(base, native[key, n], buckets[scope], sizes, trial["weight"])
        if year in (2024, 2025, 2026):
            board = common.read(PRIOR / f"{year}/results.json")["scopes"][scope][
                "trials"
            ]
            expected = next(
                item["probability_sha"] for item in board if item["id"] == trial["id"]
            )
            c.REQUIRE(c._hash(p) == expected, "ENSEMBLE_FROZEN_FORECAST_DIFFERS")
            if year == 2026:
                rel = f"2026/predictions/{trial['id']}.parquet"
                file = PRIOR / rel
                c.REQUIRE(
                    common.file_sha(file) == report["outputs"][rel],
                    "ENSEMBLE_PRIOR_PROBABILITIES_CHANGED",
                )
                stored = pd.read_parquet(file)
                rows = np.repeat(buckets[scope], sizes)
                c.REQUIRE(
                    stored[c.KEYS].equals(test.loc[rows, c.KEYS].reset_index(drop=True))
                    and np.array_equal(p[rows], stored[rank.PREDICTIONS].to_numpy()),
                    "ENSEMBLE_PRIOR_PROBABILITIES_DIFFERS",
                )
        result[trial["id"]] = p
    return result


def _layout(frame, sizes, base):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    p = base[:, 0]
    top = np.maximum.reduceat(p, starts)
    with_other = np.where(p == np.repeat(top, sizes), -np.inf, p)
    duplicate = np.add.reduceat(p == np.repeat(top, sizes), starts) > 1
    second = np.where(duplicate, top, np.maximum.reduceat(with_other, starts))
    gap = top - second
    observed = (
        np.add.reduceat(frame.previous_days_ago.notna().to_numpy(dtype=int), starts)
        / sizes
    )
    debut = frame.iloc[starts].joken_code.eq("A1").fillna(False).to_numpy(dtype=bool)
    entropy = np.add.reduceat(-p * np.log(np.maximum(p, 1e-15)), starts) / np.log(sizes)
    return {
        "always": np.ones(len(sizes), dtype=bool),
        "small_field": sizes <= 10,
        "large_field": sizes >= 15,
        "debut": debut,
        "experienced": observed >= 0.90,
        "limited_history": observed < 0.70,
        "close_favorite": gap <= 0.04,
        "clear_favorite": gap >= 0.12,
        "baseline_unconcentrated": entropy >= 0.90,
        "baseline_concentrated": entropy <= 0.80,
    }


def _alternate(distributions, buckets, anchor, sizes, key):
    result = distributions[anchor].copy()
    for scope, component in zip(BANDS, key, strict=True):
        runners = np.repeat(buckets[scope], sizes)
        result[runners] = distributions[component][runners]
    maximum_difference = np.maximum.reduceat(
        np.abs(result[:, 0] - distributions[anchor][:, 0]),
        np.r_[0, sizes.cumsum()[:-1]],
    )
    return result, maximum_difference


def _metrics(values, labels):
    sizes, win, top2, place, idx, depth = labels
    starts = np.r_[0, sizes.cumsum()[:-1]]
    residuals = np.zeros(len(values))
    residuals[idx] = np.square(values[idx, depth] - place)
    available = np.zeros(len(values))
    available[idx] = 1
    return {
        "winner_nll": (
            np.add.reduceat(
                np.where(win, -np.log(np.maximum(values[:, 0], 1e-15)), 0), starts
            ),
            np.ones(len(sizes)),
        ),
        "top2_brier": (np.add.reduceat(np.square(values[:, 1] - top2), starts), sizes),
        "place_brier": (
            np.add.reduceat(residuals, starts),
            np.add.reduceat(available, starts),
        ),
    }


def _day_interval(current, reference, days):
    unique, idx = np.unique(days, return_inverse=True)
    if len(unique) < 10:
        return None
    sampled = np.random.default_rng(20261201).integers(
        len(unique), size=(4000, len(unique))
    )
    result = {}
    for metric in OBJECTIVES:
        values, n = current[metric]
        old, m = reference[metric]
        c.REQUIRE(np.array_equal(n, m), "ENSEMBLE_LABELS_DIFFER")
        delta = np.bincount(idx, weights=values - old, minlength=len(unique))
        denominator = np.bincount(idx, weights=n, minlength=len(unique))
        x = delta[sampled].sum(axis=1) / denominator[sampled].sum(axis=1)
        result[metric] = np.quantile(x, [0.025, 0.975]).tolist()
    return result


def _probability_contract(values, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    within = values.min() >= -1e-12 and values.max() <= 1 + 1e-12
    c.REQUIRE(
        within
        and np.isfinite(values).all()
        and (np.diff(values, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(values, starts, axis=0), [1, 2, 3], rtol=0, atol=1e-9
        ),
        "ENSEMBLE_PROBABILITY_CONTRACT",
    )


def _evaluate(test, distributions, candidates, anchor, trials, replay, store, stamp):
    labels = refine.prev._fast_layout(test)
    sizes = labels[0]
    race_days = test.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    buckets = lite._masks(test, sizes)
    turf = buckets["all_turf"]
    flags = _layout(test, sizes, distributions["production"])
    baseline = _metrics(distributions["production"], labels)
    leader = _metrics(distributions[anchor], labels)
    refs = {
        k: {
            "production": a._summarize(s._subset(baseline, mask)),
            "previous_lead": a._summarize(s._subset(leader, mask)),
            "races": int(mask.sum()),
        }
        for k, mask in {"all_turf": turf, **{b: buckets[b] for b in BANDS}}.items()
        if mask.any()
    }
    weight_map = {t["id"]: t["weight"] for t in candidates}
    weight_map["production"] = 0
    board = []
    alternates = {}
    for q in trials:
        components = tuple(q["components"])
        if components not in alternates:
            alternates[components] = _alternate(
                distributions, buckets, anchor, sizes, components
            )
        values, delta = alternates[components]
        gate = q["gate"]
        if gate == "close_to_anchor":
            eligible = delta <= 0.04
        elif gate == "far_from_anchor":
            eligible = delta > 0.04
        else:
            eligible = flags[gate]
        affected = eligible & turf
        scope_change = np.zeros(len(turf), dtype=bool)
        for k, v in zip(BANDS, components, strict=True):
            if v != anchor:
                scope_change |= buckets[k]
        affected &= scope_change
        p = s._mix(distributions[anchor], values, affected, sizes, q["weight"])
        _probability_contract(p, sizes)
        results = _metrics(p, labels)
        weight = np.full(len(turf), weight_map[anchor])
        for k, v in zip(BANDS, components, strict=True):
            covered = buckets[k] & affected
            weight[covered] = (1 - q["weight"]) * weight_map[anchor] + q[
                "weight"
            ] * weight_map[v]
        row = {
            **q,
            "affected_races": int(affected.sum()),
            "affected_days": len(set(race_days[affected])),
            "mean_specialist_weight": float(weight[turf].mean()),
            "metrics": a._summarize(s._subset(results, turf)),
            "forecast_sha": c._hash(p),
        }
        if replay:
            row["by_band"] = {
                k: {
                    "races": int(mask.sum()),
                    "affected_races": int((affected & mask).sum()),
                    "metrics": a._summarize(s._subset(results, mask)),
                }
                for k in BANDS
                if (mask := buckets[k]).any()
            }
            row["day95"] = {
                k: _day_interval(
                    s._subset(results, turf), s._subset(ev, turf), race_days[turf]
                )
                for k, ev in (("production", baseline), ("previous_lead", leader))
            }
            runner_mask = np.repeat(turf, sizes)
            store.write_parquet(
                f"{stamp}/predictions/{q['id']}.parquet",
                test.loc[runner_mask, c.KEYS]
                .reset_index(drop=True)
                .assign(**dict(zip(rank.PREDICTIONS, p[runner_mask].T, strict=True))),
            )
        board.append(row)
    return {"races": int(turf.sum()), "comparators": refs, "board": board}


def _freeze(development):
    refs = development["comparators"]["all_turf"]["previous_lead"]
    sufficient = [
        x
        for x in development["board"]
        if x["affected_races"] >= 100 and x["affected_days"] >= 20
    ]
    c.REQUIRE(sufficient, "ENSEMBLE_NO_DEVELOPMENT_CANDIDATE")

    def worst(row):
        return max((row["metrics"][m] - refs[m]) / refs[m] for m in OBJECTIVES)

    chosen = {}
    for m in OBJECTIVES:
        chosen[m] = min(sufficient, key=lambda x: (x["metrics"][m], x["id"]))
    chosen["balanced"] = min(sufficient, key=lambda x: (worst(x), x["id"]))
    for family in sorted({x["family"] for x in sufficient}):
        chosen[family] = min(
            (x for x in sufficient if x["family"] == family),
            key=lambda x: (worst(x), x["id"]),
        )
    picks = {
        q["id"]: {k: q[k] for k in ("id", "family", "components", "gate", "weight")}
        for q in chosen.values()
    }
    return {k: x["id"] for k, x in chosen.items()}, list(picks.values())


def _morning(path, choices, report):
    rows, scores, temps, bounds, excluded = c.observed_inputs(path, {})
    source = rank._manifest(c.MORNING, "jrdb-morning-dataset-v1")
    cutoffs = {
        day: datetime.fromisoformat(v["cutoff"]) for day, v in source["days"].items()
    }
    keys = {
        k for k, (post, ready, *_) in bounds.items() if ready <= cutoffs[k[0]] < post
    }
    use = np.asarray(
        [x in keys for x in rows[c.KEYS[:2]].itertuples(index=False, name=None)]
    )
    rows = rows.loc[use].reset_index(drop=True)
    sizes = refine.prev._fast_layout(rows)[0]
    stages = tuple(scores[use] / t for t in temps)
    base = c._marginals(stages, sizes, (1, 1, 1))
    buckets = lite._masks(rows, sizes)
    values = _trained(
        "morning",
        None,
        rows,
        None,
        choices,
        base,
        stages,
        sizes,
        buckets,
        1,
        report,
    )
    labels = refine.prev._fast_layout(rows)
    for t in choices:
        scope = t["scope"]
        m = a._summarize(s._subset(_metrics(values[t["id"]], labels), buckets[scope]))
        expected = next(
            x["metrics"]
            for x in report["saved_morning"]["scopes"][scope]["trials"]
            if x["id"] == t["id"]
        )
        c.REQUIRE(
            all(abs(m[k] - expected[k]) < 1e-12 for k in OBJECTIVES),
            "ENSEMBLE_MORNING_REPRODUCTION_DIFFERS",
        )
    return (
        rows,
        values,
        {
            "all_eligible": len(sizes),
            "excluded": dict(excluded),
            "source_settlements": {"/".join(key): bounds[key][3] for key in keys},
        },
    )


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, spec, path, release, refs, snapshots, selection, prior = _load_history()
    candidate_info = [t for t in selection["candidates"] if t["scope"] != "dirt"]
    anchor, grid = proposal_book(selection)
    c.REQUIRE(len({q["id"] for q in grid}) == len(grid), "ENSEMBLE_REPEAT_PROPOSAL")
    reg = common.seal(
        {
            "release_sha": release["release_sha"],
            "inputs": refs,
            "prior_selection_sha": selection["selection_sha"],
            "anchor": anchor,
            "candidates": candidate_info,
            "proposals": grid,
            "policy": "Mix full coherent distributions with one weight for every runner and outcome in a race. Deviations from previous lead only affect turf.",
            "gate": "Fixed race-card field size, share of available history, pre-race winner margin and entropy, or max probability disagreement. No same-race market odds used.",
            "selection": "Select only on 2024. Replayed 2025, 2026 and saved morning sample were used by previous searches.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    assess = {}
    shortlist = grid
    years = rows.race_date.str[:4].astype(int)
    for year in (2024, 2025, 2026):
        train = rows.loc[years.between(2016, year - 2)].reset_index(drop=True)
        test = rows.loc[years.eq(year)].reset_index(drop=True)
        sizes = refine.prev._fast_layout(test)[0]
        base, stages = snapshots[year]
        projected = _trained(
            year,
            train,
            test,
            spec,
            candidate_info,
            base,
            stages,
            sizes,
            lite._masks(test, sizes),
            workers,
            prior,
        )
        result = _evaluate(
            test,
            projected,
            candidate_info,
            anchor,
            shortlist,
            year != 2024,
            store,
            str(year),
        )
        store.write_json(f"{year}/results.json", result)
        if year == 2024:
            chosen, shortlist = _freeze(result)
            locked = common.seal(
                {"selection": chosen, "candidates": shortlist}, "selection_sha"
            )
            store.write_json("selection.json", locked)
            distinct = len({x["forecast_sha"] for x in result["board"]})
            print(
                len(grid),
                "variants",
                distinct,
                "distinct predictions",
                len(shortlist),
                "frozen",
                flush=True,
            )
        else:
            assess[str(year)] = result
    morning, values, provenance = _morning(path, candidate_info, prior)
    actual = _evaluate(
        morning, values, candidate_info, anchor, shortlist, True, store, "saved_morning"
    )
    actual["input_scope"] = provenance
    store.write_json("saved_morning/results.json", actual)
    print(
        store.write_json(
            "report.json",
            common.seal(
                {
                    "registration_sha": reg["registration_sha"],
                    "selection_sha": locked["selection_sha"],
                    "candidates_evaluated": len(grid),
                    "distinct_2024_forecasts": distinct,
                    "historical": assess,
                    "saved_morning": actual,
                    "anchor": anchor,
                    "prospective_holdout": False,
                    "outputs": {
                        str(p.relative_to(store.root)): common.file_sha(p)
                        for p in store.root.rglob("*")
                        if p.is_file()
                    },
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
