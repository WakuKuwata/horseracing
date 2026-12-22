"""Search distance-specific dirt mixture guards using only pre-race JRDB context."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_mix_2023_replay as check_2023
from . import stable_dirt_mix_search as mix

d, c, a, common = mix.dirt, mix.c, mix.m, mix.common
PRED, METRICS = mix.PREDICTIONS, mix.METRICS
PRIOR = check_2023.PRIOR
DIAGNOSTIC = PRIOR.parent / "stable-dirt-mix-2023-20261201-v1"
FACTORS = {
    "large_field": "At least twelve approved runners.",
    "experienced": "Fewer than half of horses have at most two known prior dirt starts.",
    "pace_pressure": "At least three horses with lagged early-position fraction <=0.25 and records for at least 60% of the field.",
    "card_conditions": "JRDB race condition code A1 or A3.",
    "win_disagreement": "Whole-field specialist-versus-base win total variation >=0.08.",
    "top2_disagreement": "Whole-field normalized specialist-versus-base top-two total variation >=0.09.",
}
MIN_BRANCH = 25
CONTEXT = [
    "track_code",
    "distance",
    "joken_code",
    "form_surface_starts",
    "form_early_pos_frac_mean3",
]


def _factors(rows, v4, base, sizes):
    start = np.r_[0, sizes.cumsum()[:-1]]
    prior = rows.form_surface_starts.fillna(0).le(2).to_numpy()
    pace = rows.form_early_pos_frac_mean3.to_numpy(dtype=float, na_value=np.nan)
    good = np.isfinite(pace) & (pace >= 0) & (pace <= 1)
    front = good & (pace <= 0.25)
    topology = np.add.reduceat(np.abs(v4[:, :2] - base[:, :2]), start, axis=0)
    return {
        "large_field": sizes >= 12,
        "experienced": np.add.reduceat(prior, start) * 2 < sizes,
        "pace_pressure": (np.add.reduceat(front, start) >= 3)
        & (np.add.reduceat(good, start) * 5 >= sizes * 3),
        "card_conditions": rows.joken_code.isin(("A1", "A3")).to_numpy()[start],
        "win_disagreement": topology[:, 0] * 2 >= 0.08,
        "top2_disagreement": topology[:, 1] >= 0.09,
    }


def _rule(gates):
    pool = [(None, val, val) for val in (0.25, 0.375, 0.5)]
    pool.extend(
        (factor, when_false, when_true)
        for factor, value in product(gates, (0.375, 0.5))
        for when_false, when_true in ((0.25, value), (value, 0.25))
    )
    anchor_pairs = {
        (0.25, 0.25): "v4",
        (0.5, 0.5): "previous_25_50_50",
        (0.5, 0.25): "fixed_middle_only",
    }
    rules = []
    for middle, long in product(pool, repeat=2):
        if middle[0] is None and long[0] is None:
            label = anchor_pairs.get((middle[1], long[1]))
            if label is None:
                continue
        else:
            label = "context"
        spec = {"kind": label, "middle": list(middle), "long": list(long)}
        rules.append({**spec, "id": common.digest(spec)})
    return rules


def _weights(rule, bands, factors):
    weights = np.full(len(bands["short"]), 0.25)
    for band in ("middle", "long"):
        factor, low, high = rule[band]
        gate = bands[band]
        weights[gate] = (
            low if factor is None else np.where(factors[factor][gate], high, low)
        )
    return weights


def _probabilities(base, v4, sizes, weights):
    return v4 + (v4 - base) * np.repeat(weights * 4 - 1, sizes)[:, None]


def _all_deltas(values, reference):
    return {
        band: {m: scores[m] - reference[band][m] for m in METRICS}
        for band, scores in values.items()
    }


def _eval(item, grid, store, *, development, expected_previous):
    year, rows, base, v4, core = item
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    start = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.race_date.to_numpy()[start]
    bands = d._fields(rows, sizes)
    features = _factors(rows, v4, base, sizes)
    previous = _probabilities(base, v4, sizes, np.where(bands["short"], 0.25, 0.5))
    controls = {"v4": v4, "previous_25_50_50": previous}
    events = {key: a._events(rows, p, labels) for key, p in controls.items()}
    collected = {key: d._summaries(ev, bands) for key, ev in events.items()}
    for anchor, target in (
        (collected["v4"], core["previous_dirt"]),
        (collected["previous_25_50_50"], expected_previous),
    ):
        c.REQUIRE(
            all(
                scores["races"] == target[band]["races"]
                and all(abs(scores[m] - target[band][m]) <= 1e-12 for m in METRICS)
                for band, scores in anchor.items()
            ),
            "DIRT_CONTEXT_SAVED_ANCHOR_DIFFERS",
        )
    supports = {
        band: {
            key: int(np.count_nonzero(vals & mask)) for key, vals in features.items()
        }
        for band, mask in bands.items()
    }
    reports, predictions = [], {}
    for rule in grid:
        if development and any(
            factor is not None
            and min(
                supports[band][factor], int(bands[band].sum()) - supports[band][factor]
            )
            < MIN_BRANCH
            for band in ("middle", "long")
            for factor in (rule[band][0],)
        ):
            continue
        weights = _weights(rule, bands, features)
        p = _probabilities(base, v4, sizes, weights)
        c.REQUIRE(
            np.isfinite(p).all()
            and p.min() >= -1e-12
            and p.max() <= 1 + 1e-12
            and np.all(np.diff(p, axis=1) >= -1e-12)
            and np.allclose(
                np.add.reduceat(p, start, axis=0), [1, 2, 3], rtol=0, atol=1e-10
            ),
            "DIRT_CONTEXT_PROBABILITY_INVALID",
        )
        new_events = a._events(rows, p, labels)
        summary = d._summaries(new_events, bands)
        differences = {k: _all_deltas(summary, b) for k, b in collected.items()}
        global_worst = max(
            differences[anchor]["all_dirt"][m] / collected[anchor]["all_dirt"][m]
            for anchor in collected
            for m in METRICS
        )
        guard_worst = max(
            global_worst,
            *(
                differences["v4"]["long"][m] / collected["v4"]["long"][m]
                for m in METRICS
            ),
            differences["previous_25_50_50"]["middle"]["top2_brier"]
            / collected["previous_25_50_50"]["middle"]["top2_brier"],
        )
        row = {
            **rule,
            "metrics": summary,
            "delta": differences,
            "global_worst_relative_delta": global_worst,
            "guarded_worst_relative_delta": guard_worst,
            "weight_counts": {
                band: {
                    str(w): int(np.count_nonzero(weights[mask] == w))
                    for w in (0.25, 0.375, 0.5)
                }
                for band, mask in bands.items()
            },
            "probabilities_sha256": c._hash(p),
        }
        if not development:
            row["paired_day95"] = {
                key: {
                    band: d._paired(new_events, ev, mask, days)
                    for band, mask in bands.items()
                    if band != "short" and mask.any()
                }
                for key, ev in events.items()
            }
            predictions.update(
                {f"{rule['id']}_{key}": p[:, j] for j, key in enumerate(PRED)}
            )
        reports.append(row)
    if development:
        origins = {"base": base, **controls}
        predictions = {
            f"{name}_{key}": value[:, j]
            for name, value in origins.items()
            for j, key in enumerate(PRED)
        }
    store.write_parquet(
        f"{year}/predictions.parquet", rows[c.KEYS].assign(**predictions)
    )
    print(year, len(sizes), "races", len(reports), "rules", flush=True)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": collected,
        "rules": reports,
        "gate_counts": supports,
    }


def _older(refs, report):
    archive = check_2023.audit.LONG / "model-refit/2023"
    reference = c._sealed(check_2023.audit.LONG / "report.json", "report_sha")
    fit = check_2023.audit._json(
        archive / "result.json", reference["outputs"]["model-refit/2023/result.json"]
    )
    rows_path = mix.release.HISTORICAL / "features.parquet"
    features = mix._read(
        rows_path,
        report["source_pins"][str(rows_path)],
        refs,
        [*c.KEYS, *c.LABELS, *CONTEXT],
    )
    rows = features.loc[
        features.track_code.eq(2) & features.race_date.str.startswith("2023")
    ].reset_index(drop=True)
    previous = c._sealed(DIAGNOSTIC / "report.json", "report_sha")
    holdout = mix._read(
        DIAGNOSTIC / "2023/predictions.parquet",
        previous["outputs"]["2023/predictions.parquet"],
        refs,
    )
    v4 = mix._aligned(rows, holdout.rename(columns={f"v4_{p}": p for p in PRED}))
    saved = mix._read(
        archive / "predictions.parquet", fit["files"]["predictions.parquet"], refs
    )
    c.REQUIRE(
        c._hash(saved[PRED].to_numpy()) == fit["prediction_values_sha256"],
        "DIRT_CONTEXT_2023_BASE_CHANGED",
    )
    base = mix._aligned(
        rows, saved.loc[saved.race_id.isin(rows.race_id)].reset_index(drop=True)
    )
    expected = next(
        q["by_band"] for q in previous["results"]["rules"] if q["family"] == "distance"
    )
    return (
        "2023",
        rows,
        base,
        v4,
        {"previous_dirt": previous["results"]["anchors"]["v4"]},
    ), expected


def run(output):
    store = ArtifactStore(output.resolve())
    prior_path = PRIOR / "report.json"
    prior = c._sealed(prior_path, "report_sha")
    detail = c._sealed(mix.release.EVIDENCE / "report.json", "report_sha")
    ref = c._sealed(mix.release.SPECIALISTS / "report.json", "report_sha")
    d_file = mix.release.EVIDENCE / "2024/results.json"
    c.REQUIRE(
        common.file_sha(d_file) == detail["output_pins"]["2024/results.json"],
        "DIRT_CONTEXT_DEVELOPMENT_SOURCE_CHANGED",
    )
    d_board = c._sealed(d_file, "results_sha")
    compare_path = PRIOR / "2024/results.json"
    c.REQUIRE(
        common.file_sha(compare_path) == prior["outputs"]["2024/results.json"],
        "DIRT_CONTEXT_PRIOR_DEVELOPMENT_CHANGED",
    )
    previous_dev = common.read(compare_path)
    prior_distance = prior["picks"]["distance"]
    c.REQUIRE(
        next(r["weights"] for r in prior["rules"] if r["id"] == prior_distance)
        == [0.25, 0.5, 0.5],
        "DIRT_CONTEXT_PREVIOUS_RULE_CHANGED",
    )
    paths = (
        prior_path,
        d_file,
        compare_path,
        DIAGNOSTIC / "report.json",
        Path(__file__),
        Path(mix.__file__),
    )
    refs = {str(p): common.file_sha(p) for p in paths}
    c.REQUIRE(
        refs[str(Path(mix.__file__))] == prior["source_pins"][str(Path(mix.__file__))],
        "DIRT_CONTEXT_MIX_SOURCE_CHANGED",
    )
    grid = _rule(FACTORS)
    spec = common.seal(
        {
            "previous_report_sha": prior["report_sha"],
            "fit_count": 1,
            "fit": "Recreate 2024 per-horse pre-dirt and v4 probabilities using the same 2016–2022 anchor-only specialist fit. Every other period reuses source-bound saved predictions.",
            "selection": "2024 only. Overall minimizes worst relative all-dirt score versus both anchors. Guarded also penalizes long deterioration versus v4 and middle top2 deterioration versus 25/50/50.",
            "market": "No target JRA prices. Shared mixture weight for all horses and heads in a race.",
            "minimum_development_branch_races": MIN_BRANCH,
            "gates": FACTORS,
            "rules": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", spec)
    development_path = store.root / "2024/results.json"
    fit_development = not development_path.exists()
    hist = mix._historical(refs, detail, ref, d_board, fit_development=fit_development)
    previous_dev = next(
        r["by_band"] for r in previous_dev["rules"] if r["id"] == prior_distance
    )
    if fit_development:
        development = _eval(
            next(hist), grid, store, development=True, expected_previous=previous_dev
        )
        store.write_json("2024/results.json", development)
    else:
        selection = c._sealed(store.root / "selection.json", "selection_sha")
        c.REQUIRE(
            selection["registration_sha"] == spec["registration_sha"]
            and common.file_sha(development_path) == selection["development_sha"],
            "DIRT_CONTEXT_REOPENED_DEVELOPMENT_CHANGED",
        )
        development = common.read(development_path)
    winners = {
        objective: min(
            development["rules"],
            key=lambda r: (r[objective], r["kind"] == "context", r["id"]),
        )["id"]
        for objective in ("global_worst_relative_delta", "guarded_worst_relative_delta")
    }
    finalists = [
        r for r in grid if r["id"] in winners.values() or r["kind"] != "context"
    ]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": spec["registration_sha"],
                "development_sha": common.file_sha(store.root / "2024/results.json"),
                "winners": winners,
                "rules": finalists,
            },
            "selection_sha",
        ),
    )
    batches = list(hist)
    batches.append(mix._morning(refs, detail))
    holdout = {
        item[0]: _eval(
            item,
            finalists,
            store,
            development=False,
            expected_previous=next(
                r["by_band"]
                for r in prior["evidence"][item[0]]["rules"]
                if r["id"] == prior_distance
            ),
        )
        for item in batches
    }
    older, expected = _older(refs, prior)
    holdout["2023"] = _eval(
        older, finalists, store, development=False, expected_previous=expected
    )
    for period, evidence in holdout.items():
        store.write_json(f"{period}/results.json", evidence)
    result = common.seal(
        {
            "registration_sha": spec["registration_sha"],
            "winners": winners,
            "development_eligible": len(development["rules"]),
            "development_unique_outputs": len(
                {r["probabilities_sha256"] for r in development["rules"]}
            ),
            "evidence": holdout,
            "fresh_future_holdout": False,
            "source_pins": refs,
            "outputs": {
                str(f.relative_to(store.root)): common.file_sha(f)
                for f in store.root.rglob("*")
                if f.is_file()
            },
        },
        "report_sha",
    )
    return store.write_json("report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
