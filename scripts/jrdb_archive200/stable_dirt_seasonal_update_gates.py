"""Gate the preceding-season dirt update using its field-level change and evidence."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_previous_season_strict as strict

prior, t, mix, cal = strict.primary, strict.t, strict.mix, strict.cal
c, d, a, common = strict.c, strict.d, strict.a, strict.common
V5, METRICS, PRED = t.V5, t.METRICS, t.PRED
FIXED = "strict_12_5"
ORIGINAL = strict.STUDY
STRICT = ORIGINAL.parent / "stable-dirt-previous-season-strict-20261201-v1"
FEATURES = ["track_code", "distance", "form_surface_starts", "last5_runs", "rest_log"]
SHARES = (0.0, 0.0625, 0.125, 0.1875, 0.25)
QUANTILES = (1 / 3, 1 / 2, 2 / 3)
MIN_BRANCH = 125
GATES = {
    "win_shift": "Total variation of full old-versus-new forecast win probability.",
    "top3_relative_shift": "Normalized full top-three change minus normalized win change.",
    "top3_rotation": "Count of horses replaced among the three highest win probabilities.",
    "unsupported_win_shift": "Share of absolute win change among horses with fewer than three known same-surface or recent runs.",
    "stale_win_shift": "Share of absolute win change among horses with an unknown last start or more than 75 days since last start.",
    "low_probability_win_shift": "Share of absolute win change among horses whose current win probability is below uniform for their field.",
    "large_unsupported_shift": "Both overall win change and unsupported share exceed 2024 medians.",
}


def _hash_path(path, expected, refs):
    c.REQUIRE(common.file_sha(path) == expected, "DIRT_UPDATE_SAVED_BYTES_CHANGED")
    refs[str(path)] = expected
    return path


def _changes(rows, incumbent, updated, sizes, start):
    absolute = np.abs(updated - incumbent)
    by_race = np.add.reduceat(absolute, start, axis=0)
    sparse = (
        np.minimum(
            rows.form_surface_starts.fillna(0).to_numpy(dtype=float),
            rows.last5_runs.fillna(0).to_numpy(dtype=float),
        )
        < 3
    )
    rest = rows.rest_log.to_numpy(dtype=float, na_value=np.nan)
    stale = ~np.isfinite(rest) | (rest > np.log1p(75))
    low = incumbent[:, 0] < 1 / np.repeat(sizes, sizes)
    changed = []
    for first, n in zip(start, sizes, strict=True):
        old = np.argsort(-incumbent[first : first + n, 0], kind="stable")[:3]
        new = np.argsort(-updated[first : first + n, 0], kind="stable")[:3]
        changed.append(3 - len(set(old) & set(new)))

    def movement(unknown):
        return np.divide(
            np.add.reduceat(absolute[:, 0] * unknown, start),
            by_race[:, 0],
            out=np.zeros(len(sizes)),
            where=by_race[:, 0] > 1e-14,
        )

    return {
        "win_shift": by_race[:, 0] / 2,
        "top3_relative_shift": by_race[:, 2] / 6 - by_race[:, 0] / 2,
        "top3_rotation": np.asarray(changed),
        "unsupported_win_shift": movement(sparse),
        "stale_win_shift": movement(stale),
        "low_probability_win_shift": movement(low),
    }


def _thresholds(features):
    result = {
        key: sorted({float(x) for x in np.quantile(values, QUANTILES)})
        for key, values in features.items()
    }
    result["top3_rotation"] = [0.5, 1.5]
    result["large_unsupported_shift"] = [0.5]
    return result


def _mask(features, factor, threshold, medians):
    if factor == "large_unsupported_shift":
        return (features["win_shift"] > medians["win_shift"]) & (
            features["unsupported_win_shift"] > medians["unsupported_win_shift"]
        )
    return features[factor] > threshold


def _rules(features, thresholds, medians):
    grid, counts = [], {}
    for family, thresholds_for_family in thresholds.items():
        counts[family] = {}
        for threshold in thresholds_for_family:
            mask = _mask(features, family, threshold, medians)
            counts[family][str(threshold)] = [int((~mask).sum()), int(mask.sum())]
            if min(counts[family][str(threshold)]) >= MIN_BRANCH:
                grid.extend(
                    {"family": family, "threshold": threshold, "low": lo, "high": hi}
                    for lo, hi in product(SHARES, repeat=2)
                    if lo != hi
                )
    return [{**rule, "id": common.digest(rule)} for rule in grid], counts


def _development(refs, anchor_report, anchor_selection, sources):
    raw, form, _, _, _, read_refs = a._read_inputs()
    refs.update(read_refs)
    forms, _ = a._feature_groups(raw, form)
    rows = forms.loc[
        forms.track_code.eq(2) & forms.race_date.str.startswith("2024")
    ].reset_index(drop=True)
    rows = pd.concat([rows, mix.s._prior_experience(rows, form)], axis=1)
    batch = cal._read_cohort("2024", rows, anchor_report, anchor_selection, refs)
    _, rows, anchors, expected = batch
    path = cal.STUDY / "2024/predictions.parquet"
    saved = mix._read(path, anchor_report["outputs"]["2024/predictions.parquet"], refs)
    base = mix._aligned(rows, saved.rename(columns={f"base_{p}": p for p in PRED}))
    fitted = _hash_path(
        ORIGINAL / "2024/model.txt", sources["outputs"]["2024/model.txt"], refs
    )
    spec = _hash_path(
        ORIGINAL / "2024/inputs.json", sources["outputs"]["2024/inputs.json"], refs
    )
    sizes = d.refine.prev._fast_layout(rows)[0]
    marginals = t._marginals(
        lgb.Booster(model_file=str(fitted)), rows, common.read(spec), sizes
    )
    w = np.repeat(np.where(d._fields(rows, sizes)["short"], 0.25, 0.5), sizes)[:, None]
    updated = base + w * (marginals - base)
    fixed = anchors[V5] + 0.125 * (updated - anchors[V5])
    development = _hash_path(
        ORIGINAL / "2024/results.json", sources["outputs"]["2024/results.json"], refs
    )
    result = next(
        row
        for row in common.read(development)["rules"]
        if row["replacement_share"] == 0.125
    )
    c.REQUIRE(
        c._hash(fixed) == result["prediction_sha256"],
        "DIRT_UPDATE_DEVELOPMENT_REPLAY_DIFFERS",
    )
    return (
        "2024",
        rows,
        {**anchors, FIXED: fixed},
        {**expected, FIXED: result["metrics"]},
    ), updated


def _cohort(period, rows, anchor_report, anchor_selection, report, where, recipe, refs):
    nm, rows, anchors, expected = cal._read_cohort(
        period, rows, anchor_report, anchor_selection, refs
    )
    name = f"{period}/predictions.parquet"
    saved = mix._read(where / name, report["outputs"][name], refs)
    fixed = mix._aligned(rows, saved.rename(columns={f"{recipe}_{q}": q for q in PRED}))
    old = report["evidence"][period]
    target = next(r for r in old["rules"] if r["id"] == recipe)
    c.REQUIRE(
        old["races"] == rows.race_id.nunique(), "DIRT_UPDATE_REPLAY_RACE_COUNT_CHANGED"
    )
    return nm, rows, {**anchors, FIXED: fixed}, {**expected, FIXED: target["metrics"]}


def _scoring(batch):
    period, rows, controls, expected = batch
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    bands = d._fields(rows, sizes)
    days = rows.race_date.to_numpy()[starts]
    current = controls[V5]
    offset = controls[FIXED] - current
    full = current + offset * 8
    shapes = _changes(rows, current, full, sizes, starts)
    events = {k: a._events(rows, p, labels) for k, p in controls.items()}
    benchmarks = {k: d._summaries(v, bands) for k, v in events.items()}
    c.REQUIRE(
        all(
            scores["races"] == expected[k][band]["races"]
            and all(abs(scores[m] - expected[k][band][m]) <= 1e-12 for m in METRICS)
            for k, values in benchmarks.items()
            for band, scores in values.items()
        ),
        "DIRT_UPDATE_CONTROL_SCORES_CHANGED",
    )
    return (
        period,
        rows,
        labels,
        sizes,
        starts,
        bands,
        days,
        current,
        offset,
        shapes,
        events,
        benchmarks,
    )


def _assess(environment, grid, medians, store, *, development):
    (
        period,
        rows,
        labels,
        sizes,
        starts,
        bands,
        days,
        current,
        offset,
        shapes,
        events,
        benchmarks,
    ) = environment
    records, forecasts = [], {}
    masks = {}
    for r in grid:
        gate_key = (r["family"], r["threshold"])
        if gate_key not in masks:
            masks[gate_key] = _mask(shapes, *gate_key, medians)
        branch = masks[gate_key]
        weight = np.where(branch, r["high"], r["low"])
        values = current + offset * np.repeat(weight * 8, sizes)[:, None]
        c.REQUIRE(
            np.isfinite(values).all()
            and values.min() >= -1e-12
            and values.max() <= 1 + 1e-12
            and np.all(np.diff(values, axis=1) >= -1e-12)
            and np.allclose(
                np.add.reduceat(values, starts, axis=0), [1, 2, 3], rtol=0, atol=1e-10
            ),
            "DIRT_UPDATE_GATED_PROBABILITY_INVALID",
        )
        outcome = a._events(rows, values, labels)
        metrics = d._summaries(outcome, bands)
        differences = {k: t.ctx._all_deltas(metrics, b) for k, b in benchmarks.items()}
        overall = max(
            differences[k]["all_dirt"][m] / benchmarks[k]["all_dirt"][m]
            for k, m in product((V5, FIXED), METRICS)
        )
        guarded = max(
            overall,
            *(differences[V5]["long"][m] / benchmarks[V5]["long"][m] for m in METRICS),
            differences[FIXED]["middle"]["top2_brier"]
            / benchmarks[FIXED]["middle"]["top2_brier"],
        )
        record = {
            **r,
            "metrics": metrics,
            "delta": differences,
            "overall": overall,
            "guarded": guarded,
            "branch_counts": {
                band: [int((mask & ~branch).sum()), int((mask & branch).sum())]
                for band, mask in bands.items()
            },
            "predictions_sha256": c._hash(values),
        }
        if not development:
            record["paired_day95"] = {
                k: {
                    band: d._paired(outcome, ev, mask, days)
                    for band, mask in bands.items()
                    if mask.any()
                }
                for k, ev in events.items()
            }
            if period == "morning":
                record["leave_one_day_out"] = cal._omit_a_day(outcome, events, days)
            forecasts.update(
                {f"{r['id']}_{name}": values[:, j] for j, name in enumerate(PRED)}
            )
        records.append(record)
    if forecasts:
        store.write_parquet(
            f"{period}/predictions.parquet", rows[c.KEYS].assign(**forecasts)
        )
    evidence = {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": benchmarks,
        "rules": records,
    }
    store.write_json(f"{period}/results.json", evidence)
    print(period, len(sizes), "races", len(records), "candidates", flush=True)
    return evidence


def _selection(records):
    picks = {}
    for strategy, score in (
        ("overall", "overall"),
        ("guarded", "guarded"),
        *((family, "guarded") for family in GATES),
    ):
        eligible = [
            r
            for r in records
            if strategy in ("overall", "guarded") or r["family"] == strategy
        ]
        if eligible:
            picks[strategy] = min(
                eligible,
                key=lambda r: (
                    r[score],
                    abs(r["low"] - 0.125) + abs(r["high"] - 0.125),
                    r["id"],
                ),
            )["id"]
    return picks


def _passes(evidence):
    return {
        period: {
            key: [
                r["id"]
                for r in study["rules"]
                if all(x < 0 for x in r["delta"][key]["all_dirt"].values())
            ]
            for key in (V5, FIXED)
        }
        for period, study in evidence.items()
    }


def run(output):
    store = ArtifactStore(output.resolve())
    org = c._sealed(ORIGINAL / "report.json", "report_sha")
    strict_report = c._sealed(STRICT / "report.json", "report_sha")
    anchor_report = c._sealed(cal.STUDY / "report.json", "report_sha")
    anchor_selection = c._sealed(cal.STUDY / "selection.json", "selection_sha")
    prior_selection = c._sealed(ORIGINAL / "selection.json", "selection_sha")
    detail = c._sealed(mix.release.EVIDENCE / "report.json", "report_sha")
    paths = (
        ORIGINAL / "report.json",
        ORIGINAL / "selection.json",
        STRICT / "report.json",
        cal.STUDY / "report.json",
        cal.STUDY / "selection.json",
        mix.release.EVIDENCE / "report.json",
        Path(__file__),
    )
    refs = {str(p): common.file_sha(p) for p in paths}
    c.REQUIRE(
        refs[str(ORIGINAL / "selection.json")] == org["outputs"]["selection.json"]
        and refs[str(cal.STUDY / "selection.json")]
        == anchor_report["outputs"]["selection.json"]
        and len(prior_selection["rules"]) == 1
        and prior_selection["rules"][0]["replacement_share"] == 0.125
        and strict_report["fit"]["days_between"] >= 8
        and all(
            record["days_between"] >= 8
            for y, record in org["model_fits"].items()
            if y != "2026"
        ),
        "DIRT_UPDATE_STRICT_PRIOR_CHANGED",
    )
    recipe = prior_selection["rules"][0]["id"]
    proto = common.seal(
        {
            "current_jra_prices": False,
            "model_fits": 0,
            "gates": GATES,
            "development_quantiles": QUANTILES,
            "minimum_branch_2024": MIN_BRANCH,
            "seasonal_expert_shares": SHARES,
            "goal": "Change only the preceding-season contribution inside the existing dirt specialist, preserving the v5 distance fractions.",
            "selection": "All gates and thresholds are fixed before any test-cohort outcomes are read. 2024 only, minimize worst relative loss vs both anchors; guarded adds long and middle early risks. Choose one candidate per gate family plus overall and guarded.",
            "reused_cohorts": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", proto)
    dev, new = _development(refs, anchor_report, anchor_selection, org)
    env = _scoring(dev)
    c.REQUIRE(
        np.allclose(env[7] + env[8] * 8, new, rtol=0, atol=1e-12),
        "DIRT_UPDATE_FULL_SPECIALIST_DIFFERS",
    )
    features = env[9]
    thresholds = _thresholds(features)
    medians = {
        k: float(np.median(features[k])) for k in ("win_shift", "unsupported_win_shift")
    }
    rules, support = _rules(features, thresholds, medians)
    development = _assess(env, rules, medians, store, development=True)
    picks = _selection(development["rules"])
    finalists = [r for r in rules if r["id"] in picks.values()]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": proto["registration_sha"],
                "development_sha": common.file_sha(store.root / "2024/results.json"),
                "picks": picks,
                "rules": finalists,
                "thresholds": thresholds,
                "development_medians": medians,
                "development_branches": support,
            },
            "selection_sha",
        ),
    )
    history = mix._read(
        t.HISTORY,
        anchor_report["source_pins"][str(t.HISTORY)],
        refs,
        list(dict.fromkeys([*c.KEYS, *c.LABELS, *FEATURES])),
    )
    history = history.loc[history.track_code.eq(2)]
    evidence = {}
    for year in ("2023", "2025", "2026", "morning"):
        formal, where = (
            (strict_report, STRICT) if year in ("2026", "morning") else (org, ORIGINAL)
        )
        rows = (
            mix._morning(refs, detail)[1]
            if year == "morning"
            else history.loc[history.race_date.str.startswith(year)]
        )
        batch = _cohort(
            year, rows, anchor_report, anchor_selection, formal, where, recipe, refs
        )
        evidence[year] = _assess(
            _scoring(batch), finalists, medians, store, development=False
        )
    pass_by_period = _passes(evidence)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": proto["registration_sha"],
                "candidate_count": len(rules),
                "distinct_development_predictions": len(
                    {r["predictions_sha256"] for r in development["rules"]}
                ),
                "test_candidate_count": len(finalists),
                "picks": picks,
                "evidence": evidence,
                "three_score_pass_by_period": pass_by_period,
                "three_score_pass_all_periods": {
                    key: [
                        r["id"]
                        for r in finalists
                        if all(r["id"] in v[key] for v in pass_by_period.values())
                    ]
                    for key in (V5, FIXED)
                },
                "fresh_future_holdout": False,
                "source_pins": refs,
                "outputs": {
                    str(f.relative_to(store.root)): common.file_sha(f)
                    for f in store.root.rglob("*")
                    if f.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
