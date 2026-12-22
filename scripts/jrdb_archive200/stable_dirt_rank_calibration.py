"""Calibrate dirt rank marginals by transferring probability between neighboring ranks."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_context_search as context

mix, dirt, core, common = context.mix, context.d, context.c, context.common
PRED, METRICS = context.PRED, context.METRICS
STUDY = mix.release.STUDIES / "stable-dirt-context-20261201-v1"
ANCHORS = ("v4", "previous_25_50_50")
SIGNALS = ("history_reliability", "pace_fit", "recent_finish")
COLUMNS = [
    "track_code",
    "distance",
    "form_surface_starts",
    "last5_runs",
    "form_early_pos_frac_mean3",
    "form_finish_frac_mean3",
]


def _settings():
    temperatures = set(product((-0.04, 0.0, 0.04), repeat=3))
    temperatures.update(
        tuple(magnitude if active else 0.0 for active in mask)
        for magnitude in (-0.02, 0.02)
        for mask in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1))
    )
    rules = []
    for anchor in ANCHORS:
        rules.append({"anchor": anchor, "family": "control", "adjustment": [0.0] * 3})
        rules.extend(
            {"anchor": anchor, "family": "temperature", "adjustment": list(levels)}
            for levels in sorted(temperatures)
            if any(levels)
        )
        rules.extend(
            {
                "anchor": anchor,
                "family": family,
                "adjustment": [value if active else 0.0 for active in mask],
            }
            for family, value, mask in product(
                SIGNALS,
                (-0.06, -0.02, 0.02, 0.06),
                ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)),
            )
        )
    return [{**rule, "id": common.digest(rule)} for rule in rules]


def _signals(rows, sizes, start):
    starts = rows.form_surface_starts.fillna(0).to_numpy(dtype=float)
    form_count = rows.last5_runs.fillna(0).to_numpy(dtype=float)
    reliability = np.clip(np.minimum(starts, form_count) / 4.0, 0, 1)
    pace = rows.form_early_pos_frac_mean3.to_numpy(dtype=float, na_value=np.nan)
    finish = rows.form_finish_frac_mean3.to_numpy(dtype=float, na_value=np.nan)
    known_pace = (pace >= 0) & (pace <= 1)
    known_finish = (finish >= 0) & (finish <= 1)
    front = known_pace & (pace <= 0.25)
    pace_available = np.add.reduceat(known_pace, start) * 2 >= sizes
    opponents = np.repeat(np.add.reduceat(front, start), sizes) - front
    pace_fit = np.where(
        known_pace & np.repeat(pace_available, sizes),
        (0.5 - pace) * np.clip((2 - opponents) / 3.0, -1, 1),
        0.0,
    )
    known = np.add.reduceat(known_finish, start)
    means = np.add.reduceat(np.where(known_finish, finish, 0.0), start) / np.maximum(
        known, 1
    )
    finish_form = (
        np.where(known_finish, np.repeat(means, sizes) - finish, 0) * reliability
    )
    return {
        "history_reliability": reliability - 0.5,
        "pace_fit": pace_fit,
        "recent_finish": finish_form,
    }


def _transfer(values, head, family, level, signals, sizes, start):
    lower = values[:, head - 1] if head else np.zeros(len(values))
    upper = values[:, head + 1] if head < 2 else np.ones(len(values))
    capacity = np.maximum(upper - lower, 0)
    conditional = np.divide(
        values[:, head] - lower,
        capacity,
        out=np.full(len(values), 0.5),
        where=capacity > 1e-15,
    )
    scores = logit(np.clip(conditional, 1e-12, 1 - 1e-12))
    if family == "temperature":
        scores /= 1 + level
    elif family == "history_reliability":
        scores *= 1 + level * signals[family]
    else:
        scores += level * signals[family]
    active = sizes > 3 if head == 2 else np.ones(len(sizes), dtype=bool)
    offsets = np.zeros(len(sizes))
    for _ in range(15):
        shape = expit(scores + np.repeat(offsets, sizes))
        below = capacity * shape
        error = np.add.reduceat(below, start) - 1
        if np.max(np.abs(error[active]), initial=0) <= 2e-12:
            break
        derivative = np.add.reduceat(below * (1 - shape), start)
        offsets[active] -= np.clip(
            error[active] / np.maximum(derivative[active], 1e-12), -2, 2
        )
    core.REQUIRE(
        np.max(np.abs(error[active]), initial=0) <= 2e-12,
        "DIRT_CALIBRATION_TRANSFER_DID_NOT_CONVERGE",
    )
    return np.where(np.repeat(active, sizes), lower + below, values[:, head])


def _calibrate(values, rule, signals, sizes, start):
    result = values.copy()
    for head, level in enumerate(rule["adjustment"]):
        if level:
            result[:, head] = _transfer(
                result, head, rule["family"], level, signals, sizes, start
            )
    core.REQUIRE(
        np.isfinite(result).all()
        and result.min() >= -1e-12
        and result.max() <= 1 + 1e-12
        and (np.diff(result, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(result, start, axis=0), [1, 2, 3], atol=1e-10, rtol=0
        ),
        "DIRT_CALIBRATION_MARGINALS_INVALID",
    )
    return result


def _read_cohort(period, rows, references, selection, refs):
    name = f"{period}/predictions.parquet"
    saved = mix._read(STUDY / name, references["outputs"][name], refs)
    rows = rows.loc[rows.race_id.isin(saved.race_id)].reset_index(drop=True)
    origin_ids = {r["kind"]: r["id"] for r in selection["rules"]}
    values = {}
    for name in ANCHORS:
        prefix = name if period == "2024" else origin_ids[name]
        values[name] = mix._aligned(
            rows,
            saved.rename(columns={f"{prefix}_{key}": key for key in PRED}),
        )
    if period == "2024":
        saved_results_path = STUDY / "2024/results.json"
        core.REQUIRE(
            common.file_sha(saved_results_path)
            == references["outputs"]["2024/results.json"],
            "DIRT_CALIBRATION_2024_SCORES_CHANGED",
        )
        refs[str(saved_results_path)] = references["outputs"]["2024/results.json"]
        expected = common.read(saved_results_path)["anchors"]
    else:
        expected = references["evidence"][period]["anchors"]
    return period, rows, values, expected


def _omit_a_day(events, controls, days):
    result = {}
    for key, anchor in controls.items():
        gaps = {}
        for day in sorted(set(days)):
            remaining = days != day
            gaps[day] = {
                m: float(
                    np.sum(events[m][0][remaining] - anchor[m][0][remaining])
                    / np.sum(anchor[m][1][remaining])
                )
                for m in METRICS
            }
        result[key] = {
            "all_three_improved": sum(
                all(change < 0 for change in delta.values()) for delta in gaps.values()
            ),
            "delta": gaps,
        }
    return result


def _compare(batch, rules, *, development, store):
    period, rows, anchors, expected = batch
    labels = dirt.refine.prev._fast_layout(rows)
    sizes = labels[0]
    start = np.r_[0, sizes.cumsum()[:-1]]
    bands = dirt._fields(rows, sizes)
    days = rows.race_date.to_numpy()[start]
    features = _signals(rows, sizes, start)
    control_events = {
        key: mix.m._events(rows, data, labels) for key, data in anchors.items()
    }
    reference = {
        key: dirt._summaries(data, bands) for key, data in control_events.items()
    }
    core.REQUIRE(
        all(
            scores["races"] == expected[key][band]["races"]
            and all(abs(scores[m] - expected[key][band][m]) <= 1e-12 for m in METRICS)
            for key, measures in reference.items()
            for band, scores in measures.items()
        ),
        "DIRT_CALIBRATION_ANCHOR_SCORES_CHANGED",
    )
    results, forecasts = [], {}
    for rule in rules:
        predictions = _calibrate(anchors[rule["anchor"]], rule, features, sizes, start)
        events = mix.m._events(rows, predictions, labels)
        scores = dirt._summaries(events, bands)
        delta = {
            key: context._all_deltas(scores, target)
            for key, target in reference.items()
        }
        overall = max(
            delta[key]["all_dirt"][m] / reference[key]["all_dirt"][m]
            for m, key in product(METRICS, ANCHORS)
        )
        guarded = max(
            overall,
            *(delta["v4"]["long"][m] / reference["v4"]["long"][m] for m in METRICS),
            *(
                delta[key]["middle"]["top2_brier"]
                / reference[key]["middle"]["top2_brier"]
                for key in ANCHORS
            ),
        )
        row = {
            **rule,
            "metrics": scores,
            "delta": delta,
            "worst_relative_overall": overall,
            "worst_relative_guarded": guarded,
            "prediction_sha256": core._hash(predictions),
        }
        if not development:
            row["paired_day95"] = {
                key: {
                    band: dirt._paired(events, comp, gate, days)
                    for band, gate in bands.items()
                    if gate.any()
                }
                for key, comp in control_events.items()
            }
            if period == "morning":
                row["leave_one_day_out"] = _omit_a_day(events, control_events, days)
            forecasts.update(
                {
                    f"{rule['id']}_{name}": predictions[:, j]
                    for j, name in enumerate(PRED)
                }
            )
        results.append(row)
    if forecasts:
        store.write_parquet(
            f"{period}/predictions.parquet", rows[core.KEYS].assign(**forecasts)
        )
    report = {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": reference,
        "rules": results,
    }
    store.write_json(f"{period}/results.json", report)
    print(period, len(sizes), "races", len(results), "rules", flush=True)
    return report


def _select(board):
    def pick(rows, score):
        return min(
            rows,
            key=lambda r: (
                r[score],
                r["family"] != "control",
                sum(abs(x) for x in r["adjustment"]),
                r["id"],
            ),
        )["id"]

    return {
        "overall": pick(board, "worst_relative_overall"),
        "guarded": pick(board, "worst_relative_guarded"),
        **{
            family: pick(
                [r for r in board if r["family"] == family], "worst_relative_guarded"
            )
            for family in ("temperature", *SIGNALS)
        },
    }


def _passing(results, grid):
    fields = {
        period: {r["id"]: r["delta"] for r in data["rules"]}
        for period, data in results.items()
    }
    variants = [r["id"] for r in grid if r["family"] != "control"]
    cohorts = {
        **{period: [period] for period in fields},
        "two_years_and_morning": ["2025", "2026", "morning"],
        "including_2023": ["2023", "2025", "2026", "morning"],
    }
    return {
        name: {
            anchor: [
                r
                for r in variants
                if all(
                    all(
                        change < 0
                        for change in fields[period][r][anchor]["all_dirt"].values()
                    )
                    for period in periods
                )
            ]
            for anchor in ANCHORS
        }
        for name, periods in cohorts.items()
    }


def run(output):
    store = ArtifactStore(output.resolve())
    context_report = core._sealed(STUDY / "report.json", "report_sha")
    selection = core._sealed(STUDY / "selection.json", "selection_sha")
    detail = core._sealed(mix.release.EVIDENCE / "report.json", "report_sha")
    paths = (
        STUDY / "report.json",
        STUDY / "selection.json",
        mix.release.EVIDENCE / "report.json",
        Path(__file__),
    )
    refs = {str(p): common.file_sha(p) for p in paths}
    core.REQUIRE(
        refs[str(STUDY / "selection.json")]
        == context_report["outputs"]["selection.json"]
        and selection["registration_sha"] == context_report["registration_sha"],
        "DIRT_CALIBRATION_ORIGINAL_SELECTION_CHANGED",
    )
    grid = _settings()
    registration = common.seal(
        {
            "model_fits": 0,
            "market": "No current JRA prices in forecast corrections.",
            "calibration": "Transfer neighboring finish-rank probability mass using logistic tilt, with per-race intercept solving for fixed cumulative mass 1, 2 and 3.",
            "signals": {
                "history_reliability": "Lower of strict-lag same-surface and last-five run count, capped at four.",
                "pace_fit": "Strict-lag early-position fraction, inverted with field pressure, with at least half the field observed.",
                "recent_finish": "Strict-lag relative recent finishing fraction times history reliability.",
            },
            "selection": "2024 only. Worst relative proper score vs both anchors; guarded additionally compares long on all three scores and middle on top-two Brier.",
            "rules": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    historical = mix.release.HISTORICAL / "features.parquet"
    columns = list(dict.fromkeys([*core.KEYS, *core.LABELS, *COLUMNS]))
    history = mix._read(
        historical, context_report["source_pins"][str(historical)], refs, columns
    )
    history = history.loc[history.track_code.eq(2)]

    def cohort(period, rows):
        return _read_cohort(period, rows, context_report, selection, refs)

    board = _compare(
        cohort("2024", history.loc[history.race_date.str.startswith("2024")]),
        grid,
        development=True,
        store=store,
    )
    picks = _select(board["rules"])
    finalists = [
        r for r in grid if r["id"] in picks.values() or r["family"] == "control"
    ]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "picks": picks,
                "rules": finalists,
                "development_sha": common.file_sha(store.root / "2024/results.json"),
            },
            "selection_sha",
        ),
    )
    results = {
        period: _compare(
            cohort(period, history.loc[history.race_date.str.startswith(period)]),
            finalists,
            development=False,
            store=store,
        )
        for period in ("2025", "2026", "2023")
    }
    _, morning, _, _, _ = mix._morning(refs, detail)
    results["morning"] = _compare(
        cohort("morning", morning),
        finalists,
        development=False,
        store=store,
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "model_fits": 0,
                "development_rules": len(board["rules"]),
                "development_distinct_predictions": len(
                    {r["prediction_sha256"] for r in board["rules"]}
                ),
                "picks": picks,
                "evidence": results,
                "all_three_improvement": _passing(results, finalists),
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
