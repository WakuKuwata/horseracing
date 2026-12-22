"""Compare independent and partially pooled hurdle rank corrections against v4."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_campaign_confirmation as vintages
from . import stable_obstacle_v4_field_rematches as reminders
from . import stable_obstacle_v4_risk_transfer as risk

reference, ref, v1, common, study = (
    risk.reference,
    risk.ref,
    risk.v1,
    risk.common,
    risk.study,
)
KEYS, HEADS, METRICS, LAG = risk.KEYS, risk.HEADS, risk.METRICS, risk.LAG
CONTEXTS = ("debut", "one_to_three", "four_or_more")
COLUMNS = (
    "intercept",
    "current_win_strength",
    "current_second_mass",
    "current_third_mass",
    "relative_weight",
    "observed_flat_rank",
    "observed_jump_rank",
    "observed_jump_failure",
    "close_distance_jump_rank",
    "open_race",
)
DISTANCE_BOUNDARY = 3100.0
RIDGE = 0.12
PROBABILITY_SHARE = 0.35
SCALES = {
    "global_only": (1.0, 0.0, 0.0),
    "local_only": (0.0, 0.0, 1.0),
    "hierarchy_strong": (1.0, 0.45, 0.25),
    "hierarchy_moderate": (1.0, 0.80, 0.65),
}


def _design(panel, form):
    rows = panel.rows
    experience = rows.jump_starts.to_numpy(float)
    venue = rows.venue.to_numpy(float)
    distance = rows.distance.to_numpy(float)
    common.require(
        np.isfinite(experience).all()
        and np.isfinite(venue).all()
        and np.isfinite(distance).all()
        and (experience >= 0).all()
        and (venue > 0).all()
        and (distance > 0).all()
        and np.array_equal(venue, venue[panel.starts][panel.races])
        and np.array_equal(distance, distance[panel.starts][panel.races]),
        "OBSTACLE_CONTEXT_CARD",
    )
    groups = np.asarray(CONTEXTS)[np.digitize(experience, [1, 4])]
    trips = np.where(distance < DISTANCE_BOUNDARY, "short", "long")
    cells = tuple(
        f"{group}/{int(course):02}/{trip}"
        for group, course, trip in zip(groups, venue, trips, strict=True)
    )
    field_size = panel.sizes[panel.races]
    x = np.column_stack(
        (
            np.ones(len(rows)),
            np.log(np.maximum(panel.p[:, 0] * field_size, 1e-12)).clip(-3, 3),
            ((panel.p[:, 1] - panel.p[:, 0]) * field_size - 1).clip(-1, 3),
            ((panel.p[:, 2] - panel.p[:, 1]) * field_size - 1).clip(-1, 3),
            (rows.relative_weight.fillna(0).to_numpy(float) / 3).clip(-2, 2),
            form[:, 20],
            form[:, 8],
            form[:, 0],
            form[:, 12],
            rows.open_race.fillna(0.5).to_numpy(float),
        )
    )
    common.require(
        x.shape == (len(rows), len(COLUMNS)) and np.isfinite(x).all(),
        "OBSTACLE_CONTEXT_FEATURES",
    )
    return x, groups, cells


def _fit_categories(labels, weights, races):
    seen = {}
    for index, label in enumerate(labels):
        if weights[index] > 0:
            seen.setdefault(label, set()).add(int(races[index]))
    race_count = {label: len(value) for label, value in sorted(seen.items())}
    positive = Counter()
    for label, weight in zip(labels, weights, strict=True):
        if weight > 0:
            positive[label] += float(weight)
    total = float(weights.sum())
    fractions = {label: float(positive[label] / total) for label in race_count}
    return race_count, fractions


def _block(features, labels, category_weights, scale):
    width = features.shape[1]
    encoded = {name: i for i, name in enumerate(category_weights)}
    positions = np.asarray([encoded.get(label, -1) for label in labels], dtype=int)
    found = positions >= 0
    query = np.flatnonzero(found)
    key_weights = np.asarray([category_weights[labels[i]] for i in query])
    columns = positions[found, None] * width + np.arange(width)
    values = features[found] * (scale * key_weights)[:, None]
    return csr_matrix(
        (values.ravel(), (np.repeat(query, width), columns.ravel())),
        shape=(len(labels), len(encoded) * width),
    )


def _matrix(design, meta, variant):
    features, groups, cells = design
    global_scale, experience_scale, context_scale = SCALES[variant]
    matrices = []
    if global_scale:
        matrices.append(csr_matrix(features * global_scale))
    if experience_scale:
        matrices.append(
            _block(features, groups, meta["experience_scale"], experience_scale)
        )
    if context_scale:
        local = (
            meta["local_scale"] if variant == "local_only" else meta["context_scale"]
        )
        matrices.append(_block(features, cells, local, context_scale))
    return hstack(matrices, format="csr")


def _check_order(panel, mask):
    common.require(
        mask.dtype == np.dtype(bool)
        and len(mask) == len(panel.p)
        and np.array_equal(mask, mask[panel.starts][panel.races]),
        "OBSTACLE_CONTEXT_GUARD",
    )


def _combine(periods):
    rows = pd.concat([panel.rows for panel, _, _ in periods], ignore_index=True)
    panel = ref._panel(rows, np.concatenate([panel.p for panel, _, _ in periods]))
    np.testing.assert_array_equal(
        panel.rows[KEYS].to_numpy(object), rows[KEYS].to_numpy(object)
    )
    return (
        panel,
        np.concatenate([guard for _, guard, _ in periods]),
        np.concatenate([form for _, _, form in periods]),
    )


def _fit(periods, variants):
    panel, guard, form = _combine(periods)
    _check_order(panel, guard)
    design = _design(panel, form)
    _, groups, cells = design
    weights = guard / panel.sizes[panel.races]
    common.require(weights.sum() > 0, "OBSTACLE_CONTEXT_EMPTY_FIT")
    group_n, _ = _fit_categories(groups, weights, panel.races)
    cell_n, cell_mass = _fit_categories(cells, weights, panel.races)
    meta = {
        "experience_training_races": group_n,
        "context_training_races": cell_n,
        "experience_scale": dict.fromkeys(group_n, 1.0),
        "context_scale": dict.fromkeys(cell_n, 1.0),
        # Divide the local ridge penalty among cells to keep the same effective
        # regularization as an isolated fit on one cell.
        "local_scale": {key: float(frac**-0.5) for key, frac in cell_mass.items()},
        "training_races": int(weights[guard].sum().round()),
        "first_fit_date": str(panel.days.min()),
        "last_fit_date": str(panel.days.max()),
    }
    fitted = {
        name: ref.adjustment._fit(panel, _matrix(design, meta, name), weights, RIDGE)
        for name in variants
    }
    return fitted, meta


def _predictions(panel, guard, form, fits, meta):
    _check_order(panel, guard)
    design = _design(panel, form)
    values = {}
    for name, coeff in fits.items():
        adjusted = panel._balanced(np.asarray(_matrix(design, meta, name) @ coeff))
        if name == "local_only":
            active = np.isin(design[2], tuple(meta["local_scale"]))
            any_active = np.add.reduceat(active, panel.starts) > 0
            takes = guard & any_active[panel.races]
        else:
            takes = guard
        result = np.where(
            takes[:, None], panel.p + PROBABILITY_SHARE * (adjusted - panel.p), panel.p
        )
        panel.check(result)
        np.testing.assert_array_equal(result[~takes], panel.p[~takes])
        values[name] = result
    return values, design


def _scope_coverage(panel, design, meta):
    _, groups, cells = design
    coverage = {
        "runner_counts": {
            key: int(value) for key, value in sorted(Counter(groups).items())
        },
        "unsupported_local_runners": sum(
            label not in meta["local_scale"] for label in cells
        ),
    }
    coverage["thin_local_runners_fewer_than_12_training_races"] = sum(
        meta["context_training_races"].get(label, 0) < 12 for label in cells
    )
    coverage["race_count"] = len(panel.sizes)
    return coverage


def _score(panel, values, reference_prob, variant):
    comparison = "v4" if reference_prob is panel.p else "alternative"
    metric = v1._quality(panel.rows, values, {comparison: reference_prob})
    metric["delta"] = {
        m: metric["metrics"]["candidate"][m] - metric["metrics"][comparison][m]
        for m in METRICS
    }
    metric["rule"] = {"model": variant, "share": PROBABILITY_SHARE}
    ev = ref.probe.accuracy._events
    after = ev(panel.rows, values, panel.labels)
    before = (
        panel.base
        if comparison == "v4"
        else ev(panel.rows, reference_prob, panel.labels)
    )
    metric["leave_one_day_improves_all_three"] = sum(
        all(
            np.sum((after[m][0] - before[m][0])[panel.days != day]) < 0 for m in METRICS
        )
        for day in np.unique(panel.days)
    )
    metric["races_adjusted"] = int(
        np.sum(
            np.maximum.reduceat(np.max(np.abs(values - panel.p), axis=1), panel.starts)
            > 1e-12
        )
    )
    truth = panel.rows.win.to_numpy(float)
    runner_win = np.square(values[:, 0] - truth) - np.square(
        reference_prob[:, 0] - truth
    )
    metric["runner_win_brier_delta"] = float(np.mean(runner_win))
    return metric


def _detail(periods, fitted, meta, winner):
    scores = {}
    captured = None
    for stage, (panel, guard, form) in periods.items():
        forecast, design = _predictions(panel, guard, form, fitted, meta)
        row = {
            "v4_comparisons": {
                name: _score(panel, value, panel.p, name)
                for name, value in forecast.items()
            },
            "support": _scope_coverage(panel, design, meta),
        }
        if winner in forecast:
            row["selected_hierarchy_vs_controls"] = {
                name: _score(panel, forecast[winner], forecast[name], winner)
                for name in ("global_only", "local_only")
                if name in forecast
            }
        if stage == "morning":
            shock = ref._panel(
                panel.rows.assign(win_odds=900.0, place_low=1.1, place_high=30.0),
                panel.p,
            )
            after, _ = _predictions(shock, guard, form, fitted, meta)
            for name in forecast:
                np.testing.assert_array_equal(after[name], forecast[name])
            labels = [*KEYS, "win", "top2", "top3", "place", "place_training_eligible"]
            captured = panel.rows[labels].assign(
                **{
                    f"{name}_{head}": prob[:, i]
                    for name, prob in (("v4", panel.p), *forecast.items())
                    for i, head in enumerate(HEADS)
                }
            )
        scores[stage] = row
    return scores, captured


def _earlier(winner, pins):
    anchor, _, signed, base, _, evidence, coefficients, history, rows = (
        reminders._signed_prior(pins)
    )
    learning = reminders.older._older_training(
        rows, history, coefficients[3], base, evidence, pins
    )
    fits, meta = _fit(learning, ("global_only", "local_only", winner))
    panels, chronology = vintages._base_vintages(
        rows, history, coefficients, base, evidence, signed, pins
    )
    ledger = risk._ledger(history, pd.Index(rows.horse_id.unique()))
    replay = {
        str(year): (panel, guard, risk._form(ledger, panel.rows))
        for year, (panel, guard) in panels.items()
    }
    replay["older_pooled"] = _combine([replay[str(y)] for y in vintages.EARLY])
    replay["middle_pooled"] = _combine([replay[str(y)] for y in vintages.MIDDLE])
    details, _ = _detail(replay, fits, meta, winner)
    return {
        "v4_release_sha": anchor["release_sha"],
        "train_years": list(vintages.TRAIN),
        "chronology": chronology,
        "results": details,
    }


@threadpool_limits.wrap(limits=1)
def run(output, stage1, older=False):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): common.file_sha(Path(f))
        for f in (__file__, risk.__file__, vintages.__file__)
    }
    diagnosis = reference._read(stage1, "report_sha", pins)
    anchor, evaluation, periods, receipts = risk._periods(pins)
    common.require(
        diagnosis["obstacle_release_sha"] == anchor["release_sha"]
        and diagnosis["same_day_odds_used"] is False
        and diagnosis["results"]["obstacle"]["saved"]["races"]
        == len(periods["morning"][0].sizes),
        "OBSTACLE_CONTEXT_DIAGNOSIS",
    )
    serving = reference.champion.serving
    activation = reference._read(
        serving.obstacle_form_activation_path(risk.ROOT), "active_sha", pins
    )
    active_date = serving.obstacle_release_for(
        risk.ROOT,
        date.fromisoformat(activation["effective_date"]),
        now=datetime.now(UTC),
    )
    common.require(
        active_date["release_sha"] == anchor["release_sha"],
        "OBSTACLE_CONTEXT_ACTIVE_V4",
    )
    protocol = common.seal(
        {
            "stage_1_diagnosis_sha": diagnosis["report_sha"],
            "v4_release_sha": anchor["release_sha"],
            "same_day_odds_used": False,
            "rules": SCALES,
            "shared_features": COLUMNS,
            "experience": CONTEXTS,
            "distance_boundary_m": DISTANCE_BOUNDARY,
            "ridge": RIDGE,
            "share": PROBABILITY_SHARE,
            "fit_years": list(risk.FIT),
            "selection_year": 2023,
            "selection": "Choose one hierarchy by worst relative change in three official losses compared with signed v4. Both fixed controls always retained.",
            "check_years": list(risk.CHECK),
            "formal_history_lag_days": LAG,
            "saved_input_receipts": receipts,
            "source_sha": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    fitted, meta = _fit([periods[str(y)] for y in risk.FIT], SCALES)
    selection_data, _ = _detail({"2023": periods["2023"]}, fitted, meta, None)
    scores_2023 = selection_data["2023"]["v4_comparisons"]

    def order(name):
        row = scores_2023[name]
        ratios = [row["delta"][m] / row["metrics"]["v4"][m] for m in METRICS]
        return max(ratios), sum(ratios), name

    chosen = min(("hierarchy_strong", "hierarchy_moderate"), key=order)
    controls = ("global_only", "local_only", chosen)
    frozen = {name: fitted[name] for name in controls}
    selection = common.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "selected": chosen,
            "2023_scores": scores_2023,
            "fit_support": meta,
            "fitted_rank_coefficients": {
                key: array.tolist() for key, array in frozen.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    stages = {
        name: periods[name]
        for name in (*map(str, risk.CHECK), "recent_pooled", "morning")
    }
    results, vectors = _detail(stages, frozen, meta, chosen)
    morning_path = store.write_parquet("morning-predictions.parquet", vectors)
    primary = (*map(str, risk.CHECK), "morning")
    gains = {
        name: [
            date
            for date in primary
            if max(results[date]["v4_comparisons"][name]["delta"].values()) < 0
        ]
        for name in controls
    }
    hierarchy_clears = all(name in gains[chosen] for name in primary)
    older_evidence = None
    if older:
        older_evidence = _earlier(chosen, pins)
        store.write_json(
            "older-diagnostic.json", common.seal(older_evidence, "report_sha")
        )
    report = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "anchor_evaluation_sha": evaluation["evaluation_sha"],
            "selection_sha": selection["selection_sha"],
            "registration_sha": protocol["registration_sha"],
            "same_day_odds_used": False,
            "saved_scope_exact_v4_and_odds_shock_invariant": True,
            "fit_support": meta,
            "selected": chosen,
            "three_head_improvements": gains,
            "hierarchy_passed_all": hierarchy_clears,
            "results": results,
            "morning_data_sha": common.file_sha(morning_path),
            "older_diagnostic": older_evidence is not None,
            "limits": [
                "Archived vintages preserve signed v4 or a chronological analogue.",
                "Six saved fields are a repeated cohort and calendar-day uncertainty remains large.",
                "The common four-mass training loss is row-wise with race-balanced inference.",
                "All hierarchy and support parameters are fixed before holdout scores.",
            ],
            "source_sha": pins,
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)
    print("Hierarchy", chosen, "all-three by period", gains, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--older", action="store_true")
    args = parser.parse_args()
    run(args.output, args.stage1.resolve(), older=args.older)
