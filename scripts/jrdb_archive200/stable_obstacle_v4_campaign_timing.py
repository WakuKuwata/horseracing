"""Test habitual JRDB racing campaigns against the signed obstacle v4."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_field_rematches as rematches
from . import stable_obstacle_v4_risk_transfer as risk

reference, ref, v1, common, study = (
    risk.reference,
    risk.ref,
    risk.v1,
    risk.common,
    risk.study,
)
KEYS, HEADS, METRICS, LAG = risk.KEYS, risk.HEADS, risk.METRICS, risk.LAG
FAMILIES = (
    "personal_interval",
    "interval_response",
    "active_campaign",
    "break_recovery",
    "first_hurdle_preparation",
    "flat_conditioning",
    "cross_surface_alternation",
    "distance_preparation",
    "field_campaign",
    "combined",
)
GATES = ("all", "jump_campaign", "flat_preparation", "mixed_experience")
PENALTIES = (0.04, 0.16, 0.5)
SHARES = (0.15, 0.35, 0.65)
FEATURE_COLUMNS = {
    "relative_gap": 0,
    "current_gap": 1,
    "gap_deviation": 2,
    "gap_rank": 3,
    "conditioned_rank": 4,
    "conditioned_finish": 5,
    "conditioned_support": 6,
    "campaign_position": 7,
    "previous_campaign_position": 8,
    "campaign_rank": 9,
    "campaign_load": 10,
    "return_rank": 11,
    "return_finish": 12,
    "layoff": 13,
    "flat_recent_rank": 14,
    "flat_position_trend": 15,
    "flat_campaign_load": 16,
    "flat_since_hurdle": 17,
    "flat_prepared_rank": 18,
    "flat_prepared_finish": 19,
    "surface_switches": 20,
    "last_was_flat": 21,
    "flat_distance_up": 22,
    "flat_distance_top": 23,
    "route_prepared_rank": 24,
    "debut": 25,
    "jump_count": 26,
    "flat_gap": 27,
}


def _smoothed(values, weights):
    return float(np.dot(values, weights) / (weights.sum() + 2))


def _campaign(day, previous):
    if not len(previous) or day - previous[-1] > 90:
        return 0
    boundary = np.flatnonzero(np.diff(previous) > 90)
    return len(previous) - (boundary[-1] + 1 if len(boundary) else 0)


def _features(history, targets):
    h = (
        history.loc[history.horse_id.isin(targets.horse_id.unique())]
        .sort_values(["race_date", "race_id", "horse_number"], kind="stable")
        .reset_index(drop=True)
    )
    groups = h.groupby("horse_id", sort=False).indices
    days = study._stamps(h.race_date)
    track = h.track_code.to_numpy(int)
    order = h.finish_order.to_numpy(float)
    finished = h.result_status.eq("finished").to_numpy(bool) & np.isfinite(order)
    size = h.field_size.to_numpy(float)
    rank = np.where(finished, 1 - (order - 1) / np.maximum(size - 1, 1), 0)
    distance = h.distance.to_numpy(float)
    values = np.zeros((len(targets), len(FEATURE_COLUMNS)))
    for i, (horse, day, target_distance) in enumerate(
        zip(
            targets.horse_id,
            study._stamps(targets.race_date),
            targets.distance,
            strict=True,
        )
    ):
        available = groups.get(horse)
        if available is None:
            values[i, FEATURE_COLUMNS["debut"]] = 1
            continue
        prior = available[: np.searchsorted(days[available], day - LAG, side="right")]
        jump = prior[track[prior] == 3][-18:]
        flat = prior[track[prior] != 3][-18:]
        jump_dates = days[jump]
        jump_count, flat_count = len(jump), len(flat)
        values[i, 25:27] = (jump_count == 0, np.log1p(jump_count))
        if flat_count:
            latest = flat[-1]
            age = day - days[latest]
            recency = np.exp2((days[flat] - day) / 90)
            values[i, 14:17] = (
                _smoothed(rank[flat] - 0.45, recency),
                (rank[flat[-2:]].mean() - rank[flat[:-2]].mean())
                if flat_count > 2
                else 0,
                np.log1p(np.count_nonzero(day - days[flat] < 120)),
            )
            weights = recency * np.clip((distance[flat] - 1500) / 1000, 0, 1.5)
            values[i, 22:24] = (
                _smoothed(rank[flat] - 0.45, weights),
                np.clip((distance[latest] - 1800) / 1000, -1, 1),
            )
            values[i, 27] = np.log1p(age) / 6
        if not jump_count:
            continue
        gaps = np.diff(jump_dates)
        age = int(day - jump_dates[-1])
        values[i, 1] = np.log1p(age) / 6
        values[i, 7:11] = (
            np.log1p(_campaign(day, jump_dates)),
            np.log1p(_campaign(jump_dates[-1], jump_dates[:-1])),
            _smoothed(rank[jump] - 0.45, np.exp2((jump_dates - day) / 75)),
            np.log1p(np.count_nonzero(day - jump_dates < 180)),
        )
        values[i, 13] = np.clip((np.log1p(age) - np.log1p(90)) / 2, 0, 1.5)
        post_jump = int(np.count_nonzero(days[flat] > jump_dates[-1]))
        recent = prior[-8:]
        values[i, 17] = np.log1p(post_jump)
        values[i, 20:22] = (
            np.count_nonzero(np.diff(track[recent] == 3)) / max(1, len(recent) - 1),
            track[prior[-1]] != 3,
        )
        if jump_count < 2:
            continue
        dates = jump_dates[1:]
        gap_scale = np.log1p(gaps)
        median = np.median(gap_scale)
        individual_gap = np.clip(np.log1p(age) - median, -2.5, 2.5)
        response = np.clip(rank[jump[1:]] - rank[jump[:-1]], -1, 1)
        weights = np.exp2((dates - day) / 500)
        similar = weights * np.exp(-np.abs(gap_scale - np.log1p(age)) / 0.45)
        centered = rank[jump[1:]] - np.average(rank[jump[:-1]], weights=weights)
        values[i, [0, 2, 3, 4, 5, 6]] = (
            individual_gap,
            min(2, np.median(np.abs(gap_scale - median))),
            np.count_nonzero(gaps < age) / len(gaps) - 0.5,
            _smoothed(centered, similar),
            _smoothed(finished[jump[1:]] - 0.88, similar),
            np.log1p(similar.sum()),
        )
        past_break = weights * (gaps > 90)
        values[i, 11:13] = (
            _smoothed(response, past_break),
            _smoothed(finished[jump[1:]] - 0.88, past_break),
        )
        daily_flat = days[flat]
        flat_between = np.searchsorted(
            daily_flat, dates, side="left"
        ) > np.searchsorted(daily_flat, jump_dates[:-1], side="right")
        prep_weights = weights * (flat_between == bool(post_jump))
        values[i, 18:20] = (
            _smoothed(response, prep_weights),
            _smoothed(finished[jump[1:]] - 0.88, prep_weights),
        )
        route_weights = similar * np.exp(
            -np.abs(distance[jump[1:]] - target_distance) / 350
        )
        values[i, 24] = _smoothed(centered, route_weights)
    common.require(np.isfinite(values).all(), "OBSTACLE_CAMPAIGN_NONFINITE")
    return pd.DataFrame(values, columns=FEATURE_COLUMNS)


def _composition(panel, x):
    def columns(*names):
        return x[list(names)].to_numpy(float)

    def race_average(values):
        return (np.add.reduceat(values, panel.starts) / panel.sizes)[panel.races]

    strength = np.log(np.maximum(panel.p[:, 0] * panel.sizes[panel.races], 1e-9)).clip(
        -2.5, 2.5
    )
    debut = x.debut.to_numpy()
    experience = x.jump_count.to_numpy()
    campaign = x.campaign_position.to_numpy()
    layoff = x.layoff.to_numpy()
    flat_prep = x.flat_since_hurdle.to_numpy()
    flat_ready = (flat_prep > 0) | ((debut > 0) & (x.flat_campaign_load.to_numpy() > 0))
    active = (campaign > 0) & (debut == 0)
    active_fraction = race_average(active)
    debut_fraction = race_average(debut)
    groups = {
        "personal_interval": np.column_stack(
            (
                columns("relative_gap", "gap_deviation", "gap_rank"),
                x.relative_gap * strength,
                x.gap_deviation * x.gap_rank,
            )
        ),
        "interval_response": np.column_stack(
            (
                columns(
                    "conditioned_rank", "conditioned_finish", "conditioned_support"
                ),
                x.conditioned_rank * strength,
                x.route_prepared_rank * x.relative_gap,
            )
        ),
        "active_campaign": np.column_stack(
            (
                columns(
                    "campaign_position",
                    "previous_campaign_position",
                    "campaign_rank",
                    "campaign_load",
                ),
                x.campaign_position * x.campaign_rank,
                (campaign > 0) * strength,
            )
        ),
        "break_recovery": np.column_stack(
            (
                columns("layoff", "return_rank", "return_finish") * layoff[:, None],
                layoff * strength,
                (x.relative_gap > 0) * x.conditioned_finish,
            )
        ),
        "first_hurdle_preparation": columns(
            "flat_recent_rank",
            "flat_position_trend",
            "flat_campaign_load",
            "flat_distance_up",
            "flat_distance_top",
            "flat_gap",
        )
        * debut[:, None],
        "flat_conditioning": np.column_stack(
            (
                columns(
                    "flat_since_hurdle", "flat_prepared_rank", "flat_prepared_finish"
                ),
                x.flat_recent_rank * flat_prep,
                x.flat_prepared_rank * layoff,
            )
        ),
        "cross_surface_alternation": np.column_stack(
            (
                columns("surface_switches", "last_was_flat"),
                x.surface_switches * x.flat_prepared_finish,
                x.surface_switches * experience,
                x.last_was_flat * strength,
            )
        ),
        "distance_preparation": np.column_stack(
            (
                columns("route_prepared_rank", "flat_distance_up"),
                x.route_prepared_rank * campaign,
                x.flat_distance_top * debut,
                x.flat_distance_up * flat_prep,
            )
        ),
        "field_campaign": np.column_stack(
            (
                x.relative_gap * active_fraction,
                campaign * active_fraction,
                x.flat_recent_rank * debut * debut_fraction,
                x.layoff * active_fraction,
                strength * (active_fraction - debut_fraction),
            )
        ),
    }
    groups["combined"] = np.column_stack(list(groups.values()))
    gates = {
        "all": np.ones(len(x), bool),
        "jump_campaign": active_fraction >= 0.4,
        "flat_preparation": race_average(flat_ready) >= 0.35,
        "mixed_experience": (debut_fraction >= 0.2) & (debut_fraction <= 0.65),
    }
    return {
        name: ref.adjustment._scale(value, panel) for name, value in groups.items()
    }, gates


def _evaluate(panel, guard, featured, fitted, rules):
    outs = []
    for ruleid, prediction, applied in risk._predictions(
        panel, guard, featured, fitted, rules
    ):
        rule = next(item for item in rules if common.digest(item) == ruleid)
        metrics = reference._new_score(panel, rule, prediction, panel.rows)
        metrics["races_adjusted"] = int(applied[panel.starts].sum())
        metrics["win_brier_delta"] = float(
            np.mean(
                np.square(prediction[:, 0] - panel.labels[1])
                - np.square(panel.p[:, 0] - panel.labels[1])
            )
        )
        outs.append((ruleid, prediction, applied, metrics))
    return outs


def _features_for_original_morning(panel, history, dataset, original):
    pieces = []
    for stamp, rows in panel.rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(dataset["morning_form"][stamp]["cutoff"])
        members = v1.inputs._recent_members(
            risk.ROOT, day - timedelta(days=LAG), cutoff
        )
        common.require(
            [v1.inputs.morning.reference(member) for member in members]
            == original[stamp],
            "OBSTACLE_CAMPAIGN_ORIGINAL_FORMAL_SED",
        )
        additions = [
            v1.inputs._history_frame(v1.inputs.sed_history(member))[
                study.HISTORY_COLUMNS
            ]
            for member in members
        ]
        source = pd.concat([history, *additions], ignore_index=True)
        features = _features(source, rows)
        too_late = source.race_date.gt((day - timedelta(days=LAG)).isoformat())
        mutated = source.assign(
            finish_order=source.finish_order.mask(too_late, 99),
            result_status=source.result_status.mask(too_late, "stopped"),
        )
        pd.testing.assert_frame_equal(
            features, _features(mutated, rows), check_exact=True
        )
        pieces.append(features)
    return pd.concat(pieces, ignore_index=True)


def _fit(periods, rules, history):
    panel = ref._panel(
        pd.concat([p.rows for p, *_ in periods], ignore_index=True),
        np.concatenate([p.p for p, *_ in periods]),
    )
    mask = np.concatenate([g for _, g, *_ in periods])
    features, _ = _composition(panel, _features(history, panel.rows))
    weights = mask / panel.sizes[panel.races]
    return {
        (family, penalty): ref.adjustment._fit(
            panel, features[family], weights, penalty
        )
        for family, penalty in sorted({(r["family"], r["penalty"]) for r in rules})
    }


def _export(panel, scored):
    values = {f"v4_{head}": panel.p[:, i] for i, head in enumerate(HEADS)}
    for key, pred, guard, _ in scored:
        values.update({f"{key[:12]}_{h}": pred[:, i] for i, h in enumerate(HEADS)})
        values[f"{key[:12]}_adjusted"] = guard
    return panel.rows[
        KEYS + ["win", "top2", "top3", "place", "place_training_eligible"]
    ].assign(**values)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m)): common.file_sha(Path(m))
        for m in (__file__, risk.__file__, reference.__file__, rematches.__file__)
    }
    anchor, evaluation, periods, original = risk._periods(pins)
    again, _, _, _, dataset, _, _ = reference._release(pins)
    history = pd.read_parquet(
        v1._manifest_file(ref.DATA, dataset, "history.parquet"),
        columns=study.HISTORY_COLUMNS,
    )
    common.require(again == anchor, "OBSTACLE_CAMPAIGN_RELEASE")
    rules = [
        dict(family=f, gate=g, penalty=p, share=s)
        for f, g, p, s in product(FAMILIES, GATES, PENALTIES, SHARES)
    ]
    registration = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "evaluation_sha": evaluation["evaluation_sha"],
            "fit_years": list(risk.FIT),
            "selection_year": 2023,
            "evaluation_years": list(risk.CHECK),
            "source_sha": pins,
            "same_day_odds_used": False,
            "formal_sed_original_morning": original,
            "history_lag_days": LAG,
            "rules": rules,
            "feature_columns": FEATURE_COLUMNS,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    fitted = _fit([periods[str(year)] for year in risk.FIT], rules, history)
    dev, guard, _ = periods["2023"]
    baseline = study._outcome(dev.rows, dev.p)
    development = {
        key: study._outcome(dev.rows, pred)
        for key, pred, _ in risk._predictions(
            dev, guard, _composition(dev, _features(history, dev.rows)), fitted, rules
        )
    }

    def priority(rule):
        key = common.digest(rule)
        relative = [
            development[key][metric] / baseline[metric] - 1 for metric in METRICS
        ]
        return max(relative), sum(relative), key

    fixed = [
        min((rule for rule in rules if rule["family"] == family), key=priority)
        for family in FAMILIES
    ]
    selection = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "chosen": fixed,
            "best_2023": common.digest(min(fixed, key=priority)),
            "development": development,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    result, exports = {}, {}
    checked = [*map(str, risk.CHECK), "morning"]
    for period in [*checked, "recent_pooled"]:
        panel, guard, _ = periods[period]
        data = (
            _features_for_original_morning(panel, history, dataset, original)
            if period == "morning"
            else _features(history, panel.rows)
        )
        if period == "morning":
            mixed = _composition(panel, data)
            shock = ref._panel(
                panel.rows.assign(win_odds=501.0, place_low=30.0, place_high=300.0),
                panel.p.copy(),
            )
            compare = _composition(shock, data)
            for section, other in zip(mixed, compare, strict=True):
                for key in section:
                    np.testing.assert_array_equal(section[key], other[key])
        scored = _evaluate(panel, guard, _composition(panel, data), fitted, fixed)
        result[period] = {key: score for key, _, _, score in scored}
        if period in ("morning", "recent_pooled"):
            exports[period] = common.file_sha(
                store.write_parquet(
                    f"{period}-predictions.parquet", _export(panel, scored)
                )
            )
    passed = [
        key
        for key in result["morning"]
        if all(
            result[period][key]["races_adjusted"] > 0
            and max(result[period][key]["delta"].values()) < 0
            for period in checked
        )
    ]
    report = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "same_day_odds_used": False,
            "quote_mutation_invariant": True,
            "late_formal_results_mutation_invariant": True,
            "morning_v4_forecast_bit_exact": True,
            "archive_v4_metric_parity": True,
            "registration_sha": registration["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "screened": len(rules),
            "fixed": len(fixed),
            "selected": {common.digest(rule): rule for rule in fixed},
            "all_three_all_periods": passed,
            "results": result,
            "prediction_files": exports,
            "limitations": [
                "Six saved obstacle races were already used to validate the v4 benchmark.",
                "Archive years use signed v4 vintage backtest predictions.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)
    print("Simultaneous holdout improvement:", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
