"""Fit 100 new, race-constrained probability updates around the adopted turf v4."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_three_year_production_training as v4

c, flat, old, prior = v4.c, v4.flat, v4.study, v4.prior
KEYS, LABELS, HEADS = list(v4.KEYS), list(v4.LABELS), list(v4.HEADS)
OUT = old.OUT.with_name("stable-turf-v4-entropic-cycles-20261204-v1")
YEARS = old.YEARS
EPS = 1e-12
CAP = 0.22
OPTIONS = ((0.0010, 0.55), (0.0010, 1.0), (0.0080, 0.55), (0.0080, 1.0))
GROUPS = {
    "race_strength_and_starts": ("idm", "relative_idm_gap", "form_surface_starts"),
    "finishing_shape_change": (
        "last5_finish_trend",
        "form_finish_frac_last",
        "form_finish_frac_mean3",
    ),
    "early_clock_contrast": (
        "form_first3f_frac_last",
        "form_first3f_frac_mean3",
        "last5_clock_trend",
    ),
    "finishing_clock_contrast": (
        "form_last3f_frac_last",
        "form_last3f_frac_mean3",
        "form_time_gap_km_last",
    ),
    "repeat_distance_evidence": (
        "band_surface_count",
        "form_last_distance_gap",
        "band_surface_finish",
    ),
    "last_workout_and_inactivity": (
        "workout_fresh_index",
        "cyb_finish_index",
        "previous_days_ago",
    ),
    "change_in_expected_pace": (
        "early_pressure",
        "early_position_vs_field",
        "form_finish_gain_frac_last",
    ),
    "draw_inexperienced_weight": ("frame", "carried_weight", "age"),
    "returning_to_course": (
        "course_surface_finish",
        "course_surface_count",
        "form_last_same_surface",
    ),
    "rating_resilience": ("last5_finish_sd", "last5_clock_sd", "relative_late_rank"),
}
METHODS = {
    "common_first_second_third": ((0, 1, 2), "continuous", "equal"),
    "strong_fields_tail_contrast": ((0, 2), "underpowered", "equal"),
    "graded_evidence_by_field": ((1, 2), "field_size", "equal"),
    "rank_context_interactions": ((0, 2), "strength", "equal"),
    "uncertainty_fraction": ((0, 1, 2), "uncertainty", "equal"),
    "ranked_recent_measurements": ((0, 1, 2), "ordered", "decay"),
    "steady_win_and_paid": ((0, 2), "concentration", "stable"),
    "payout_boundary_by_history": ((1, 2), "disagreement", "paid"),
    "fatigue_and_missing_history": ((0, 2), "missing", "decay"),
    "field_pressure_tail": ((0, 1, 2), "pace", "paid"),
}
ROUNDS = tuple((group, method) for method in METHODS for group in GROUPS)
CARD = sorted(
    {name for family in GROUPS.values() for name in family}
    | {
        "field_size",
        "distance",
        "early_observed_share",
        "relative_idm_spread",
        "previous_days_ago",
        "form_surface_starts",
    }
)


def _scope(pins):
    read = flat.production._doc
    bundle = v4.train.OUTPUT / v4.FIRST / v4.policy()["id"]
    report = read(bundle / "report.json", "report_sha", pins)
    bound = read(bundle / "registration.json", "registration_sha", pins)
    old_cycle = read(old.OUT / "report.json", "report_sha", pins)
    old_chain = read(old.OUT / "locked-chain.json", "lock_sha", pins)
    previous_inputs = read(old.inputs.OUT / "report.json", "report_sha", pins)
    c.require(
        report["status"] == "training_recipe_adopted"
        and report["registration_sha"] == bound["registration_sha"]
        and bound["study_report_sha"] == old_cycle["report_sha"]
        and old_cycle["lock_sha"] == old_chain["lock_sha"]
        and old_cycle["covered_races"] == previous_inputs["matched"] == 5014
        and not previous_inputs["missing"],
        "TURF_ENTROPIC_ADOPTED_V4",
    )
    flat._checked_file(bundle / "layers.json", report["coefficients_sha"], pins)
    test = flat.production._table(
        old.OUT / "frozen-candidate.parquet", old_cycle["forecast_sha"], pins
    )
    head = [f"candidate_{h}" for h in HEADS]
    test = test.drop(columns=HEADS).rename(columns=dict(zip(head, HEADS, strict=True)))
    warm = flat.production._table(
        old.inputs.OUT / "training-warmup.parquet",
        previous_inputs["files"]["training-warmup.parquet"],
        pins,
    )
    last = old_chain["promoted_rounds"][-1]
    round_path = old.OUT / f"round-{last:03d}"
    adopted = read(round_path / "report.json", "report_sha", pins)
    vintage = flat.production._table(
        round_path / "adopted.parquet", adopted["forecast_sha"], pins
    )
    warm = flat._join(warm.drop(columns=HEADS), vintage, HEADS)
    np.testing.assert_array_equal(
        test[HEADS].to_numpy(float),
        flat._join(test[KEYS], vintage, HEADS)[HEADS].to_numpy(float),
    )
    c.require(not test.duplicated(KEYS).any(), "TURF_ENTROPIC_DUPLICATE_KEYS")
    return report, test, warm, previous_inputs


def _feature(cards, panel, group, method):
    modes, axis, _ = METHODS[method]
    values = np.column_stack([prior.old._num(cards, name) for name in GROUPS[group]])
    exists = np.isfinite(values)
    count = np.add.reduceat(exists, panel.starts, axis=0)[panel.races]
    avg = np.add.reduceat(np.where(exists, values, 0), panel.starts, axis=0)[
        panel.races
    ] / np.maximum(count, 1)
    centered = np.where(exists, values - avg, 0)
    sd = np.sqrt(
        np.add.reduceat(centered**2, panel.starts, axis=0)[panel.races]
        / np.maximum(count, 1)
    )
    x = np.tanh(centered / np.maximum(sd, 1e-9))
    strength = np.tanh(
        np.log(np.maximum(panel.p[:, 0] * panel.sizes[panel.races], 1e-9))
    )
    profile = panel.p[:, 2] - panel.p[:, 0]
    trip = np.tanh((prior.old._num(cards, "distance") - 1650) / 700)
    pressure = np.tanh(
        np.nan_to_num(prior.old._num(cards, "relative_idm_spread"), nan=0) / 5
    )
    history = prior.old._num(cards, "form_surface_starts")
    known = np.nan_to_num(history, nan=0).clip(0, 30) / 30
    rival_count = panel.sizes[panel.races]
    if axis == "underpowered":
        x = x * (0.5 - 0.5 * strength[:, None])
    elif axis == "field_size":
        x = np.column_stack((x, x * ((rival_count[:, None] - 11) / 8).clip(-1, 1)))
    elif axis == "strength":
        x = np.column_stack((x * strength[:, None], x * trip[:, None]))
    elif axis == "uncertainty":
        x = x * (1 - strength[:, None] ** 2)
    elif axis == "ordered":
        ranks = pd.DataFrame(values).groupby(panel.races, sort=False).rank().to_numpy()
        x = np.where(exists, (2 * ranks - count - 1) / np.maximum(count - 1, 1), 0)
    elif axis == "concentration":
        x = np.column_stack(
            (x * np.tanh((panel.p[:, 0] - 0.10) * 10)[:, None], x * pressure[:, None])
        )
    elif axis == "disagreement":
        x = np.column_stack(
            (x, x * np.tanh((profile - 0.14) * 8)[:, None] * (1 - known[:, None]))
        )
    elif axis == "missing":
        rest = np.nan_to_num(prior.old._num(cards, "previous_days_ago"), nan=35).clip(
            0, 500
        )
        fatigue = np.tanh((np.log1p(rest) - 3.6) / 1.5)
        x = np.column_stack(
            (x * fatigue[:, None], (exists.astype(float) - 0.5) * strength[:, None])
        )
    elif axis == "pace":
        visible = np.nan_to_num(prior.old._num(cards, "early_observed_share"), nan=0)
        x = np.column_stack(
            (x * visible[:, None], x * pressure[:, None] * strength[:, None])
        )
    contrasts = np.eye(4, dtype=float)[:, list(modes)]
    contrasts -= 0.25
    return np.einsum("nd,km->nkdm", x, contrasts).reshape(len(x), 4, -1)


def _linear_response(panel, shifts):
    """Implicit derivative of exact race-slot entropy projection at its reference."""
    derivative = np.empty((len(shifts), 3, shifts.shape[-1]))
    for size, index in panel.rows_by_size.items():
        mass = panel.mass[index].clip(0, 1)
        u = shifts[index]
        row_mean = (mass[..., None] * u).sum(axis=2)
        centered = u - row_mean[:, :, None]
        bias = (mass[..., None] * centered).sum(axis=1)
        transpose = mass.transpose(0, 2, 1)
        # The outside-slot multiplier fixes the arbitrary common log factor. An
        # infinitesimal diagonal is used only for structurally zero columns.
        margin = np.eye(4)[None] * mass.sum(axis=1)[:, :, None] - transpose @ mass
        gauges = np.linalg.solve(margin[:, :3, :3] + EPS * np.eye(3), -bias[:, :3])
        gauges = np.pad(gauges, ((0, 0), (0, 1), (0, 0)))
        balanced = centered + gauges[:, None] - (mass @ gauges)[:, :, None]
        derivative[index] = np.cumsum(mass[..., None] * balanced, axis=2)[:, :, :3]
    return derivative


def _moments(panel, response, mode):
    _, win, top2, paid, row, rank = panel.labels
    weight = np.ones(len(panel.p))
    if mode == "decay":
        day = panel.rows.race_date.to_numpy(dtype="datetime64[D]")
        weight = np.exp2(-((day.max() - day).astype(int)) / 540)
    p = panel.p[win, 0].clip(EPS)
    d = response[win, 0] / p[:, None]
    total = ((-np.log(p)) * weight[win]).sum()
    grad = -(d.T @ weight[win]) / total
    info = (d.T @ (weight[win, None] * d)) / total
    paid_priority = 2 if mode == "paid" else 1
    for probability, labels, design, use, prop in (
        (panel.p[:, 1], top2, response[:, 1], weight, 1),
        (panel.p[row, rank], paid, response[row, rank], weight[row], paid_priority),
    ):
        residual = probability - labels
        denominator = max((use * residual**2).sum(), EPS)
        grad += prop * 2 * design.T @ (use * residual) / denominator
        info += prop * 2 * (design.T @ (use[:, None] * design)) / denominator
    return grad / (2 + paid_priority), info / (2 + paid_priority)


def _fit(panel, response, method, penalty):
    _, _, mode = METHODS[method]
    grad, curvature = _moments(panel, response, mode)
    if mode == "stable":
        season = panel.rows.race_date.str[:4].to_numpy()
        smooth = [grad]
        for y in np.unique(season):
            at = season == y
            if at.sum() >= 1200:
                smooth.append(
                    _moments(flat.p.Panel(panel.rows.loc[at]), response[at], "equal")[0]
                )
        if len(smooth) > 1:
            trend = np.stack(smooth)
            stable = np.all(np.sign(trend) == np.sign(grad), axis=0)
            grad = np.where(
                stable, np.sign(grad) * np.median(np.abs(trend), axis=0), grad / 5
            )
    scale = penalty + EPS
    weight = np.linalg.solve(curvature + scale * np.eye(len(grad)), -grad)
    return weight * min(1.0, CAP / max(np.abs(weight).sum(), EPS))


def _make_candidates(p, x, method, folds, options=OPTIONS):
    output = {option: p.p.copy() for option in options}
    fits = {}
    derivative = _linear_response(p, x)
    for anchor, (learn, target) in folds.items():
        cutoff = (
            date.fromisoformat(anchor) - timedelta(days=prior.old.LAG)
        ).isoformat()
        before = flat.p.Panel(p.rows.loc[learn])
        evaluated = flat.p.Panel(p.rows.loc[target])
        c.require(
            str(before.days[-1]) <= cutoff < str(evaluated.days[0]),
            "TURF_ENTROPIC_CAUSAL_FOLD",
        )
        fitted = {
            penalty: _fit(before, derivative[learn], method, penalty)
            for penalty in dict.fromkeys(a for a, _ in options)
        }
        for option in options:
            penalty, portion = option
            reweight = portion * np.einsum("nkd,d->nk", x[target], fitted[penalty])
            output[option][target] = evaluated._balanced(reweight)
            evaluated.check(output[option][target])
        fits[anchor] = {
            "through": str(before.days[-1]),
            "weights": {str(a): w.tolist() for a, w in fitted.items()},
        }
    return output, fits


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, v4.__file__, old.__file__, prior.__file__)
    }
    active, test, prep, source = _scope(pins)
    data = flat._order(pd.concat((prep, test), ignore_index=True))
    c.require(set(CARD) <= set(data), "TURF_ENTROPIC_MISSING_ALLOWLIST")
    for column in CARD:
        c.require("odds" not in column, "TURF_ENTROPIC_CARD_CURRENT_MARKET")
    mask = data.race_date.ge(source["period"]["start"]).to_numpy()
    pd.testing.assert_frame_equal(
        data.loc[mask, KEYS].reset_index(drop=True), test[KEYS], check_dtype=False
    )
    layout, normal = old._layout_labels(data)
    panel = prior._panel(layout, data[HEADS].to_numpy(float))
    folds = {
        anchor: (learn & normal, predict)
        for anchor, (learn, predict) in prior._periods(panel, YEARS).items()
    }
    score = old.Scores(test)
    initial = score.events(panel.p[mask])
    active_score = initial
    q = c.seal(
        {
            "inputs": pins,
            "adopted_recipe": active["recipe"],
            "adopted_bundle_sha": active["report_sha"],
            "scope": source["period"],
            "races": int(test.race_id.nunique()),
            "groups": GROUPS,
            "modes": METHODS,
            "projection": "Joint entropy projection on exact race slot masses, derivative and first/second proper loss moments",
            "rounds": ROUNDS,
            "options": OPTIONS,
            "same_day_jra_odds_used": False,
            "decision": "2024 nomination, 2025 and Dec 2023 working admission, 2026 and saved originals never consulted for a next round",
        },
        "study_sha",
    )
    store.write_json("registration.json", q)
    altered = data.assign(**v4.train.hurdle.baseline.deployed.PRICE_MUTATION)
    previous = active["report_sha"]
    summaries, accepted = [], []
    for i, (group, method) in enumerate(ROUNDS, 1):
        round_store = ArtifactStore(store.root / f"round-{i:03d}")
        register = c.seal(
            {
                "round": i,
                "group": group,
                "method": method,
                "previous_round": previous,
                "study_sha": q["study_sha"],
                "reference_sha": prior._sha(panel.p),
            },
            "round_sha",
        )
        round_store.write_json("registration.json", register)
        if (round_store.root / "report.json").is_file():
            report = c.sealed(c.read(round_store.root / "report.json"), "report_sha")
            c.require(
                report["round_sha"] == register["round_sha"], "TURF_ENTROPIC_RESUME"
            )
            if report["working_adoption"]:
                persisted = round_store.read_parquet(
                    "adopted.parquet", expected_sha=report["forecast_sha"]
                )
                panel = prior._panel(layout, persisted[HEADS].to_numpy(float))
                active_score = score.events(panel.p[mask])
                accepted.append(i)
        else:
            x = _feature(data, panel, group, method)
            np.testing.assert_array_equal(x, _feature(altered, panel, group, method))
            available, fits = _make_candidates(panel, x, method, folds)
            measures = {
                option: score.events(revised[mask])
                for option, revised in available.items()
            }
            dev = {
                option: score.compare(active_score, event, score.years == "2024")
                for option, event in measures.items()
            }
            ranked = [a for a in dev if dev[a]["all_three"]]
            candidate = min(
                ranked,
                key=lambda a: (
                    sum(metric["relative"] for metric in dev[a]["metrics"].values()),
                    a,
                ),
                default=None,
            )
            selected = c.seal(
                {
                    "round_sha": register["round_sha"],
                    "nominee": candidate,
                    "development": {str(o): v for o, v in dev.items()},
                },
                "selection_sha",
            )
            round_store.write_json("selection.json", selected)
            retrospective = {
                option: {
                    year: score.compare(active_score, event, score.years == year)
                    for year in YEARS
                }
                for option, event in measures.items()
            }
            fitted, forecast = None, None
            if candidate and all(
                retrospective[candidate][yr]["all_three"] for yr in ("2023", "2025")
            ):
                panel = prior._panel(layout, available[candidate])
                active_score = measures[candidate]
                fitted = c.file_sha(
                    round_store.write_json(
                        "model.json", {"fits": fits, "working_option": list(candidate)}
                    )
                )
                forecast = c.file_sha(
                    round_store.write_parquet(
                        "adopted.parquet",
                        layout[KEYS].assign(**dict(zip(HEADS, panel.p.T, strict=True))),
                    )
                )
                accepted.append(i)
            else:
                candidate = None
            stored = {str(option): v for option, v in retrospective.items()}
            report = c.seal(
                {
                    "round_sha": register["round_sha"],
                    "selection_sha": selected["selection_sha"],
                    "working_adoption": candidate,
                    "complete_trial_scores": stored,
                    "model_sha": fitted,
                    "forecast_sha": forecast,
                    "trials": len(OPTIONS),
                    "updated_probability_sha": prior._sha(panel.p),
                },
                "report_sha",
            )
            round_store.write_json("report.json", report)
        previous = report["report_sha"]
        summaries.append(
            {
                "number": i,
                "report_sha": previous,
                "working_adoption": report["working_adoption"],
                "trials": report["trials"],
            }
        )
        if i % 10 == 0 or report["working_adoption"]:
            print(i, group, method, "working promotions", len(accepted), flush=True)
    locked = c.seal(
        {
            "study_sha": q["study_sha"],
            "rounds": summaries,
            "working_promotions": accepted,
            "probabilities_sha": prior._sha(panel.p),
        },
        "lock_sha",
    )
    store.write_json("locked-chain.json", locked)
    result = {
        year: score.compare(initial, active_score, score.years == year, intervals=True)
        for year in YEARS
    }
    result["all"] = score.compare(initial, active_score, intervals=True)
    original = test.source.eq("saved_morning_original").to_numpy()[score.starts]
    saved = score.compare(initial, active_score, original, intervals=True)
    tape = store.write_parquet(
        "frozen-candidate.parquet",
        test.assign(
            **{f"candidate_{h}": panel.p[mask, i] for i, h in enumerate(HEADS)}
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "lock_sha": locked["lock_sha"],
                "forecast_sha": c.file_sha(tape),
                "adopted_bundle_sha": active["report_sha"],
                "races": int(test.race_id.nunique()),
                "round_count": len(summaries),
                "options_tested": sum(a["trials"] for a in summaries),
                "working_promotions": accepted,
                "full_period": result,
                "real_saved_morning": saved,
                "training_candidate": bool(accepted)
                and all(v["all_three"] for v in result.values())
                and saved["all_three"],
                "same_day_odds_mutation_bitwise": True,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
