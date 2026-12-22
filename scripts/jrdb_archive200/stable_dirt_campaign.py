"""Run 100 forward-trained probability experiments, then score the locked chain once."""

from copy import copy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_campaign_inputs as inputs

c, flat, train, adopted = inputs.c, inputs.flat, inputs.train, inputs.adopted
OUT = inputs.OUT.with_name("stable-dirt-100-campaign-20261203-v1")
HEADS = flat.HEADS
SCREEN = ("2024", "2025")
CHECK = ("2023", "2026")
STRENGTHS = (0.35, 0.70, 1.0)
MODES = ("ordering", "separate_slots", "field_interactions", "recency", "paid_boundary")
METRICS = ("winner_nll", "top2_brier", "place_brier")
GROUPS = {
    "abilities_and_dominance": ("idm", "relative_idm_gap", "relative_idm_rank"),
    "race_clock": (
        "form_time_gap_km_last",
        "form_time_gap_km_mean3",
        "relative_last_clock_rank",
    ),
    "late_acceleration": (
        "form_last3f_frac_last",
        "form_last3f_frac_mean3",
        "relative_late_rank",
    ),
    "early_speed": (
        "form_first3f_frac_last",
        "form_first3f_frac_mean3",
        "early_position_vs_field",
    ),
    "position_change": (
        "form_finish_gain_frac_last",
        "form_finish_gain_frac_mean3",
        "finish_gain_vs_field",
    ),
    "recent_result_distribution": (
        "previous_finish_order",
        "previous_top3_rate_last3_observed",
        "form_finish_frac_mean3",
    ),
    "pace_against_field": (
        "late_advantage_under_pressure",
        "early_late_balance",
        "late_speed_vs_field",
    ),
    "distance_fit": ("form_last_distance_gap", "form_finish_frac_last"),
    "surface_familiarity": (
        "form_surface_starts",
        "form_surface_top3_mean3",
        "form_last_same_surface",
    ),
    "layoff": ("previous_days_ago", "workout_rest_strength"),
    "training_freshness": (
        "cha_workout_days_ago",
        "workout_fresh_index",
        "workout_rank",
    ),
    "training_finish": (
        "cyb_finish_index",
        "workout_relative_finish",
        "cyb_workout_index",
    ),
    "lane_and_burden": ("frame", "carried_weight"),
    "age_and_experience": ("age", "form_surface_starts"),
    "clock_under_opposition": (
        "past_relative_clock_rank_300d",
        "past_field_clock_spread_300d",
        "relative_last_clock_rank",
    ),
    "history_availability": (
        "previous_days_ago",
        "form_surface_starts",
        "form_first3f_frac_last",
    ),
    "last_start_vs_typical": (
        "form_finish_frac_last",
        "form_finish_frac_mean3",
        "previous_top3_rate_last3_observed",
    ),
    "race_strength": ("relative_idm_spread", "idm_vs_field", "workout_relative_index"),
    "previous_slot_projections": (
        "form_early_pos_frac_last",
        "form_early_pos_frac_mean3",
        "form_finish_gain_frac_mean3",
    ),
    "historical_market_assessment": (
        "past_final_win_mean3",
        "past_final_place_mean3",
        "past_win_move_mean3",
    ),
}
PLAN = tuple((name, mode) for mode in MODES for name in GROUPS)


def _mass(values):
    return np.diff(
        np.column_stack((np.zeros(len(values)), values, np.ones(len(values)))), axis=1
    ).clip(min=0)


def _ranks(panel):
    features = {field for columns in GROUPS.values() for field in columns}
    parsed = {}
    for field in sorted(features):
        series = pd.to_numeric(panel.rows[field], errors="coerce")
        ranks = series.groupby(panel.races, sort=False).rank().to_numpy(float)
        observed = np.isfinite(ranks)
        size = np.add.reduceat(observed, panel.starts)[panel.races]
        parsed[field] = np.where(
            observed, (2 * ranks - size - 1) / np.maximum(size - 1, 1), 0
        )
        parsed[f"present_{field}"] = observed.astype(float)
    return parsed


def _design(panel, ranks, base, hypothesis, mode):
    fields = GROUPS[hypothesis]
    x = np.column_stack([ranks[k] for k in fields])
    if hypothesis == "history_availability":
        x = np.column_stack((x, *(ranks[f"present_{k}"] for k in fields)))
    if mode == "field_interactions":
        size = panel.sizes[panel.races]
        distance = pd.to_numeric(panel.rows.distance).to_numpy(float)
        density = np.tanh(np.log(np.maximum(base[:, 0] * size, 1e-9)))
        x = np.column_stack(
            (x, x * np.tanh((distance - 1500) / 500)[:, None], x * density[:, None])
        )
    if mode == "paid_boundary":
        diff = np.tanh(12 * (base[:, 2] - base[:, 1] - 0.10))
        x = np.column_stack((x, x * diff[:, None]))
    return x


def _fit(panel, base, x, learn, mode, cutoff):
    c.require(
        learn.any() and panel.rows.race_date[learn].max() <= cutoff,
        "DIRT_CAMPAIGN_FIT_BOUNDARY",
    )
    feature = x[learn]
    mass = _mass(base[learn])
    outcomes = panel.outcomes[learn]
    weight = np.ones(len(feature))
    if mode == "recency":
        age = (
            np.datetime64(cutoff)
            - panel.rows.race_date[learn].to_numpy(dtype="datetime64[D]")
        ).astype(float)
        weight = np.exp2(-age / 900)
    ridge = 0.035 * weight.sum()
    eye = ridge * np.eye(feature.shape[1])
    residual = outcomes - mass
    if mode == "ordering":
        utility = np.array([1.0, 0.62, 0.34, 0.0])
        curvature = mass @ utility**2 - (mass @ utility) ** 2
        value = (residual @ utility) * weight
        coefficients = np.linalg.solve(
            eye + feature.T @ (feature * (curvature * weight)[:, None]),
            feature.T @ value,
        )
        return coefficients[:, None] * utility[None, :]
    output = np.zeros((feature.shape[1], 4))
    for category in range(3):
        slot_weight = weight.copy()
        if mode == "paid_boundary" and category == 2:
            paid = np.zeros(len(base))
            _, _, _, _, eligible, target = panel.labels
            paid[eligible] = np.where(target == 2, 1, 0)
            slot_weight *= 0.2 + 0.8 * paid[learn]
        score = mass[:, category]
        grad = residual[:, category] * slot_weight
        hess = score * (1 - score) * slot_weight
        output[:, category] = np.linalg.solve(
            eye + feature.T @ (feature * hess[:, None]), feature.T @ grad
        )
    return output


def _predict(panel, base, design, coefficients):
    view = copy(panel)
    view.p = base
    view.mass = _mass(base)
    candidate = view._balanced(np.clip(design @ coefficients, -0.28, 0.28))
    view.check(candidate)
    return candidate


def _panels(frame, stages):
    panels = {}
    for key, window in stages.items():
        mask = frame.race_date.ge(key) & frame.race_date.lt(window["next_anchor"])
        if mask.any():
            panels[key] = flat.p.Panel(frame.loc[mask])
    return panels


def _estimate(panel, probability):
    _, winner, top2, place, paid, depth = panel.labels
    return np.array(
        (
            -np.log(probability[winner, 0].clip(min=1e-15)).mean(),
            np.mean((probability[:, 1] - top2) ** 2),
            np.mean((probability[paid, depth] - place) ** 2),
        )
    )


def _summary(panel, base, candidate):
    events = flat.comparison._vector_scores
    return flat.comparison._summary(
        {"fixed": (events(panel, base), events(panel, candidate), panel.days)},
        ["fixed"],
    )


def _forecasts(panel, baseline, features, sections, hypothesis, mode):
    design = _design(panel, features, baseline, hypothesis, mode)
    out = baseline.copy()
    fits = {}
    for anchor, section in sections.items():
        day, stop = section["anchor"], section["next_anchor"]
        cutoff = (date.fromisoformat(day) - timedelta(days=8)).isoformat()
        learn = panel.rows.race_date.le(cutoff).to_numpy()
        evaluate = panel.rows.race_date.ge(day) & panel.rows.race_date.lt(stop)
        c.require(evaluate.any() and learn.any(), "DIRT_CAMPAIGN_FOLD_COVERAGE")
        coefficients = _fit(panel, baseline, design, learn, mode, cutoff)
        out[evaluate] = _predict(
            section["panel"], baseline[evaluate], design[evaluate], coefficients
        )
        fits[anchor] = {
            "cutoff": cutoff,
            "learn_through": panel.rows.race_date[learn].max(),
            "coefficients": coefficients.tolist(),
        }
    return out, fits


def _wire(store, frame, years):
    windows = {
        rule["anchor"]: rule
        for y in years
        for m in (1, 7)
        if (rule := train.period(date(int(y), m, 1), train.policy()))
    }
    sections = _panels(frame, windows)
    return {k: {**rule, "panel": sections[k]} for k, rule in windows.items()}


def _rounds(store, draft, source):
    panel = flat.p.Panel(draft)
    features = _ranks(panel)
    sections = _wire(store, panel.rows, inputs.DEVELOPMENT)
    selectors = {
        y: panel.rows.race_date.str.startswith(y).to_numpy() for y in (*SCREEN, *CHECK)
    }
    books = {y: flat.p.Panel(panel.rows.loc[mask]) for y, mask in selectors.items()}
    state, current, decisions, chain = (
        source["registration_sha"],
        panel.p.copy(),
        [],
        [],
    )
    for number, trial in enumerate(PLAN, 1):
        folder = f"round-{number:03}"
        f = store.path(f"{folder}/report.json")
        if f.is_file():
            result = c.sealed(c.read(f), "round_sha")
            c.require(
                result["baseline_sha"] == state and result["recipe"] == list(trial),
                "DIRT_CAMPAIGN_RESUME_CHAIN",
            )
        else:
            hypothesis, mode = trial
            estimate, fits = _forecasts(
                panel, current, features, sections, hypothesis, mode
            )

            def losses(values, period):
                return _estimate(books[period], values[selectors[period]])

            controls = {y: losses(current, y) for y in books}
            arms, passing = {}, []
            for strength in STRENGTHS:
                changed = current + strength * (estimate - current)
                loss = {y: losses(changed, y) - controls[y] for y in SCREEN}
                arms[str(strength)] = {y: d.tolist() for y, d in loss.items()}
                if all((v < 0).all() for v in loss.values()):
                    relative = sum(
                        float(np.mean(loss[y] / controls[y])) for y in SCREEN
                    )
                    passing.append((relative, strength))
            elected = min(passing)[1] if passing else None
            verification = {}
            accepted = None
            if elected is not None:
                candidate = current + elected * (estimate - current)
                verification = {
                    y: (losses(candidate, y) - controls[y]).tolist() for y in CHECK
                }
                if all(max(value) < 0 for value in verification.values()):
                    accepted = elected
            sha = None
            if accepted is not None:
                tape = panel.rows[flat.KEYS].assign(
                    **dict(zip(HEADS, candidate.T, strict=True))
                )
                sha = c.file_sha(
                    store.write_parquet(f"{folder}/working-parent.parquet", tape)
                )
            result = c.seal(
                {
                    "round": number,
                    "recipe": trial,
                    "baseline_sha": state,
                    "development": arms,
                    "nominated_strength": elected,
                    "confirmation": verification,
                    "accepted_strength": accepted,
                    "working_parent_sha": sha,
                    "fits": fits,
                },
                "round_sha",
            )
            store.write_json(f"{folder}/report.json", result)
        if result["accepted_strength"] is not None:
            accepted_tape = flat._checked_file(
                store.path(f"{folder}/working-parent.parquet"),
                result["working_parent_sha"],
                {},
            )
            current = flat._join(
                panel.rows[flat.KEYS], pd.read_parquet(accepted_tape), HEADS
            )[HEADS].to_numpy(float)
            panel.check(current)
            state = result["round_sha"]
            chain.append(result)
        decisions.append(result["round_sha"])
        print("dirt round", number, *trial, result["accepted_strength"], flush=True)
    locked = c.seal(
        {
            "registration_sha": source["registration_sha"],
            "rounds": decisions,
            "working_parents": [r["round"] for r in chain],
            "locked_parent_sha": state,
        },
        "lock_sha",
    )
    store.write_json("locked.json", locked)
    return chain, locked


def _final_layer(history, reserve, morning, archived, fresh, saved, recipe):
    hypothesis, mode = recipe["recipe"]
    strength = recipe["accepted_strength"]
    hx = _design(history, archived, history.p, hypothesis, mode)
    rx = _design(reserve, fresh, fresh["probability"], hypothesis, mode)
    tx = _design(morning, saved, saved["probability"], hypothesis, mode)
    for year in inputs.RESERVE:
        for month in (1, 7):
            window = train.period(date(int(year), month, 1), train.policy())
            role = reserve.rows.race_date.ge(
                window["anchor"]
            ) & reserve.rows.race_date.lt(window["next_anchor"])
            checkpoint = _fit(
                history,
                history.p,
                hx,
                history.rows.race_date.le(window["results_through"]).to_numpy(),
                mode,
                window["results_through"],
            )
            partition = flat.p.Panel(reserve.rows.loc[role])
            base = fresh["probability"][role]
            fresh["probability"][role] = base + strength * (
                _predict(partition, base, rx[role], checkpoint) - base
            )
    weights = np.asarray(recipe["fits"]["2026-07-01"]["coefficients"])
    base = saved["probability"]
    saved["probability"] = base + strength * (
        _predict(morning, base, tx, weights) - base
    )


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, inputs.__file__, train.__file__, adopted.__file__)
    }
    card = flat.production._doc(inputs.OUT / "report.json", "report_sha", pins)
    origin = flat.production._doc(
        inputs.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        card["registration_sha"] == origin["registration_sha"]
        and card["actual_same_day_odds_in_predictors"] is False
        and len(set(PLAN)) == 100,
        "DIRT_CAMPAIGN_INPUT_BINDING",
    )

    def load(role):
        filename = f"{role}.parquet"
        return flat.production._table(
            inputs.OUT / filename, card["predictions_sha"][filename], {}
        )

    source = c.seal(
        {
            "input_sha": pins,
            "starting_train_bundle": origin["foundation_report_sha"],
            "input_report": card["report_sha"],
            "rounds": PLAN,
            "hypotheses": GROUPS,
            "strengths": STRENGTHS,
            "nomination": SCREEN,
            "working_parent_confirmation": CHECK,
            "market_win_place_at_target": False,
            "quarantine": [*inputs.RESERVE, "saved_morning"],
        },
        "registration_sha",
    )
    store.write_json("registration.json", source)
    warm, dev = load("warmup"), load("development")
    chain, locked = _rounds(store, pd.concat((warm, dev), ignore_index=True), source)
    past, reserve, morning = (
        flat.p.Panel(table) for table in (warm, load("reserve"), load("morning"))
    )
    cached, fresh, saved = map(_ranks, (past, reserve, morning))
    fresh["probability"], saved["probability"] = reserve.p.copy(), morning.p.copy()
    for recipe in chain:
        _final_layer(past, reserve, morning, cached, fresh, saved, recipe)
    # Original morning fields are the only snapshot evidence; actual target prices are absent.
    mutated = flat.p.Panel(
        morning.rows.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
    )
    altered = _ranks(mutated)
    altered["probability"] = morning.p.copy()
    mirrored = {**fresh, "probability": reserve.p.copy()}
    for recipe in chain:
        _final_layer(past, reserve, mutated, cached, mirrored, altered, recipe)
    np.testing.assert_array_equal(saved["probability"], altered["probability"])
    panels = {
        "morning": (morning, saved["probability"]),
        "reserve_pooled": (reserve, fresh["probability"]),
    }
    for year in inputs.RESERVE:
        keep = reserve.rows.race_date.str.startswith(year).to_numpy()
        panels[year] = flat.p.Panel(reserve.rows.loc[keep]), fresh["probability"][keep]
    report, files = {}, {}
    for role, (panel, prediction) in panels.items():
        panel.check(prediction)
        report[role] = _summary(panel, panel.p, prediction)
        if role in ("morning", "reserve_pooled"):
            frame = panel.rows[flat.KEYS].assign(
                **dict(zip(HEADS, prediction.T, strict=True))
            )
            path = store.write_parquet(f"final/{role}.parquet", frame)
            files[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": source["registration_sha"],
                "lock_sha": locked["lock_sha"],
                "rounds_complete": len(locked["rounds"]),
                "working_parents": locked["working_parents"],
                "final_confirmation": report,
                "files": files,
                "training_adoption_eligible": bool(chain)
                and all(row["all_three_improved"] for row in report.values()),
                "same_day_odds_perturbation_invariant": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
