"""Refit a JRDB turf contender with multivariate opponent-set features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import stable_turf_v4_entropic_cycles as previous

v4, c, flat, study = previous.v4, previous.c, previous.flat, previous.old
KEYS, HEADS, LABELS = previous.KEYS, previous.HEADS, previous.LABELS
OUT = study.OUT.with_name("stable-goal-turf-rival-set-20261204-v1")
ARMS = ("own_form", "opponent_set")
PENALTY, MIX, BOUND = 0.018, 0.65, 0.60
WEIGHT = np.asarray((2.0, 1.5, 1.15, 0.80))
FIELDS = (
    "form_early_pos_frac_last",
    "form_first3f_frac_mean3",
    "form_last3f_frac_mean3",
    "form_finish_frac_mean3",
    "last5_finish_sd",
    "form_last_distance_gap",
    "form_surface_starts",
    "previous_days_ago",
    "distance",
)
ODDS_PROBE = {
    "jra_win_odds": 583.6,
    "jra_place_odds_low": 56.7,
    "jra_place_odds_high": 99.1,
    "odds10_win": 13.0,
    "odds10_place": 26.0,
    "win_odds": 254.1,
    "place_odds": 80.8,
}


def _num(rows, field):
    return rows[field].to_numpy(float, na_value=np.nan)


def _design(rows, panel, arm):
    inputs = np.column_stack([_num(rows, name) for name in FIELDS])
    transforms = np.asarray(
        (
            (0.5, 0.3),
            (0.5, 0.3),
            (0.5, 0.3),
            (0.5, 0.3),
            (0.25, 0.18),
            (300, 350),
            (6, 6),
            (38, 52),
            (1800, 650),
        )
    )
    z = (inputs - transforms[:, 0]) / transforms[:, 1]
    known = np.isfinite(z)
    x = np.tanh(np.where(known, z, 0))
    confidence = np.tanh(
        np.log(np.maximum(panel.p[:, 0] * panel.sizes[panel.races], 1e-12))
    )
    early, early_clock, late, consistency = (-x[:, i] for i in (0, 1, 2, 3))
    forecast = np.column_stack(
        (x, known, confidence, confidence * late, confidence * early, early * late)
    )
    if arm == "own_form":
        return forecast

    # Match each runner to the actual opponents around its plausible pace and
    # ability. These smooth opponent weights and their cross-trait averages
    # distinguish different competitive fields with the same average speed.
    opponent = np.empty((len(rows), 16))
    for size, indices in panel.rows_by_size.items():
        no_self = ~np.eye(size, dtype=bool)[None, :, :]
        self_early, self_late = early[indices], late[indices]
        self_conf = confidence[indices]
        k = known[indices]

        def pool(w, values):
            w = np.where(no_self, w, 0.0)
            return np.einsum("bik,bk->bi", w, values) / (0.75 + w.sum(axis=2))

        speed_gap = self_early[:, :, None] - self_early[:, None, :]
        ability_gap = self_conf[:, :, None] - self_conf[:, None, :]
        close = np.exp(-(2.1 * speed_gap**2 + 2.5 * ability_gap**2))
        faster = np.exp(-1.2 * ability_gap**2) * (1 + np.tanh(-3 * speed_gap)) / 2
        established = np.exp(-2 * ability_gap**2)
        close = close * (k[:, :, None, 0] & k[:, None, :, 0])
        faster = faster * (k[:, :, None, 0] & k[:, None, :, 0])
        pressure = pool(faster, (1 + early_clock[indices]) * k[:, :, 1] / 2)
        closing = pool(established, self_late * k[:, :, 2])
        stamina = pool(close, consistency[indices] * k[:, :, 3])
        close_strength = pool(close, self_conf)
        tactical_gap = pool(faster, (self_early - self_late) * k[:, :, 2])
        clock_defined = pool(faster, k[:, :, 1])
        closing_variance = pool(established, self_late**2 * k[:, :, 2]) - closing**2
        pressure_reliable = pool(close, k[:, :, 0] & k[:, :, 1])
        opponent[indices] = np.stack(
            (
                pressure,
                closing,
                stamina,
                close_strength,
                tactical_gap,
                clock_defined,
                closing_variance,
                pressure_reliable,
                pressure * self_late,
                pressure * self_early,
                closing * self_early,
                tactical_gap * self_late,
                pressure * x[indices, 8],
                closing * x[indices, 8],
                close_strength * self_late,
                stamina * self_conf,
            ),
            axis=2,
        )
    return np.column_stack((forecast, opponent))


def _fit(features, observed, mass):
    offset = np.log(np.maximum(mass, 1e-14))
    labels = observed.argmax(axis=1)
    w = WEIGHT[labels] / WEIGHT[labels].sum()

    def objective(weights):
        param = weights.reshape(features.shape[1], 4)
        logits = offset + features @ param
        lognorm = logsumexp(logits, axis=1)
        error = (np.exp(logits - lognorm[:, None]) - observed) * w[:, None]
        loss = np.dot(w, lognorm - logits[np.arange(len(labels)), labels])
        gradient = features.T @ error + PENALTY * param
        return loss + 0.5 * PENALTY * np.dot(weights, weights), gradient.ravel()

    result = minimize(
        objective,
        np.zeros(features.shape[1] * 4),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 100, "gtol": 2e-7, "ftol": 2e-12},
    )
    c.require(result.success and np.isfinite(result.x).all(), "GOAL_TURF_SET_FIT")
    return result.x.reshape(features.shape[1], 4), int(result.nit)


def apply(rows, base, arm, weights):
    panel = v4.native.Field(rows, base)
    x = _design(rows, panel, arm)
    result = panel._balanced(np.clip(MIX * (x @ weights), -BOUND, BOUND))
    panel.check(result)
    return result


def _score(rows, probabilities):
    evaluator = study.Scores(rows)
    events = {name: evaluator.events(values) for name, values in probabilities.items()}
    return {
        f"{name}_vs_{base}": evaluator.compare(
            events[base], events[name], intervals=True
        )
        for base, name in (
            ("v4", "own_form"),
            ("v4", "opponent_set"),
            ("own_form", "opponent_set"),
        )
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    report, scored, warmup, source = previous._scope(pins)
    rows = flat._order(pd.concat((warmup, scored), ignore_index=True))
    c.require(
        set(FIELDS) <= set(rows)
        and not set(FIELDS).intersection(ODDS_PROBE)
        and rows.race_id.nunique() == 8067
        and scored.race_id.nunique() == 5014,
        "GOAL_TURF_SET_CENSUS",
    )
    legal_label, legal = study._layout_labels(rows)
    base = rows[HEADS].to_numpy(float)
    panel = study.prior._panel(legal_label, base)
    scope = rows.race_date.ge(source["period"]["start"]).to_numpy()
    dates = rows.race_date.to_numpy()
    bounds = {
        name: (fit & legal & rows.source.ne("saved_morning_original"), target & scope)
        for name, (fit, target) in study.prior._periods(panel, study.YEARS).items()
        if (target & scope).any()
    }
    registration = c.seal(
        {
            "hypothesis": (
                "The same runner and v4 baseline react differently to comparable early-pace "
                "opponents and to likely closers. Learn smooth leave-one-out pooled rival "
                "traits, with versions that share identical own-form terms and likelihood."
            ),
            "v4_training_sha": report["report_sha"],
            "three_year_input_sha": source["report_sha"],
            "files": pins,
            "arms": list(ARMS),
            "input_fields": list(FIELDS),
            "algorithm": "L2-penalized 4-slot log likelihood with prior v4 log-mass offset and race-wise balancing",
            "penalty": PENALTY,
            "max_logit_move": BOUND,
            "fit_move_share": MIX,
            "likelihood_position_weights": WEIGHT.tolist(),
            "folds": {
                name: {
                    "fit_through": str(dates[learn].max()),
                    "test_from": str(dates[test].min()),
                    "test_through": str(dates[test].max()),
                }
                for name, (learn, test) in bounds.items()
            },
            "selection": "No post-score variant selection. All settled archival targets previously evaluated.",
            "jra_target_odds_features": False,
            "saved_morning_input": "Previously used signed 09:00 snapshots, not used to fit the contender.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    predicts, findings = {"v4": base[scope]}, {}
    models, mutation = {}, {}
    for arm in ARMS:
        x = _design(rows, panel, arm)
        values = np.full_like(base, np.nan)
        models[arm] = {}
        for stamp, (learn, test) in bounds.items():
            weights, iterations = _fit(
                x[learn], panel.outcomes[learn], panel.mass[learn]
            )
            test_rows = rows.loc[test].reset_index(drop=True)
            values[test] = apply(test_rows, base[test], arm, weights)
            models[arm][stamp] = {
                "weights": weights.tolist(),
                "training_rows": int(learn.sum()),
                "test_rows": int(test.sum()),
                "iterations": iterations,
            }
            print(arm, stamp, int(learn.sum()), int(test.sum()), iterations, flush=True)
            genuine = test & rows.source.eq("saved_morning_original")
            if genuine.any():
                check = rows.loc[genuine].reset_index(drop=True)
                original = apply(check, base[genuine], arm, weights)
                altered = apply(check.assign(**ODDS_PROBE), base[genuine], arm, weights)
                np.testing.assert_array_equal(original, altered)
                np.testing.assert_allclose(values[genuine], original, rtol=0, atol=2e-12)
                mutation[arm] = int(check.race_id.nunique())
        c.require(np.isfinite(values[scope]).all(), "GOAL_TURF_SET_MISSING_TARGET")
        predicts[arm] = values[scope]
    weights_path = store.write_json("weights.json", models)
    result_rows = rows.loc[scope, [*KEYS, *LABELS, "source"]].reset_index(drop=True)
    for name, raw in predicts.items():
        result_rows = result_rows.assign(
            **{f"{name}_{head}": raw[:, index] for index, head in enumerate(HEADS)}
        )
    for name, mask in {
        "overall": np.ones(len(result_rows), dtype=bool),
        "reused_archive": result_rows.source.ne("saved_morning_original").to_numpy(),
        "reused_original_morning": result_rows.source.eq(
            "saved_morning_original"
        ).to_numpy(),
        **{stamp: test[scope] for stamp, (_, test) in bounds.items()},
    }.items():
        findings[name] = _score(
            result_rows.loc[mask], {arm: value[mask] for arm, value in predicts.items()}
        )
    tape = store.write_parquet("raw-predictions.parquet", result_rows)
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "scores": findings,
                "raw_model": "v4 research, half-year vintage predictions",
                "real_refits": sum(map(len, models.values())),
                "per_arm_price_mutation_races": mutation,
                "files": {p.name: c.file_sha(p) for p in (weights_path, tape)},
                "all_evaluation_dates_previously_used": True,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
