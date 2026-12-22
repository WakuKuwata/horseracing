"""Fit past-only conditional finishing stages around the registered turf blend."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import stable_turf_blend_production_training as adopted
from . import stable_turf_rival_meta_search as meta

c, flat = meta.c, meta.flat
KEYS, HEADS = meta.KEYS, meta.HEADS
OUT = flat.production.ROOT / "stable-turf-blend-conditional-heads-20261203-v1"
EPS = 1e-12
FOLDS = tuple(date(year, m, 1) for year in (2024, 2025, 2026) for m in (1, 7))
FAMILIES = {
    "conditional_temperature": ("conditional", 2, 0.018, 0),
    "conditional_consensus": ("conditional", 6, 0.018, 0),
    "conditional_context": ("conditional", 9, 0.045, 0),
    "balanced_consensus": ("balanced", 6, 0.014, 0),
    "balanced_paid_place": ("balanced", 6, 0.014, 2),
    "balanced_paid_context": ("balanced", 9, 0.038, 4),
}
SHARES = (0.25, 0.50)


def _read(path, field, pins):
    return flat.production._doc(path, field, pins)


def _load(pins):
    registration = _read(meta.OUT / "registration.json", "registration_sha", pins)
    report = _read(meta.OUT / "report.json", "report_sha", pins)
    selection = _read(meta.OUT / "selection.json", "selection_sha", pins)
    bundle = adopted.train.OUTPUT / "2026-07-01" / adopted.policy()["id"]
    active = _read(bundle / "report.json", "report_sha", pins)
    build = _read(bundle / "registration.json", "registration_sha", pins)
    replay = _read(bundle / "foundation-replay.json", "replay_sha", pins)
    c.require(
        registration["registration_sha"]
        == report["registration_sha"]
        == selection["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"]
        and report["report_sha"] == build["study_sha"]
        and active["registration_sha"] == build["registration_sha"]
        and replay["model_report_sha"] == active["report_sha"]
        and replay["fixed_blend_parity_bitwise"]
        and replay["saved_09_odds_mutation_bitwise"]
        and registration["same_day_jra_odds_in_input"] is False
        and build["same_day_jra_odds_in_predictors"] is False
        and "plain_25" in report["confirmed"],
        "TURF_CONDITIONAL_INPUT_LINK",
    )
    for name, sha in active["files"].items():
        flat._checked_file(bundle / name, sha, pins)
    tape = flat.production._table(
        meta.OUT / "components.parquet", report["source_prediction_sha"], pins
    )
    v16, reference = flat.production.load(pins)
    history, saved = reference["turf"]
    source = pd.concat(
        [history.loc[history.race_date.ge("2023-01-01")], saved], ignore_index=True
    )
    panel = flat.p.Panel(source)
    rows = flat._join(
        panel.rows[KEYS],
        tape,
        ["period", *[k for name in meta.STREAMS for k in meta._prefix(name)]],
    )
    streams = [rows[meta._prefix(name)].to_numpy(float) for name in meta.STREAMS]
    probability = adopted._compose(*streams[:2])
    panel.check(probability)
    for year in ("2024", "2025", "2026", "morning"):
        yes = rows.period.eq(year).to_numpy()
        data = flat.p.Panel(panel.rows.loc[yes])
        expected = (
            report["development"]
            if year in ("2024", "2025")
            else report["confirmation"]
        )["plain_25"][year]["vs_adopted_turf"]["candidate"]
        meta._score_replay(data, probability[yes], expected)
    return panel, rows.period.to_numpy(), probability, streams, active, v16


def _mass(probabilities):
    return np.diff(
        np.column_stack(
            (np.zeros(len(probabilities)), probabilities, np.ones(len(probabilities)))
        ),
        axis=1,
    )


def _inputs(panel, base, streams):
    mass = _mass(base)

    def log(x):
        return np.log(np.maximum(x, EPS))

    base_log = log(mass)
    hit = base_log - log(np.column_stack((np.ones(len(base)), 1 - base)))
    second = _mass(streams[0])
    third = _mass(streams[1])
    small = _mass(streams[2])
    ordinal = _mass(streams[3])
    entropy = -np.add.reduceat(base[:, 0] * log(base[:, 0]), panel.starts) / np.log(
        panel.sizes
    )
    relative_strength = log(base[:, 0] * panel.sizes[panel.races])
    relative_strength = relative_strength.clip(-4, 3)
    own_rank = np.column_stack(
        [
            pd.Series(base[:, k])
            .groupby(panel.races, sort=False)
            .rank(pct=True)
            .to_numpy()
            for k in range(3)
        ]
    )
    own_rank = np.column_stack((own_rank, 1 - own_rank[:, 2])) - 0.5

    def repeats(x):
        return np.broadcast_to(x[:, None], mass.shape)

    features = np.stack(
        (
            hit.clip(-7, 3),
            own_rank,
            (log(third) - log(second)).clip(-0.9, 0.9),
            (log(small) - base_log).clip(-1.2, 1.2),
            (log(ordinal) - base_log).clip(-1.2, 1.2),
            repeats(relative_strength),
            repeats(relative_strength * (entropy[panel.races] - 0.85)),
            repeats(relative_strength * (panel.sizes[panel.races] - 13) / 5),
            repeats(abs(relative_strength)),
        ),
        axis=2,
    )
    return mass, hit, features


def _conditional_fit(panel, base, features, count, penalty):
    outputs = []
    for stage in range(3):
        risk = (
            np.ones(len(base), dtype=bool)
            if not stage
            else panel.outcomes[:, :stage].sum(axis=1) == 0
        )
        truth = panel.outcomes[:, stage]
        eligible = np.add.reduceat(truth, panel.starts) == 1
        y = truth * eligible[panel.races]
        z0 = np.where(risk, base[:, stage], -1e25)
        active = eligible[panel.races]
        x = np.ascontiguousarray(features[:, stage, :count])

        def objective(coef):
            z = z0 + x @ coef
            z -= np.maximum.reduceat(z, panel.starts)[panel.races]
            normal = np.add.reduceat(np.exp(z), panel.starts)
            p = np.exp(z) / normal[panel.races]
            nll = -np.sum(y * (z - np.log(normal[panel.races]))) / eligible.sum()
            g = x.T @ (p * active - y) / eligible.sum()
            return nll + 0.5 * penalty * (coef @ coef), g + penalty * coef

        test = minimize(
            objective,
            np.zeros(count),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-0.65, 0.65)] * count,
            options={"ftol": 1e-11},
        )
        c.require(
            test.success and np.isfinite(test.x).all(), "TURF_CONDITIONAL_STAGE_FIT"
        )
        outputs.append(test.x)
    return np.stack(outputs)


def _conditional_predict(panel, hit, x, coef):
    strength = hit[:, :3] + np.einsum("nkd,kd->nk", x[:, :3, : coef.shape[1]], coef)
    out = np.empty_like(hit[:, :3])
    for size, keys in panel.rows_by_size.items():
        p1, p2, p3 = softmax(strength[keys], axis=1).transpose(2, 0, 1)
        pair = p1[:, :, None] * p2[:, None, :] / np.maximum(1 - p2[:, :, None], EPS)
        pair[:, np.arange(size), np.arange(size)] = 0
        second = pair.sum(axis=1)
        joint = pair / np.maximum(1 - p3[:, :, None] - p3[:, None, :], EPS)
        third = p3 * (
            joint.sum(axis=(1, 2))[:, None] - joint.sum(axis=1) - joint.sum(axis=2)
        )
        out[keys] = np.cumsum(np.stack((p1, second, third), axis=2), axis=2).clip(0, 1)
    panel.check(out)
    return out


def _balanced_fit(panel, base, x, count, penalty, paid_weight):
    truth = panel.outcomes
    _, _, top2, paid, paid_rows, depth = panel.labels
    a = np.log(np.maximum(base, EPS))
    x = np.ascontiguousarray(x[:, :, :count])
    top = (np.arange(4) <= 1)[None, :]
    paid_heads = np.arange(4)[None, :] <= depth[:, None]
    n = len(base)

    def objective(flattened):
        coef = flattened.reshape(4, count)
        z = a + np.einsum("nkd,kd->nk", x, coef)
        p = softmax(z, axis=1)
        value = -np.sum(truth * np.log(np.maximum(p, EPS))) / n
        residual = (p - truth) / n
        if paid_weight:
            err2 = p[:, :2].sum(axis=1) - top2
            errp = (p[paid_rows] * paid_heads).sum(axis=1) - paid
            value += paid_weight * (np.mean(err2**2) + np.mean(errp**2))
            d = 2 * paid_weight / n * err2[:, None] * top
            d[paid_rows] += (
                2 * paid_weight / len(paid_rows) * errp[:, None] * paid_heads
            )
            residual += p * (d - np.sum(p * d, axis=1, keepdims=True))
        gradient = np.einsum("nk,nkd->kd", residual, x) + penalty * coef
        return value + 0.5 * penalty * (flattened @ flattened), gradient.ravel()

    fitted = minimize(
        objective,
        np.zeros(4 * count),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.65, 0.65)] * (4 * count),
        options={"ftol": 1e-11},
    )
    c.require(
        fitted.success and np.isfinite(fitted.x).all(), "TURF_CONDITIONAL_BALANCED_FIT"
    )
    return fitted.x.reshape(4, count)


def _observe(reference, candidate, baseline):
    projected = flat.comparison._vector_scores(reference, candidate)
    return (
        flat.comparison._vector_scores(reference, baseline),
        projected,
        reference.days,
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    panel, period, base, streams, adopted_report, v16 = _load(pins)
    registration = c.seal(
        {
            "inputs": pins,
            "adopted_turf_sha": adopted_report["report_sha"],
            "serving_reference": v16,
            "families": FAMILIES,
            "shares": SHARES,
            "semester_anchors": [d.isoformat() for d in FOLDS],
            "odds_cutoff_lag_days": 8,
            "same_day_jra_odds_in_input": False,
            "selection": "2024–2025 pooled, all-three point improvements; fixed 2026 and saved morning confirmation",
            "novelty": "Risk-set likelihood fitted at each finish stage, and exact-slot calibration with constrained race masses",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def subset(mask):
        rows = panel.rows.loc[mask].copy()
        selected = base[mask]
        own = flat.p.Panel(rows.assign(**dict(zip(HEADS, selected.T, strict=True))))
        mass, hit, features = _inputs(own, selected, [v[mask] for v in streams])
        return own, mass, hit, features

    days = panel.rows.race_date.to_numpy()
    fits, outputs = {}, {}
    recipes = tuple(f"{name}-{s}" for name in FAMILIES for s in SHARES)

    def execute(years):
        for anchor in (d for d in FOLDS if d.year in years):
            key = anchor.isoformat()
            stop = (
                date(anchor.year, 7, 1)
                if anchor.month == 1
                else date(anchor.year + 1, 1, 1)
            )
            limit = (anchor - timedelta(days=8)).isoformat()
            training = (days <= limit) & (period != "morning")
            target = (days >= key) & (days < stop.isoformat())
            fit_panel, fit_mass, fit_hit, fit_x = subset(training)
            test_panel, _, test_hit, test_x = subset(target)
            c.require(
                fit_panel.days.max() <= limit and str(test_panel.days.min()) >= key,
                "TURF_CONDITIONAL_TEMPORAL",
            )
            fit_rows = {
                "trained_through": str(fit_panel.days.max()),
                "training_races": len(fit_panel.days),
            }
            predictions = {}
            for name, (family, count, penalty, paid) in FAMILIES.items():
                if family == "conditional":
                    coef = _conditional_fit(fit_panel, fit_hit, fit_x, count, penalty)
                    candidate = _conditional_predict(test_panel, test_hit, test_x, coef)
                else:
                    coef = _balanced_fit(
                        fit_panel, fit_mass, fit_x, count, penalty, paid
                    )
                    candidate = test_panel._balanced(
                        np.einsum("nkd,kd->nk", test_x[:, :, :count], coef)
                    )
                fit_rows[name] = coef.tolist()
                for share in SHARES:
                    tag = f"{name}-{share}"
                    predictions[tag] = test_panel.p + share * (candidate - test_panel.p)
                    test_panel.check(predictions[tag])
            fits[key] = fit_rows
            outputs[key] = target, predictions
            print(
                key,
                fit_rows["training_races"],
                "past races",
                len(test_panel.days),
                "target races",
                flush=True,
            )

    def score(scopes, halves):
        bouts = [outputs[a.isoformat()] for a in FOLDS if a.year in halves]
        combine = np.logical_or.reduce([mask for mask, _ in bouts])
        squeezed = {k: np.concatenate([w[k] for _, w in bouts]) for k in recipes}
        results = {k: {} for k in recipes}
        for role, periods in scopes.items():
            mask = np.isin(period, periods)
            target = mask[combine]
            reference = flat.p.Panel(panel.rows.loc[mask])
            for name, forecast in squeezed.items():
                step = forecast[target]
                reference.check(step)
                results[name][role] = {
                    "vs_adopted": flat.comparison._summary(
                        {"turf": _observe(reference, step, base[mask])}, ("turf",)
                    ),
                    "vs_v16": flat.comparison._summary(
                        {"turf": _observe(reference, step, reference.p)}, ("turf",)
                    ),
                }
        return results, combine, squeezed

    execute((2024, 2025))
    dev, _, _ = score(
        {"2024": ["2024"], "2025": ["2025"], "2024-25": ["2024", "2025"]}, (2024, 2025)
    )
    shortlist = [
        k for k in recipes if dev[k]["2024-25"]["vs_adopted"]["all_three_improved"]
    ]
    selection = c.seal(
        {"registration_sha": registration["registration_sha"], "shortlist": shortlist},
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    execute((2026,))
    confirmation, mask, pred = score(
        {"2026": ["2026"], "morning": ["morning"]}, (2026,)
    )
    winners = [
        k
        for k in shortlist
        if all(v["vs_adopted"]["all_three_improved"] for v in confirmation[k].values())
    ]
    tape = panel.rows.loc[mask, KEYS].assign(period=period[mask])
    tape = tape.assign(
        **{
            f"{name}:{head}": value[:, i]
            for name, value in pred.items()
            for i, head in enumerate(HEADS)
        }
    )
    target = store.write_parquet("predictions.parquet", tape)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development": dev,
                "confirmation": confirmation,
                "fixed_anchors": fits,
                "qualified": winners,
                "predictions_sha": c.file_sha(target),
                "same_day_jra_odds_in_input": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    print(run(cli.parse_args().output), flush=True)
