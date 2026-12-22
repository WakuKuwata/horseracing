"""Train bounded adjacent finishing-slot transfers on the adopted turf forecast."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from . import stable_turf_blend_conditional_heads as reference
from . import stable_turf_year_robust_mix as evaluation

flat, c = reference.flat, reference.c
KEYS, HEADS, FOLDS = reference.KEYS, reference.HEADS, reference.FOLDS
OUT = reference.OUT.with_name("stable-turf-rank-transport-20261203-v1")
CARD = (
    "age",
    "distance",
    "form_surface_starts",
    "previous_days_ago",
    "form_surface_top3_mean3",
    "form_finish_frac_last",
    "form_finish_frac_mean3",
    "last5_clock_sd",
    "course_surface_count",
    "course_surface_top3",
    "band_surface_count",
    "band_surface_top3",
    "sire_surface_distance_top3_advantage",
    "damsire_surface_distance_top3_advantage",
)
FAMILIES = {
    "tails": ("shape",),
    "readiness": ("shape", "readiness"),
    "specialization": ("shape", "course"),
    "volatility": ("shape", "readiness", "interactions"),
    "joint": ("shape", "readiness", "course", "interactions"),
}
SETUPS = {
    "light": (0.0025, False),
    "shrink": (0.015, False),
    "stable": (0.006, True),
}
SHARES = (0.5, 1.0)
BOUND = 0.32
SMOOTH = 0.0015
LAG = 8
METRICS = ("winner_nll", "top2_brier", "paid_place_brier")


def _cards(panel, pins):
    flat._inputs(pins)
    files = (
        flat.SOURCE / "features.parquet",
        flat.SOURCE / "morning-replay/morning-features.parquet",
    )
    c.require(all(str(f) in pins for f in files), "TURF_TRANSPORT_UNSIGNED_CARD")
    combined = pd.concat(
        [pd.read_parquet(f, columns=[*KEYS, *CARD]) for f in files],
        ignore_index=True,
    )
    return flat._join(panel.rows[KEYS], combined, CARD)


def _features(panel, p, card):
    fields = panel.sizes[panel.races]
    uniform = np.minimum(np.arange(1, 4) / fields[:, None], 1.0)
    strength = np.tanh(0.55 * np.log(np.maximum(p / uniform, 1e-9)))
    entropy = -np.add.reduceat(
        p[:, 0] * np.log(np.maximum(p[:, 0], 1e-12)), panel.starts
    ) / np.log(panel.sizes)
    entropy = ((entropy[panel.races] - 0.84) * 6).clip(-1, 1)

    def num(key, fill):
        value = pd.to_numeric(card[key], errors="coerce").to_numpy(
            float, na_value=np.nan
        )
        return np.where(np.isfinite(value), value, fill)

    def expand(col):
        return np.broadcast_to(col[:, None], p.shape)

    rest = ((np.log1p(num("previous_days_ago", 35).clip(0, 500)) - 3.5) / 2).clip(-1, 1)
    age = ((num("age", 4) - 4) / 3).clip(-1, 1)
    experience = 2 / (2 + num("form_surface_starts", 0).clip(0, 50))
    dist = ((num("distance", 1700) - 1700) / 900).clip(-1, 1)
    trend = (
        2 * (num("form_finish_frac_mean3", 0.5) - num("form_finish_frac_last", 0.5))
    ).clip(-1, 1)
    prior = (num("form_surface_top3_mean3", 0.25).clip(0, 1) - p[:, 2]) * 2
    prior = prior.clip(-1, 1) * (1 - experience)
    clock_sd = np.tanh((num("last5_clock_sd", 1.4).clip(0, 20) - 1.4) / 1.5) * (
        1 - experience
    )

    def course(prefix):
        count = num(prefix + "_count", 0).clip(0, 50)
        return (2 * (num(prefix + "_top3", 0.25).clip(0, 1) - p[:, 2])).clip(
            -1, 1
        ) * np.sqrt(count / (count + 4))

    pedigree = [
        np.tanh(4 * num(f"{side}_surface_distance_top3_advantage", 0))
        for side in ("sire", "damsire")
    ]
    return {
        "shape": np.stack(
            [
                strength,
                np.abs(strength),
                strength**3,
                strength * expand(entropy),
                strength * expand(((fields - 12) / 6).clip(-1, 1)),
            ],
            axis=2,
        ),
        "readiness": np.stack(
            [expand(col) for col in (rest, age, experience, trend, prior, clock_sd)],
            axis=2,
        ),
        "course": np.stack(
            [
                expand(col)
                for col in (course("course_surface"), course("band_surface"), *pedigree)
            ],
            axis=2,
        ),
        "interactions": np.stack(
            [
                strength * expand(col)
                for col in (rest, age, experience, clock_sd, trend, dist)
            ]
            + [np.abs(strength) * expand(experience * rest)],
            axis=2,
        ),
    }


def _transport_basis(panel, probability, card):
    slots = reference._mass(probability).clip(min=0)
    available = np.minimum(slots[:, :-1], slots[:, 1:])
    denom = np.add.reduceat(available, panel.starts, axis=0)
    weights = available[..., None]
    basis = {}
    for name, feature in _features(panel, probability, card).items():
        total = np.add.reduceat(weights * feature, panel.starts, axis=0)
        average = np.divide(
            total,
            denom[..., None],
            out=np.zeros_like(total),
            where=denom[..., None] > 0,
        )
        basis[name] = 0.5 * weights * (feature - average[panel.races])
    return basis


def _brier(prob, x, label):
    error = prob - label
    scale = max(np.mean(error**2), 1e-12) * len(error)
    return (2 * (error @ x) / scale, x.T @ x / scale)


def _terms(panel, base, design, head, races):
    _, wins, top2, paid, paid_rows, depths = panel.labels
    active = races[panel.races]
    if head == 0:
        winners = active & wins
        p = base[winners, head]
        x = design[winners]
        return p, x, np.mean(-np.log(p))
    pay = active[paid_rows] & (depths == head)
    rows = paid_rows[pay]
    official = _brier(base[rows, head], design[rows], paid[pay])
    if head == 2:
        return official
    field = _brier(base[active, head], design[active], top2[active])
    return tuple(0.8 * x + 0.2 * y for x, y in zip(field, official, strict=True))


def _difference(beta, head, terms):
    if head == 0:
        p, x, scale = terms
        predicted = p + x @ beta
        return -np.log(predicted / p).mean() / scale, -(x.T @ (1 / predicted)) / (
            len(p) * scale
        )
    slope, matrix = terms
    curve = matrix @ beta
    return (slope + curve) @ beta, slope + 2 * curve


def _fit(panel, base, basis, rules):
    ridge, robust = rules
    use = np.ones(len(panel.days), dtype=bool)
    buckets = [use]
    if robust:
        years = np.array([d[:4] for d in panel.days])
        buckets.extend(
            mask for y in np.unique(years) if (mask := years == y).sum() >= 100
        )
    coefficients = []
    count = basis.shape[2]
    for head in range(3):
        design = np.ascontiguousarray(basis[:, head])
        terms = [_terms(panel, base, design, head, bucket) for bucket in buckets]

        def objective(split):
            beta = split[:count] - split[count:]
            values, grads = zip(
                *(_difference(beta, head, pieces) for pieces in terms), strict=True
            )
            logits = np.asarray(values) / SMOOTH
            point = SMOOTH * (logsumexp(logits) - np.log(len(logits)))
            gradient = softmax(logits) @ np.asarray(grads) + 2 * ridge * beta
            return point + ridge * (beta @ beta), np.r_[gradient, -gradient]

        fit = minimize(
            objective,
            np.zeros(2 * count),
            jac=True,
            method="SLSQP",
            bounds=[(0, BOUND)] * (2 * count),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda w: BOUND - w.sum(),
                    "jac": lambda w: -np.ones_like(w),
                }
            ],
            options={"ftol": 1e-10, "maxiter": 100},
        )
        c.require(
            fit.success and np.isfinite(fit.x).all() and fit.x.sum() <= BOUND + 1e-10,
            f"TURF_TRANSPORT_OPTIMIZATION: {fit.message}",
        )
        coefficients.append(fit.x[:count] - fit.x[count:])
    return np.asarray(coefficients)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(Path(module))
        for module in (__file__, reference.__file__, evaluation.__file__)
    }
    panel, period, base, _, adopted, v16 = reference._load(pins)
    card = _cards(panel, pins)
    groups = _transport_basis(panel, base, card)
    altered = card.assign(
        jra_win_odds=np.linspace(1.0, 999, len(card)), jra_place_odds=22
    )
    for name, basis in _transport_basis(panel, base, altered).items():
        np.testing.assert_array_equal(basis, groups[name])
        np.testing.assert_allclose(
            np.add.reduceat(basis, panel.starts, axis=0), 0, atol=2e-14
        )
    registration = c.seal(
        {
            "inputs": pins,
            "adopted_turf_sha": adopted["report_sha"],
            "reference_v16": v16,
            "card": CARD,
            "families": FAMILIES,
            "setups": SETUPS,
            "shares": SHARES,
            "semester_anchors": [d.isoformat() for d in FOLDS],
            "availability_lag_days": LAG,
            "l1_cap_per_boundary": BOUND,
            "same_day_jra_odds_in_input": False,
            "injected_market_columns_invariance": True,
            "selection": "2024–25 pooled all three improve; fixed hypotheses confirmed separately on 2026 archive and saved 09:00",
            "method": "Race-balanced zero-sum transfers between adjacent exclusive slots, with each transfer bounded by both slots' mass",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    tags = [
        f"{family}-{rule}-{share}"
        for family in FAMILIES
        for rule in SETUPS
        for share in SHARES
    ]
    rows_day = panel.rows.race_date.to_numpy()
    forecasts = {tag: base.copy() for tag in tags}
    fits = {}

    def execute(years):
        for anchor in (d for d in FOLDS if d.year in years):
            slot = anchor.isoformat()
            end = (
                f"{anchor.year}-07-01"
                if anchor.month == 1
                else f"{anchor.year + 1}-01-01"
            )
            cutoff = (anchor - timedelta(days=LAG)).isoformat()
            history = (rows_day <= cutoff) & (period != "morning")
            target = (rows_day >= slot) & (rows_day < end)
            train = flat.p.Panel(panel.rows.loc[history])
            test = flat.p.Panel(panel.rows.loc[target])
            fit_rows = {
                "trained_through": str(train.days.max()),
                "past_races": len(train.days),
                "test_races": len(test.days),
            }
            for family, names in FAMILIES.items():
                trained = np.concatenate(
                    [groups[name][history] for name in names], axis=2
                )
                unseen = np.concatenate(
                    [groups[name][target] for name in names], axis=2
                )
                for rule, setup in SETUPS.items():
                    coef = _fit(train, base[history], trained, setup)
                    correction = np.einsum("nkd,kd->nk", unseen, coef)
                    fit_rows[f"{family}-{rule}"] = coef.tolist()
                    for share in SHARES:
                        tag = f"{family}-{rule}-{share}"
                        candidate = base[target] + share * correction
                        test.check(candidate)
                        forecasts[tag][target] = candidate
            fits[slot] = fit_rows
            print(
                slot,
                fit_rows["past_races"],
                "prior races",
                fit_rows["test_races"],
                "scored races",
                flush=True,
            )

    def score(scopes):
        result = {tag: {} for tag in tags}
        for scope, periods in scopes.items():
            mask = np.isin(period, periods)
            sliced = flat.p.Panel(panel.rows.loc[mask])
            for tag in tags:
                result[tag][scope] = evaluation._score(
                    sliced, base[mask], forecasts[tag][mask]
                )
        return result

    execute((2024, 2025))
    dev = score({"2024": ["2024"], "2025": ["2025"], "2024-25": ["2024", "2025"]})
    shortlist = [
        tag for tag in tags if dev[tag]["2024-25"]["vs_adopted"]["all_three_improved"]
    ]
    selection = c.seal(
        {"registration_sha": registration["registration_sha"], "shortlist": shortlist},
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    execute((2026,))
    confirmation = score({"2026": ["2026"], "morning": ["morning"]})
    winners = [
        tag
        for tag in shortlist
        if all(
            by["vs_adopted"]["all_three_improved"] for by in confirmation[tag].values()
        )
    ]
    proper = np.isin(period, ["2024", "2025", "2026", "morning"])
    tape = panel.rows.loc[proper, KEYS].assign(period=period[proper])
    tape = tape.assign(
        **{
            f"{tag}:{head}": probabilities[proper, i]
            for tag, probabilities in {"baseline": base, **forecasts}.items()
            for i, head in enumerate(HEADS)
        }
    )
    receipts = {}
    for role in ("2024-25", "2026", "morning"):
        population = (
            dev[tags[0]][role] if role == "2024-25" else confirmation[tags[0]][role]
        )["vs_adopted"]
        receipts[role] = {"races": population["races"], "days": population["days"]}
    predictions = store.write_parquet("predictions.parquet", tape)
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
                "populations": receipts,
                "predictions_sha": c.file_sha(predictions),
                "same_day_jra_odds_in_input": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    print(run(cli.parse_args().output), flush=True)
