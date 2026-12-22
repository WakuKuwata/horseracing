"""Test course-aware probability mixtures fitted against prior-year loss stability."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from . import stable_turf_blend_conditional_heads as reference

flat, c = reference.flat, reference.c
KEYS, HEADS = reference.KEYS, reference.HEADS
OUT = reference.OUT.with_name("stable-turf-year-robust-mix-20261203-v1")
BRANCHES = ("conditional_context", "balanced_paid_context")
COMPS = ("conditional", "paid_context", "ordinal", "plain_rivals")
CARD = ["distance", "age", "form_surface_starts", "track_code"]
GROUPS = ("global", "distance", "novice_share", "distance_and_novice_share")
SETUPS = {
    "pooled_heads": (False, 0.025, 0.0040),
    "stable_years": (True, 0.025, 0.0040),
    "stable_years_shrunk": (True, 0.070, 0.0018),
}
MODELS = {f"{group}-{rule}": (group, rule) for group in GROUPS for rule in SETUPS}
FOLDS = reference.FOLDS
MAX_ADJUST = 0.60
MIN_RACES = 90


def _cards(panel, pins):
    archive, saved, _, _, _, _, _, _ = flat._inputs(pins)
    cards = pd.concat(
        [archive[[*KEYS, *CARD]], saved[[*KEYS, *CARD]]], ignore_index=True
    )
    cards = flat._join(panel.rows[KEYS], cards, CARD)
    c.require(
        cards.track_code.eq(1).all() and cards.distance.gt(0).all(),
        "TURF_ROBUST_NATIVE_TRACK",
    )
    trip = np.digitize(cards.distance.to_numpy(float)[panel.starts], (1401, 2001))
    seen = cards.form_surface_starts.to_numpy(float, na_value=np.nan)
    novice = np.nan_to_num(seen, nan=0) <= 2
    shares = np.add.reduceat(novice, panel.starts) / panel.sizes
    level = np.digitize(shares, (1 / 3, 2 / 3))
    return {
        "global": np.zeros(len(trip), dtype=int),
        "distance": trip,
        "novice_share": level,
        "distance_and_novice_share": 3 * trip + level,
    }


def _source(pins):
    panel, period, base, streams, adopted, v16 = reference._load(pins)
    prior = reference._read(reference.OUT / "report.json", "report_sha", pins)
    plan = reference._read(
        reference.OUT / "registration.json", "registration_sha", pins
    )
    tape = flat.production._table(
        reference.OUT / "predictions.parquet", prior["predictions_sha"], pins
    )
    c.require(
        prior["registration_sha"] == plan["registration_sha"]
        and plan["adopted_turf_sha"] == adopted["report_sha"]
        and prior["same_day_jra_odds_in_input"] is False
        and plan["same_day_jra_odds_in_input"] is False,
        "TURF_ROBUST_SOURCE_LINK",
    )
    days = panel.rows.race_date.to_numpy()
    branch = {key: base.copy() for key in BRANCHES}
    for anchor in FOLDS:
        cutoff = anchor.isoformat()
        end = (
            f"{anchor.year}-07-01" if anchor.month == 1 else f"{anchor.year + 1}-01-01"
        )
        active = (days >= cutoff) & (days < end)
        own = flat.p.Panel(
            panel.rows.loc[active].assign(
                **dict(zip(HEADS, base[active].T, strict=True))
            )
        )
        _, hit, design = reference._inputs(
            own, base[active], [v[active] for v in streams]
        )
        for name in BRANCHES:
            weight = np.asarray(prior["fixed_anchors"][cutoff][name])
            if name == BRANCHES[0]:
                trained = reference._conditional_predict(own, hit, design, weight)
            else:
                trained = own._balanced(
                    np.einsum("nkd,kd->nk", design[:, :, : weight.shape[1]], weight)
                )
            branch[name][active] = base[active] + 0.5 * (trained - base[active])
    verification = days >= "2026-01-01"
    for name in BRANCHES:
        cols = [f"{name}-0.5:{h}" for h in HEADS]
        q = flat._join(panel.rows.loc[verification, KEYS], tape, cols)
        np.testing.assert_array_equal(
            branch[name][verification], q[cols].to_numpy(float)
        )
    # These two postprocessors have no 2023 vintage. Use zero incremental contribution
    # for 2023, while the independent ordinal and rival-only components are available.
    cube = np.stack((*branch.values(), streams[3], streams[1]), axis=-1)
    return (
        panel,
        period,
        base,
        cube - base[..., None],
        _cards(panel, pins),
        adopted,
        v16,
    )


def _prepare(panel, base, delta, races):
    """Cache quadratic Brier differences and winner log-loss terms on fixed rosters."""
    _, wins, top2, paid, paid_rows, depths = panel.labels
    active = races[panel.races]
    winning = active & wins
    b = base[winning, 0]
    move = delta[winning, 0]
    first = np.mean(-np.log(b))

    pay = active[paid_rows]
    all_horses = np.flatnonzero(active)
    payout_horses = paid_rows[pay]
    terms = (
        (base[all_horses, 1] - top2[all_horses], delta[all_horses, 1]),
        (
            base[payout_horses, depths[pay]] - paid[pay],
            delta[payout_horses, depths[pay]],
        ),
    )
    slopes, hessians = [], []
    for error, change in terms:
        scale = max(float(np.mean(error**2)), 1e-8)
        slopes.append((2 / (len(error) * scale)) * (error @ change))
        hessians.append((change.T @ change) / (len(error) * scale))
    return b, move, first, np.asarray(slopes), np.asarray(hessians)


def _objective(beta, scores):
    b, move, first, slopes, matrix = scores
    p = b + move @ beta
    value = -np.log(p / b).mean() / first
    grad = -(move.T @ (1 / p)) / (len(b) * first)
    quadratic = matrix @ beta
    return np.r_[value, slopes @ beta + quadratic @ beta], np.vstack(
        (grad, slopes + 2 * quadratic)
    )


def _weights(panel, base, delta, available, rule, prior):
    yearwise, ridge, smoothing = SETUPS[rule]
    buckets = [available]
    if yearwise:
        years = np.array([d[:4] for d in panel.days])
        buckets.extend(
            mask
            for y in np.unique(years[available])
            if (mask := available & (years == y)).sum() >= MIN_RACES
        )
    packed = [_prepare(panel, base, delta, mask) for mask in buckets]

    def loss(beta):
        values, diffs = zip(*(_objective(beta, q) for q in packed), strict=True)
        values = np.concatenate(values)
        diffs = np.vstack(diffs)
        offset = beta - prior
        point = smoothing * (logsumexp(values / smoothing) - np.log(len(values)))
        grad = softmax(values / smoothing) @ diffs
        return point + ridge * (offset @ offset), grad + 2 * ridge * offset

    fit = minimize(
        loss,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0, MAX_ADJUST)] * len(prior),
        constraints=[
            {
                "type": "ineq",
                "fun": lambda w: MAX_ADJUST - w.sum(),
                "jac": lambda w: -np.ones_like(w),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 100},
    )
    c.require(
        fit.success and np.isfinite(fit.x).all() and fit.x.sum() <= MAX_ADJUST + 1e-10,
        "TURF_ROBUST_MIX_OPTIMIZATION",
    )
    return fit.x


def _score(panel, base, forecast):
    panel.check(forecast)
    return {
        name: flat.comparison._summary(
            {"eval": reference._observe(panel, forecast, probabilities)}, ("eval",)
        )
        for name, probabilities in (("vs_adopted", base), ("vs_v16", panel.p))
    }


@threadpool_limits.wrap(limits=1)
def run(output=OUT):
    store = ArtifactStore(output)
    pins = {
        str(Path(__file__).resolve()): c.file_sha(Path(__file__)),
        str(Path(reference.__file__).resolve()): c.file_sha(reference.__file__),
    }
    panel, period, base, delta, strata, adopted, v16 = _source(pins)
    start = c.seal(
        {
            "source_files": pins,
            "adopted_training_sha": adopted["report_sha"],
            "reference": v16,
            "probability_components": COMPS,
            "recipes": MODELS,
            "rules": SETUPS,
            "minimum_context_races": MIN_RACES,
            "max_alternative_weight": MAX_ADJUST,
            "availability_lag_days": 8,
            "same_day_jra_odds_in_input": False,
            "novelty": "guard average and worst-year score within physical distance/experience contexts",
            "selection": "2024–25 pool all three better; do not use saved morning as training",
        },
        "registration_sha",
    )
    store.write_json("registration.json", start)
    predictions = {name: base.copy() for name in MODELS}
    fits = {}

    def execute(years):
        for anchor in (d for d in FOLDS if d.year in years):
            floor = anchor.isoformat()
            end = (
                f"{anchor.year}-07-01"
                if anchor.month == 1
                else f"{anchor.year + 1}-01-01"
            )
            cutoff = (anchor - timedelta(days=8)).isoformat()
            history = (
                (panel.days <= cutoff)
                & (panel.days >= "2023-01-01")
                & (panel.days < "2026-11-15")
            )
            target = (panel.days >= floor) & (panel.days < end)
            c.require(
                panel.days[history].max() <= cutoff and not (history & target).any(),
                "TURF_ROBUST_CHRONOLOGY",
            )
            data = {
                "training_races": int(history.sum()),
                "training_through": str(panel.days[history].max()),
            }
            fit_pool = {
                rule: _weights(panel, base, delta, history, rule, np.zeros(len(COMPS)))
                for rule in SETUPS
            }
            for name, (group, rule) in MODELS.items():
                collection = strata[group]
                pool = fit_pool[rule]
                split = {}
                for level in np.unique(collection[target]):
                    observed = history & (collection == level)
                    coefficients = (
                        _weights(panel, base, delta, observed, rule, pool)
                        if group != "global" and observed.sum() >= MIN_RACES
                        else pool
                    )
                    use = (target & (collection == level))[panel.races]
                    predictions[name][use] = base[use] + np.einsum(
                        "nck,k->nc", delta[use], coefficients
                    )
                    split[int(level)] = coefficients.tolist()
                data[name] = {str(k): v for k, v in split.items()}
            print(floor, data["training_races"], "prior races", flush=True)
            fits[floor] = data

    def measure(scopes):
        output = {name: {} for name in MODELS}
        for role, ids in scopes.items():
            use = np.isin(period, ids)
            local = flat.p.Panel(panel.rows.loc[use])
            for name in MODELS:
                output[name][role] = _score(local, base[use], predictions[name][use])
        return output

    execute((2024, 2025))
    dev = measure({"2024": ("2024",), "2025": ("2025",), "2024-25": ("2024", "2025")})
    shortlist = [
        name
        for name, result in dev.items()
        if result["2024-25"]["vs_adopted"]["all_three_improved"]
    ]
    chosen = c.seal(
        {"registration_sha": start["registration_sha"], "shortlist": shortlist},
        "selection_sha",
    )
    store.write_json("selection.json", chosen)
    execute((2026,))
    confirmation = measure({"2026": ("2026",), "morning": ("morning",)})
    qualified = [
        k
        for k in shortlist
        if all(v["vs_adopted"]["all_three_improved"] for v in confirmation[k].values())
    ]
    record = panel.rows[KEYS].assign(period=period)
    record = record.loc[
        np.isin(period, ("2024", "2025", "2026", "morning"))
    ].reset_index(drop=True)
    use = np.isin(period, ("2024", "2025", "2026", "morning"))
    path = store.write_parquet(
        "predictions.parquet",
        record.assign(
            **{
                f"{name}:{head}": values[use, i]
                for name, values in predictions.items()
                for i, head in enumerate(HEADS)
            }
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": start["registration_sha"],
                "selection_sha": chosen["selection_sha"],
                "qualified": qualified,
                "fits": fits,
                "development": dev,
                "confirmation": confirmation,
                "predictions_sha": c.file_sha(path),
                "same_day_jra_odds_in_input": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
