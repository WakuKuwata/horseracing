"""Learn separate turf mixtures for the three forecast heads without breaking race totals."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from . import stable_turf_year_robust_mix as common

c, flat = common.c, common.flat
KEYS, HEADS = common.KEYS, common.HEADS
OUT = common.OUT.with_name("stable-turf-coherent-head-mix-20261203-v1")
REGIMES = {
    "guarded": (0.020, 0.003, 0.50),
    "more_response": (0.008, 0.005, 0.65),
}
SHAPES = {
    f"{group}-{method}": (group, method)
    for group in common.GROUPS
    for method in REGIMES
}


def _cohere(panel, base, move):
    gap = np.diff(
        np.column_stack((np.zeros(len(base)), base, np.ones(len(base)))), axis=1
    )
    shift = np.diff(
        np.column_stack((np.zeros(len(base)), move, np.zeros(len(base)))), axis=1
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        allowed = np.where(shift < -1e-15, np.maximum(gap, 0) / -shift, 1.0)
    row_limit = np.minimum(allowed.min(axis=1), 1)
    field_limit = np.minimum.reduceat(row_limit, panel.starts)
    corrected = base + field_limit[panel.races, None] * move
    panel.check(corrected)
    return corrected, field_limit


def _score_terms(panel, base, delta, races, index):
    _, wins, second, paid, paid_rows, paid_depth = panel.labels
    runners = races[panel.races]
    use = runners[paid_rows] & (paid_depth == index)

    def squared(q, truth, move):
        residual = q - truth
        weight = 1 / (max(np.mean(residual**2), 1e-8) * len(q))
        a = 2 * weight * residual @ move
        b = weight * move.T @ move

        def f(w):
            d = b @ w
            return float(a @ w + d @ w), a + 2 * d

        return f

    if index == 0:
        keys = runners & wins
        p, d = base[keys, 0], delta[keys, 0]
        inv = 1 / np.mean(-np.log(p))

        def winner(w):
            value = p + d @ w
            return -np.log(value / p).mean() * inv, -(d.T @ (1 / value)) * inv / len(p)

        return [winner]
    indices = paid_rows[use]
    moments = []
    if index == 1:
        moments.append(
            squared(base[runners, index], second[runners], delta[runners, index])
        )
    if use.sum() >= 64:
        moments.append(squared(base[indices, index], paid[use], delta[indices, index]))
    return moments


def _fit(panel, base, delta, use, method, prior):
    penalty, smooth, cap = REGIMES[method]
    year = np.array([stamp[:4] for stamp in panel.days])
    cohorts = [use]
    cohorts.extend(
        subset
        for tag in np.unique(year[use])
        if (subset := use & (year == tag)).sum() >= common.MIN_RACES
    )
    votes = []
    for index in range(3):
        terms = [
            term
            for c0 in cohorts
            for term in _score_terms(panel, base, delta, c0, index)
        ]
        if not terms:
            votes.append(prior[index])
            continue

        def objective(w):
            loss, gradient = zip(*(score(w) for score in terms))
            centered = w - prior[index]
            ls = np.asarray(loss) / smooth
            return (
                smooth * (logsumexp(ls) - np.log(len(loss)))
                + penalty * (centered @ centered),
                softmax(ls) @ np.asarray(gradient) + 2 * penalty * centered,
            )

        result = minimize(
            objective,
            prior[index],
            jac=True,
            method="SLSQP",
            bounds=[(0, cap)] * len(common.COMPS),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda a: cap - a.sum(),
                    "jac": lambda a: -np.ones_like(a),
                }
            ],
            options={"ftol": 1e-12, "maxiter": 100},
        )
        c.require(
            result.success
            and np.isfinite(result.x).all()
            and result.x.sum() <= cap + 1e-10,
            "TURF_HEAD_MIX_FIT",
        )
        votes.append(result.x)
    return np.stack(votes)


@threadpool_limits.wrap(limits=1)
def run(output=OUT):
    store = ArtifactStore(output)
    pins = {
        str(Path(__file__).resolve()): c.file_sha(Path(__file__)),
        str(Path(common.__file__).resolve()): c.file_sha(common.__file__),
        str(Path(common.reference.__file__).resolve()): c.file_sha(
            common.reference.__file__
        ),
    }
    panel, period, base, delta, strata, adopted, v16 = common._source(pins)
    reg = c.seal(
        {
            "source_files": pins,
            "component_names": common.COMPS,
            "recipes": SHAPES,
            "penalties": REGIMES,
            "field_nesting": "uniform within-race bound on each jointly proposed head change",
            "adopted_turf_sha": adopted["report_sha"],
            "reference": v16,
            "availability_lag_days": 8,
            "same_day_jra_odds_used": False,
            "selection": "2024–25 all three improved then confirm 2026 and morning; current race outcome not an input",
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    predictions = {name: base.copy() for name in SHAPES}
    fitting = {}

    def stage(years):
        for anchor in (a for a in common.FOLDS if a.year in years):
            start = anchor.isoformat()
            end = (
                f"{anchor.year}-07-01"
                if anchor.month == 1
                else f"{anchor.year + 1}-01-01"
            )
            cutoff = (anchor - timedelta(days=8)).isoformat()
            earlier = (panel.days <= cutoff) & (panel.days >= "2023-01-01")
            test = (panel.days >= start) & (panel.days < end)
            c.require(
                not (earlier & test).any() and panel.days[earlier].max() <= cutoff,
                "TURF_HEAD_MIX_TEMPORAL",
            )
            target = test[panel.races]
            sample = flat.p.Panel(panel.rows.loc[target])
            pools = {
                method: _fit(
                    panel,
                    base,
                    delta,
                    earlier,
                    method,
                    np.zeros((3, len(common.COMPS))),
                )
                for method in REGIMES
            }
            table = {}
            for key, (group, method) in SHAPES.items():
                groups = strata[group]
                piece = {}
                for band in np.unique(groups[test]):
                    possible = earlier & (groups == band)
                    root = pools[method]
                    learned = (
                        _fit(panel, base, delta, possible, method, root)
                        if group != "global" and possible.sum() >= common.MIN_RACES
                        else root
                    )
                    piece[int(band)] = learned
                decisions = np.stack([piece[g] for g in groups[test]])
                move = np.einsum("nck,nck->nc", delta[target], decisions[sample.races])
                corrected, multiplier = _cohere(sample, base[target], move)
                predictions[key][target] = corrected
                table[key] = {
                    "coefficients": {str(k): v.tolist() for k, v in piece.items()},
                    "field_scaling_count": int(
                        np.count_nonzero(multiplier < 1 - 1e-10)
                    ),
                }
            fitting[start] = {
                "trained_through": str(panel.days[earlier].max()),
                "validation_floor": start,
                "weights": table,
            }
            print(start, int(earlier.sum()), "past races", flush=True)

    def summarize(cohorts):
        result = {name: {} for name in SHAPES}
        for label, values in cohorts.items():
            take = np.isin(period, values)
            local = flat.p.Panel(panel.rows.loc[take])
            for key in SHAPES:
                result[key][label] = common._score(
                    local, base[take], predictions[key][take]
                )
        return result

    stage((2024, 2025))
    development = summarize(
        {"2024": ("2024",), "2025": ("2025",), "pooled": ("2024", "2025")}
    )
    shortlist = [
        k
        for k in SHAPES
        if development[k]["pooled"]["vs_adopted"]["all_three_improved"]
    ]
    choice = c.seal(
        {"registration_sha": reg["registration_sha"], "shortlist": shortlist},
        "selection_sha",
    )
    store.write_json("selection.json", choice)
    stage((2026,))
    result = summarize({"2026": ("2026",), "morning": ("morning",)})
    winners = [
        k
        for k in shortlist
        if all(v["vs_adopted"]["all_three_improved"] for v in result[k].values())
    ]
    used = np.isin(period, ("2024", "2025", "2026", "morning"))
    scores = panel.rows.loc[used, KEYS].assign(period=period[used])
    tape = store.write_parquet(
        "predictions.parquet",
        scores.assign(
            **{
                f"{name}:{head}": values[used, i]
                for name, values in predictions.items()
                for i, head in enumerate(HEADS)
            }
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "selection_sha": choice["selection_sha"],
                "qualified": winners,
                "development": development,
                "confirmation": result,
                "fits": fitting,
                "predictions_sha": c.file_sha(tape),
                "same_day_jra_odds_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
