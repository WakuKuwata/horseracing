"""Train coherent race probabilities with the three release evaluation losses."""

from __future__ import annotations

import argparse
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline

p, c = baseline.probe, baseline.common
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
FAMILIES = ("rank_curve", "upper_shape", "concentration", "joint")
OBJECTIVES = {
    "balanced": (1.0, 1.0, 1.0, 0.0),
    "runner_calibrated": (0.75, 1.0, 1.0, 1.0),
    "paid_place": (0.75, 1.0, 1.8, 0.5),
}
SCOPES = ("all", "small", "large", "close")
PENALTIES, SHARES = (0.12, 0.50), (0.10, 0.25, 0.50)
SPLIT = "2024-07-01"


def _features(panel):
    def center(values):
        spread = (np.add.reduceat(values, panel.starts, axis=0) / panel.sizes[:, None])[
            panel.races
        ]
        return values - spread

    win, second, third = panel.p.T
    size = panel.sizes[panel.races]
    chance = np.clip(size[:, None] * panel.p, 0, 6)
    rank_curve = center(
        np.column_stack(
            [
                np.sqrt(chance[:, 0]),
                np.log1p(chance[:, 0]),
                np.log1p(chance[:, 1]),
                np.log1p(chance[:, 2]),
            ]
        )
    )
    conditional = np.column_stack(
        [
            win / np.maximum(second, 1e-12),
            (second - win) / np.maximum(third - win, 1e-12),
            (third - second) * size,
            (second - win) * size,
        ]
    )
    upper_shape = center(conditional)
    uniformity = -np.add.reduceat(
        win * np.log(np.maximum(win, 1e-12)), panel.starts
    ) / np.log(panel.sizes)
    # Keep the ordering of runners within each actual field for the gap.
    order = np.lexsort((panel.rows.horse_number.to_numpy(int), -win, panel.races))
    gap = win[order[panel.starts]] - win[order[panel.starts + 1]]
    dispersion = (1.0 - uniformity)[panel.races]
    lead = gap[panel.races]
    concentration = np.column_stack(
        [
            rank_curve[:, 0] * dispersion,
            rank_curve[:, 0] * lead,
            upper_shape[:, 0] * lead,
            upper_shape[:, 1] * (size / 18.0),
        ]
    )
    return {
        "rank_curve": rank_curve,
        "upper_shape": upper_shape,
        "concentration": concentration,
        "joint": np.column_stack([rank_curve, upper_shape, concentration]),
    }, {
        "all": np.ones(len(panel.sizes), bool),
        "small": panel.sizes <= 11,
        "large": panel.sizes >= 14,
        "close": gap <= 0.04,
    }


def _labels(panel):
    _, win, top2, paid, use, depth = panel.labels
    rows = len(panel.p)
    index = np.arange(rows)
    place = np.zeros(rows)
    valid = np.zeros(rows, bool)
    column = np.ones(rows, int)
    place[use], valid[use], column[use] = paid, True, depth
    return win, top2, place, valid, column, index


def _gradient(data, logits, panel, weight):
    win, top2, place, paid, depth, idx = data
    q = softmax(logits, axis=1)
    cumulative = q.cumsum(axis=1)
    prediction = cumulative[idx, depth]
    squares = (cumulative[:, 1] - top2, prediction - place, cumulative[:, 0] - win)
    error1, place_error, win_error = squares
    races, runners = len(panel.sizes), len(q)
    value = -weight[0] * np.log(np.maximum(q[win, 0], 1e-15)).sum() / races
    value += weight[1] * np.square(error1).mean()
    value += weight[2] * np.square(place_error[paid]).mean()
    value += weight[3] * np.square(win_error).mean()
    brier_derivative = np.zeros_like(q)
    brier_derivative[:, :2] += (2.0 * weight[1] * error1 / runners)[:, None]
    dplace = np.where(paid, 2.0 * weight[2] * place_error / paid.sum(), 0.0)
    brier_derivative += dplace[:, None] * (np.arange(4)[None, :] <= depth[:, None])
    brier_derivative[:, 0] += 2.0 * weight[3] * win_error / runners
    gradient = q * (
        brier_derivative - np.sum(q * brier_derivative, axis=1, keepdims=True)
    )
    gradient[win] += weight[0] * q[win] / races
    gradient[win, 0] -= weight[0] / races
    return value, gradient


def _fit(panel, x, objective, penalty):
    data = _labels(panel)
    reference = np.log(np.maximum(panel.mass, 1e-16))
    # Scale the terms by their incumbent losses so the weights are interpretable.
    win, top2, place, paid, depth, ix = data
    scale = np.array(
        [
            -np.log(np.maximum(panel.p[win, 0], 1e-15)).mean(),
            np.square(panel.p[:, 1] - top2).mean(),
            np.square(panel.p[ix[paid], depth[paid]] - place[paid]).mean(),
            np.square(panel.p[:, 0] - win).mean(),
        ]
    )
    c.require((scale > 0).all(), "JOINT_SCORE_DEGENERATE_TRAIN_LABELS")
    relative_weight = np.array(OBJECTIVES[objective]) / scale

    def evaluate(theta):
        co = theta.reshape(x.shape[1], 4)
        value, gradient = _gradient(data, reference + x @ co, panel, relative_weight)
        return float(value + 0.5 * penalty * (theta @ theta)), (
            x.T @ gradient
        ).ravel() + penalty * theta

    fit = minimize(evaluate, np.zeros(x.shape[1] * 4), jac=True, method="L-BFGS-B")
    c.require(fit.success and np.isfinite(fit.x).all(), "JOINT_SCORE_FIT")
    return fit.x.reshape(x.shape[1], 4)


def _score(panel, prob, mask, *, detail=False):
    if not mask.any():
        return {"races": 0, "delta": None}
    values = p.accuracy._events(panel.rows, prob, panel.labels)
    base, changed = (
        {
            m: (numerator[mask], denominator[mask])
            for m, (numerator, denominator) in entry.items()
        }
        for entry in (panel.base, values)
    )
    previous, revised = map(p.accuracy._summarize, (base, changed))
    delta = {m: revised[m] - previous[m] for m in METRICS}
    row = {
        "races": int(mask.sum()),
        "delta": delta,
        "worst_relative": max(delta[m] / previous[m] for m in METRICS),
    }
    if detail:
        days = panel.days[mask]
        truth = panel.rows.win.to_numpy(bool)
        active = mask[panel.races]
        row["runner_win_brier_delta"] = float(
            (
                np.square(prob[active, 0] - truth[active])
                - np.square(panel.p[active, 0] - truth[active])
            ).mean()
        )
        row["days"] = int(len(np.unique(days)))
        bounds = p.accuracy._day_bounds(changed, base, days) if row["days"] > 1 else {}
        row["paired_day95"] = {m: bounds[m] for m in METRICS if m in bounds}
        row["leave_one_day_all_three"] = (
            sum(
                all((changed[m][0] - base[m][0])[days != d].sum() < 0 for m in METRICS)
                for d in np.unique(days)
            )
            if row["days"] > 1
            else None
        )
    return row


def _subset(panel, which):
    return p.Panel(panel.rows.loc[which[panel.races]].copy())


def _predict(panel, rules, fits):
    features, scopes = _features(panel)
    cache = {}
    for key, rule in rules.items():
        family, loss, penalty = (rule[k] for k in ("family", "objective", "penalty"))
        triple = family, loss, penalty
        if triple not in cache:
            fit = fits[triple]
            cache[triple] = panel._balanced(features[family] @ fit) - panel.p
        gate = scopes[rule["scope"]]
        revised = np.where(
            gate[panel.races, None], panel.p + rule["share"] * cache[triple], panel.p
        )
        panel.check(revised)
        yield key, gate, revised


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(f)): c.file_sha(Path(f)) for f in (__file__, baseline.__file__)}
    flat, obstacle, panels = baseline._baselines(pins)
    additional = {}
    for surface in ("turf", "dirt"):
        panel, _, included, _ = morning.load(surface, pins)
        panels[surface]["morning"] = panel
        additional[surface] = included
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(
                family=family, objective=loss, penalty=penalty, share=share, scope=scope
            )
            for family, loss, penalty, share, scope in product(
                FAMILIES, OBJECTIVES, PENALTIES, SHARES, SCOPES
            )
        )
    }
    descriptor = c.seal(
        {
            "rules": rules,
            "same_day_odds_used": False,
            "source_sha": pins,
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "fit_before": SPLIT,
            "selection_from": SPLIT,
            "selection_until": "2024-12-31",
            "units": "Compare late-2024 only; the original and additional mornings are scored separately.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", descriptor)
    results = {}
    for surface, vintages in panels.items():
        t = vintages["2024"]
        learn = _subset(t, t.days < SPLIT)
        dev = _subset(t, t.days >= SPLIT)
        c.require(
            date.fromisoformat(learn.days.max()) < date.fromisoformat(dev.days.min()),
            "JOINT_SCORE_TIME",
        )
        design, _ = _features(learn)
        pairs = product(FAMILIES, OBJECTIVES, PENALTIES)
        fitted = {
            (family, loss, penalty): _fit(learn, design[family], loss, penalty)
            for family, loss, penalty in pairs
        }
        board = {
            key: _score(dev, revised, gate)
            for key, gate, revised in _predict(dev, rules, fitted)
        }
        eligible = {key for key, row in board.items() if row["races"] > 0}

        def order(key):
            return board[key]["worst_relative"], key

        selected = {
            min((k for k in eligible if rules[k][tag] == option), key=order)
            for tag, options in (
                ("family", FAMILIES),
                ("objective", OBJECTIVES),
                ("scope", SCOPES),
            )
            for option in options
            if any(rules[k][tag] == option for k in eligible)
        }
        locked = {k: rules[k] for k in sorted(selected)}
        selection = c.seal(
            {
                "registration_sha": descriptor["registration_sha"],
                "locked": locked,
                "board": board,
                "fixed_before_reading_holdout_metrics": True,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        periods, vectors = {}, []
        for name in ("2025", "2026", "morning"):
            q = vintages[name]
            if name == "morning" and surface in additional:
                extension = additional[surface]
                stages = {
                    "morning_all": np.ones(len(q.sizes), bool),
                    "morning_original": ~extension,
                    "morning_additional": extension,
                }
            else:
                stages = {name: np.ones(len(q.sizes), bool)}
            for key, gate, values in _predict(q, locked, fitted):
                if name == "morning":
                    frame = q.rows[KEYS].assign(candidate=key, applied=gate[q.races])
                    for prefix, array in (("base", q.p), ("candidate", values)):
                        for index, h in enumerate(HEADS):
                            frame[f"{prefix}_{h}"] = array[:, index]
                    vectors.append(frame)
                for stage, use in stages.items():
                    periods.setdefault(stage, {})[key] = {
                        "whole": _score(q, values, use, detail=True),
                        "scope": _score(q, values, use & gate, detail=True),
                    }
        passing = [
            key
            for key in locked
            if all(
                period[key]["scope"]["delta"]
                and max(period[key]["scope"]["delta"].values()) < 0
                for period in periods.values()
            )
        ]
        data = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
        )
        results[surface] = {
            "rules_screened": len(eligible),
            "rules_fixed": len(locked),
            "selection_sha": selection["selection_sha"],
            "passes_all_periods": passing,
            "holdouts": periods,
            "morning_vector_sha": c.file_sha(data),
            "fit_races": len(learn.sizes),
            "development_races": len(dev.sizes),
        }
        print(surface, len(eligible), len(locked), passing, flush=True)
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "registration_sha": descriptor["registration_sha"],
                    "flat_release_sha": flat["release_sha"],
                    "obstacle_release_sha": obstacle["release_sha"],
                    "same_day_odds_used": False,
                    "results": results,
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
