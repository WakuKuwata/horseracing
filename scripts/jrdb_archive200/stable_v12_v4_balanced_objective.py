"""Train and score rank losses on the same field-balanced probabilities."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_morning_matched_diagnostics as diagnosis
from . import stable_v12_v4_joint_scores as prior

p, c, source = prior.p, prior.c, prior.baseline
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
FAMILIES = ("rank_curve", "joint")
OBJECTIVES = ("balanced", "runner_calibrated")
PENALTIES = (0.04, 0.16)
SHARE = 0.35
APPROACHES = ("runner_softmax_then_balance", "field_balanced_loss")
FALLBACK = "2024-07-01"


def _ranks(panel, logits):
    masses = np.zeros_like(logits)
    for size, groups in panel.rows_by_size.items():
        width = 3 if size == 3 else 4
        total = np.array([1.0, 1.0, 1.0, size - 3])[:width]
        block = logits[groups, :width]
        current = np.exp(block - block.max(axis=2, keepdims=True))
        for _ in range(200):
            current /= current.sum(axis=2, keepdims=True)
            current *= total[None, None, :] / current.sum(axis=1, keepdims=True)
            if np.max(np.abs(current.sum(axis=2) - 1.0)) < 1e-12:
                break
        c.require(
            np.max(np.abs(current.sum(axis=2) - 1.0)) < 1e-10,
            "BALANCED_OBJECTIVE_TRANSPORT",
        )
        masses[groups, :width] = current
    return masses


def _pullback(panel, mass, gradient):
    """Apply the implicit gradient of the fixed row and column sums."""
    output = np.zeros_like(gradient)
    for size, groups in panel.rows_by_size.items():
        width = 3 if size == 3 else 4
        q = mass[groups, :width]
        grad = gradient[groups, :width]
        weighted = q * grad
        row = weighted.sum(axis=2)
        column = weighted.sum(axis=1)
        transpose = np.swapaxes(q, 1, 2)
        counts = np.array([1.0, 1.0, 1.0, size - 3])[:width]
        system = np.diag(counts)[None] - transpose @ q
        rhs = column - (transpose @ row[:, :, None])[:, :, 0]
        col_effect = np.zeros_like(column)
        col_effect[:, :-1] = np.linalg.solve(system[:, :-1, :-1], rhs[:, :-1, None])[
            :, :, 0
        ]
        row_effect = row - (q @ col_effect[:, :, None])[:, :, 0]
        output[groups, :width] = q * (
            grad - row_effect[:, :, None] - col_effect[:, None, :]
        )
    return output


def _loss(panel, mass, data, weights):
    win, top2, place, paid, depth, index = data
    posterior = (1.0 - SHARE) * panel.p + SHARE * mass.cumsum(axis=1)[:, :3]
    first = posterior[:, 0]
    second = posterior[:, 1]
    paid_prediction = posterior[index, depth]
    loss = -weights[0] * np.log(first[win]).mean()
    loss += weights[1] * np.mean(np.square(second - top2))
    loss += weights[2] * np.mean(np.square(paid_prediction[paid] - place[paid]))
    loss += weights[3] * np.mean(np.square(first - win))
    derivative = np.zeros_like(mass)
    derivative[win, 0] = -weights[0] / (win.sum() * first[win])
    derivative[:, :2] += (weights[1] * 2.0 * (second - top2) / len(first))[:, None]
    derivative[:, 0] += weights[3] * 2.0 * (first - win) / len(first)
    place_derivative = np.where(
        paid, weights[2] * 2.0 * (paid_prediction - place) / paid.sum(), 0.0
    )
    derivative += place_derivative[:, None] * (np.arange(4)[None, :] <= depth[:, None])
    return float(loss), SHARE * derivative


def _weight(panel, data, mode):
    win, second, place, paid, depth, ix = data
    losses = [
        -np.log(np.maximum(panel.p[win, 0], 1e-15)).mean(),
        np.mean(np.square(panel.p[:, 1] - second)),
        np.mean(np.square(panel.p[ix[paid], depth[paid]] - place[paid])),
        np.mean(np.square(panel.p[:, 0] - win)),
    ]
    c.require(np.all(np.asarray(losses) > 0), "BALANCED_OBJECTIVE_LABELS")
    return np.asarray(prior.OBJECTIVES[mode]) / losses


def _fit(panel, design, mode, penalty):
    labels = prior._labels(panel)
    reference = np.log(np.maximum(panel.mass, 1e-16))
    weights = _weight(panel, labels, mode)

    def objective(flat):
        coef = flat.reshape(design.shape[1], 4)
        mass = _ranks(panel, reference + design @ coef)
        value, gradient = _loss(panel, mass, labels, weights)
        back = _pullback(panel, mass, gradient)
        return value + 0.5 * penalty * (flat @ flat), (
            design.T @ back
        ).ravel() + penalty * flat

    shape = (design.shape[1], 4)
    target = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B")
    c.require(
        target.success and np.isfinite(target.x).all(), "BALANCED_OBJECTIVE_OPTIMIZER"
    )
    return target.x.reshape(shape)


def _fit_check(panel):
    design, _ = prior._features(panel)
    x = design["rank_curve"]
    coeff = np.random.default_rng(9413).normal(size=(x.shape[1], 4)) * 0.017
    base = np.log(np.maximum(panel.mass, 1e-16))
    data = prior._labels(panel)
    weights = _weight(panel, data, "runner_calibrated")
    logits = base + x @ coeff
    mass = _ranks(panel, logits)
    _, dq = _loss(panel, mass, data, weights)
    direction = np.random.default_rng(9414).normal(size=logits.shape)
    derivative = _pullback(panel, mass, dq)
    eps = 2e-6
    high, low = (
        _loss(panel, _ranks(panel, logits + sign * eps * direction), data, weights)[0]
        for sign in (1.0, -1.0)
    )
    np.testing.assert_allclose(
        (high - low) / (2.0 * eps),
        np.sum(derivative * direction),
        atol=2e-8,
        rtol=2e-6,
    )


def _data(pins):
    flat, obstacle, panels = source._baselines(pins)
    heldouts = {}
    for surface in ("turf", "dirt"):
        panel, _, extra, _ = prior.morning.load(surface, pins)
        panels[surface]["morning"] = panel
        heldouts[surface] = extra
    folder = p.ROOT / "stable-morning-matched-diagnostics-20261202-v2"
    info = source.audit._sealed(folder / "report.json", "report_sha", pins)
    c.require(
        flat["release_sha"] == info["flat_release_sha"]
        and obstacle["release_sha"] == info["obstacle_release_sha"],
        "BALANCED_OBJECTIVE_MATCH_RELEASE",
    )
    matches = source.audit._table(
        folder / "matched-fields.parquet", info["match_pairs_sha"], pins
    )
    target = matches.loc[matches.stage.eq(diagnosis.STAGES[-1])]
    grouped = target.groupby(["surface", target.historical_date.str[:4]])
    matched = {k: set(v.historical_race_id) for k, v in grouped}
    return flat, obstacle, panels, heldouts, matched


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): c.file_sha(Path(path))
        for path in (__file__, prior.__file__, diagnosis.__file__)
    }
    flat, obstacle, panels, added, matched = _data(pins)
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(approach=approach, family=family, objective=loss, penalty=penalty)
            for approach, family, loss, penalty in product(
                APPROACHES, FAMILIES, OBJECTIVES, PENALTIES
            )
        )
    }
    registry = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "fit_before": FALLBACK,
            "select_from": FALLBACK,
            "select_until": "2024-12-31",
            "rules": rules,
            "share": SHARE,
            "same_day_odds_used": False,
            "source_sha": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)
    results = {}
    for surface, years in panels.items():
        current = years["2024"]
        learn = prior._subset(current, current.days < FALLBACK)
        dev = prior._subset(current, current.days >= FALLBACK)
        _fit_check(prior._subset(learn, learn.days == learn.days[0]))
        learn_x, _ = prior._features(learn)
        refined = {}
        for key, rule in rules.items():
            mode = rule["approach"]
            fit = _fit if mode == "field_balanced_loss" else prior._fit
            refined[key] = fit(
                learn, learn_x[rule["family"]], rule["objective"], rule["penalty"]
            )

        def values(panel, key, x):
            head = panel._balanced(x[rules[key]["family"]] @ refined[key])
            y = panel.p + SHARE * (head - panel.p)
            panel.check(y)
            return y

        dev_x, _ = prior._features(dev)
        full = np.ones(len(dev.sizes), bool)
        board = {k: prior._score(dev, values(dev, k, dev_x), full) for k in rules}
        keep = {
            min(
                (
                    k
                    for k, r in rules.items()
                    if r["family"] == family and r["approach"] == approach
                ),
                key=lambda k: (board[k]["worst_relative"], k),
            )
            for approach, family in product(APPROACHES, FAMILIES)
        }
        selection = c.seal(
            {
                "registry_sha": registry["registration_sha"],
                "scores": board,
                "fixed": {k: rules[k] for k in sorted(keep)},
                "coefficients": {k: refined[k].tolist() for k in sorted(keep)},
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        outcomes, vectors = {}, []
        for name in ("2025", "2026", "morning"):
            panel = years[name]
            full = np.ones(len(panel.sizes), bool)
            use = {name: full}
            if name == "morning" and surface in added:
                use.update(
                    {
                        "morning_original": ~added[surface],
                        "morning_additional": added[surface],
                    }
                )
            if name != "morning" and (surface, name) in matched:
                ids = panel.rows.race_id.iloc[panel.starts]
                use[f"{name}_matched"] = ids.isin(matched[surface, name]).to_numpy(bool)
            x, _ = prior._features(panel)
            for key in sorted(keep):
                revised = values(panel, key, x)
                for period, take in use.items():
                    outcomes.setdefault(period, {})[key] = prior._score(
                        panel, revised, take, detail=True
                    )
                if name == "morning":
                    frame = panel.rows[KEYS].assign(candidate=key)
                    for prefix, array in (("base", panel.p), ("candidate", revised)):
                        for i, h in enumerate(HEADS):
                            frame[f"{prefix}_{h}"] = array[:, i]
                    vectors.append(frame)
        pass_three = [
            k
            for k in sorted(keep)
            if all(
                row[k]["delta"] and max(row[k]["delta"].values()) < 0
                for row in outcomes.values()
            )
        ]
        pass_four = [
            k
            for k in pass_three
            if all(r[k]["runner_win_brier_delta"] < 0 for r in outcomes.values())
        ]
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
        )
        results[surface] = {
            "screened": len(rules),
            "fixed": selection["fixed"],
            "selection_sha": selection["selection_sha"],
            "matched_counts": {
                name: len(ids)
                for (kind, name), ids in matched.items()
                if kind == surface
            },
            "passes_all_three": pass_three,
            "passes_all_four": pass_four,
            "holdout_scores": outcomes,
            "gradient_checked": True,
            "morning_vectors_sha": c.file_sha(path),
        }
        print(surface, len(rules), len(keep), pass_three, pass_four, flush=True)
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "registration_sha": registry["registration_sha"],
                    "flat_release_sha": flat["release_sha"],
                    "obstacle_release_sha": obstacle["release_sha"],
                    "results": results,
                    "same_day_odds_used": False,
                    "limits": [
                        "Archive inputs are reconstructed before losses are evaluated.",
                        "Original and added saved races are repeated and share dates.",
                    ],
                    "source_sha": pins,
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
