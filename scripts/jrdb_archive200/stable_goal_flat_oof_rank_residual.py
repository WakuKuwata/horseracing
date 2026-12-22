"""Learn bounded neural rank-mass residuals from frozen out-of-fold forecasts."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_contextual_margin as dirt_candidate
from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_direct_rank_mass as direct
from . import stable_goal_turf_rival_graph_embedding as turf_candidate

c, flat, fitting, network = direct.c, direct.flat, direct.fitting, direct.learning
KEYS, HEADS, LABELS = direct.KEYS, direct.HEADS, direct.LABELS
TRANSPORT = direct.transport
OUT = fitting.OUT.with_name("stable-goal-flat-oof-rank-residual-20261205-v1")
ARMS = ("current", "oof_rank_residual")
FIRST_VALIDATION = "2025-01-01"
MIN_LEARN_RACES = 1200
LAG_DAYS = 7
CAP = 0.34
LOSS_WEIGHTS = (0.5, 10.0, 1.0 / 0.14, 0.0)


def _inputs(rows):
    baseline = rows[[f"current_{head}" for head in HEADS]].to_numpy(float)
    mass = np.diff(
        np.column_stack((np.zeros(len(rows)), baseline, np.ones(len(rows)))), axis=1
    )
    log_mass = np.log(mass.clip(1e-12))
    values = np.column_stack((network._inputs(rows), baseline))
    return values, baseline, log_mass


def _initial(width):
    return [
        np.random.default_rng(network.SEED).normal(0.0, 0.1, (width, network.WIDTH)),
        np.zeros(network.WIDTH),
        np.zeros((network.WIDTH, 4)),
        np.zeros((network.WIDTH, 4)),
    ]


def _probabilities(values, reference, panel, coefficients):
    private, peer, denominator, latent = network._embedding(
        values, panel.sizes, coefficients, True
    )
    update = np.tanh(latent / CAP)
    mass = TRANSPORT._ranks(panel, reference + CAP * update)
    return private, peer, denominator, update, mass


def _labels(rows, panel):
    win, top2, top3, place, paid = direct._labels(rows)
    three = np.logical_or.reduceat(paid & place & ~top2, panel.starts)
    three |= ~np.logical_or.reduceat(paid & (place != top3), panel.starts) & (
        panel.sizes >= 8
    )
    depth = np.repeat(1 + three, panel.sizes)
    return win, top2, place, paid, depth, np.arange(len(win))


def _objective(values, reference, panel, labels, coefficients):
    private, peer, denominator, bounded, mass = _probabilities(
        values, reference, panel, coefficients
    )
    objective, mass_gradient = TRANSPORT._loss(panel, mass, labels, LOSS_WEIGHTS)
    derivative = TRANSPORT._pullback(panel, mass, mass_gradient) * (1 - bounded**2)
    _, _, own, interaction = coefficients
    relation = derivative @ interaction.T
    peer_gradient = relation * private
    by_field = np.repeat(
        np.add.reduceat(peer_gradient, panel.starts, axis=0), panel.sizes, axis=0
    )
    hidden = (
        derivative @ own.T + relation * peer + (by_field - peer_gradient) / denominator
    )
    hidden *= 1 - private**2
    gradients = (
        values.T @ hidden,
        hidden.sum(axis=0),
        private.T @ derivative,
        (private * peer).T @ derivative,
    )
    penalty = sum(np.square(weight).sum() for weight in coefficients)
    return objective + (network.RIDGE / 2) * penalty, [
        gradient + network.RIDGE * weight
        for gradient, weight in zip(gradients, coefficients, strict=True)
    ]


def _fixture(rows):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())[:8]
    sample = rows.iloc[: sizes.sum()]
    values, baseline, reference = _inputs(sample)
    panel = direct._panel(sizes)
    panel.p = baseline
    parameters = _initial(values.shape[1])
    initial = _probabilities(values, reference, panel, parameters)[-1]
    np.testing.assert_allclose(
        initial.cumsum(axis=1)[:, :3], baseline, atol=2e-10, rtol=0
    )
    gradient_seed = np.random.default_rng(network.SEED)
    for values_array in parameters[-2:]:
        values_array[:] = gradient_seed.normal(0.0, 0.02, values_array.shape)
    y = _labels(sample, panel)
    _, gradients = _objective(values, reference, panel, y, parameters)
    for i, index in enumerate(((1, 2), (1,), (3, 2), (5, 0))):
        center = parameters[i][index]
        parameters[i][index] = center + 1e-5
        above = _objective(values, reference, panel, y, parameters)[0]
        parameters[i][index] = center - 1e-5
        below = _objective(values, reference, panel, y, parameters)[0]
        parameters[i][index] = center
        np.testing.assert_allclose(
            (above - below) / 2e-5, gradients[i][index], atol=1e-8, rtol=5e-5
        )


def _fit(rows):
    features, p, logits = _inputs(rows)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    starts = network._starts(sizes)
    parameter = _initial(features.shape[1])
    rng = np.random.default_rng(network.SEED)
    momentum, variance = (
        [np.zeros_like(weight) for weight in parameter] for _ in range(2)
    )
    step = 0
    for _ in range(network.EPOCHS):
        order = rng.permutation(len(sizes))
        for left in range(0, len(order), network.BATCH):
            fields = order[left : left + network.BATCH]
            selected = network._selected(sizes, starts, fields)
            panel = direct._panel(sizes[fields])
            panel.p = p[selected]
            loss, direction = _objective(
                features[selected],
                logits[selected],
                panel,
                _labels(rows.iloc[selected], panel),
                parameter,
            )
            c.require(np.isfinite(loss), "GOAL_OOF_RANK_RESIDUAL_LOSS")
            step += 1
            for i, g in enumerate(direction):
                momentum[i] = 0.9 * momentum[i] + 0.1 * g
                variance[i] = 0.999 * variance[i] + 0.001 * g**2
                rate = network.STEP * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                parameter[i] -= rate * momentum[i] / (np.sqrt(variance[i]) + 1e-8)
    return parameter, step


def _predict(rows, weights):
    features, baseline, logits = _inputs(rows)
    cohort = direct.parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, baseline.T, strict=True)))
    )
    probability = baseline
    if np.any(weights[2]) or np.any(weights[3]):
        mass = _probabilities(features, logits, cohort, weights)[-1]
        probability = (1 - TRANSPORT.SHARE) * baseline + TRANSPORT.SHARE * mass.cumsum(
            axis=1
        )[:, :3]
    flat.p.Panel.check(cohort, probability)
    return rows[[*KEYS, *LABELS, *[f"current_{head}" for head in HEADS]]].assign(
        **{
            f"oof_rank_residual_{head}": probability[:, i]
            for i, head in enumerate(HEADS)
        }
    )


def _cohorts(pins):
    read, table = flat.production._doc, flat.production._table
    original = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    turf = read(turf_candidate.OUT / "raw-report.json", "report_sha", pins)
    dirt = read(dirt_candidate.OUT / "raw-report.json", "report_sha", pins)
    matches = {
        "turf": table(
            turf_candidate.OUT / "archived-predictions.parquet",
            turf["predictions_sha"],
            pins,
        ).rename(columns={f"v4_{head}": f"current_{head}" for head in HEADS}),
        "dirt": table(
            dirt_candidate.OUT / "archive.parquet",
            dirt["files"]["archive.parquet"],
            pins,
        ),
    }
    archives, saved = {}, {}
    cols = [f"current_{head}" for head in HEADS]
    for surface in ("turf", "dirt"):
        key = f"{surface}_archive_full.parquet"
        rows = table(fitting.OUT / key, original["files"][key], pins)
        archives[surface] = flat._order(flat._join(rows, matches[surface], cols))
        pd.testing.assert_frame_equal(
            archives[surface][[*KEYS, *LABELS]],
            flat._order(matches[surface])[[*KEYS, *LABELS]],
            check_dtype=False,
        )
    dirt_morning = table(
        dirt_candidate.OUT / "original-morning.parquet",
        dirt["files"]["original-morning.parquet"],
        pins,
    )
    saved["dirt"] = flat._order(
        flat._join(
            table(
                fitting.OUT / "dirt_original_morning.parquet",
                original["files"]["dirt_original_morning.parquet"],
                pins,
            ),
            dirt_morning,
            cols,
        )
    )
    ledger = read(fitting.projection.LEDGER / "report.json", "report_sha", pins)
    truth = table(
        fitting.projection.LEDGER / "runners.parquet",
        ledger["files"]["runners.parquet"],
        pins,
    )
    turf_morning, _, receipts = turf_candidate._original(truth, pins)
    saved["turf"] = turf_morning.rename(
        columns={f"v4_{head}": f"current_{head}" for head in HEADS}
    )
    return archives, saved, receipts


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            TRANSPORT.__file__,
            network.__file__,
            dirt_candidate.__file__,
            turf_candidate.__file__,
        )
    }
    archives, saved, receipt = _cohorts(pins)
    config = direct.parent.train.policy()
    windows = [
        direct.parent.train.period(anchor, config)
        for anchor in direct.parent.ANCHORS
        if anchor.isoformat() >= FIRST_VALIDATION
    ]
    store.write_json("original-sources.json", c.seal(receipt, "receipt_sha"))
    plan = c.seal(
        {
            "hypothesis": "Fit corrections around actual out-of-fold probabilities, so the neural model learns which errors survive incumbent turf v4 and dirt margin50 instead of relearning raw ranking.",
            "fit": "Chronological folds, official outcomes ending at least seven days before each halfyear. Independent learned weights for turf and dirt, fixed architecture and optimizer.",
            "fit_minimum_races": MIN_LEARN_RACES,
            "holdout_gap_days": LAG_DAYS,
            "windows": windows,
            "loss_weights": list(LOSS_WEIGHTS),
            "logit_limit": CAP,
            "fixed_transport_mix": TRANSPORT.SHARE,
            "selection_reuses_dates": True,
            "same_day_odds_in_predictors": False,
            "pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    detail, scores, files = {}, {}, {}
    for surface, archive in archives.items():
        blocks = []
        c.require(
            not archive.race_id.isin(saved[surface].race_id).any(),
            "GOAL_OOF_RANK_ORIGINALS_IN_ARCHIVE",
        )
        _fixture(archive)
        for window in windows:
            anchor = window["anchor"]
            bound = (date.fromisoformat(anchor) - timedelta(days=LAG_DAYS)).isoformat()
            training = archive.loc[archive.race_date.le(bound)]
            target = fitting._rows_for_fold(archive, window)
            c.require(
                training.race_id.nunique() >= MIN_LEARN_RACES,
                "GOAL_OOF_RANK_TRAIN_COUNT",
            )
            c.require(
                training.race_date.max() < target.race_date.min(),
                "GOAL_OOF_RANK_OUTCOMES_AFTER_TARGET",
            )
            params, steps = _fit(training)
            file = store.write_json(
                f"fits/{surface}/{anchor}.json",
                {
                    "coefficients": [array.tolist() for array in params],
                    "updates": steps,
                },
            )
            detail[f"{surface}:{anchor}"] = {
                "through": training.race_date.max(),
                "training_races": int(training.race_id.nunique()),
                "evaluation_races": int(target.race_id.nunique()),
                "fit_sha": c.file_sha(file),
            }
            blocks.append(_predict(target, params))
            if window == windows[-1]:
                original = _predict(saved[surface], params)
                altered = _predict(
                    saved[surface].assign(**direct.parent.ODDS_PROBES), params
                )
                pd.testing.assert_frame_equal(original, altered, check_exact=True)
            print(surface, anchor, "out-of-fold rank residual fitted", flush=True)
        results = {
            "archive": flat._order(pd.concat(blocks, ignore_index=True)),
            "morning": original,
        }
        scores[surface] = {
            name: fitting.measure(rows, arms=ARMS) for name, rows in results.items()
        }
        files.update(
            {
                f"{surface}-{name}.parquet": c.file_sha(
                    store.write_parquet(f"{surface}-{name}.parquet", rows)
                )
                for name, rows in results.items()
            }
        )
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "files": files,
                "fits": detail,
                "comparisons": scores,
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    blocks = []
    for surface, track in fitting.SURFACES.items():
        name = f"{surface}-morning.parquet"
        rows = flat.production._table(store.root / name, raw["files"][name], pins)
        blocks.append(rows.assign(track_code=track))
    targets = flat._order(pd.concat(blocks, ignore_index=True))
    predictions, report = replay.run(targets, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": report,
                "native_forecasts_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.command](args.output), flush=True)
