"""Train a whole-field flat rank model with learned opponent representations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_pair_order as signals

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-learned-field-20261205-v1")
ARMS = ("current", "runner_embedding", "opponent_embedding")
WIDTH, EPOCHS, BATCH, SEED = 16, 7, 256, 20261205
STEP, RIDGE, BLEND = 0.003, 0.001, 0.25


def _inputs(rows):
    relative = signals._relative(rows)
    rest = np.log1p(rows.previous_days_ago.astype(float).fillna(0).clip(0, 365)) / 5
    return np.column_stack(
        (
            relative,
            rows[list(signals.TERMS)].isna().to_numpy(float),
            (rows.distance.astype(float).to_numpy() - 1800) / 600,
            (rows.field_size.astype(float).to_numpy() - 12) / 5,
            rows.track_code.eq(1).to_numpy(float),
            rest.to_numpy(),
            rows.previous_days_ago.isna().to_numpy(float),
        )
    ).astype(np.float64)


def _starts(sizes):
    return np.r_[0, sizes.cumsum()[:-1]]


def _embedding(values, sizes, weights, conditioned):
    matrix, bias, own_weight, context_weight = weights
    private = np.tanh(values @ matrix + bias)
    starts = _starts(sizes)
    field = np.repeat(np.add.reduceat(private, starts, axis=0), sizes, axis=0)
    denominator = np.repeat(sizes - 1, sizes).clip(min=1)[:, None]
    peer = (field - private) / denominator
    result = private @ own_weight
    if conditioned:
        result += (private * peer) @ context_weight
    return private, peer, denominator, result


def _objective(values, sizes, ranks, offset, weights, conditioned):
    private, peer, denominator, latent = _embedding(values, sizes, weights, conditioned)
    starts = _starts(sizes)
    u = latent + offset
    loss, dscore = 0.0, np.zeros(len(values))
    for stage in (1, 2, 3):
        winner = ranks == stage
        p = flat.refinement.rank._stage_prob(u, ranks >= stage, sizes, starts)
        loss -= np.log(p[winner]).sum()
        dscore += p - winner
    scale = 3 * len(sizes)
    loss /= scale
    dscore /= scale
    matrix, bias, only, context = weights
    dh = dscore[:, None] * only
    if conditioned:
        peer_gradient = dscore[:, None] * private * context
        field_gradient = np.repeat(
            np.add.reduceat(peer_gradient, starts, axis=0), sizes, axis=0
        )
        dh += dscore[:, None] * peer * context
        dh += (field_gradient - peer_gradient) / denominator
    dz = dh * (1 - np.square(private))
    dmatrix = values.T @ dz
    dbias = dz.sum(axis=0)
    downly = private.T @ dscore
    dcontext = (private * peer).T @ dscore if conditioned else np.zeros_like(context)
    penalty = sum(np.square(x).sum() for x in weights)
    gradients = [
        raw + RIDGE * parameter
        for raw, parameter in zip(
            (dmatrix, dbias, downly, dcontext), weights, strict=True
        )
    ]
    return loss + RIDGE * penalty / 2, gradients


def _initial(width):
    rng = np.random.default_rng(SEED)
    return [
        rng.normal(0, 0.10, size=(width, WIDTH)),
        np.zeros(WIDTH),
        rng.normal(0, 0.1, WIDTH),
        np.zeros(WIDTH),
    ]


def _selected(sizes, starts, races):
    return np.concatenate([starts[i] + np.arange(sizes[i]) for i in races])


def _gradient_check(training):
    sizes = flat.refinement.odds.sizes_from_ids(training.race_id.to_numpy())
    rows = training.iloc[: sizes[:3].sum()]
    values, sizes = _inputs(rows), sizes[:3]
    ranks = rows.finish_order.fillna(4).clip(upper=4).to_numpy(int)
    offset = flat.refinement._offset(rows)
    weights = _initial(values.shape[1])
    weights[-1][:] = np.linspace(-0.1, 0.1, WIDTH)
    for conditioned in (False, True):
        if not conditioned:
            weights[-1][:] = 0
        else:
            weights[-1][:] = np.linspace(-0.1, 0.1, WIDTH)
        _, gradients = _objective(values, sizes, ranks, offset, weights, conditioned)
        for n, loc in enumerate(((4, 2), (0,), (7,), (5,))):
            before = weights[n][loc]
            weights[n][loc] = before + 1e-5
            high = _objective(values, sizes, ranks, offset, weights, conditioned)[0]
            weights[n][loc] = before - 1e-5
            low = _objective(values, sizes, ranks, offset, weights, conditioned)[0]
            weights[n][loc] = before
            np.testing.assert_allclose(
                (high - low) / 2e-5, gradients[n][loc], atol=1e-7, rtol=1e-3
            )


def _fit(rows, tune, conditioned):
    values, calibrate = _inputs(rows), _inputs(tune)
    ranks, _, starts, _ = flat.refinement.rank._stage_layout(rows)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    offset = flat.refinement._offset(rows)
    rng = np.random.default_rng(SEED)
    weights = _initial(values.shape[1])
    momentum = [np.zeros_like(w) for w in weights]
    speed = [np.zeros_like(w) for w in weights]
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(sizes))
        for left in range(0, len(order), BATCH):
            races = order[left : left + BATCH]
            selected = _selected(sizes, starts, races)
            loss, gradients = _objective(
                values[selected],
                sizes[races],
                ranks[selected],
                offset[selected],
                weights,
                conditioned,
            )
            c.require(np.isfinite(loss), "GOAL_LEARNED_FIELD_INVALID_LOSS")
            step += 1
            for j, direction in enumerate(gradients):
                momentum[j] = 0.9 * momentum[j] + 0.1 * direction
                speed[j] = 0.999 * speed[j] + 0.001 * np.square(direction)
                first = momentum[j] / (1 - 0.9**step)
                second = speed[j] / (1 - 0.999**step)
                weights[j] -= STEP * first / (np.sqrt(second) + 1e-8)
    tune_sizes = flat.refinement.odds.sizes_from_ids(tune.race_id.to_numpy())
    score = _embedding(calibrate, tune_sizes, weights, conditioned)[3]
    temperatures = flat.refinement._temperatures(
        score + flat.refinement._offset(tune), tune, "stage"
    )
    return weights, temperatures, conditioned, step


def _forecast(rows, baseline, side, ensemble):
    base = fitting._predict(rows, baseline, side)
    initial = base[HEADS].to_numpy(float)
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], base, HEADS))
    output = rows[[*KEYS, *LABELS]].assign(
        **{f"current_{name}": initial[:, i] for i, name in enumerate(HEADS)}
    )
    inputs = _inputs(rows)
    sizes = panel.sizes
    offset = flat.refinement._offset(rows)
    for name, (parameters, temperatures, conditioned, _) in ensemble.items():
        latent = _embedding(inputs, sizes, parameters, conditioned)[3]
        alternative = flat.refinement._marginals(latent + offset, sizes, temperatures)
        result = (1 - BLEND) * initial + BLEND * alternative
        flat.p.Panel.check(panel, result)
        output = output.assign(
            **{f"{name}_{head}": result[:, i] for i, head in enumerate(HEADS)}
        )
    return output


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, signals.__file__, replay.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    config, models = parent.train.policy(), parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registry = c.seal(
        {
            "hypothesis": "Learning a nonlinear representation of other entrants jointly with the whole-field ordinal objective can capture structure lost by fixed opponent summary features.",
            "matched_baseline": "Same hidden representation width, nominal features, initialization, updates, window and stage calibration, with the opponent interaction disabled.",
            "context": "Leave-one-out mean of all other learned runner representations multiplied component-wise by the current runner representation; no current runner label inside the context.",
            "max_epochs": EPOCHS,
            "hidden_width": WIDTH,
            "fixed_absolute_blend": BLEND,
            "learn_rate": STEP,
            "weight_penalty": RIDGE,
            "rng_seed": SEED,
            "features": [
                *signals.TERMS,
                "distance",
                "field_size",
                "track_code",
                "previous_days_ago",
            ],
            "feature_availability": "Within-field centered signals with separate missing indicators and a fixed default for rest.",
            "windows": windows,
            "same_day_jra_odds_in_predictors": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)

    def load(label):
        name = f"{label}.parquet"
        return flat._order(table(fitting.OUT / name, source["files"][name], pins))

    training = load("training_full")
    _gradient_check(training)
    archives = {side: load(f"{side}_archive_full") for side in fitting.SURFACES}
    mornings = {side: load(f"{side}_original_morning") for side in fitting.SURFACES}
    output_rows, held, records = {side: [] for side in archives}, [], {}
    for w in windows:
        stamp = w["anchor"]
        learn, tune = parent.train._split(
            training, "flat", w, config, training.race_date.max()
        )
        fitted = {
            name: _fit(learn, tune, conditioned)
            for name, conditioned in zip(ARMS[1:], (False, True), strict=True)
        }
        path = store.write_json(
            f"fits/{stamp}.json",
            {
                name: {
                    "parameters": [parameter.tolist() for parameter in spec[0]],
                    "temperatures": spec[1],
                    "conditioned": spec[2],
                    "updates": spec[3],
                }
                for name, spec in fitted.items()
            },
        )
        records[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "fit_file_sha": c.file_sha(path),
        }
        for side, surface in fitting.SURFACES.items():
            target = fitting._rows_for_fold(archives[side], w)
            output_rows[side].append(_forecast(target, models[stamp], side, fitted))
            if w == windows[-1]:
                cards = mornings[side]
                observed = _forecast(cards, models[stamp], side, fitted)
                pd.testing.assert_frame_equal(
                    observed,
                    _forecast(
                        cards.assign(**parent.ODDS_PROBES), models[stamp], side, fitted
                    ),
                    check_exact=True,
                )
                held.append(observed.assign(track_code=surface))
        print(stamp, "whole-field neural rank models fitted", flush=True)

    forecasts = {
        side: flat._order(pd.concat(rows, ignore_index=True))
        for side, rows in output_rows.items()
    }
    for side, rows in forecasts.items():
        pd.testing.assert_frame_equal(
            rows[KEYS], archives[side][KEYS], check_dtype=False
        )
    morning = flat._order(pd.concat(held, ignore_index=True))
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registry["registration_sha"],
                "actual_halfyear_model_fits": len(records) * 2,
                "finite_difference_gradient_verified": True,
                "fitted_checkpoints": records,
                "archive": {
                    side: {
                        ref: fitting.measure(rows, reference=ref, arms=ARMS)
                        for ref in ("current", "runner_embedding")
                    }
                    for side, rows in forecasts.items()
                },
                "archive_prediction_sha": {
                    side: c.file_sha(
                        store.write_parquet(f"{side}-archive.parquet", rows)
                    )
                    for side, rows in forecasts.items()
                },
                "saved_prediction_sha": c.file_sha(
                    store.write_parquet("saved-raw-predictions.parquet", morning)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    post, summary = replay.run(morning, ARMS, ("current", "runner_embedding"), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": summary,
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", post)
                ),
                "same_day_odds_mutation_bitwise": True,
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
