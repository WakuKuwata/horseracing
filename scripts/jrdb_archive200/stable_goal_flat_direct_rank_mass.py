"""Learn coherent rank masses from win, top-two and certified paid-place losses."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_learned_field as learning
from . import stable_v12_v4_balanced_objective as transport

fitting, c, flat, parent = learning.fitting, learning.c, learning.flat, learning.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-direct-rank-mass-20261205-v1")
ARMS = ("current", "direct_rank_mass")
RANK_OFFSETS = np.array([1.0, 0.65, 0.35, 0.0])
LOSS_SCALES = np.array([2.0, 0.10, 0.14])
EPOCHS, BATCH = learning.EPOCHS, learning.BATCH
LOGIT_LIMIT = 1.5


def _panel(sizes):
    start = learning._starts(sizes)
    return SimpleNamespace(
        sizes=sizes,
        starts=start,
        rows_by_size={
            n: start[sizes == n, None] + np.arange(n) for n in np.unique(sizes)
        },
    )


def _labels(rows):
    paid = rows.place_training_eligible.fillna(False).to_numpy(bool)
    return tuple(
        rows[col].fillna(False).to_numpy(bool)
        for col in ("win", "top2", "top3", "place")
    ) + (paid,)


def _fit_inputs(rows):
    data = learning._inputs(rows)
    offset = flat.refinement._offset(rows)[:, None] * RANK_OFFSETS[None]
    return data, offset


def _forward(values, offset, panel, weights):
    encode, bias, decode = weights
    hidden = np.tanh(values @ encode + bias)
    bounded = np.tanh((offset + hidden @ decode) / LOGIT_LIMIT)
    mass = transport._ranks(panel, LOGIT_LIMIT * bounded)
    return hidden, mass, 1 - bounded**2


def _objective(values, offset, panel, target, weights):
    win, top2, top3, place, paid = target
    hidden, mass, slope = _forward(values, offset, panel, weights)
    probability = np.cumsum(mass, axis=1)
    three = np.logical_or.reduceat(paid & place & ~top2, panel.starts)
    three |= ~np.logical_or.reduceat(paid & (place != top3), panel.starts) & (
        panel.sizes >= 8
    )
    official = np.repeat(1 + three, panel.sizes)
    win_denominator = max(int(win.sum()), 1) * LOSS_SCALES[0]
    top2_denominator = len(top2) * LOSS_SCALES[1]
    place_denominator = max(int(paid.sum()), 1) * LOSS_SCALES[2]

    loss = -np.log(probability[win, 0]).sum() / win_denominator
    top_error = probability[:, 1] - top2
    place_error = probability[np.arange(len(place)), official] - place
    loss += np.dot(top_error, top_error) / top2_denominator
    loss += np.dot(place_error[paid], place_error[paid]) / place_denominator

    derivatives = np.zeros_like(mass)
    derivatives[win, 0] = -1 / (win_denominator * probability[win, 0])
    derivatives[:, :2] += (2 * top_error / top2_denominator)[:, None]
    place_gradient = np.where(paid, 2 * place_error / place_denominator, 0.0)
    derivatives += place_gradient[:, None] * (np.arange(4)[None] <= official[:, None])
    logits_gradient = transport._pullback(panel, mass, derivatives) * slope
    hidden_gradient = logits_gradient @ weights[-1].T * (1 - hidden**2)
    gradients = [
        values.T @ hidden_gradient,
        hidden_gradient.sum(axis=0),
        hidden.T @ logits_gradient,
    ]
    penalty = sum(np.square(weight).sum() for weight in weights)
    return loss + (learning.RIDGE / 2) * penalty, [
        gradient + learning.RIDGE * weight
        for gradient, weight in zip(gradients, weights, strict=True)
    ]


def _initial(width):
    r = np.random.default_rng(learning.SEED)
    return [
        r.normal(0, 0.1, (width, learning.WIDTH)),
        np.zeros(learning.WIDTH),
        r.normal(0, 0.1, (learning.WIDTH, 4)),
    ]


def _gradient_check(rows):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())[:3]
    sample = rows.iloc[: sizes.sum()]
    panel, y = _panel(sizes), _labels(sample)
    values, offset = _fit_inputs(sample)
    weights = _initial(values.shape[1])
    _, slopes = _objective(values, offset, panel, y, weights)
    for slot, pointer in enumerate(((2, 4), (5,), (6, 2))):
        center = weights[slot][pointer]
        weights[slot][pointer] = center + 1e-5
        above = _objective(values, offset, panel, y, weights)[0]
        weights[slot][pointer] = center - 1e-5
        below = _objective(values, offset, panel, y, weights)[0]
        weights[slot][pointer] = center
        np.testing.assert_allclose(
            (above - below) / 2e-5, slopes[slot][pointer], atol=1e-7, rtol=1e-4
        )


def _fit(rows):
    features, offset = _fit_inputs(rows)
    labels = _labels(rows)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    starts = learning._starts(sizes)
    rng = np.random.default_rng(learning.SEED)
    weights = _initial(features.shape[1])
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(sizes))
        for left in range(0, len(order), BATCH):
            chosen = order[left : left + BATCH]
            indices = learning._selected(sizes, starts, chosen)
            loss, direction = _objective(
                features[indices],
                offset[indices],
                _panel(sizes[chosen]),
                tuple(y[indices] for y in labels),
                weights,
            )
            c.require(np.isfinite(loss), "GOAL_DIRECT_RANK_INVALID_LOSS")
            step += 1
            for n, gradient in enumerate(direction):
                momentum[n] = 0.9 * momentum[n] + 0.1 * gradient
                speed[n] = 0.999 * speed[n] + 0.001 * gradient**2
                first, second = (
                    momentum[n] / (1 - 0.9**step),
                    speed[n] / (1 - 0.999**step),
                )
                weights[n] -= learning.STEP * first / (np.sqrt(second) + 1e-8)
    return weights, step


def _predict(rows, baseline, side, weights):
    base = fitting._predict(rows, baseline, side)
    p = base[HEADS].to_numpy(float)
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], base, HEADS))
    values, offset = _fit_inputs(rows)
    _, mass, _ = _forward(values, offset, panel, weights)
    probability = (1 - learning.BLEND) * p + learning.BLEND * mass.cumsum(axis=1)[:, :3]
    flat.p.Panel.check(panel, probability)
    return rows[[*KEYS, *LABELS]].assign(
        **{f"current_{name}": p[:, i] for i, name in enumerate(HEADS)},
        **{
            f"direct_rank_mass_{name}": probability[:, i]
            for i, name in enumerate(HEADS)
        },
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, learning.__file__, transport.__file__, replay.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    labels_doc = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    loc = flat.SOURCE / "features.parquet"
    labels_path = flat._checked_file(loc, labels_doc["sources"][str(loc)], pins)
    config, models = parent.train.policy(), parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    plan = c.seal(
        {
            "hypothesis": "The ranker's conventional conditional race likelihood may optimize a proxy; train the probability model with the paid outcomes that will actually be evaluated.",
            "architecture": "Own-runner hidden state; four rank mass logits normalized to the known totals within each field and runner; no input from current rank labels or live prices.",
            "normalized_loss_scales": LOSS_SCALES.tolist(),
            "reference_slot_weights": RANK_OFFSETS.tolist(),
            "epochs": EPOCHS,
            "run_seed": learning.SEED,
            "fixed_architecture_width": learning.WIDTH,
            "smooth_logit_limit": LOGIT_LIMIT,
            "canonical_blend": learning.BLEND,
            "folds": windows,
            "training_bound": "Certified outcomes from the fixed pre-calibration fit segment. The canonical one-year calibration segment stays outside the fits.",
            "same_day_odds_in_predictors": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)

    def load(label):
        name = f"{label}.parquet"
        return flat._order(table(fitting.OUT / name, source["files"][name], pins))

    raw = load("training_full")
    labels = pd.read_parquet(labels_path, columns=[*KEYS, *LABELS])
    available = flat._join(raw.drop(columns=["finish_order"]), labels, LABELS)
    archives = {side: load(f"{side}_archive_full") for side in fitting.SURFACES}
    mornings = {side: load(f"{side}_original_morning") for side in fitting.SURFACES}
    _gradient_check(available)
    archived, saved, details = {side: [] for side in archives}, [], {}
    for w in windows:
        stamp = w["anchor"]
        learn, _ = parent.train._split(
            available, "flat", w, config, available.race_date.max()
        )
        coefficients, steps = _fit(learn)
        receipt = store.write_json(
            f"weights/{stamp}.json",
            {
                "weights": [x.tolist() for x in coefficients],
                "training_through": learn.race_date.max(),
                "updates": steps,
            },
        )
        details[stamp] = c.file_sha(receipt)
        for side, track in fitting.SURFACES.items():
            chosen = fitting._rows_for_fold(archives[side], w)
            archived[side].append(_predict(chosen, models[stamp], side, coefficients))
            if w == windows[-1]:
                cards = mornings[side]
                original = _predict(cards, models[stamp], side, coefficients)
                pd.testing.assert_frame_equal(
                    original,
                    _predict(
                        cards.assign(**parent.ODDS_PROBES),
                        models[stamp],
                        side,
                        coefficients,
                    ),
                    check_exact=True,
                )
                saved.append(original.assign(track_code=track))
        print(stamp, "canonical paid outcome and rank-mass model fitted", flush=True)
    result = {
        side: flat._order(pd.concat(frames, ignore_index=True))
        for side, frames in archived.items()
    }
    for side, rows in result.items():
        pd.testing.assert_frame_equal(
            rows[KEYS], archives[side][KEYS], check_dtype=False
        )
    morning = flat._order(pd.concat(saved, ignore_index=True))
    raw_report = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fits": details,
                "finite_difference_gradients_verified": True,
                "actual_halfyear_model_fits": len(details),
                "archive": {
                    side: fitting.measure(rows, arms=ARMS)
                    for side, rows in result.items()
                },
                "prediction_sha": {
                    side: c.file_sha(
                        store.write_parquet(f"{side}-archive.parquet", rows)
                    )
                    for side, rows in result.items()
                },
                "original_morning_raw_sha": c.file_sha(
                    store.write_parquet("saved-raw-predictions.parquet", morning)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    corrected, report = replay.run(morning, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw_report),
                "native": report,
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", corrected)
                ),
                "same_day_odds_mutation_bitwise": True,
                "fresh_adoption_fields": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
