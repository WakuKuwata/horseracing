"""Refit the category PL under self-excluding learned opponent attention."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_rival_factorial as basis
from . import stable_goal_turf_rival_graph_embedding as original

model, replay, history = original.model, basis.replay, original.history
c, flat, KEYS, HEADS, LABELS = (
    basis.c,
    basis.flat,
    basis.KEYS,
    basis.HEADS,
    basis.LABELS,
)
OUT = basis.OUT.with_name("stable-goal-turf-rival-attention-20261205-v1")
BASE, MEAN, ATTN, JOINT = ARMS = (
    "adopted_v4",
    "same_category_mean",
    "category_attention",
    "frozen_joint_research",
)
TEMPERATURE = 1.0
SCALE = 1.0 / (np.sqrt(model.WIDTH) * TEMPERATURE)
OLD_EMBEDDING, OLD_OBJECTIVE = model._embedding, model._objective


def _peers(private, sizes, scale):
    """For each runner, normalize dot products over other runners in its own race."""
    starts = model._starts(sizes)
    projected = np.empty_like(private)
    buffers = []
    c.require((sizes >= 3).all(), "GOAL_TURF_ATTENTION_INCOMPLETE_FIELD")
    for count in np.unique(sizes):
        index = starts[sizes == count, None] + np.arange(count)
        field = private[index]
        scores = (field @ field.swapaxes(1, 2)) * scale
        no_self = np.arange(count)
        scores[:, no_self, no_self] = -np.inf
        mass = np.exp(scores - scores.max(axis=2, keepdims=True))
        mass /= mass.sum(axis=2, keepdims=True)
        projected[index] = mass @ field
        buffers.append((index, field, mass))
    return projected, buffers


def _forward(values, sizes, weights, scale):
    matrix, bias, own, context = weights
    private = np.tanh(values @ matrix + bias)
    peers, buffers = _peers(private, sizes, scale)
    utility = private @ own + (private * peers) @ context
    return private, peers, utility, buffers


def _objective(values, sizes, ranks, offset, weights, scale):
    private, peer, utility, groups = _forward(values, sizes, weights, scale)
    starts = model._starts(sizes)
    scores = utility + offset
    loss, dscore = 0.0, np.zeros(len(ranks))
    for stage in (1, 2, 3):
        winner = ranks == stage
        p = flat.refinement.rank._stage_prob(scores, ranks >= stage, sizes, starts)
        loss -= np.log(p[winner]).sum()
        dscore += p - winner
    scale_by = 3 * len(sizes)
    dscore /= scale_by
    _, _, own, context = weights
    dh = dscore[:, None] * (own + peer * context)
    peer_gradient = dscore[:, None] * private * context
    for selected, feature, mass in groups:
        dvalue = peer_gradient[selected]
        through_values = mass.swapaxes(1, 2) @ dvalue
        pre_softmax = dvalue @ feature.swapaxes(1, 2)
        dscores = mass * (
            pre_softmax - np.sum(mass * pre_softmax, axis=2, keepdims=True)
        )
        # The same embeddings are queries, keys and values, so both sides of
        # the symmetric similarity and the direct value contribution matter.
        dh[selected] += through_values + scale * (
            (dscores + dscores.swapaxes(1, 2)) @ feature
        )
    dz = dh * (1 - private**2)
    terms = (
        values.T @ dz,
        dz.sum(axis=0),
        private.T @ dscore,
        (private * peer).T @ dscore,
    )
    gradients = [
        delta + model.RIDGE * old for delta, old in zip(terms, weights, strict=True)
    ]
    penalty = sum(np.square(array).sum() for array in weights) * model.RIDGE / 2
    return loss / scale_by + penalty, gradients


def validate_gradients():
    rng = np.random.default_rng(526)
    sizes = np.array([3, 5, 7])
    x = rng.normal(0, 0.8, size=(sizes.sum(), 9))
    ranks = np.concatenate(
        [rng.permutation(np.arange(1, amount + 1)) for amount in sizes]
    )
    offset = rng.normal(0, 0.25, size=len(x))
    weights = model._initial(x.shape[1])
    weights[-1] = rng.normal(0, 0.3, size=model.WIDTH)
    old_utility = OLD_EMBEDDING(x, sizes, weights, True)[3]
    zero = _forward(x, sizes, weights, 0)[2]
    np.testing.assert_allclose(zero, old_utility, atol=2e-15, rtol=0)
    old_loss, old_grads = OLD_OBJECTIVE(x, sizes, ranks, offset, weights, True)
    zero_loss, zero_grads = _objective(x, sizes, ranks, offset, weights, 0)
    np.testing.assert_allclose(zero_loss, old_loss, atol=2e-15, rtol=0)
    for fitted, known in zip(zero_grads, old_grads, strict=True):
        np.testing.assert_allclose(fitted, known, atol=2e-15, rtol=0)
    _, grad = _objective(x, sizes, ranks, offset, weights, SCALE)
    errors = []
    for number, current in enumerate(weights):
        for location in np.ndindex(current.shape):
            start = current[location]
            current[location] = start + 1e-6
            high = _objective(x, sizes, ranks, offset, weights, SCALE)[0]
            current[location] = start - 1e-6
            low = _objective(x, sizes, ranks, offset, weights, SCALE)[0]
            current[location] = start
            observed = (high - low) / 2e-6
            np.testing.assert_allclose(
                observed, grad[number][location], atol=4e-9, rtol=2e-5
            )
            errors.append(abs(observed - grad[number][location]))
    _, _, attention, groups = _forward(x, sizes, weights, SCALE)
    for _, _, weight in groups:
        np.testing.assert_array_equal(np.diagonal(weight, axis1=1, axis2=2), 0)
        np.testing.assert_allclose(weight.sum(axis=2), 1, atol=1e-14, rtol=0)
    starts = model._starts(sizes)
    reverse = np.concatenate(
        [starts[i] + np.arange(k)[::-1] for i, k in enumerate(sizes)]
    )
    np.testing.assert_allclose(
        attention[reverse],
        _forward(x[reverse], sizes, weights, SCALE)[2],
        atol=2e-15,
        rtol=0,
    )
    return {
        "gradient_entries_checked": len(errors),
        "maximum_central_difference_error": max(errors),
        "uniform_zero_matches_original_algebra": float(
            np.max(np.abs(zero - old_utility))
        ),
        "uniform_zero_gradient_max_error": max(
            float(np.max(np.abs(a - b)))
            for a, b in zip(zero_grads, old_grads, strict=True)
        ),
        "adaptive_context_is_nontrivial": float(np.max(np.abs(attention - zero))),
        "excludes_self_and_respects_field_order": True,
    }


def _fit_attention(learn, tune, features, vocab):
    def objective(x, sizes, ranks, offset, weights, conditioned):
        c.require(conditioned, "GOAL_TURF_ATTENTION_MUST_ENABLE_PEERS")
        return _objective(x, sizes, ranks, offset, weights, SCALE)

    def embedding(x, sizes, weights, conditioned):
        c.require(conditioned, "GOAL_TURF_ATTENTION_CALIBRATION_CONTRACT")
        hidden, peer, utility, _ = _forward(x, sizes, weights, SCALE)
        return hidden, peer, None, utility

    with (
        patch.object(model, "_objective", side_effect=objective),
        patch.object(model, "_embedding", side_effect=embedding),
    ):
        return original._fit(learn, tune, features, vocab)


def _mix(rows, features, fit, anchor, scale):
    weights, temp, vocab, _ = fit
    counts = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    values = original._design(rows, features, vocab)
    score = (
        OLD_EMBEDDING(values, counts, weights, True)[3]
        if scale == 0
        else _forward(values, counts, weights, scale)[2]
    )
    marginals = flat.refinement._marginals(
        score + flat.refinement._offset(rows),
        counts,
        temp,
    )
    mixed = (1 - model.BLEND) * anchor + model.BLEND * marginals
    field = basis.long.native.Field(rows, anchor)
    field.check(mixed)
    return mixed


def _seal_rows(rows, matched, features, comparable_mean, newer):
    pd.testing.assert_frame_equal(rows[KEYS], matched[KEYS], check_dtype=False)
    baseline = basis._forecast(matched, basis.CURRENT)
    mixture = _mix(rows, features, comparable_mean, baseline, 0)
    c.require(
        np.allclose(
            mixture, basis._forecast(matched, basis.CATEGORY), atol=2e-12, rtol=0
        ),
        "GOAL_TURF_ATTENTION_MEAN_PREDICTION_WITNESS",
    )
    values = (
        baseline,
        mixture,
        _mix(rows, features, newer, baseline, SCALE),
        basis._forecast(matched, basis.BOTH),
    )
    return matched[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": matrix[:, i]
            for arm, matrix in zip(ARMS, values, strict=True)
            for i, head in enumerate(HEADS)
        }
    )


def _quality(rows):
    evaluator = basis.long.study.Scores(rows)
    events = {arm: evaluator.events(basis._forecast(rows, arm)) for arm in ARMS}
    return {
        f"{ATTN}_vs_{name}": evaluator.compare(
            events[name], events[ATTN], intervals=True
        )
        for name in (BASE, MEAN, JOINT)
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (
            __file__,
            original.__file__,
            model.__file__,
            replay.__file__,
            basis.__file__,
        )
    }
    bank = read(history.OUT / "inputs.json", "input_sha", pins)
    prior_recipe = read(original.OUT / "registration.json", "registration_sha", pins)
    prior_fits = read(original.OUT / "raw-report.json", "report_sha", pins)
    benchmark = read(basis.OUT / "report.json", "report_sha", pins)
    declaration = read(basis.OUT / "registration.json", "registration_sha", pins)
    c.require(
        declaration["registration_sha"] == benchmark["registration_sha"]
        and prior_fits["registration_sha"] == prior_recipe["registration_sha"]
        and prior_recipe["training_start"] == "2016-01-01"
        and model.BLEND == basis.WEIGHT == 0.25
        and TEMPERATURE >= 1
        and benchmark["dirt_forecasts_unchanged_bitwise"],
        "GOAL_TURF_ATTENTION_FROZEN_BENCHMARK",
    )
    gradients = validate_gradients()
    train_rows, cards = [
        table(history.OUT / name, bank["files"][name], pins)
        for name in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    ]
    archive, originals = [
        table(basis.OUT / name, benchmark["files"][name], pins)
        for name in ("strict-archive-raw.parquet", "saved-raw-alternatives.parquet")
    ]
    trained = flat._order(
        train_rows.loc[
            train_rows.track_code.eq(1) & train_rows.race_date.ge("2016-01-01")
        ]
    )
    cards = flat._order(cards.loc[cards.race_id.isin(archive.race_id)])
    pd.testing.assert_frame_equal(cards[KEYS], archive[KEYS], check_dtype=False)
    saved_turf = originals.loc[originals.track_code.eq(1)].reset_index(drop=True)
    features, categories = (
        prior_recipe["added_rival_features"],
        prior_recipe["categorical_features"],
    )
    windows = prior_recipe["windows"]
    known = {
        w["anchor"]: c.read(
            flat._checked_file(
                original.OUT / f"fits/{w['anchor']}.json",
                prior_fits["fits"][w["anchor"]]["model_sha"],
                pins,
            )
        )["rival_and_categories"]
        for w in windows
    }
    locked = c.seal(
        {
            "hypothesis": "Using learned runner embeddings for dot-product opponent attention can improve the same v4 category-PL architecture that currently averages opponents uniformly.",
            "primary_ablation": "Uniform mean versus learned dot-product attention, self excluded; same v4 anchor and fixed 25% PL",
            "adoption_benchmark": BASE,
            "strongest_existing_fixed_research_only": JOINT,
            "temperature": TEMPERATURE,
            "key_scale": SCALE,
            "features": features,
            "categories": categories,
            "epoch_count": model.EPOCHS,
            "random_seed": model.SEED,
            "optimizer_steps_unchanged": True,
            "gradient_check": gradients,
            "pre_registered_archived_match": benchmark["registration_sha"],
            "already_evaluated_archival_fields": sorted(archive.race_id.unique()),
            "already_evaluated_original_fields": sorted(saved_turf.race_id.unique()),
            "train_cutoffs": windows,
            "same_day_jra_odds_in_features": False,
            "registry_changes_authorized": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", locked)

    ledger = read(
        original.fitting.projection.LEDGER / "report.json", "report_sha", pins
    )
    truth = table(
        original.fitting.projection.LEDGER / "runners.parquet",
        ledger["files"]["runners.parquet"],
        pins,
    )
    morning, _, source_receipts = original._original(truth, pins)
    pd.testing.assert_frame_equal(morning[KEYS], saved_turf[KEYS], check_dtype=False)
    config = original.parent.train.policy()
    output, records, morning_set = [], {}, None
    for window in (windows[-1], *windows[:-1]):
        stamp = window["anchor"]
        learn, tune = original.parent.train._split(
            trained, "flat", window, config, trained.race_date.max()
        )
        recorded = known[stamp]
        vocab = original._vocab(learn, categories)
        c.require(
            list(vocab) == recorded["encoding"], "GOAL_TURF_ATTENTION_SAME_VOCABULARY"
        )
        incumbent = (
            [np.asarray(item) for item in recorded["weights"]],
            recorded["temperatures"],
            vocab,
            recorded["updates"],
        )
        if window == windows[-1]:
            control = original._fit(learn, tune, features, vocab)
            for before, after in zip(incumbent[0], control[0], strict=True):
                np.testing.assert_array_equal(before, after)
            np.testing.assert_array_equal(incumbent[1], control[1])
            c.require(
                incumbent[3] == control[3], "GOAL_TURF_ATTENTION_CONTROL_STEP_PARITY"
            )
            store.write_json(
                "newest-control-parity.json",
                c.seal(
                    {
                        "registration_sha": locked["registration_sha"],
                        "weight_and_temperatures_bitwise": True,
                        "steps": control[3],
                    },
                    "receipt_sha",
                ),
            )
        candidate = _fit_attention(learn, tune, features, vocab)
        c.require(candidate[3] == incumbent[3], "GOAL_TURF_ATTENTION_EQUAL_COMPUTE")
        matrix = store.write_json(
            f"fits/{stamp}/model.json",
            {
                "weights": [w.tolist() for w in candidate[0]],
                "vocab": candidate[2],
                "temperatures": candidate[1],
            },
        )
        records[stamp] = {
            "train_through": learn.race_date.max(),
            "tune_through": tune.race_date.max(),
            "adam_steps": candidate[3],
            "weights_sha": c.file_sha(matrix),
        }
        actual = original.fitting._rows_for_fold(cards, window)
        prior = original.fitting._rows_for_fold(archive, window)
        output.append(_seal_rows(actual, prior, features, incumbent, candidate))
        if window == windows[-1]:
            morning_set = _seal_rows(
                morning, saved_turf, features, incumbent, candidate
            )
            dirty = _seal_rows(
                morning.assign(**original.parent.ODDS_PROBES),
                saved_turf,
                features,
                incumbent,
                candidate,
            )
            pd.testing.assert_frame_equal(morning_set, dirty, check_exact=True)
        print(stamp, "fixed attention fit", candidate[3], "equal steps", flush=True)

    archived = flat._order(pd.concat(output, ignore_index=True))
    pd.testing.assert_frame_equal(archived[KEYS], archive[KEYS], check_dtype=False)
    first = store.write_parquet("archive-predictions.parquet", archived)
    second = store.write_parquet("saved-raw-predictions.parquet", morning_set)
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": locked["registration_sha"],
                "scores": {
                    "archive": _quality(archived),
                    "saved_raw": _quality(morning_set),
                },
                "fits": records,
                "actual_new_fits": len(records),
                "verification_control_fits": 1,
                "original_sources": source_receipts,
                "files": {path.name: c.file_sha(path) for path in (first, second)},
                "same_day_price_probe_bitwise": True,
                "independent_final_dates": [],
            },
            "report_sha",
        ),
    )

    dirt = originals.loc[
        originals.track_code.eq(2), [*KEYS, *LABELS, "track_code"]
    ].copy()
    untouched = basis._forecast(
        originals.loc[originals.track_code.eq(2)], basis.CURRENT
    )
    for arm in ARMS:
        dirt = dirt.assign(
            **{f"{arm}_{h}": untouched[:, i] for i, h in enumerate(HEADS)}
        )
    targets = flat._order(
        pd.concat([morning_set.assign(track_code=1), dirt], ignore_index=True)
    )
    tested, native_report = replay.run(targets, ARMS, (BASE, MEAN, JOINT), pins)
    untouched = tested.loc[tested.track_code.eq(2)]
    for stage in ("raw_", "corrected_"):
        accepted = basis._forecast(untouched, replay.replay.PUBLIC, stage)
        for arm in ARMS:
            np.testing.assert_array_equal(
                accepted, basis._forecast(untouched, arm, stage)
            )
    earlier = table(
        basis.OUT / "native-predictions.parquet",
        benchmark["files"]["native-predictions.parquet"],
        pins,
    )
    pd.testing.assert_frame_equal(tested[KEYS], earlier[KEYS], check_dtype=False)
    parity = {}
    for stage in ("raw_", "corrected_"):
        for ref, known in (
            (BASE, basis.CURRENT),
            (MEAN, basis.CATEGORY),
            (JOINT, basis.BOTH),
        ):
            observed, signed = (
                basis._forecast(tested, ref, stage),
                basis._forecast(earlier, known, stage),
            )
            np.testing.assert_allclose(observed, signed, atol=2e-12, rtol=0)
            parity[f"{stage}{ref}"] = float(np.max(np.abs(observed - signed)))
    results = store.write_parquet("native-predictions.parquet", tested)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": locked["registration_sha"],
                "raw_report_sha": c.file_sha(raw),
                "native": native_report,
                "native_archive_parity": parity,
                "odds_and_unrelated_dirt_bitwise": True,
                "native_predictions_sha": c.file_sha(results),
                "frozen_joint_registry_changed": False,
                "independent_dates": [],
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output), flush=True)
