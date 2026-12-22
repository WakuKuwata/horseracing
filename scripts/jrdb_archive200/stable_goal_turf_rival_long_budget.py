"""Refit the turf category PL with 2007+ inputs under the exact 2016 compute budget."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy import sparse
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_rival_factorial as prior
from . import stable_goal_turf_rival_graph_embedding as existing

c, flat, KEYS, HEADS, LABELS = (
    prior.c,
    prior.flat,
    prior.KEYS,
    prior.HEADS,
    prior.LABELS,
)
model, replay = existing.model, prior.replay
graph, parent = existing.history, existing.parent
OUT = prior.OUT.with_name("stable-goal-turf-rival-long-budget-20261205-v1")
BASE, FIXED, LONG_PL = ARMS = ("adopted_v4", "v4long_pl2016", "v4long_pl2007")


def _batch_sizes(races):
    bulk, tail = divmod(races, model.BATCH)
    return [model.BATCH] * bulk + ([tail] if tail else [])


def _fit(learn, tune, features, vocab, batches):
    x, calibration = (
        existing._design(learn, features, vocab),
        existing._design(tune, features, vocab),
    )
    groups = flat.refinement.odds.sizes_from_ids(learn.race_id.to_numpy())
    ranks, sizes, starts, _ = flat.refinement.rank._stage_layout(learn)
    np.testing.assert_array_equal(groups, sizes)
    reference = flat.refinement._offset(learn)
    weights = existing._initial(x.shape[1], vocab[1])
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    rng = np.random.default_rng(model.SEED)
    step = 0
    book = {"old_race_exposures": 0, "all_race_exposures": 0}
    old = learn.race_date.to_numpy()[starts] < "2016-01-01"
    seen = np.zeros(len(sizes), dtype=bool)
    c.require(sum(batches) <= len(sizes), "GOAL_TURF_RIVAL_FAIR_RACE_POOL")
    for _ in range(model.EPOCHS):
        order = rng.permutation(len(sizes))
        left = 0
        for quantity in batches:
            races = order[left : left + quantity]
            left += quantity
            seen[races] = True
            book["old_race_exposures"] += int(old[races].sum())
            book["all_race_exposures"] += quantity
            rows = model._selected(sizes, starts, races)
            values = x[rows]
            if sparse.issparse(values):
                values = values.toarray()
            loss, direction = model._objective(
                values, sizes[races], ranks[rows], reference[rows], weights, True
            )
            c.require(np.isfinite(loss), "GOAL_TURF_RIVAL_FAIR_PL_LOSS")
            step += 1
            for i, gradient in enumerate(direction):
                momentum[i] = 0.9 * momentum[i] + 0.1 * gradient
                speed[i] = 0.999 * speed[i] + 0.001 * gradient**2
                first = momentum[i] / (1 - 0.9**step)
                second = speed[i] / (1 - 0.999**step)
                weights[i] -= model.STEP * first / (np.sqrt(second) + 1e-8)
    book["unique_old_races"] = int((seen & old).sum())
    book["unique_training_races"] = int(seen.sum())
    field = flat.refinement.odds.sizes_from_ids(tune.race_id.to_numpy())
    raw = model._embedding(calibration, field, weights, True)[3]
    temperatures = flat.refinement._temperatures(
        raw + flat.refinement._offset(tune), tune, "stage"
    )
    return weights, temperatures, step, book


def _mixed(rows, features, weights, temperatures, vocab, long):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    shifted = model._embedding(
        existing._design(rows, features, vocab), sizes, weights, True
    )[3]
    over = flat.refinement._marginals(
        shifted + flat.refinement._offset(rows), sizes, temperatures
    )
    result = (1 - prior.WEIGHT) * long + prior.WEIGHT * over
    prior.long.native.Field(rows, long).check(result)
    return result


def _add(rows, locked, fresh):
    pd.testing.assert_frame_equal(rows[KEYS], locked[KEYS], check_dtype=False)
    result = locked[[*KEYS, *LABELS]].assign(
        **{
            **{
                f"{arm}_{head}": locked[f"{source}_{head}"].to_numpy()
                for arm, source in ((BASE, prior.CURRENT), (FIXED, prior.BOTH))
                for head in HEADS
            },
            **{f"{LONG_PL}_{head}": fresh[:, i] for i, head in enumerate(HEADS)},
        }
    )
    return result


def _scores(rows):
    evaluator = prior.long.study.Scores(rows)
    events = {arm: evaluator.events(prior._forecast(rows, arm)) for arm in ARMS}
    return {
        f"{arm}_vs_{base}": evaluator.compare(events[base], events[arm], intervals=True)
        for base, arm in ((BASE, FIXED), (BASE, LONG_PL), (FIXED, LONG_PL))
    }


def _publication(scores, fits, plan, artifacts):
    return c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "archive": scores,
            "per_fold_fits": fits,
            "artifacts": {path.name: c.file_sha(path) for path in artifacts},
            "fit_count": len(fits),
            "extra_equivalent_control_fit_count": 1,
            "same_day_jra_odds_mutation_bitwise": True,
            "independent_final_dates": [],
            "production_changed": False,
        },
        "report_sha",
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, existing.__file__, prior.__file__, model.__file__)
    }
    source_lock = read(prior.OUT / "registration.json", "registration_sha", pins)
    previous = read(existing.OUT / "raw-report.json", "report_sha", pins)
    contract = read(existing.OUT / "registration.json", "registration_sha", pins)
    prepared = read(graph.OUT / "inputs.json", "input_sha", pins)
    c.require(
        previous["registration_sha"] == contract["registration_sha"]
        and contract["training_start"] == "2016-01-01"
        and prior.WEIGHT == model.BLEND
        and len(source_lock["archived_pairwise_eligible_fields"]) == 4921,
        "GOAL_TURF_RIVAL_FAIR_REGISTRATION_SOURCE",
    )
    fixed_archive, fixed_original, _, _, _ = prior._fixed_inputs(pins)
    c.require(
        sorted(fixed_archive.race_id.unique())
        == source_lock["archived_pairwise_eligible_fields"]
        and source_lock["branch_probability_share"] == prior.WEIGHT,
        "GOAL_TURF_RIVAL_FAIR_STRICT_FIELDS",
    )
    known = {}
    for window in contract["windows"]:
        stamp = window["anchor"]
        weights = flat._checked_file(
            existing.OUT / f"fits/{stamp}.json",
            previous["fits"][stamp]["model_sha"],
            pins,
        )
        known[stamp] = c.read(weights)["rival_and_categories"]
    plan = c.seal(
        {
            "hypothesis": "The category PL's long historical observations help rankings atop the same frozen 2007 v4 without spending more optimizer steps.",
            "arms": {
                "adopted": BASE,
                "existing_equal_weight": FIXED,
                "long_equal_weight": LONG_PL,
            },
            "prior_factorial_sha": source_lock["registration_sha"],
            "existing_neural_report_sha": previous["report_sha"],
            "row_source_sha": prepared["input_sha"],
            "past_data_treatment": "Sample 2007+ turf in deterministic shuffled prefixes, with identical per-epoch number of races and final partial batch sizes as the canonical 2016 train. Calibrate on the same pre-boundary year.",
            "budget_per_anchor": {
                stamp: value["updates"] for stamp, value in known.items()
            },
            "epochs": model.EPOCHS,
            "seed": model.SEED,
            "batch_race_cap": model.BATCH,
            "numeric_and_vocab": "Exactly existing random numeric and zero category initialization, current 2016-fit categorical vocabulary held in both arms.",
            "probability_share": prior.WEIGHT,
            "no_same_day_market_uses": True,
            "independent_dates": [],
            "matched_archival_fields": source_lock["archived_pairwise_eligible_fields"],
            "matched_saved_fields": source_lock["original_turf_eligible_fields"],
            "files": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    training, archived = [
        table(graph.OUT / name, prepared["files"][name], pins)
        for name in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    ]
    training = flat._order(training.loc[training.track_code.eq(1)])
    archived = flat._order(archived.loc[archived.race_id.isin(fixed_archive.race_id)])
    saved_turf = fixed_original.loc[fixed_original.track_code.eq(1)].reset_index(
        drop=True
    )
    ledger = read(
        existing.fitting.projection.LEDGER / "report.json", "report_sha", pins
    )
    official = table(
        existing.fitting.projection.LEDGER / "runners.parquet",
        ledger["files"]["runners.parquet"],
        pins,
    )
    morning, _, receipts = existing._original(official, pins)
    pd.testing.assert_frame_equal(morning[KEYS], saved_turf[KEYS], check_dtype=False)
    source = store.write_json(
        "original-sources.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "source_receipts": receipts,
            },
            "receipt_sha",
        ),
    )
    features, categories = (
        contract["added_rival_features"],
        contract["categorical_features"],
    )
    current = parent.train.policy()
    long = {
        **current,
        "history_from": {**current["history_from"], "flat": "2007-01-01"},
    }
    limit = training.race_date.max()
    predictions, fit, morning_output = [], {}, None
    windows = contract["windows"]
    for rules in (windows[-1], *windows[:-1]):
        stamp = rules["anchor"]
        learn, tune = parent.train._split(training, "flat", rules, long, limit)
        modern, contemporary_tune = parent.train._split(
            training, "flat", rules, current, limit
        )
        modern, tune, contemporary_tune = (
            frame.reset_index(drop=True) for frame in (modern, tune, contemporary_tune)
        )
        pd.testing.assert_frame_equal(
            tune[KEYS], contemporary_tune[KEYS], check_dtype=False
        )
        item = known[stamp]
        vocab = existing._vocab(modern, categories)
        c.require(list(vocab) == item["encoding"], "GOAL_TURF_RIVAL_FAIR_VOCABULARY")
        batches = _batch_sizes(int(modern.race_id.nunique()))
        c.require(
            len(batches) * model.EPOCHS == item["updates"],
            "GOAL_TURF_RIVAL_FAIR_BATCH_COUNT",
        )
        if rules == windows[-1]:
            weights, temp, steps, parity = _fit(modern, tune, features, vocab, batches)
            for computed, signed in zip(weights, item["weights"], strict=True):
                np.testing.assert_array_equal(computed, np.asarray(signed))
            np.testing.assert_array_equal(temp, item["temperatures"])
            c.require(
                steps == item["updates"] and parity["old_race_exposures"] == 0,
                "GOAL_TURF_RIVAL_FAIR_CONTROL_PARITY",
            )
            store.write_json(
                "newest-fold-2016-control-parity.json",
                c.seal(
                    {
                        "registration_sha": plan["registration_sha"],
                        "bitwise_weights_and_temperature": True,
                        "actual_updates": steps,
                        "reports": parity,
                    },
                    "receipt_sha",
                ),
            )
        weights, temp, steps, book = _fit(learn, tune, features, vocab, batches)
        c.require(
            steps == item["updates"]
            and book["all_race_exposures"] == sum(batches) * model.EPOCHS,
            "GOAL_TURF_RIVAL_FAIR_UPDATE_BUDGET",
        )
        payload = store.write_json(
            f"fits/{stamp}/model.json",
            {
                "weights": [value.tolist() for value in weights],
                "temperatures": temp,
                "training_only_2016_vocabulary": vocab,
            },
        )
        until = learn.race_date.max()
        latest = tune.race_date.max()
        fit[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "matched_steps": steps,
                "same_2016_category_width": vocab[1],
                "training_start": learn.race_date.min(),
                "training_end": until,
                "calibration_end": latest,
                "training_pool": int(learn.race_id.nunique()),
                "identical_per_epoch_batch_sizes": batches,
                "training_details": book,
                "weights_sha": c.file_sha(payload),
            },
            "receipt_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", fit[stamp])
        target = existing.fitting._rows_for_fold(archived, rules)
        left = existing.fitting._rows_for_fold(fixed_archive, rules)
        raw = _mixed(
            target, features, weights, temp, vocab, prior._forecast(left, prior.LONG)
        )
        predictions.append(_add(target, left, raw))
        if rules == windows[-1]:
            locked = prior._forecast(saved_turf, prior.LONG)
            fresh = _mixed(morning, features, weights, temp, vocab, locked)
            unchanged = _mixed(
                morning.assign(**parent.ODDS_PROBES),
                features,
                weights,
                temp,
                vocab,
                locked,
            )
            np.testing.assert_array_equal(fresh, unchanged)
            morning_output = _add(morning, saved_turf, fresh)
        print(stamp, steps, book, flush=True)
    historic = flat._order(pd.concat(predictions, ignore_index=True))
    pd.testing.assert_frame_equal(
        historic[KEYS], fixed_archive[KEYS], check_dtype=False
    )
    raw_path = store.write_parquet("archived-predictions.parquet", historic)
    exact = store.write_parquet(
        "original-morning-raw-predictions.parquet", morning_output
    )
    before = store.write_json(
        "raw-report.json",
        _publication(
            {
                "strict_historical": _scores(historic),
                "saved_morning": _scores(morning_output),
            },
            fit,
            plan,
            (raw_path, exact, source),
        ),
    )

    dirt = fixed_original.loc[
        fixed_original.track_code.eq(2), [*KEYS, *LABELS, "track_code"]
    ]
    vectors = prior._forecast(
        fixed_original.loc[fixed_original.track_code.eq(2)], prior.CURRENT
    )
    for arm in ARMS:
        dirt = dirt.assign(
            **{f"{arm}_{head}": vectors[:, i] for i, head in enumerate(HEADS)}
        )
    targets = flat._order(
        pd.concat((morning_output.assign(track_code=1), dirt), ignore_index=True)
    )
    adjusted, verified = replay.run(targets, ARMS, (BASE, FIXED), pins)
    core = adjusted.loc[adjusted.track_code.eq(2)]
    for stage in ("raw_", "corrected_"):
        public = prior._forecast(core, replay.replay.PUBLIC, stage)
        for arm in ARMS:
            np.testing.assert_array_equal(public, prior._forecast(core, arm, stage))
    factorial_report = prior.OUT / "report.json"
    same_control = {}
    if factorial_report.is_file():
        factor = read(factorial_report, "report_sha", pins)
        c.require(
            factor["registration_sha"] == plan["prior_factorial_sha"],
            "GOAL_TURF_RIVAL_FAIR_EXTERNAL_FACTORIAL",
        )
        earlier = table(
            prior.OUT / "native-predictions.parquet",
            factor["files"]["native-predictions.parquet"],
            pins,
        )
        pd.testing.assert_frame_equal(adjusted[KEYS], earlier[KEYS], check_dtype=False)
        for stage in ("raw_", "corrected_"):
            for arm, older in ((BASE, prior.CURRENT), (FIXED, prior.BOTH)):
                left, right = (
                    prior._forecast(adjusted, arm, stage),
                    prior._forecast(earlier, older, stage),
                )
                np.testing.assert_allclose(left, right, atol=2e-12, rtol=0)
                same_control[f"{stage}{arm}"] = float(np.max(np.abs(left - right)))
    evidence = store.write_parquet("native-predictions.parquet", adjusted)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(before),
                "registration_sha": plan["registration_sha"],
                "scores": verified,
                "native_predictions_sha": c.file_sha(evidence),
                "same_day_odds_mutation_bitwise": True,
                "dirt_unchanged_bitwise": True,
                "fixed_graph_error_max": same_control,
                "new_independent_dates": [],
                "decision": "Research-only replay. No use of reused dates for production promotion.",
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
