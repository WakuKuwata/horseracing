"""Train opponent-aware embeddings on the actual turf v4 rival feature contract."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy import sparse
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_learned_field as model
from . import stable_goal_turf_long_graph_inputs as history
from . import stable_turf_campaign_shadow as original

fitting, c, flat, parent = model.fitting, model.c, model.flat, model.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-turf-rival-graph-embedding-20261205-v2")
ARMS = ("v4", "rival_numeric", "rival_and_categories")
MIN_OBSERVATIONS = 32
MISSING_CATEGORY = "<missing>"


def _vocab(rows, names):
    vocabs, offset = {}, 0
    for name in names:
        supported = rows[name].astype("string").fillna(MISSING_CATEGORY).value_counts()
        keys = sorted(supported.index[supported.ge(MIN_OBSERVATIONS)])
        vocabs[name] = {key: offset + i for i, key in enumerate(keys)}
        offset += len(keys)
    return vocabs, offset


def _design(rows, features, vocab):
    dense = rows[features].astype(float)
    by_race = dense.groupby(rows.race_id, sort=False)
    scale = by_race.transform("std").clip(lower=1e-6)
    contrast = ((dense - by_race.transform("mean")) / scale).clip(-3.0, 3.0).fillna(0)
    numeric = np.column_stack((model._inputs(rows), contrast, dense.isna()))
    codes, width = vocab
    if not width:
        return numeric
    i, j = [], []
    for name, index in codes.items():
        encoded = (
            rows[name]
            .astype("string")
            .fillna(MISSING_CATEGORY)
            .map(index)
            .to_numpy(float, na_value=np.nan)
        )
        found = np.isfinite(encoded)
        i.append(np.flatnonzero(found))
        j.append(encoded[found].astype(int))
    i, j = np.concatenate(i), np.concatenate(j)
    indicator = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(rows), width))
    return sparse.hstack((sparse.csr_matrix(numeric), indicator), format="csr")


def _initial(width, categorical_width):
    weights = model._initial(width - categorical_width)
    weights[0] = np.vstack([weights[0], np.zeros((categorical_width, model.WIDTH))])
    return weights


def _fit(train, tune, features, vocab):
    data, calibration = _design(train, features, vocab), _design(tune, features, vocab)
    sizes = flat.refinement.odds.sizes_from_ids(train.race_id.to_numpy())
    ranks, counts, starts, _ = flat.refinement.rank._stage_layout(train)
    np.testing.assert_array_equal(sizes, counts)
    reference = flat.refinement._offset(train)
    rng = np.random.default_rng(model.SEED)
    weights = _initial(data.shape[1], vocab[1])
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    step = 0
    for _ in range(model.EPOCHS):
        race_order = rng.permutation(len(sizes))
        for left in range(0, len(sizes), model.BATCH):
            races = race_order[left : left + model.BATCH]
            rows = model._selected(sizes, starts, races)
            batch = data[rows]
            if sparse.issparse(batch):
                batch = batch.toarray()
            loss, direction = model._objective(
                batch,
                sizes[races],
                ranks[rows],
                reference[rows],
                weights,
                True,
            )
            c.require(np.isfinite(loss), "GOAL_TURF_RIVAL_EMBEDDING_LOSS")
            step += 1
            for i, gradient in enumerate(direction):
                momentum[i] = 0.9 * momentum[i] + 0.1 * gradient
                speed[i] = 0.999 * speed[i] + 0.001 * gradient**2
                first, second = (
                    momentum[i] / (1 - 0.9**step),
                    speed[i] / (1 - 0.999**step),
                )
                weights[i] -= model.STEP * first / (np.sqrt(second) + 1e-8)
    sizes_tune = flat.refinement.odds.sizes_from_ids(tune.race_id.to_numpy())
    margins = model._embedding(calibration, sizes_tune, weights, True)[3]
    temp = flat.refinement._temperatures(
        margins + flat.refinement._offset(tune), tune, "stage"
    )
    return weights, temp, vocab, step


def _predict(rows, features, fitted):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    base = rows[[f"v4_{head}" for head in HEADS]].to_numpy(float)
    panel = parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, base.T, strict=True)))
    )
    output = rows[[*KEYS, *LABELS, *[f"v4_{head}" for head in HEADS]]]
    offset = flat.refinement._offset(rows)
    for name, (weights, temp, vocab, _) in fitted.items():
        utility = model._embedding(
            _design(rows, features, vocab), sizes, weights, True
        )[3]
        alternative = flat.refinement._marginals(utility + offset, sizes, temp)
        mix = (1 - model.BLEND) * base + model.BLEND * alternative
        flat.p.Panel.check(panel, mix)
        output = output.assign(
            **{f"{name}_{head}": mix[:, i] for i, head in enumerate(HEADS)}
        )
    return output


def _original(v4_truth, pins):
    _, witness, authentic = replay.replay._witnesses(pins)
    source = replay.replay.publisher.rank._manifest(
        flat.MORNING, "jrdb-morning-dataset-v1"
    )
    inputs = replay.replay.REPLAY._morning_raw(
        source, sorted(authentic.race_date.unique())
    )
    release = history.old.recent.backfill.RELEASE
    seal = flat.production._doc(release, "release_sha", pins)
    result, receipts = [], {}
    for stamp, field in authentic.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        deadline = datetime.fromisoformat(source["days"][stamp]["cutoff"])
        card = replay.replay.publisher.morning.build_features(
            day, inputs[stamp], deadline
        )
        kept = card.loc[
            card.race_id.isin(field.race_id) & card.entry_status.eq("started")
        ]
        pd.testing.assert_frame_equal(
            flat._order(kept)[KEYS], flat._order(field)[KEYS], check_dtype=False
        )
        enriched, refs, _, form = replay.replay.publisher._history_with_form(
            seal, release, flat._order(kept), day, deadline, recover=True
        )
        count = flat.refinement.odds.sizes_from_ids(enriched.race_id.to_numpy())
        features = original._projection(enriched, count, form, day)
        targets = flat._join(features, v4_truth, LABELS)
        aliases = {f"repaired_raw_v4_{name}": f"v4_{name}" for name in HEADS}
        result.append(
            flat._join(targets, field.rename(columns=aliases), aliases.values())
        )
        receipts[stamp] = {
            "as_of": deadline.isoformat(),
            "history": refs,
            "original_cards": {
                k: replay.replay.publisher.morning.reference(v)
                for k, v in inputs[stamp].items()
            },
        }
    c.require(authentic.race_id.nunique() == 57, "GOAL_TURF_RIVAL_MORNING_SCOPE")
    return flat._order(pd.concat(result, ignore_index=True)), witness, receipts


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, model.__file__, replay.__file__, original.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    record = read(history.OUT / "registration.json", "registration_sha", pins)
    sources = read(history.OUT / "inputs.json", "input_sha", pins)
    c.require(
        sources["registration_sha"] == record["registration_sha"],
        "GOAL_TURF_RIVAL_INPUT_SCOPE",
    )
    features = list(history.rivals.ARMS[history.v2.MAIN])
    categories = [
        name
        for name in record["architecture"][history.v2.MAIN]["categorical"]
        if name != "track_code"
    ]
    base = read(history.v4.study.OUT / "report.json", "report_sha", pins)
    v4_data = table(
        history.v4.study.OUT / "frozen-candidate.parquet", base["forecast_sha"], pins
    )
    rename = {f"candidate_{name}": f"v4_{name}" for name in HEADS}
    v4_archive = v4_data.loc[v4_data.source.ne("saved_morning_original")].rename(
        columns=rename
    )
    config = parent.train.policy()
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    ledger = read(fitting.projection.LEDGER / "report.json", "report_sha", pins)
    truth = table(
        fitting.projection.LEDGER / "runners.parquet",
        ledger["files"]["runners.parquet"],
        pins,
    )
    plan = c.seal(
        {
            "hypothesis": "Actual turf v4 rival and pace signals provide a richer input space for learned opponent representations; training-only rider, trainer and other categorical embeddings may add context beyond raw continuous JRDB form.",
            "matched_ablation": "Train both opponent-context PL variants with identical numeric initialization, rival signals, windows and optimizer; only the second receives zero-initialized discrete categories.",
            "baseline": "Dated signed v4 predictions; network receives 25% weight only after fitting.",
            "training_start": config["history_from"]["flat"],
            "minimum_category_observations": MIN_OBSERVATIONS,
            "added_rival_features": features,
            "categorical_features": categories,
            "windows": windows,
            "same_day_jra_odds_in_predictors": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    train = table(
        history.OUT / "long-rival-training.parquet",
        sources["files"]["long-rival-training.parquet"],
        pins,
    )
    train = flat._order(
        train.loc[
            train.track_code.eq(1) & train.race_date.ge(config["history_from"]["flat"])
        ]
    )
    archived = table(
        history.OUT / "turf-archive-paired-inputs.parquet",
        sources["files"]["turf-archive-paired-inputs.parquet"],
        pins,
    )
    archived = flat._order(flat._join(archived, v4_archive, rename.values()))
    morning, public, authentic = _original(truth, pins)
    store.write_json(
        "original-sources.json",
        c.seal(
            {"registration_sha": plan["registration_sha"], "dates": authentic},
            "receipt_sha",
        ),
    )
    forecast_blocks, saved, receipts = [], None, {}
    for w in windows:
        stamp = w["anchor"]
        learn, tune = parent.train._split(
            train, "flat", w, config, train.race_date.max()
        )
        encoding = _vocab(learn, categories)
        models = {
            "rival_numeric": _fit(learn, tune, features, ({}, 0)),
            "rival_and_categories": _fit(learn, tune, features, encoding),
        }
        files = store.write_json(
            f"fits/{stamp}.json",
            {
                name: {
                    "weights": [value.tolist() for value in weights],
                    "temperatures": temp,
                    "encoding": vocab,
                    "updates": steps,
                }
                for name, (weights, temp, vocab, steps) in models.items()
            },
        )
        receipts[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "fitted_actor_categories": encoding[1],
            "model_sha": c.file_sha(files),
        }
        forecast_blocks.append(
            _predict(fitting._rows_for_fold(archived, w), features, models)
        )
        if w == windows[-1]:
            saved = _predict(morning, features, models)
            pd.testing.assert_frame_equal(
                saved,
                _predict(morning.assign(**parent.ODDS_PROBES), features, models),
                check_exact=True,
            )
        print(stamp, "turf v4 feature contract and opponent embedding fit", flush=True)
    predictions = flat._order(pd.concat(forecast_blocks, ignore_index=True))
    pd.testing.assert_frame_equal(predictions[KEYS], archived[KEYS], check_dtype=False)
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fits": receipts,
                "actual_halfyear_neural_fits": 2 * len(receipts),
                "archive": {
                    base: fitting.measure(predictions, reference=base, arms=ARMS)
                    for base in ARMS[:2]
                },
                "original_morning": {
                    base: fitting.measure(saved, reference=base, arms=ARMS)
                    for base in ARMS[:2]
                },
                "predictions_sha": c.file_sha(
                    store.write_parquet("archived-predictions.parquet", predictions)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    dirt_keys = public["raw"].loc[~public["raw"].race_id.isin(saved.race_id)]
    dirt = flat._join(dirt_keys[KEYS], truth, LABELS)
    dirt = flat._join(dirt, dirt_keys, HEADS)
    for arm in ARMS:
        dirt = dirt.assign(**{f"{arm}_{head}": dirt[head].to_numpy() for head in HEADS})
    rows = flat._order(
        pd.concat(
            [saved.assign(track_code=1), dirt[saved.columns].assign(track_code=2)],
            ignore_index=True,
        )
    )
    forecasts, report = replay.run(rows, ARMS, ("v4", "rival_numeric"), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": report,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", forecasts)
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
