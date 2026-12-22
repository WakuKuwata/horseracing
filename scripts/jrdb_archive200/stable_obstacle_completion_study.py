"""Evaluate new causal obstacle form features and an auxiliary completion model."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import stable_obstacle_features as inputs
from . import stable_obstacle_model as v1

common, keys, metrics = v1.common, v1.KEYS, v1.METRICS
ROOT = inputs.ROOT / "artifacts/jrdb-morning-dataset"
DATASET = ROOT / "stable-obstacle-dataset-20261202-v1"
BASELINE = ROOT / "stable-obstacle-model-20261202-v1"
SUPPLEMENT = ROOT / "stable-obstacle-morning-settlement-20261202-v1"
CARD = [*keys, "jockey_id", "trainer_id", "venue_code", "distance"]
BLOCKS = {
    "completion": [
        "last_started_stopped",
        "days_since_stop",
        "stopped_last5",
        "finish_streak",
        "finish_rate_prior",
        "finished_rank_last5",
    ],
    "transition": [
        "last_jump_progress",
        "experience_flat_form",
        "early_jump_rank",
        "short_rest_after_stop",
        "post_layoff_first_form",
        "last_two_jump_progress",
    ],
    "course": [
        "similar_trip_starts",
        "similar_trip_finish",
        "similar_trip_top3",
        "course_switch",
        "course_similarity",
        "course_trip_starts",
        "course_trip_finish",
        "course_trip_top3",
    ],
    "partnership": [
        "horse_jockey_starts",
        "horse_jockey_finish",
        "horse_jockey_top3",
        "horse_trainer_starts",
        "horse_trainer_finish",
        "horse_trainer_top3",
        "trainer_jockey_starts",
        "trainer_jockey_finish",
        "trainer_jockey_top3",
    ],
}
NEW = [key for group in BLOCKS.values() for key in group]
TREE = {**BLOCKS, "all_features": NEW}
BASE_RISK = [
    "age",
    "distance",
    "field_size",
    "relative_weight",
    "open_race",
    "jump_starts",
    "jump_days",
    "jump_finish_rate3",
    "jump_rank_score3",
    "flat_rank_score3",
    "jockey_jump_finish_rate50",
    "trainer_jump_finish_rate50",
]
HEADS = ("win", "top2", "top3")


def _stats(runs):
    count = len(runs)
    if not count:
        return 0, np.nan, np.nan
    return (
        count,
        float(np.mean([r[0] for r in runs])),
        float(np.mean([r[1] <= 3 for r in runs])),
    )


def _finite_key(*parts):
    return tuple(parts) if all(pd.notna(x) for x in parts) else None


def extension(rows, cards, history):
    """Derive strictly prior jump features. Current identities come from pre-race KYI."""
    joined = rows[
        [*keys, "flat_rank_score3", "flat_days", "jump_rank_score3", "jump_starts"]
    ].merge(cards[CARD], on=keys, validate="one_to_one", sort=False)
    common.require(
        len(joined) == len(rows)
        and list(joined[keys].itertuples(index=False, name=None))
        == list(rows[keys].itertuples(index=False, name=None)),
        "OBSTACLE_EXT_CURRENT_CARD_DIFFERS",
    )
    jump = history.loc[history.track_code.eq(3)].sort_values(
        [*keys[:2], "horse_number"]
    )
    columns = [
        "race_date",
        "horse_id",
        "jockey_id",
        "trainer_id",
        "venue_code",
        "distance",
        "field_size",
        "result_status",
        "finish_order",
    ]
    races = iter(jump[columns].itertuples(index=False, name=None))
    incoming = next(races, None)
    horse_runs = defaultdict(list)
    jocks, trainers, pairs = [defaultdict(lambda: deque(maxlen=15)) for _ in range(3)]
    feature_rows = []
    for stamp, part in joined.groupby("race_date", sort=True):
        cutoff = (
            date.fromisoformat(stamp) - timedelta(days=inputs.LAG_DAYS)
        ).isoformat()
        while incoming is not None and incoming[0] <= cutoff:
            when, horse, jock, trainer, venue, dist, size, status, finish = incoming
            finished = status == "finished"
            rank = float(finish) if finished else np.inf
            row = (
                finished,
                rank,
                when,
                venue,
                dist,
                1 - (rank - 1) / max(size - 1, 1) if finished else 0.0,
            )
            horse_runs[horse].append(row)
            for book, group in zip(
                (jocks, trainers, pairs),
                (
                    _finite_key(horse, jock),
                    _finite_key(horse, trainer),
                    _finite_key(trainer, jock),
                ),
                strict=True,
            ):
                if group is not None:
                    book[group].append(row)
            incoming = next(races, None)
        for row in part.itertuples():
            runs = horse_runs.get(row.horse_id, ())
            previous = runs[-1] if runs else None
            tail = runs[-5:]
            stopped = [r for r in runs if not r[0]]
            last_stop = stopped[-1] if stopped else None
            since_stop = (
                (date.fromisoformat(stamp) - date.fromisoformat(last_stop[2])).days
                if last_stop
                else np.nan
            )
            streak = next(
                (i for i, run in enumerate(reversed(tail)) if not run[0]), len(tail)
            )
            if len(runs) != row.jump_starts:
                raise ValueError("OBSTACLE_EXT_JUMP_EXPOSURE_DIFFERS_FROM_V1")
            stopped_n = sum(not r[0] for r in tail)
            ranked = [r[-1] for r in tail if r[0]]
            rest = (
                (date.fromisoformat(stamp) - date.fromisoformat(previous[2])).days
                if previous
                else np.nan
            )
            delta = runs[-1][-1] - runs[-2][-1] if len(runs) >= 2 else np.nan
            trip = [r for r in runs if abs(r[4] - row.distance) <= 150][-5:]
            venue_trip = [r for r in trip if r[3] == row.venue_code]
            runner = _finite_key(row.horse_id, row.jockey_id)
            yard = _finite_key(row.horse_id, row.trainer_id)
            provider = _finite_key(row.trainer_id, row.jockey_id)
            completion = (
                float(not previous[0]) if previous else np.nan,
                since_stop,
                stopped_n,
                streak,
                (sum(r[0] for r in tail) + 3.8) / (len(tail) + 4),
                float(np.mean(ranked)) if ranked else np.nan,
            )
            transition = (
                previous[-1] - row.jump_rank_score3 if previous else np.nan,
                row.flat_rank_score3 / (1 + len(runs)),
                row.jump_rank_score3 if 0 < len(runs) <= 3 else np.nan,
                float(not previous[0] and rest <= 45) if previous else np.nan,
                row.flat_rank_score3 if not previous or rest > 180 else np.nan,
                delta,
            )
            course = (
                *_stats(trip),
                float(previous[3] != row.venue_code) if previous else np.nan,
                min((abs(r[4] - row.distance) for r in tail), default=np.nan),
                *_stats(venue_trip),
            )
            partnership = (
                *_stats(jocks.get(runner, ())),
                *_stats(trainers.get(yard, ())),
                *_stats(pairs.get(provider, ())),
            )
            feature_rows.append(
                (row.Index, *completion, *transition, *course, *partnership)
            )
    features = (
        pd.DataFrame(feature_rows, columns=["_index", *NEW])
        .set_index("_index")
        .sort_index()
    )
    common.require(len(features) == len(rows), "OBSTACLE_EXT_ALL_HEADS_REQUIRED")
    return rows.reset_index(drop=True).join(features, validate="one_to_one")


def _historical_cards(source):
    manifest = v1._read(inputs.LONG / "manifest.json", "manifest_sha")
    common.require(
        common.file_sha(inputs.LONG / "manifest.json")
        == source["original_long_manifest"]["sha256"],
        "OBSTACLE_EXT_LONG_SOURCE_CHANGED",
    )
    frames = []
    for year in manifest["years"].values():
        ref = year["files"]["features"]
        f = inputs.LONG / ref["path"]
        common.require(
            common.file_sha(f) == ref["sha256"], "OBSTACLE_EXT_CARD_SOURCE_CHANGED"
        )
        card = pd.read_parquet(f, columns=[*CARD, "track_code", "entry_status"])
        frames.append(
            card.loc[card.track_code.eq(3) & card.entry_status.eq("started"), CARD]
        )
    return pd.concat(frames, ignore_index=True)


def _observed(source, history):
    saved = v1._read(inputs.MORNING / "manifest.json", "manifest_sha")
    common.require(
        common.file_sha(inputs.MORNING / "manifest.json")
        == source["original_morning_manifest"]["sha256"],
        "OBSTACLE_EXT_MORNING_SOURCE_CHANGED",
    )
    supplement = v1._read(SUPPLEMENT / "manifest.json", "manifest_sha")
    common.require(
        supplement["parent_manifest_sha"] == source["manifest_sha"]
        and supplement["parent_morning_input"]
        == source["files"]["morning-features.parquet"],
        "OBSTACLE_EXT_MORNING_LABEL_SOURCE_CHANGED",
    )
    fields = inputs._read(inputs.MORNING, saved["files"]["features.parquet"])
    fields = fields.loc[
        fields.track_code.eq(3) & fields.entry_status.eq("started"), CARD
    ]
    features = pd.read_parquet(
        v1._manifest_file(DATASET, source, "morning-features.parquet")
    )
    labels = pd.read_parquet(
        v1._manifest_file(SUPPLEMENT, supplement, "morning-labels.parquet")
    )
    rows = (
        features.merge(labels, on=keys, validate="one_to_one")
        .sort_values([*keys[:2], "horse_number"])
        .reset_index(drop=True)
    )
    common.require(
        len(rows) == len(features) == len(labels) and rows.training_eligible.all(),
        "OBSTACLE_EXT_MORNING_FIELDS_MISSING",
    )
    ready = datetime.fromisoformat(source["archive_ready_at"])
    parts, proof = [], {}
    for stamp, frame in rows.groupby("race_date", sort=True):
        dates = source["morning_form"][stamp]
        cutoff = datetime.fromisoformat(dates["cutoff"])
        runs, refs = inputs.production_history(
            inputs.ROOT,
            date.fromisoformat(stamp),
            cutoff,
            history,
            archive_ready_at=ready,
        )
        common.require(
            refs == dates["formal_sed"], "OBSTACLE_EXT_MORNING_RECENT_CHANGED"
        )
        part_card = fields.loc[fields.race_date.eq(stamp)]
        proof[stamp] = refs
        parts.append(extension(frame.reset_index(drop=True), part_card, runs))
    return pd.concat(parts, ignore_index=True), proof, supplement["manifest_sha"]


def _protocol():
    cases = [
        {"method": "tree", "group": block, "share": share}
        for block, share in product(TREE, (0.25, 0.50, 0.75, 1.0))
    ]
    cases.extend(
        {
            "method": "completion",
            "group": group,
            "strength": strength,
            "profile": profile,
        }
        for group, strength, profile in product(
            ("absolute", "incremental"),
            (-1.0, -0.5, 0.25, 0.5, 1.0, 2.0),
            ("all_fields", "at_most_three_starts", "first_verified_jump"),
        )
    )
    return [{**x, "id": common.digest(x)} for x in cases]


def _quality(rows, pred, base, *, bounds=False):
    if bounds:
        return v1._quality(rows, pred, {"v1": base})
    layout = v1.labels._fast_layout(rows)
    values = v1.evaluation._events(rows, pred, layout)
    return {key: float(total.sum() / n.sum()) for key, (total, n) in values.items()}


def _risk(train, test):
    label = train.result_status.eq("finished").to_numpy()
    priors = []
    for columns in (BASE_RISK, [*BASE_RISK, *NEW]):
        transformer = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=500),
        ).fit(train[columns], label)
        prediction = transformer.decision_function(test[columns])
        priors.append(np.log(np.clip(expit(prediction), 0.05, 0.999)))
    return {"absolute": priors[1], "incremental": priors[1] - priors[0]}


def _predictions(train, tune, test, estimator, spec, recipe, cases):
    baseline = v1._probabilities(estimator, test, spec)
    raw = estimator.predict(
        v1._matrix(test, spec["numeric"]), raw_score=True, num_threads=1
    )
    sizes = v1.ranking.race.sizes_from_ids(test.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    x = {}
    groups = sorted({case["group"] for case in cases if case["method"] == "tree"})
    for group in groups:
        a, params = v1._model(train, tune, recipe, [*inputs.FEATURES, *TREE[group]])
        x[group] = v1._probabilities(a, test, params)
    hazards = _risk(train, test)
    verified = test.jump_starts.to_numpy()
    guards = {
        "all_fields": np.ones(len(test), dtype=bool),
        "at_most_three_starts": verified <= 3,
        "first_verified_jump": verified == 0,
    }
    predictions = {}
    for case in cases:
        if case["method"] == "tree":
            p = baseline + case["share"] * (x[case["group"]] - baseline)
        else:
            shift = np.where(guards[case["profile"]], hazards[case["group"]], 0)
            p = v1.v7._marginals(
                raw + shift * case["strength"], sizes, spec["temperatures"]
            )
        common.require(
            np.isfinite(p).all()
            and (p >= 0).all()
            and (p <= 1).all()
            and (np.diff(p, axis=1) >= -1e-10).all()
            and np.allclose(
                np.add.reduceat(p, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0
            ),
            "OBSTACLE_EXT_PROBABILITY_MASS",
        )
        predictions[case["id"]] = p
    return baseline, predictions


def _emission(store, key, rows, base, predictions):
    records = {
        f"{name}_{head}": p[:, i]
        for name, p in {"v1": base, **predictions}.items()
        for i, head in enumerate(HEADS)
    }
    output = rows[keys].assign(**records)
    return store.write_parquet(f"{key}/predictions.parquet", output)


def _order(code, development):
    delta = [
        years["rules"][code][m] / years["v1"][m] - 1
        for years in development.values()
        for m in metrics
    ]
    return max(delta), sum(delta), code


def run(output):
    store = ArtifactStore(output.resolve())
    manifest = v1._read(DATASET / "manifest.json", "manifest_sha")
    release = v1._read(BASELINE / "manifest.json", "release_sha")
    archive = v1._read(BASELINE / "evaluation.json", "evaluation_sha")
    common.require(
        release["data_sha"] == manifest["manifest_sha"]
        and release["evaluation_sha"] == archive["evaluation_sha"]
        and release["same_day_win_or_place_odds"] is False,
        "OBSTACLE_EXT_BASELINE_CHANGED",
    )
    for name, sha in release["code_sha"].items():
        common.require(
            common.file_sha(inputs.ROOT / name) == sha,
            "OBSTACLE_EXT_BASELINE_CODE_CHANGED",
        )
    recipe = release["recipe"]
    rows, _ = v1._dataset_rows(DATASET, manifest)
    history = pd.read_parquet(v1._manifest_file(DATASET, manifest, "history.parquet"))
    frames = extension(rows, _historical_cards(manifest), history)
    cases = _protocol()
    registration = common.seal(
        {
            "release_sha": release["release_sha"],
            "dataset_sha": manifest["manifest_sha"],
            "code_sha": common.file_sha(Path(__file__)),
            "development": list(v1.DEVELOPMENT),
            "confirmation": [*v1.CONFIRMATION, "morning"],
            "feature_blocks": BLOCKS,
            "rules": cases,
            "current_race_market_features": False,
            "past_lag_days": inputs.LAG_DAYS,
            "selection": "Choose up to one candidate per method and feature group by minimax relative loss across 2021–23; resolve ties by summed relative differences, then SHA.",
            "adoption_gate": "Same complete fields as exact V1 vintages; require lower pooled and per-cohort win, top2 and paid-place loss. Six morning fields are descriptive, and confirmation periods have been seen in prior research.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def annual(year, rules):
        test = frames.loc[frames.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        train, tune = v1._training(
            frames, year, date.fromisoformat(test.race_date.min()), recipe["window"]
        )
        model, spec = v1._model(train, tune, recipe, inputs.FEATURES)
        base, items = _predictions(train, tune, test, model, spec, recipe, rules)
        return test, base, items

    development = {}
    for year in v1.DEVELOPMENT:
        test, base, items = annual(year, cases)
        development[str(year)] = {
            "races": test.race_id.nunique(),
            "v1": _quality(test, base, base),
            "rules": {k: _quality(test, p, base) for k, p in items.items()},
        }
        print(year, "development", len(items), "candidates", flush=True)
    store.write_json("development.json", development)
    selection = {}
    for method, group in dict.fromkeys((c["method"], c["group"]) for c in cases):
        in_group = [c for c in cases if (c["method"], c["group"]) == (method, group)]
        winner = min(in_group, key=lambda c: _order(c["id"], development))
        selection[f"{method}/{group}"] = winner
    chosen = list(selection.values())
    freeze = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "candidates": selection,
        },
        "selection_sha",
    )
    store.write_json("selection.json", freeze)
    results, archived, baseline, pooled = {}, [], [], defaultdict(list)
    for year in v1.CONFIRMATION:
        test, base, items = annual(year, chosen)
        actual = _quality(test, base, base)
        expected = archive["holdouts"][str(year)]["metrics"]["candidate"]
        common.require(
            all(abs(actual[m] - expected[m]) <= 5e-15 for m in metrics)
            and test.race_id.nunique() == archive["holdouts"][str(year)]["races"],
            "OBSTACLE_EXT_V1_ANNUAL_NOT_REPRODUCED",
        )
        _emission(store, year, test, base, items)
        archived.append(test)
        baseline.append(base)
        for code, prediction in items.items():
            pooled[code].append(prediction)
        results[str(year)] = {
            code: _quality(test, p, base, bounds=True) for code, p in items.items()
        }
        print(year, "confirmed", len(items), "candidates", flush=True)
    results["historical_pooled"] = {
        code: _quality(
            pd.concat(archived, ignore_index=True),
            np.concatenate(parts),
            np.concatenate(baseline),
            bounds=True,
        )
        for code, parts in pooled.items()
    }
    observed, proof, settlement_sha = _observed(manifest, history)
    cutoff = date.fromisoformat(archive["deployment_requested_date"])
    train, tune = v1._training(frames, cutoff.year + 1, cutoff, recipe["window"])
    stored_spec = common.read(v1._manifest_file(BASELINE, release, "model-inputs.json"))
    model = v1.lgb.Booster(
        model_file=str(v1._manifest_file(BASELINE, release, "model.txt"))
    )
    base, items = _predictions(
        train, tune, observed, model, stored_spec, recipe, chosen
    )
    common.require(
        len(observed) == 65
        and observed.race_id.nunique() == 6
        and hashlib.sha256(base.tobytes()).hexdigest()
        == archive["morning"]["original_morning"]["output_sha256"]
        and tune.race_date.max() < observed.race_date.min(),
        "OBSTACLE_EXT_V1_MORNING_NOT_REPRODUCED",
    )
    _emission(store, "morning", observed, base, items)
    results["morning"] = {
        code: _quality(observed, p, base, bounds=True) for code, p in items.items()
    }
    passes = {
        key: [
            code
            for code, entry in values.items()
            if all(
                entry["metrics"]["candidate"][m] < entry["metrics"]["v1"][m]
                for m in metrics
            )
        ]
        for key, values in results.items()
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": freeze["selection_sha"],
                "morning_settlement_sha": settlement_sha,
                "morning_history_receipts": proof,
                "v1_control": "Historical V1 fitted from sealed recipe using identical fold and feature data and verified against archived three-metric scores and field counts; live V1 loaded from released booster and exact morning forecast bytes verified.",
                "original_annual_input_availability_proven": False,
                "fresh_prospective_holdout": False,
                "total_candidates": len(cases),
                "results": results,
                "passes_all_three": passes,
                "passes_every_period": sorted(
                    set.intersection(*(set(x) for x in passes.values()))
                ),
                "outputs": {
                    str(path.relative_to(store.root)): common.file_sha(path)
                    for path in store.root.rglob("*")
                    if path.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
