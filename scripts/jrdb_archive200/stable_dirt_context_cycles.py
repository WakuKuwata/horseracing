"""Run 100 chronological dirt experiments with strictly lagged tactical context."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_context_features as context
from . import stable_dirt_three_year_rounds as old

c, flat, source, KEYS, HEADS = old.c, old.flat, old.source, old.KEYS, old.HEADS
OUT = source.OUT.with_name("stable-dirt-context-cycles-20261204-v1")
FEATURES = tuple(key for cols in context.GROUPS.values() for key in cols)
METHODS = (
    "ordinal_shape",
    "reliable_and_sparse",
    "distance_and_field",
    "course_shrinkage",
    "target_boundary",
    "ranked_pair_response",
    "seasonal_regime",
    "winner_contrast",
    "joint_ordinal_error",
    "low_support_regularization",
)
ROUNDS = tuple(product(context.GROUPS, METHODS))
SHARE = 0.55


def _source_tapes(pins):
    read = flat.production._doc
    historical = read(source.OUT / "report.json", "report_sha", pins)
    existing = read(old.base.inputs.OUT / "report.json", "report_sha", pins)
    full = flat.production._table(
        source.OUT / "historical.parquet", historical["historical_prediction_sha"], pins
    )
    existing = {
        status: flat.production._table(
            old.base.inputs.OUT / f"{status}.parquet",
            existing["predictions_sha"][f"{status}.parquet"],
            pins,
        )
        for status in ("warmup", "development", "reserve", "morning")
    }
    warm, reserve, morning = (existing[k] for k in ("warmup", "reserve", "morning"))
    prior = existing["development"].loc[
        existing["development"].race_date.lt(source.universe.START.isoformat())
    ]
    c.require(
        full.race_id.nunique() == historical["historical_races"] == 4943
        and morning.race_id.nunique() == 60,
        "DIRT_CONTEXT_FULL_REPLAY_COHORT",
    )
    return historical, {
        "warm": warm,
        "prior": prior,
        "archive": full,
        "reserve": reserve,
        "morning": morning,
    }


@threadpool_limits.wrap(limits=1)
def prepare():
    pins = {
        str(Path(name).resolve()): c.file_sha(name)
        for name in (__file__, context.__file__, source.__file__)
    }
    original, tapes = _source_tapes(pins)
    publisher = source.backfill.publisher
    projector = source.backfill.Archive(pins)
    (form, _), additional = projector.official_history(source.universe.END)
    development = pd.concat(
        [frame for key, frame in tapes.items() if key != "morning"], ignore_index=True
    )
    broad = context.project(development, form)
    saved, receipts = [], {}
    release_ready = datetime.fromisoformat(projector.release["archive_ready_at"])
    for day, rows in tapes["morning"].groupby("race_date", sort=True):
        current = date.fromisoformat(day)
        cutoff = datetime.fromisoformat(projector.morning["days"][day]["cutoff"])
        c.require(release_ready <= cutoff, "DIRT_CONTEXT_MORNING_ARCHIVE_TIMING")
        seen = publisher._recent(current - timedelta(days=context.LAG), cutoff)
        visible = pd.concat(
            [
                projector.base_form,
                *(publisher._result_fields(member)[0] for member in seen),
            ],
            ignore_index=True,
        )
        saved.append(context.project(rows, visible))
        receipts[day] = [source.backfill.morning.reference(member) for member in seen]
    saved = pd.concat(saved, ignore_index=True)
    store = ArtifactStore(OUT)
    files = {}
    for label, frame in tapes.items():
        joined = flat._join(
            frame, saved if label == "morning" else broad, list(FEATURES)
        )
        path = store.write_parquet(f"inputs/{label}.parquet", flat._order(joined))
        files[label] = {
            "sha256": c.file_sha(path),
            "races": int(frame.race_id.nunique()),
        }
    return store.write_json(
        "inputs/report.json",
        c.seal(
            {
                "source_sha": original["report_sha"],
                "source_pins": pins,
                "same_day_market_odds_in_predictors": False,
                "additional_form": [
                    source.backfill.morning.reference(m) for m in additional
                ],
                "saved_morning_form_receipts": receipts,
                "races": files,
            },
            "report_sha",
        ),
    )


def _design(cohort, features):
    blocks = {}
    for feature in features:
        raw = cohort.rows[feature].astype(float)
        by_race = raw.groupby(cohort.races, sort=False)
        rank = by_race.rank(pct=True).to_numpy(float)
        center = by_race.transform("median").to_numpy(float)
        scale = by_race.transform("std").to_numpy(float)
        value = raw.to_numpy(float)
        blocks[feature] = np.column_stack(
            (
                np.nan_to_num(2 * rank - 1),
                np.nan_to_num(
                    np.clip((value - center) / np.maximum(scale, 1e-6), -2, 2)
                ),
                ~np.isfinite(value),
            )
        )
    return blocks


def _matrix(cohort, design, hypothesis, method):
    x = np.column_stack([design[k][:, :2] for k in context.GROUPS[hypothesis]])
    ranks = x[:, ::2]
    distance = np.tanh((cohort.rows.distance.to_numpy(float) - 1500) / 250)
    size = np.tanh((cohort.sizes[cohort.races] - 12) / 4)
    step = [x]
    if method == "ordinal_shape":
        step.extend([ranks**2, ranks * abs(ranks)])
    elif method == "distance_and_field":
        step.extend([ranks * distance[:, None], ranks * size[:, None]])
    elif method == "course_shrinkage":
        venue = cohort.rows.race_id.str[4:6].to_numpy()
        step.extend(ranks * (venue == f"{n:02}")[:, None] for n in range(1, 11))
    elif method == "ranked_pair_response":
        step.append(
            np.column_stack(
                [ranks[:, i] * ranks[:, j] for i, j in ((0, 1), (0, 3), (1, 2), (2, 3))]
            )
        )
    elif method == "seasonal_regime":
        phase = cohort.rows.race_date.str[5:7].astype(int).to_numpy() * np.pi / 6
        step.extend((ranks * np.sin(phase[:, None]), ranks * np.cos(phase[:, None])))
    elif method in {"reliable_and_sparse", "low_support_regularization"}:
        present = 1 - np.column_stack(
            [design[k][:, 2] for k in context.GROUPS[hypothesis]]
        )
        step.append((2 * present - 1) * (0.25 * ranks + 0.12))
    return np.column_stack(step)


def _weights(cohort, baseline, matrix, method, anchor):
    cutoff = (date.fromisoformat(anchor) - timedelta(days=8)).isoformat()
    until = cohort.rows.race_date.le(cutoff).to_numpy()
    x = matrix[until]
    p = baseline[until]
    truth = cohort.true[until]
    paid = cohort.depth[until]
    c.require(
        len(x) >= 1000 and cohort.rows.race_date[until].max() <= cutoff,
        "DIRT_CONTEXT_FIT_CUTOFF",
    )
    variance = p * (1 - p)
    age = (
        np.datetime64(cutoff) - cohort.rows.race_date[until].to_numpy("datetime64[D]")
    ).astype(float)
    recent = np.exp2(-age / (370 if method == "seasonal_regime" else 900))
    coefficient = np.zeros((x.shape[1], 4))
    for head in range(3):
        v = variance[:, head]
        err = truth[:, head] - p[:, head]
        w = recent.copy()
        if method == "winner_contrast":
            w *= 1 + 3 * p[:, 0] * (1 - p[:, 0])
        elif method == "joint_ordinal_error":
            w *= np.sqrt(v + 0.06)
        elif method == "target_boundary" and head > 0:
            w *= np.where(paid == head, 1.0, 0.18)
        elif method == "low_support_regularization":
            w *= 0.5 + np.count_nonzero(x, axis=1) / x.shape[1]
        ridge = np.full(x.shape[1], 0.018)
        if method == "course_shrinkage":
            ridge[8:] *= 2.8
        if method == "reliable_and_sparse":
            ridge[8:] *= 1.8
        lhs = (x.T @ (x * (w * (v + 0.025))[:, None])) + np.diag(ridge * w.sum())
        step = np.linalg.solve(lhs, x.T @ (w * err)) / 2
        coefficient[:, : head + 1] += step[:, None]
    return {
        "coefficient": coefficient.tolist(),
        "through": str(cohort.rows.race_date[until].max()),
    }


def _predict(cohort, p, x, weights):
    shift = np.zeros((len(x), 4))
    for anchor, fit in weights.items():
        rows = cohort.anchor == anchor
        shift[rows] = x[rows] @ np.asarray(fit["coefficient"])
    learned = cohort.transform(p, shift)
    return p + SHARE * (learned - p)


def _improves(values):
    return all(float(x) < 0 for x in values.values())


def _tapes(pins):
    info = flat.production._doc(OUT / "inputs/report.json", "report_sha", pins)
    tables = {
        name: flat.production._table(
            OUT / f"inputs/{name}.parquet", item["sha256"], pins
        )
        for name, item in info["races"].items()
    }
    return info, tables


@threadpool_limits.wrap(limits=1)
def run():
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    source_report, tapes = _tapes(pins)
    combined = old.Cohort(
        pd.concat([tapes[x] for x in ("warm", "prior", "archive")], ignore_index=True)
    )
    test = old.Cohort(tapes["archive"])
    saved = old.Cohort(tapes["morning"])
    reserve = old.Cohort(tapes["reserve"])
    warm = old.Cohort(tapes["warm"])
    full_design, test_design, morning_design, old_design, warm_design = (
        _design(panel, FEATURES) for panel in (combined, test, saved, reserve, warm)
    )
    c.require(
        len(set(ROUNDS)) == 100 and len(test.sizes) == 4943, "DIRT_CONTEXT_GOAL_COHORT"
    )
    store = ArtifactStore(OUT)
    reg = c.seal(
        {
            "input_report_sha": source_report["report_sha"],
            "sources": pins,
            "hypotheses": context.GROUPS,
            "rounds": ROUNDS,
            "share": SHARE,
            "selection": ["2024", "2025"],
            "locked_confirmation": ["2026", "2020–21", "saved morning"],
            "same_day_jra_market_odds_allowed": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    reference, working = test.p.copy(), combined.p.copy()
    accepted, receipts = [], []
    for index, (name, method) in enumerate(ROUNDS, 1):
        x = _matrix(combined, full_design, name, method)
        xt = _matrix(test, test_design, name, method)
        weights = {
            anchor: _weights(combined, working, x, method, anchor)
            for anchor in sorted(set(test.anchor))
        }
        candidate = _predict(test, reference, xt, weights)
        delta = old._compare(test, reference, candidate)
        gate = all(_improves(delta[year]) for year in ("2024", "2025"))
        round_doc = c.seal(
            {
                "round": index,
                "hypothesis": name,
                "method": method,
                "fits": weights,
                "races": len(test.sizes),
                "metrics_against_working_parent": delta,
                "working_acceptance": gate,
                "prior_round_sha": receipts[-1]
                if receipts
                else reg["registration_sha"],
            },
            "round_sha",
        )
        store.write_json(f"rounds/{index:03}.json", round_doc)
        receipts.append(round_doc["round_sha"])
        if gate:
            accepted.append(round_doc)
            reference, working = candidate, _predict(combined, working, x, weights)
        if index % 10 == 0 or gate:
            print(
                f"dirt context {index}/100, {len(test.sizes)} races, {len(accepted)} accepted in sequence",
                flush=True,
            )
    lock = c.seal(
        {
            "registration_sha": reg["registration_sha"],
            "rounds": receipts,
            "adopted_research_rounds": [i["round"] for i in accepted],
        },
        "lock_sha",
    )
    store.write_json("locked-chain.json", lock)
    am, reserve_forecast = saved.p.copy(), reserve.p.copy()
    changed = old.Cohort(
        saved.rows.assign(
            win_odds=999.0,
            place_odds=40.0,
            odds10_win=1.01,
            place_low=1.02,
            place_high=330.0,
        )
    )
    changed_design = _design(changed, FEATURES)
    rerun = changed.p.copy()
    for accepted_round in accepted:
        name, method = accepted_round["hypothesis"], accepted_round["method"]
        xs = _matrix(saved, morning_design, name, method)
        am = _predict(saved, am, xs, accepted_round["fits"])
        xm = _matrix(changed, changed_design, name, method)
        rerun = _predict(changed, rerun, xm, accepted_round["fits"])
        xw = _matrix(warm, warm_design, name, method)
        xr = _matrix(reserve, old_design, name, method)
        early_weights = {
            anchor: _weights(warm, warm.p, xw, method, anchor)
            for anchor in sorted(set(reserve.anchor))
        }
        reserve_forecast = _predict(reserve, reserve_forecast, xr, early_weights)
    np.testing.assert_array_equal(am, rerun)
    archive_delta = old._compare(test, test.p, reference)
    am_delta = old._compare(saved, saved.p, am)["all"]
    reserve_delta = old._compare(reserve, reserve.p, reserve_forecast)["all"]
    outputs = {}
    for name, cohort, probability in (
        ("archive", test, reference),
        ("morning", saved, am),
    ):
        path = store.write_parquet(
            f"final/{name}.parquet",
            cohort.rows[KEYS].assign(**dict(zip(HEADS, probability.T, strict=True))),
        )
        outputs[str(path.relative_to(OUT))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "lock_sha": lock["lock_sha"],
                "rounds_completed": len(receipts),
                "historical_races": len(test.sizes),
                "saved_morning_races": len(saved.sizes),
                "historical_delta_vs_adopted": archive_delta,
                "saved_morning_delta_vs_adopted": am_delta,
                "fixed_2020_21_transfer_delta_vs_adopted": reserve_delta,
                "fixed_2020_21_races": len(reserve.sizes),
                "training_recipe_candidate": bool(accepted)
                and all(
                    _improves(results)
                    for results in (
                        archive_delta["all"],
                        archive_delta["2026"],
                        am_delta,
                        reserve_delta,
                    )
                ),
                "published_serving_changed": False,
                "same_day_odds_mutation_bitwise": True,
                "prediction_files": outputs,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    command = parser.parse_args()
    print(prepare() if command.stage == "prepare" else run(), flush=True)
