"""Refit the flat foundation for dirt using point-in-time race-condition transfer."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_rival_base_study as earlier

flat, train, c, scores = earlier.flat, earlier.train, earlier.c, earlier.scores
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = flat.production.ROOT / "stable-dirt-base-transfer-study-20261203-v1"
LAG = 7
TRANSFER = [
    "other_surface_match_rank",
    "other_surface_match_clock",
    "other_surface_near_support",
    "recent_surface_transfer",
    "cross_surface_rank_difference",
    "cross_surface_clock_difference",
]
LOCAL = [
    "trip_matched_form",
    "trip_matched_clock",
    "trip_matched_count",
    "course_matched_form",
    "course_matched_clock",
    "course_matched_count",
    "trip_form_above_generic",
]
CAMPAIGN = [
    "recent_form_level",
    "recent_clock_level",
    "recent_vs_older_form",
    "recent_vs_older_clock",
    "previous_runs_count",
    "prior_trip_variance",
    "prior_rank_dispersion",
    "days_since_dirt_start",
]
FEATURES = TRANSFER + LOCAL + CAMPAIGN
ARMS = {
    "control": (False, []),
    "dirt_only": (True, []),
    "surface_transfer_shared": (False, TRANSFER),
    "local_conditions_dirt": (True, LOCAL),
    "campaign_dirt": (True, CAMPAIGN),
    "all_conditions_dirt": (True, FEATURES),
    "all_conditions_shared": (False, FEATURES),
}
RAW = [*KEYS, "track_code", "distance", "finish_time", "finish_order", "abnormal_code"]


def _days(rows):
    return rows.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _records(raw):
    f = raw.loc[raw.track_code.isin((1, 2))].reset_index(drop=True)
    dates = _days(f)
    horses = pd.Index(f.horse_id.unique())
    code = horses.get_indexer(f.horse_id)
    # Only reordering the index, keeping each source race intact for relative outcomes.
    key = code * 100_000 + dates
    order = np.argsort(key, kind="stable")
    c.require((np.diff(key[order]) > 0).all(), "DIRT_TRANSFER_HISTORY_HORSE_DAY")
    count = f.groupby("race_id", sort=False).horse_number.transform("size").to_numpy()
    rank = f.finish_order.to_numpy(float, na_value=np.nan)
    trip = f.distance.to_numpy(float, na_value=np.nan)
    rate = f.finish_time.to_numpy(float, na_value=np.nan) * 1000 / trip
    valid = (
        (rank >= 1) & (rank <= count) & ~f.abnormal_code.isin((3, 4, 5, 6)).to_numpy()
    )
    quality = np.where(valid, 0.5 - (rank - 1) / np.maximum(1, count - 1), np.nan)
    rate = pd.Series(np.where(valid & (rate >= 45) & (rate <= 95), rate, np.nan))
    clock = ((rate.groupby(f.race_id, sort=False).transform("median") - rate) / 4).clip(
        -1.5, 1.5
    )
    return (
        horses,
        code,
        dates,
        order,
        key[order],
        trip,
        f.track_code.to_numpy(int),
        f.race_id.str[4:6].to_numpy(),
        quality,
        clock.to_numpy(float),
    )


def _project(cards, raw):
    (
        horses,
        codes,
        days,
        order,
        ordered_keys,
        distance,
        surface,
        venue,
        quality,
        clock,
    ) = _records(raw)
    target = horses.get_indexer(cards.horse_id)
    stamps = _days(cards)
    target_distance = cards.distance.to_numpy(float)
    target_surface = cards.track_code.to_numpy(int)
    target_venue = cards.race_id.str[4:6].to_numpy()
    values = np.zeros((len(cards), len(FEATURES)))
    for start in range(0, len(cards), 20_000):
        j = slice(start, start + 20_000)
        offsets = np.searchsorted(
            ordered_keys, target[j] * 100_000 + stamps[j] - LAG, side="right"
        )
        attempts = offsets[:, None] - np.arange(1, 11)
        past = order[attempts.clip(min=0)]
        elapsed = stamps[j, None] - days[past]
        known = (attempts >= 0) & (target[j, None] == codes[past])
        c.require((elapsed[known] >= LAG).all(), "DIRT_TRANSFER_UNAVAILABLE_RESULT")
        known &= elapsed <= 660
        current = surface[past] == target_surface[j, None]
        same, other = known & current, known & ~current
        recent = np.exp2(-elapsed.clip(0, 660) / 170)
        trip = np.exp(-abs(np.log(distance[past] / target_distance[j, None])) / 0.20)
        trip = np.nan_to_num(trip)
        course = venue[past] == target_venue[j, None]
        rank, time = quality[past], clock[past]

        def mean(x, w):
            w = w * np.isfinite(x)
            return (w * np.nan_to_num(x)).sum(axis=1) / (1.2 + w.sum(axis=1))

        generic, local, away = (
            recent * same,
            recent * same * trip,
            recent * other * trip,
        )
        rank_same, time_same = mean(rank, generic), mean(time, generic)
        instant = recent * known * (np.arange(10) < 2)
        earlier_runs = recent * known * (np.arange(10) >= 2)
        combined = recent * known
        average = mean(rank, combined)
        rest = np.where(same, elapsed, 700).min(axis=1)
        values[j] = np.column_stack(
            (
                mean(rank, away),
                mean(time, away),
                np.log1p(away.sum(axis=1)),
                other[:, 0].astype(float),
                mean(rank, away) - rank_same,
                mean(time, away) - time_same,
                mean(rank, local),
                mean(time, local),
                np.log1p(local.sum(axis=1)),
                mean(rank, local * course),
                mean(time, local * course),
                np.log1p((local * course).sum(axis=1)),
                mean(rank, local) - rank_same,
                average,
                mean(time, combined),
                mean(rank, instant) - mean(rank, earlier_runs),
                mean(time, instant) - mean(time, earlier_runs),
                np.log1p(combined.sum(axis=1)),
                mean(
                    np.square(np.log(distance[past] / target_distance[j, None])),
                    combined,
                ),
                mean(np.square(rank - average[:, None]), combined),
                np.log1p(rest),
            )
        )
    c.require(np.isfinite(values).all(), "DIRT_TRANSFER_NONFINITE")
    return cards.assign(**dict(zip(FEATURES, values.T, strict=True)))


def _load(pins):
    rows, morning, clock_history, archive, manifest, numeric, cats, limit = (
        flat._inputs(pins)
    )
    active, comparison = flat.production.load(pins)
    path = flat.refinement.RELEASE / "form.parquet"
    raw = pd.read_parquet(path, columns=RAW)
    rows = _project(rows, raw)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, clock_history).T, strict=True))
    )
    observed, proof = flat._clock_morning(
        morning, comparison, clock_history, archive, manifest
    )
    saved = []
    for stamp, frame in observed.groupby("race_date", sort=False):
        when = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        recent = earlier.publisher._recent(when - timedelta(days=LAG), cutoff)
        c.require(
            all(
                v[stamp]["formal_sed"]
                == [earlier.publisher.morning.reference(m) for m in recent]
                for v in proof.values()
            ),
            "DIRT_TRANSFER_MORNING_RECEIPTS",
        )
        confirmed = raw.loc[
            raw.race_date.between(
                (when - timedelta(days=660)).isoformat(),
                (when - timedelta(days=LAG)).isoformat(),
            )
        ]
        raw_day = pd.concat(
            [confirmed, *(earlier.publisher._result_fields(m)[0][RAW] for m in recent)],
            ignore_index=True,
        )
        saved.append(_project(frame, raw_day))
    return (
        rows,
        pd.concat(saved, ignore_index=True),
        numeric + flat.CLOCK,
        cats,
        comparison,
        active,
        proof,
        limit,
    )


def _batch(rows, morning, bounds, specs, names, store, config):
    anchor = bounds["anchor"]
    learn, tune = train._split(rows, "flat", bounds, config, rows.race_date.max())
    test = rows.loc[
        rows.race_date.ge(anchor)
        & rows.race_date.lt(bounds["next_anchor"])
        & rows.track_code.eq(2)
    ]
    observed = morning.loc[
        morning.race_date.ge(anchor)
        & morning.race_date.lt(bounds["next_anchor"])
        & morning.track_code.eq(2)
    ]
    prediction, proof = {}, {}
    for name in names:
        only, extra = ARMS[name]
        if name == "control":
            estimator, spec = earlier._lookup({}, anchor)
            c.require(
                spec["numeric"] == specs["numeric"]
                and estimator.current_iteration() == 82,
                "DIRT_TRANSFER_ADOPTED_BASE",
            )
        else:
            selection = {**specs, "numeric": specs["numeric"] + extra}
            model, spec = train._fit_flat(
                learn.loc[learn.track_code.eq(2)] if only else learn,
                tune.loc[tune.track_code.eq(2)] if only else tune,
                selection,
                date.fromisoformat(anchor),
            )
            name_root = f"models/{anchor}/{name}"
            model_path = store.write_bytes(
                f"{name_root}/model.txt", model.model_to_string().encode()
            )
            inputs = store.write_json(f"{name_root}/model-inputs.json", spec)
            estimator = lgb.Booster(model_file=str(model_path))
            proof[name] = {
                str(p.relative_to(store.root)): c.file_sha(p)
                for p in (model_path, inputs)
            }
        output = flat._predict(estimator, test, spec)
        saved = None
        if len(observed):
            saved = flat._predict(estimator, observed, spec)
            mutant = observed.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
            np.testing.assert_array_equal(
                saved[HEADS], flat._predict(estimator, mutant, spec)[HEADS]
            )
        prediction[name] = output, saved
        print(anchor, name, flush=True)
    return prediction, proof


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    config = train.policy()
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, earlier.__file__, train.__file__, train.CONFIG)
    }
    study_years = ("2024", "2025")
    anchors = {
        year: [train.period(date(int(year), m, 1), config) for m in (1, 7)]
        for year in (*study_years, "2026")
    }
    for sets in anchors.values():
        for rules in sets:
            earlier._lookup(pins, rules["anchor"])
    rows, morning, numeric, categorical, controls, active, refs, limit = _load(pins)
    specs = {
        "numeric": numeric,
        "categorical": categorical,
        "recipe": {
            **flat.refinement.PROFILES["deep"],
            **config["flat_recipe"]["tree_overrides"],
        },
    }
    registration = c.seal(
        {
            "sources": pins,
            "arms": ARMS,
            "anchors": anchors,
            "reference": specs,
            "as_of_history_days": LAG,
            "historic_source_limit": limit,
            "serving_reference": active,
            "same_day_jra_odds_used": False,
            "selection": "2024–2025, all 3 points gain then minimax; confirm three fixed finalists in 2026 and AM",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits = {}
    dirt = {"dirt": controls["dirt"]}

    def stage(years, names):
        parts = []
        for y in years:
            for rules in anchors[y]:
                values, fitting = _batch(
                    rows, morning, rules, specs, names, store, config
                )
                parts.append(values)
                fits[rules["anchor"]] = fitting
        return scores._combine(parts)

    development = scores._summaries(
        scores._panels(dirt, study_years), stage(study_years, list(ARMS))
    )
    candidates = {
        k: v["vs_halfyear_foundation"]["pooled"]
        for k, v in development["dirt"].items()
        if k != "control"
    }
    chosen = sorted(
        candidates,
        key=lambda n: (
            not candidates[n]["all_three_improved"],
            max(
                candidates[n]["delta"][m] / candidates[n]["reference"][m]
                for m in scores.METRICS
            ),
            n,
        ),
    )[:3]
    selection = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selected": chosen,
            "development": development,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    predictions = stage(("2026",), ["control", *chosen])
    confirmation = scores._summaries(
        scores._panels(dirt, ("2026", "morning")), predictions
    )
    files = {}
    for name, (past, now) in predictions.items():
        for role, frame in (("archive", past), ("morning", now)):
            path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            files[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development": development,
                "confirmation": confirmation,
                "fits": fits,
                "prediction_sha": files,
                "morning_receipts": refs,
                "same_day_odds_mutation_invariance": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
