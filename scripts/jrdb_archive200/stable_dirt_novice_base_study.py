"""Refit the dirt foundation with leave-horse-out lineage and human context."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_rival_base_study as structure

flat, scores, train, c = structure.flat, structure.scores, structure.train, structure.c
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = flat.production.ROOT / "stable-dirt-novice-base-study-20261203-v1"
PERIODS = ("2024", "2025")
LAG = 30
GROUPS = {
    "sire_track_trip": ["sire_line", "track_code", "trip_band"],
    "damsire_track_trip": ["damsire_line", "track_code", "trip_band"],
    "sire_young": ["sire_line", "track_code", "age_band", "experience_band"],
    "damsire_young": ["damsire_line", "track_code", "age_band", "experience_band"],
    "trainer_novice": ["trainer_id", "track_code", "experience_band", "age_band"],
    "pair_novice": ["jockey_id", "trainer_id", "track_code", "experience_band"],
    "trainer_local": ["trainer_id", "track_code", "venue_code", "trip_band"],
}
SIGNALS = ("win", "top2", "top3", "rank_surprise")
TRAINING = ("finish_order", "win", "top2", "top3")
INPUT_COLUMNS = (
    "sire_line",
    "damsire_line",
    "trainer_id",
    "jockey_id",
    "venue_code",
    "track_code",
    "relative_idm_rank",
    "form_surface_starts",
    "distance",
    "age",
    "field_size",
)
BLOCKS = {
    "lineage_trip": ("sire_track_trip", "damsire_track_trip"),
    "lineage_young": ("sire_young", "damsire_young"),
    "connections": ("trainer_novice", "pair_novice", "trainer_local"),
}
ARMS = {
    "control": ((), False),
    "lineage_trip": (("lineage_trip",), False),
    "lineage_young": (("lineage_young",), False),
    "connections": (("connections",), False),
    "lineage_and_connections": (tuple(BLOCKS), False),
    "lineage_and_connections_dirt_only": (tuple(BLOCKS), True),
}


def _contexts(rows):
    starts = rows.form_surface_starts.to_numpy(float, na_value=np.nan)
    age = rows.age.to_numpy(float, na_value=np.nan)
    trip = rows.distance.to_numpy(float, na_value=np.nan)
    return rows.assign(
        trip_band=np.digitize(trip, [1310, 1810, 2110]),
        age_band=np.digitize(age, [2.5, 3.5, 4.5]),
        experience_band=np.digitize(np.nan_to_num(starts), [0.5, 2.5, 6.5]),
    )


def _measure(rows):
    size = rows.field_size.to_numpy(float)
    rank = rows.finish_order.to_numpy(float, na_value=np.nan)
    normalized = 0.5 - (np.nan_to_num(rank, nan=99).clip(1, size) - 1) / (size - 1)
    idm = rows.relative_idm_rank.to_numpy(float, na_value=np.nan)
    return rows.assign(
        win=rows.win.to_numpy(float) - (1 / size),
        top2=rows.top2.to_numpy(float) - (2 / size),
        top3=rows.top3.to_numpy(float) - (3 / size),
        rank_surprise=normalized - 0.6 * (np.nan_to_num(idm, nan=0.5) - 0.5),
    )


def _dates(rows):
    return rows.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _lagged_totals(history, entries, keys):
    """Return result sums with a 540-day half-life and a 30-day source lag."""
    h = history[list(keys)].copy()
    q = entries[list(keys)].copy()
    known, request = h.notna().all(axis=1), q.notna().all(axis=1)
    h, q = h.loc[known].copy(), q.loc[request].copy()
    anchor = np.datetime64("2016-01-01", "D").astype(np.int64)
    dated, target = _dates(history)[known] - anchor, _dates(entries)[request] - anchor
    w = np.exp2(dated / 540)
    for key in keys:
        codes, _ = pd.factorize(pd.concat([h[key], q[key]], ignore_index=True))
        h[key], q[key] = codes[: len(h)], codes[len(h) :]
    sums = ["support", *SIGNALS]
    observed = history.loc[known, list(SIGNALS)].to_numpy(float) * w[:, None]
    h = h.assign(
        ready=dated + LAG,
        **dict(zip(sums, np.column_stack((w, observed)).T, strict=True)),
    )
    daily = (
        h.groupby([*keys, "ready"], sort=False, as_index=False)[sums]
        .sum()
        .sort_values("ready")
    )
    daily[sums] = daily.groupby(list(keys), sort=False)[sums].cumsum()
    ordered = q.assign(target=target, slot=np.flatnonzero(request)).sort_values(
        "target"
    )
    selected = pd.merge_asof(
        ordered,
        daily,
        by=list(keys),
        left_on="target",
        right_on="ready",
        direction="backward",
    )
    c.require(
        selected.ready.dropna().le(selected.target[selected.ready.notna()]).all(),
        "DIRT_NOVICE_FUTURE_OUTCOME",
    )
    result = np.zeros((len(entries), len(sums)))
    result[selected.slot.to_numpy(int)] = (
        selected[sums].fillna(0).to_numpy(float)
        * np.exp2(-selected.target.to_numpy() / 540)[:, None]
    )
    return result


def _project(history, entries):
    history, entries = _measure(_contexts(history)), _contexts(entries)
    numbers = {}
    counts = np.nan_to_num(entries.form_surface_starts.to_numpy(float, na_value=np.nan))
    for name, keys in GROUPS.items():
        others = _lagged_totals(history, entries, keys) - _lagged_totals(
            history, entries, [*keys, "horse_id"]
        )
        support = others[:, 0].clip(min=0)
        average = others[:, 1:] / (support[:, None] + 12)
        numbers.update(
            {
                f"peer_{name}_{kind}": value
                for kind, value in zip(SIGNALS, average.T, strict=True)
            }
        )
        numbers[f"peer_{name}_support"] = np.log1p(support)
        numbers[f"peer_{name}_novice_rank"] = average[:, -1] / (1 + counts)
    return entries.assign(**numbers)


def _columns(blocks):
    return [
        f"peer_{group}_{m}"
        for block in blocks
        for group in BLOCKS[block]
        for m in (*SIGNALS, "support", "novice_rank")
    ]


def _load(pins):
    rows, morning, clock, archive, manifest, numeric, categorical, limits = (
        flat._inputs(pins)
    )
    source = flat.SOURCE / "features.parquet"
    truth = pd.read_parquet(
        source, columns=list(dict.fromkeys([*KEYS, *INPUT_COLUMNS, *TRAINING]))
    )
    for frame in (rows, morning):
        c.require(
            set(INPUT_COLUMNS).issubset(frame), "DIRT_NOVICE_NATIVE_INPUT_COLUMNS"
        )
    c.require(
        truth.race_date.max()
        >= (
            date.fromisoformat(morning.race_date.max()) - timedelta(days=LAG)
        ).isoformat()
        and all(
            datetime.fromisoformat(archive["archive_ready_at"])
            <= datetime.fromisoformat(day["cutoff"])
            for day in manifest["days"].values()
        ),
        "DIRT_NOVICE_MORNING_PRIOR_COVERAGE",
    )
    active, controls = flat.production.load(pins)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, clock).T, strict=True))
    )
    morning, refs = flat._clock_morning(morning, controls, clock, archive, manifest)
    projected = _project(truth, pd.concat([rows, morning], ignore_index=True))
    historic, now = projected.iloc[: len(rows)], projected.iloc[len(rows) :]
    return (
        historic,
        now,
        numeric + flat.CLOCK,
        categorical,
        {"dirt": controls["dirt"]},
        active,
        refs,
        limits,
    )


def _batch(rows, saved, rules, columns, categories, names, store, config):
    anchor = rules["anchor"]
    train_rows, tune_rows = train._split(
        rows, "flat", rules, config, rows.race_date.max()
    )
    test = rows.loc[
        rows.race_date.ge(anchor)
        & rows.race_date.lt(rules["next_anchor"])
        & rows.track_code.eq(2)
    ]
    morning = saved.loc[
        saved.race_date.ge(anchor)
        & saved.race_date.lt(rules["next_anchor"])
        & saved.track_code.eq(2)
    ]
    recipe = {
        **flat.refinement.PROFILES["deep"],
        **config["flat_recipe"]["tree_overrides"],
    }
    predictions, fits = {}, {}
    for name in names:
        blocks, only_dirt = ARMS[name]
        if name == "control":
            model, spec = structure._lookup({}, anchor)
            c.require(
                model.current_iteration() == 82 and spec["numeric"] == columns,
                "DIRT_NOVICE_FROZEN_CONTROL",
            )
        else:
            learn = (
                train_rows.loc[train_rows.track_code.eq(2)] if only_dirt else train_rows
            )
            calibrate = (
                tune_rows.loc[tune_rows.track_code.eq(2)] if only_dirt else tune_rows
            )
            model, spec = train._fit_flat(
                learn,
                calibrate,
                {
                    "numeric": columns + _columns(blocks),
                    "categorical": categories,
                    "recipe": recipe,
                },
                date.fromisoformat(anchor),
            )
            stem = f"models/{anchor}/{name}"
            path = store.write_bytes(
                f"{stem}/model.txt", model.model_to_string().encode()
            )
            inputs = store.write_json(f"{stem}/model-inputs.json", spec)
            fits[name] = {
                str(k.relative_to(store.root)): c.file_sha(k) for k in (path, inputs)
            }
            model = lgb.Booster(model_file=str(path))
        observed = flat._predict(model, morning, spec) if len(morning) else None
        if observed is not None:
            alternative = morning.assign(
                **train.hurdle.baseline.deployed.PRICE_MUTATION
            )
            np.testing.assert_array_equal(
                observed[HEADS], flat._predict(model, alternative, spec)[HEADS]
            )
        predictions[name] = flat._predict(model, test, spec), observed
        print(anchor, name, flush=True)
    return predictions, fits


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    config = train.policy()
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, structure.__file__, train.__file__, train.CONFIG)
    }
    rules = {
        y: [train.period(date(int(y), m, 1), config) for m in (1, 7)]
        for y in (*PERIODS, "2026")
    }
    for windows in rules.values():
        for window in windows:
            structure._lookup(pins, window["anchor"])
    rows, morning, columns, categories, controls, active, refs, limits = _load(pins)
    reg = c.seal(
        {
            "source_files": pins,
            "arms": ARMS,
            "groups": GROUPS,
            "feature_lag_days": LAG,
            "decay_half_life_days": 540,
            "horse_before_aggregation_excluded": True,
            "folds": rules,
            "selected_on": PERIODS,
            "baseline": config["flat_recipe"]["id"],
            "serving_reference": active["model_version"],
            "historic_source_limit": limits,
            "same_day_jra_odds_predictor": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    fits = {}

    def fit(periods, names):
        output = []
        for y in periods:
            for bound in rules[y]:
                outputs, models = _batch(
                    rows, morning, bound, columns, categories, names, store, config
                )
                output.append(outputs)
                fits[bound["anchor"]] = models
        return scores._combine(output)

    dev = scores._summaries(scores._panels(controls, PERIODS), fit(PERIODS, list(ARMS)))
    options = {
        k: v["vs_halfyear_foundation"]["pooled"]
        for k, v in dev["dirt"].items()
        if k != "control"
    }
    chosen = sorted(
        options,
        key=lambda k: (
            not options[k]["all_three_improved"],
            max(
                options[k]["delta"][m] / options[k]["reference"][m]
                for m in scores.METRICS
            ),
            k,
        ),
    )[:3]
    decision = c.seal(
        {
            "registration_sha": reg["registration_sha"],
            "finalists": chosen,
            "development": dev,
        },
        "selection_sha",
    )
    store.write_json("selection.json", decision)
    forecasts = fit(("2026",), ["control", *chosen])
    confirmation = scores._summaries(
        scores._panels(controls, ("2026", "morning")), forecasts
    )
    output_files = {}
    for name, frames in forecasts.items():
        for role, frame in zip(("archive", "morning"), frames, strict=True):
            f = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            output_files[str(f.relative_to(store.root))] = c.file_sha(f)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "selection_sha": decision["selection_sha"],
                "development": dev,
                "confirmation": confirmation,
                "fits": fits,
                "predictions_sha": output_files,
                "baseline_morning_receipts": refs,
                "same_day_odds_mutation_invariance": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
