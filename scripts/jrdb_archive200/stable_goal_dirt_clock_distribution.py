"""Learn dirt time-derived location and uncertainty, then compare joint ranks."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_replay as replay
from . import stable_goal_availability_train as protocol
from . import stable_rank_dispersion_replay as rank_distribution

c, flat, parent = protocol.c, protocol.flat, protocol.parent
KEYS, HEADS, LABELS = protocol.KEYS, protocol.HEADS, protocol.LABELS
OUT = protocol.OUT.with_name("stable-goal-dirt-clock-distribution-20261204-v1")
ARMS = ("current", "mean_only", "mean_and_scale")
NEW_WEIGHT = 0.25
MODEL_COLUMNS = (
    "distance",
    "field_size",
    "frame",
    "carried_weight",
    "idm",
    "age",
    "previous_finish_order",
    "previous_days_ago",
    "previous_top3_rate_last3_observed",
    "form_time_gap_km_last",
    "form_time_gap_km_mean3",
    "form_last3f_frac_last",
    "form_last3f_frac_mean3",
    "form_first3f_frac_last",
    "form_first3f_frac_mean3",
    "form_finish_frac_last",
    "form_finish_frac_mean3",
    "form_last_same_surface",
    "form_surface_top3_mean3",
    "form_surface_starts",
    "form_last_distance_gap",
    "relative_idm_rank",
    "relative_idm_gap",
    "relative_last_clock_rank",
    "past_relative_clock_rank_300d",
    "past_field_clock_spread_300d",
    "cyb_workout_index",
    "cyb_finish_index",
    "cha_workout_days_ago",
)
CATEGORIES = ("venue_code", "joken_code", "grade_code", "sex_code")
MODEL_OPTIONS = {
    "objective": "regression",
    "num_leaves": 11,
    "min_data_in_leaf": 140,
    "learning_rate": 0.06,
    "lambda_l2": 8,
    "verbosity": -1,
    "num_threads": 1,
    "deterministic": True,
    "force_col_wise": True,
}


def _clock_teacher(rows, pins):
    official = parent.margin._join_teacher(rows, pins)
    seconds, incident = parent.margin.TEACHER
    rate = official[seconds] / (official.distance.astype(float) / 1000)
    measurable = rate.where(
        rate.between(44, 96) & ~official[incident].isin((3, 4, 5, 6))
    )
    fields = measurable.groupby(official.race_id, sort=False)
    return (
        (fields.transform("median") - measurable)
        .clip(-3, 3)
        .where(fields.transform("count").ge(3))
    )


def _regress(rows, target, rounds):
    good = target.notna()
    c.require(good.sum() > 1000, "GOAL_DIRT_CLOCK_TEACHER_COVERAGE")
    learn = rows.loc[good]
    maps, values = category_maps(learn, list(CATEGORIES))
    spec = {
        "numeric": list(MODEL_COLUMNS),
        "categorical": list(CATEGORIES),
        "cat_maps": maps,
        "observed_categories": values,
    }
    booster = lgb.train(
        MODEL_OPTIONS,
        lgb.Dataset(
            design_matrix(learn, spec),
            label=target.loc[good].to_numpy(float),
            feature_name=[*MODEL_COLUMNS, *CATEGORIES],
            categorical_feature=list(CATEGORIES),
        ),
        num_boost_round=rounds,
    )
    return booster, spec


def _expected(rows, bundle):
    model, spec = bundle
    return model.predict(design_matrix(rows, spec), num_threads=1)


def _fit(rows, bounds, config, pins):
    learn, tune = parent.train._split(
        rows, "flat", bounds, config, rows.race_date.max()
    )
    learn = learn.loc[learn.track_code.eq(2)].reset_index(drop=True)
    tune = tune.loc[tune.track_code.eq(2)].reset_index(drop=True)
    y_train, y_calibration = _clock_teacher(learn, pins), _clock_teacher(tune, pins)
    center = _regress(learn, y_train, 65)
    expected = pd.Series(_expected(tune, center), index=tune.index)
    residual = y_calibration - (
        expected - expected.groupby(tune.race_id).transform("median")
    )
    squared = residual.pow(2).clip(0.01, 6.25)
    scale = _regress(tune, np.log(squared), 35)
    common_noise = float(np.sqrt(squared.mean()) * np.sqrt(6) / np.pi)
    c.require(0.0 < common_noise < 3.0, "GOAL_DIRT_CLOCK_NOISE_SCALE")
    return {"center": center, "scale": scale}, {
        "location_last_label_day": learn.race_date.max(),
        "spread_last_label_day": tune.race_date.max(),
        "location_teacher_rows": int(y_train.notna().sum()),
        "spread_teacher_rows": int(squared.notna().sum()),
        "equal_gumbel_scale": common_noise,
    }


def _models(rows, incumbent, learned, common_scale):
    control = parent.adopted._predict_blend(rows, incumbent, 2)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    location = _expected(rows, learned["center"]) / common_scale
    equal = flat.refinement._marginals(location, sizes, [1.0, 1.0, 1.0])
    panel = parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, equal.T, strict=True)))
    )
    relative = rank_distribution._normalize_scale(
        panel, np.exp(0.5 * _expected(rows, learned["scale"]))
    ).clip(0.5, 2)
    unequal = rank_distribution._kernel(panel, relative)
    stable = panel.transform(
        equal, rank_distribution._log_mass(unequal) - rank_distribution._log_mass(equal)
    )
    p = control[HEADS].to_numpy(float)
    result = rows[[*KEYS, *LABELS]]
    for name, probability in (
        ("current", p),
        ("mean_only", (1 - NEW_WEIGHT) * p + NEW_WEIGHT * equal),
        ("mean_and_scale", (1 - NEW_WEIGHT) * p + NEW_WEIGHT * stable),
    ):
        flat.p.Panel.check(panel, probability)
        result = result.assign(
            **{f"{name}_{head}": probability[:, i] for i, head in enumerate(HEADS)}
        )
    return result


def _native(store, saved, pins):
    read, table = flat.production._doc, flat.production._table
    release, receipt = flat.production._active(pins)
    history, reference, _ = replay._witnesses(pins)
    now = datetime.now(UTC)
    parent_release = replay.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        release["release_sha"] == history["active_graph"]
        and release["turf_connection_release_sha"] == parent_release["release_sha"],
        "GOAL_DIRT_CLOCK_NATIVE_GRAPH",
    )
    data = read(protocol.OUT / "inputs.json", "inputs_sha", pins)
    filename = "turf_original_morning.parquet"
    turf = table(protocol.OUT / filename, data["files"][filename], pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], reference["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    race_days = sorted(saved.race_date.unique())
    manifest = replay.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    originals = replay.REPLAY._morning_raw(manifest, race_days)
    frames, receipts = [], {}
    for stamp, dirt in saved.groupby("race_date", sort=True):
        companion = turf.loc[turf.race_date.eq(stamp)]
        rows = flat._order(
            pd.concat([dirt, companion[dirt.columns]], ignore_index=True)
        )
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw, corrected, refs = replay._day(
            rows,
            date.fromisoformat(stamp),
            cutoff,
            originals[stamp],
            release,
            parent_release,
            now,
            arms=ARMS,
        )
        result = flat._order(dirt[[*KEYS, *LABELS]])
        for stage, predictions in (("raw", raw), ("corrected", corrected)):
            expected = flat._join(rows[KEYS], reference[stage], HEADS)
            pd.testing.assert_frame_equal(
                predictions[replay.PUBLIC], expected, check_exact=True
            )
            for arm, vector in predictions.items():
                pd.testing.assert_frame_equal(
                    flat._join(companion[KEYS], vector, HEADS),
                    flat._join(companion[KEYS], expected, HEADS),
                    check_exact=True,
                )
                values = flat._join(result[KEYS], vector, HEADS)
                result = result.assign(
                    **{
                        f"{stage}_{arm}_{head}": values[head].to_numpy()
                        for head in HEADS
                    }
                )
        frames.append(result)
        receipts[stamp] = refs
        print(stamp, "native dirt distribution replay complete", flush=True)
    result = flat._order(pd.concat(frames, ignore_index=True))
    model_hash = c.file_sha(store.write_parquet("native-predictions.parquet", result))
    comparisons = {}
    for stage in ("raw", "corrected"):
        values = result.rename(columns=lambda col: col.removeprefix(f"{stage}_"))
        values = values.drop(
            columns=[col for col in values if col.startswith(("raw_", "corrected_"))]
        )
        comparisons[stage] = {
            baseline: protocol.measure(values, reference=baseline, arms=ARMS)
            for baseline in ("current", "mean_only", replay.PUBLIC)
        }
    return {
        "native_release_sha": release["release_sha"],
        "activation_receipt_sha": receipt["receipt_sha"],
        "predictions_sha": model_hash,
        "same_day_odds_mutation_bitwise": True,
        "other_surface_unchanged_bitwise": True,
        "receipts": receipts,
        "comparisons": comparisons,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read, table = flat.production._doc, flat.production._table
    source = read(protocol.OUT / "inputs.json", "inputs_sha", pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    seal = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, seal["files"][teacher.name], pins)
    reference = parent.earlier._models(pins)
    config = parent.train.policy()
    bounds = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "For the same estimated average speed, horse-specific uncertainty changes the odds-free joint ordering.",
            "prior_art": "Old dispersion used errors of ordinal forecasts; this proposal learns residual dispersion from independently predicted held-out JRDB clock targets.",
            "feature_columns": [*MODEL_COLUMNS, *CATEGORIES],
            "inputs_sha": source["inputs_sha"],
            "source_pins": pins,
            "fixed_alternatives": list(ARMS),
            "distribution_share": NEW_WEIGHT,
            "windows": bounds,
            "same_day_jra_odds_in_predictors": False,
            "cohorts": "The registered reconstructed archive dates and the reused actual saved mornings; final independent adoption cohort unavailable at registration.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    rows = {
        name: table(protocol.OUT / name, source["files"][name], pins)
        for name in (
            "training_full.parquet",
            "dirt_archive_full.parquet",
            "dirt_original_morning.parquet",
        )
    }
    out, fits, saved = [], {}, None
    for window, anchor in zip(bounds, parent.ANCHORS, strict=True):
        stamp = anchor.isoformat()
        learned, evidence = _fit(rows["training_full.parquet"], window, config, pins)
        evidence["files"] = parent._weights_files(
            store,
            stamp,
            "clock",
            {name: ([model], settings) for name, (model, settings) in learned.items()},
        )
        visible = protocol._rows_for_fold(rows["dirt_archive_full.parquet"], window)
        result = _models(
            visible, reference[stamp], learned, evidence["equal_gumbel_scale"]
        )
        out.append(result)
        evidence["archive_scores"] = protocol.measure(result, arms=ARMS)
        fits[stamp] = evidence
        if anchor == parent.ANCHORS[-1]:
            morning = rows["dirt_original_morning.parquet"]
            saved = _models(
                morning, reference[stamp], learned, evidence["equal_gumbel_scale"]
            )
            pd.testing.assert_frame_equal(
                saved,
                _models(
                    morning.assign(**parent.ODDS_PROBES),
                    reference[stamp],
                    learned,
                    evidence["equal_gumbel_scale"],
                ),
                check_exact=True,
            )
        print(
            stamp,
            "clock location and dispersion fit",
            result.race_id.nunique(),
            flush=True,
        )
    archive = flat._order(pd.concat(out, ignore_index=True))
    c.require(
        archive.race_id.nunique() == source["counts"]["dirt_archive_full"]["races"]
        and saved is not None,
        "GOAL_DIRT_CLOCK_COVERAGE",
    )
    names = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (
            ("archive-predictions.parquet", archive),
            ("saved-raw-predictions.parquet", saved),
        )
    }
    store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "folds": fits,
                "files": names,
                "archive": {
                    ref: protocol.measure(archive, reference=ref, arms=ARMS)
                    for ref in ("current", "mean_only")
                },
                "original_morning": protocol.measure(saved, arms=ARMS),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    return finalize(output)


@threadpool_limits.wrap(limits=1)
def finalize(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(replay.__file__).resolve()): c.file_sha(replay.__file__)}
    read, table = flat.production._doc, flat.production._table
    raw = store.root / "raw-report.json"
    evidence = read(raw, "report_sha", pins)
    registration = read(store.root / "registration.json", "registration_sha", pins)
    c.require(
        evidence["registration_sha"] == registration["registration_sha"]
        and evidence["same_day_odds_mutation_bitwise"],
        "GOAL_DIRT_CLOCK_RAW_BINDING",
    )
    filename = "saved-raw-predictions.parquet"
    saved = table(store.root / filename, evidence["files"][filename], pins)
    native = _native(store, saved, pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native_source_pins": pins,
                "native": native,
                "fresh_adoption_fields": 0,
                "public_switch": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    print((finalize if args.native_only else run)(args.output), flush=True)
