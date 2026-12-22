"""Refit uncertainty for the adopted dirt margin model without replacing its mean."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_replay as replay
from . import stable_goal_dirt_clock_distribution as earlier

fitting, dispersion = earlier.protocol, earlier.rank_distribution
c, flat, parent = earlier.c, earlier.flat, earlier.parent
KEYS, HEADS, LABELS = earlier.KEYS, earlier.HEADS, earlier.LABELS
OUT = earlier.OUT.with_name("stable-goal-dirt-margin-dispersion-20261204-v1")
ARMS = ("current", "clock_dispersion")
WEIGHT = 0.25


def _fit(train, config, window, incumbent, pins):
    _, eligible = parent.train._split(
        train, "flat", window, config, train.race_date.max()
    )
    # The incumbent rank trees use none of this calibration year's result rows.
    # Regress normalized clocks on their actually available baseline forecast shape.
    tune = eligible.loc[eligible.track_code.eq(2)].reset_index(drop=True)
    forecast = parent.adopted._predict_blend(tune, incumbent, 2)
    score = np.log(forecast[HEADS[0]].clip(lower=1e-12))
    center = score.groupby(tune.race_id, sort=False).transform("median")
    x = (score - center).clip(-5, 5).to_numpy(float)
    y = earlier._clock_teacher(tune, pins)
    good = y.notna().to_numpy()
    slope = np.dot(x[good], y.loc[good].to_numpy(float)) / (
        500 + np.dot(x[good], x[good])
    )
    residual = y - slope * x
    log_residual = np.log(residual.pow(2).clip(0.01, 6.25))
    scale = earlier._regress(tune, log_residual, 35)
    return scale, {
        "earliest_teacher_day": tune.race_date.min(),
        "latest_teacher_day": tune.race_date.max(),
        "teacher_rows": int(good.sum()),
        "clock_on_incumbent_log_probability_slope": float(slope),
    }


def _predict(rows, incumbent, scale):
    baseline = parent.adopted._predict_blend(rows, incumbent, 2)
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], baseline, HEADS))
    unit_sigma = np.ones(len(rows))
    trained_sigma = dispersion._normalize_scale(
        panel, np.exp(0.5 * earlier._expected(rows, scale))
    ).clip(0.5, 2)
    null = dispersion._kernel(panel, unit_sigma)
    heterogeneous = dispersion._kernel(panel, trained_sigma)
    change = dispersion._log_mass(heterogeneous) - dispersion._log_mass(null)
    adjusted = panel.transform(panel.p, WEIGHT * change)
    values = rows[[*KEYS, *LABELS]].copy()
    for arm, prediction in (("current", panel.p), ("clock_dispersion", adjusted)):
        values = values.assign(
            **{f"{arm}_{head}": prediction[:, j] for j, head in enumerate(HEADS)}
        )
    return values


def _native(store, original, release, pins):
    history, witnesses, _ = replay._witnesses(pins)
    now = datetime.now(UTC)
    configured = replay.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        release["release_sha"] == history["active_graph"],
        "GOAL_MARGIN_DISPERSION_RELEASE",
    )
    manifest = replay.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    originals = replay.REPLAY._morning_raw(
        manifest, sorted(original.race_date.unique())
    )
    turf_target = [
        r for r in witnesses["raw"].race_id.unique() if r not in set(original.race_id)
    ]
    turf = witnesses["raw"].loc[
        witnesses["raw"].race_id.isin(turf_target), [*KEYS, *HEADS]
    ]
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    all_rows, evidence = [], {}
    for stamp, dirt in original.groupby("race_date", sort=True):
        companion = turf.loc[turf.race_date.eq(stamp)]
        needed = [*KEYS, *[f"{arm}_{head}" for arm in ARMS for head in HEADS]]
        rows = flat._order(
            pd.concat([dirt[needed], companion[needed]], ignore_index=True)
        )
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        base, corrected, evidence[stamp] = replay._day(
            rows,
            date.fromisoformat(stamp),
            cutoff,
            originals[stamp],
            release,
            configured,
            now,
            arms=ARMS,
        )
        target = flat._order(dirt[[*KEYS, *LABELS]])
        for label, outputs in (("raw", base), ("corrected", corrected)):
            expected = flat._join(rows[KEYS], witnesses[label], HEADS)
            replay._assert_witness(outputs[replay.PUBLIC], expected)
            for arm, frame in outputs.items():
                replay._assert_witness(
                    flat._join(companion[KEYS], frame, HEADS),
                    flat._join(companion[KEYS], expected, HEADS),
                )
                received = flat._join(target[KEYS], frame, HEADS)
                target = target.assign(
                    **{
                        f"{label}_{arm}_{head}": received[head].to_numpy()
                        for head in HEADS
                    }
                )
        all_rows.append(target)
        print(stamp, "margin-dispersion replay complete", flush=True)
    result = flat._order(pd.concat(all_rows, ignore_index=True))
    score = {}
    for label in ("raw", "corrected"):
        cols = [col for col in result if col.startswith(f"{label}_")]
        stage = result[[*KEYS, *LABELS, *cols]].rename(
            columns=lambda col: col.removeprefix(f"{label}_")
        )
        score[label] = {
            ref: fitting.measure(stage, reference=ref, arms=ARMS)
            for ref in ("current", replay.PUBLIC)
        }
    return {
        "comparisons": score,
        "source_receipts": evidence,
        "predictions_sha": c.file_sha(
            store.write_parquet("native-predictions.parquet", result)
        ),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, earlier.__file__, replay.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    previous = read(earlier.OUT / "raw-report.json", "report_sha", pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    manifest = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, manifest["files"][teacher.name], pins)
    release, _ = flat.production._active(pins)
    config, incumbent = parent.train.policy(), parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "Runner uncertainty can improve the adopted joint probabilities without replacing the incumbent locations with weaker clock regressions.",
            "learned_component": "One pre-anchor supervised variance model per half year; scale target is JRDB clock residual around the incumbent's calibrated rank score on its calibration year.",
            "fixed_probability_transport_share": WEIGHT,
            "conditional_noise_vs_equal_noise_only": True,
            "prior_result_sha": previous["report_sha"],
            "same_day_jra_odds_in_predictors": False,
            "cohorts": "Identical frozen archival dirt field and the actual previously reused six morning dates.",
            "windows": windows,
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def load(name):
        filename = f"{name}.parquet"
        return flat._order(
            table(fitting.OUT / filename, source["files"][filename], pins)
        )

    history, targets, morning = (
        load(name)
        for name in ("training_full", "dirt_archive_full", "dirt_original_morning")
    )
    forecasts, receipts, saved = [], {}, None
    for window in windows:
        stamp = window["anchor"]
        fit, details = _fit(history, config, window, incumbent[stamp], pins)
        model, setup = fit
        details["model_files"] = parent._weights_files(
            store, stamp, "clock_dispersion", {"variance": ([model], setup)}
        )
        forecasts.append(
            _predict(fitting._rows_for_fold(targets, window), incumbent[stamp], fit)
        )
        if window == windows[-1]:
            saved = _predict(morning, incumbent[stamp], fit)
            pd.testing.assert_frame_equal(
                saved,
                _predict(morning.assign(**parent.ODDS_PROBES), incumbent[stamp], fit),
                check_exact=True,
            )
        receipts[stamp] = details
        print(stamp, "clock-residual dispersion refit", flush=True)
    observed = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(observed[KEYS], targets[KEYS], check_dtype=False)
    raw_report = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "folds": receipts,
                "archive": fitting.measure(observed, arms=ARMS),
                "saved": fitting.measure(saved, arms=ARMS),
                "archive_prediction_sha": c.file_sha(
                    store.write_parquet("archive-predictions.parquet", observed)
                ),
                "saved_prediction_sha": c.file_sha(
                    store.write_parquet("saved-raw-predictions.parquet", saved)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    native = _native(store, saved, release, pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw_report),
                "native": native,
                "other_surface_unchanged_bitwise": True,
                "same_day_odds_mutation_bitwise": True,
                "fresh_adoption_fields": 0,
                "public_switch": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
