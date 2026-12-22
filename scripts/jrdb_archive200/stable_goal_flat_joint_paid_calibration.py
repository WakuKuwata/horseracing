"""Fit the flat ranker's temperatures against the three settled probability losses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-joint-paid-calibration-20261205-v1")
ARMS = ("current", "joint_calibration")
PENALTY, SHARPNESS, LIMIT = 0.1, 24.0, 0.25


def _components(rows, models, surface):
    name = parent.adopted.CONTROL
    components = parent.adopted.WEIGHTS if surface == "dirt" else {name: 1.0}
    result = []
    raw_offset = flat.refinement._offset(rows)
    for name, weight in components.items():
        model, spec = models[name]
        raw = model.predict(design_matrix(rows, spec), raw_score=True, num_threads=1)
        result.append((weight, raw + raw_offset, np.array(spec["temperatures"])))
    return result


def _vectors(pieces, sizes, log_change):
    factor = np.exp(log_change)
    result = sum(
        weight * flat.refinement._marginals(score, sizes, temperature * factor)
        for weight, score, temperature in pieces
    )
    return result


def _loss(panel, probability):
    values, units = panel.measure(probability)
    return values.sum(axis=0) / units.sum(axis=0)


def _fit(rows, incumbent, surface):
    pieces = _components(rows, incumbent, surface)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    original = _vectors(pieces, sizes, np.zeros(3))
    panel = parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, original.T, strict=True)))
    )
    c.require(
        panel.paid.any() and panel.rows.race_date.is_monotonic_increasing,
        "GOAL_JOINT_PAID_CALIBRATION_LABELS",
    )
    base_loss = _loss(panel, original)

    def objective(theta):
        probability = _vectors(pieces, sizes, theta)
        relative = _loss(panel, probability) / base_loss - 1
        return float(
            logsumexp(SHARPNESS * relative) / SHARPNESS + PENALTY * np.dot(theta, theta)
        )

    result = minimize(
        objective,
        np.zeros(3),
        method="L-BFGS-B",
        bounds=[(-LIMIT, LIMIT)] * 3,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 80},
    )
    c.require(
        result.success and np.isfinite(result.x).all(),
        "GOAL_JOINT_PAID_CALIBRATION_DID_NOT_CONVERGE",
    )
    return result.x, {
        "races": len(sizes),
        "days": int(rows.race_date.nunique()),
        "paid_runners": int(panel.paid.sum()),
        "log_temperature_change": result.x.tolist(),
        "existing_loss": base_loss.tolist(),
        "new_loss": _loss(panel, _vectors(pieces, sizes, result.x)).tolist(),
    }


def _predict(rows, incumbent, surface, fitted):
    pieces = _components(rows, incumbent, surface)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    current = fitting._predict(rows, incumbent, surface)
    base = current[HEADS].to_numpy(float)
    np.testing.assert_allclose(
        base, _vectors(pieces, sizes, np.zeros(3)), atol=1e-14, rtol=0
    )
    alternative = _vectors(pieces, sizes, fitted)
    probe = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], current, HEADS))
    flat.p.Panel.check(probe, alternative)
    return rows[[*KEYS, *LABELS]].assign(
        **{f"current_{head}": base[:, i] for i, head in enumerate(HEADS)},
        **{
            f"joint_calibration_{head}": alternative[:, i]
            for i, head in enumerate(HEADS)
        },
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, fitting.__file__, replay.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    origin = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    source = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    file = flat.SOURCE / "features.parquet"
    verified = flat._checked_file(file, source["sources"][str(file)], pins)
    config, incumbent = parent.train.policy(), parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "Fit pre-anchor stage temperatures jointly using exact win NLL, top2 Brier and certified paid-place Brier instead of fitting three independent conditional rank likelihoods.",
            "calibration_learner": "Three factors per surface applied to existing underlying probability trees, held fixed; same factors shared by the two dirt components.",
            "method": "Smooth-max of three relative proper losses with L2 and factor bounds, fixed before scoring.",
            "relative_loss_smoothmax": SHARPNESS,
            "l2_on_log_temperature": PENALTY,
            "bounded_log_factor": LIMIT,
            "windows": windows,
            "same_day_jra_odds_predictor": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def data(label):
        name = f"{label}.parquet"
        return flat._order(table(fitting.OUT / name, origin["files"][name], pins))

    target = {side: data(f"{side}_archive_full") for side in fitting.SURFACES}
    saved = {side: data(f"{side}_original_morning") for side in fitting.SURFACES}
    learn = data("training_full")
    labels = pd.read_parquet(verified, columns=[*KEYS, *LABELS])
    c.require(not labels.duplicated(KEYS).any(), "GOAL_JOINT_PAID_CALIBRATION_KEYS")
    archive, morning, coefficients = {side: [] for side in target}, [], {}
    for window in windows:
        stamp = window["anchor"]
        _, candidate_cal = parent.train._split(
            learn, "flat", window, config, learn.race_date.max()
        )
        fold = {}
        for side, track in fitting.SURFACES.items():
            measured = flat._order(
                candidate_cal.loc[candidate_cal.track_code.eq(track)]
            )
            calibrated = flat._join(
                measured.drop(columns=["finish_order"]), labels, LABELS
            )
            c.require(
                calibrated.race_date.max() <= window["results_through"],
                "GOAL_JOINT_PAID_CALIBRATION_TIME",
            )
            scale, witness = _fit(calibrated, incumbent[stamp], side)
            fold[side] = {**witness, "learn_through": calibrated.race_date.max()}
            archive[side].append(
                _predict(
                    fitting._rows_for_fold(target[side], window),
                    incumbent[stamp],
                    side,
                    scale,
                )
            )
            if window == windows[-1]:
                rows = saved[side]
                pred = _predict(rows, incumbent[stamp], side, scale)
                pd.testing.assert_frame_equal(
                    pred,
                    _predict(
                        rows.assign(**parent.ODDS_PROBES), incumbent[stamp], side, scale
                    ),
                    check_exact=True,
                )
                morning.append(pred.assign(track_code=track))
        coefficients[stamp] = fold
        store.write_json(f"folds/{stamp}.json", fold)
        print(stamp, "joint paid-place calibration fitted", flush=True)
    archive = {
        side: flat._order(pd.concat(parts, ignore_index=True))
        for side, parts in archive.items()
    }
    for side, rows in archive.items():
        pd.testing.assert_frame_equal(rows[KEYS], target[side][KEYS], check_dtype=False)
    morning = flat._order(pd.concat(morning, ignore_index=True))
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "learned_calibration_vectors": coefficients,
                "actual_halfyear_calibration_fits": 2 * len(coefficients),
                "unchanged_tree_weights": True,
                "archive_scores": {
                    side: fitting.measure(rows, arms=ARMS)
                    for side, rows in archive.items()
                },
                "archive_prediction_sha": {
                    side: c.file_sha(
                        store.write_parquet(f"{side}-archive.parquet", rows)
                    )
                    for side, rows in archive.items()
                },
                "saved_predictions_sha": c.file_sha(
                    store.write_parquet("saved-raw-predictions.parquet", morning)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    result, native = replay.run(morning, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": native,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", result)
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
