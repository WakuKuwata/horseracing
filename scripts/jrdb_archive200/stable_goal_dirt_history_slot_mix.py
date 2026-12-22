"""Fit a frozen dirt 2016/2007 history mixture on coherent rank-slot masses."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as native
from . import stable_goal_flat_direct_rank_mass as rank
from . import stable_goal_flat_long_window_train as prior

c, flat, fitting, parent = rank.c, rank.flat, rank.fitting, rank.parent
KEYS, HEADS, LABELS = rank.KEYS, rank.HEADS, rank.LABELS
OUT = prior.OUT.with_name("stable-goal-dirt-history-slot-mix-20261205-v1")
ARMS = ("current", "shared_history", "per_slot_history")
OLDER = "long_2007"
EVALUATION_FIRST = "2025-01-01"
TRAIN_THROUGH = "2024-12-24"
UPPER, RIDGE = 0.50, 0.005


def _exclusive(p):
    mass = np.column_stack((p[:, 0], np.diff(p, axis=1), 1 - p[:, 2]))
    c.require(np.isfinite(mass).all() and (mass > 0).all(), "DIRT_MIX_MASS")
    return mass


def _inputs(rows):
    baseline = rows[[f"{prior.CURRENT}_{name}" for name in HEADS]].to_numpy(float)
    older = rows[[f"{OLDER}_{name}" for name in HEADS]].to_numpy(float)
    reference = np.log(_exclusive(baseline))
    direction = np.log(_exclusive(older)) - reference
    panel = parent.scoring.Cohort(rows.assign(**dict(zip(HEADS, baseline.T, strict=True))))
    return panel, baseline, reference, direction


def _loss(panel, mass):
    prob = np.cumsum(mass, axis=1)
    winners = np.add.reduceat(prob[:, 0] * panel.win, panel.starts)
    c.require(
        (winners > 0).all() and panel.paid.any() and (panel.sizes > 3).all(),
        "DIRT_MIX_LABELS",
    )
    first, second, place = rank.LOSS_SCALES
    one_weight = 1 / (len(winners) * first)
    two_weight = 1 / (len(prob) * second)
    paid_weight = 1 / (panel.paid.sum() * place)
    top_error = prob[:, 1] - panel.top2
    paid_error = prob[panel.indices, panel.depth] - panel.place
    loss = (
        -one_weight * np.log(winners).sum()
        + two_weight * np.square(top_error).sum()
        + paid_weight * np.square(paid_error[panel.paid]).sum()
    )
    gradient = np.zeros_like(mass)
    gradient[panel.win, 0] = -one_weight / winners[panel.races[panel.win]]
    gradient[:, :2] += (2 * two_weight * top_error)[:, None]
    paid = np.where(panel.paid, 2 * paid_weight * paid_error, 0)
    gradient += paid[:, None] * (np.arange(4)[None, :] <= panel.depth[:, None])
    return loss, gradient


def _fit(rows, dimension):
    panel, _, log_baseline, direction = _inputs(rows)

    def objective(coefficients):
        parameter = np.broadcast_to(coefficients, (4,))
        mass = rank.transport._ranks(panel, log_baseline + direction * parameter)
        loss, dz = _loss(panel, mass)
        derivative = (rank.transport._pullback(panel, mass, dz) * direction).sum(axis=0)
        derivative += RIDGE * parameter / len(parameter)
        if dimension == 1:
            derivative = np.array([derivative.sum()])
        return loss + RIDGE * np.square(parameter).mean() / 2, derivative

    initial = np.full(dimension, 0.12)
    probe = np.arange(1, dimension + 1) / dimension
    delta = 1e-6
    estimated = (objective(initial + delta * probe)[0] - objective(initial - delta * probe)[0]) / (
        2 * delta
    )
    np.testing.assert_allclose(
        estimated, objective(initial)[1] @ probe, rtol=1e-4, atol=5e-8
    )
    fitted = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, UPPER)] * dimension,
        options={"gtol": 5e-8, "ftol": 1e-13},
    )
    c.require(
        fitted.success and np.isfinite(fitted.x).all(), "DIRT_MIX_OPTIMIZATION"
    )
    return np.broadcast_to(fitted.x, (4,)).copy(), {
        "updates": int(fitted.nit),
        "value": float(fitted.fun),
    }


def _predict(rows, coefficients):
    panel, baseline, reference, direction = _inputs(rows)
    values = {
        "current": baseline,
        OLDER: rows[[f"{OLDER}_{head}" for head in HEADS]].to_numpy(float),
    }
    for arm, coefficient in coefficients.items():
        mass = rank.transport._ranks(panel, reference + direction * coefficient)
        values[arm] = baseline if not coefficient.any() else mass.cumsum(axis=1)[:, :3]
        flat.p.Panel.check(panel, values[arm])
    return rows[[*KEYS, *LABELS]].assign(
        **{f"{arm}_{head}": value[:, i] for arm, value in values.items() for i, head in enumerate(HEADS)}
    )


def _replay(saved, pins):
    _, witness, turf = native.replay._witnesses(pins)
    original = flat.production._doc(fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "turf_original_morning.parquet"
    labels = flat.production._table(fitting.OUT / file, original["files"][file], pins)
    companion = flat._join(labels[[*KEYS, *LABELS]], turf, [])
    companion = flat._join(companion, witness["raw"], HEADS)
    for arm in ARMS:
        companion = companion.assign(
            **{f"{arm}_{head}": companion[head].to_numpy() for head in HEADS}
        )
    columns = [*KEYS, *LABELS, *(f"{arm}_{head}" for arm in ARMS for head in HEADS)]
    matter = flat._order(
        pd.concat(
            [saved[columns].assign(track_code=2), companion[columns].assign(track_code=1)],
            ignore_index=True,
        )
    )
    results, report = native.run(matter, ARMS, ("current", "shared_history"), pins)
    turf = results.loc[results.track_code.eq(1)]
    for stage in ("raw", "corrected"):
        current = turf[[f"{stage}_{native.replay.PUBLIC}_{h}" for h in HEADS]].to_numpy()
        for arm in ARMS:
            np.testing.assert_array_equal(
                turf[[f"{stage}_{arm}_{h}" for h in HEADS]].to_numpy(), current
            )
    return results, report


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, rank.transport.__file__, prior.__file__, native.__file__)
    }
    training = read(prior.OUT / "fit-registration.json", "registration_sha", pins)
    source = read(prior.OUT / "raw-report.json", "report_sha", pins)
    original_native = read(prior.OUT / "native-report.json", "report_sha", pins)
    c.require(
        source["registration_sha"] == training["registration_sha"]
        and source["same_day_quotes_mutation_bitwise"]
        and training["candidates"][OLDER] == "2007-01-01"
        and training["candidates"][prior.CURRENT] == "2016-01-01"
        and date.fromisoformat(TRAIN_THROUGH)
        < date.fromisoformat(EVALUATION_FIRST) - timedelta(days=7),
        "DIRT_MIX_SIGNED_STUDY",
    )
    for anchor, expected in source["folds"].items():
        fold = read(prior.OUT / f"folds/{anchor}/receipt.json", "fold_sha", pins)
        c.require(
            fold == expected
            and fold["fit_registration"] == training["registration_sha"]
            and fold["training"][OLDER]["calibration_through"]
            <= fold["calibration"]["results_through"]
            < anchor,
            "DIRT_MIX_OOF_ROOT",
        )
    archive, original = [
        flat._order(table(prior.OUT / name, source["files"][name], pins))
        for name in ("dirt_archive_full.parquet", "dirt_original_morning.parquet")
    ]
    fit = archive.loc[archive.race_date.le(TRAIN_THROUGH)].reset_index(drop=True)
    test = archive.loc[archive.race_date.ge(EVALUATION_FIRST)].reset_index(drop=True)
    c.require(
        archive.race_id.nunique() == 4880
        and original.race_id.nunique() == 60
        and set(fit.race_date).isdisjoint(test.race_date)
        and set(archive.race_id).isdisjoint(original.race_id),
        "DIRT_MIX_CORPUS",
    )
    plan = c.seal(
        {
            "hypothesis": "A separate log-mass contribution by exclusive finishing slot could preserve newer training's paid-place support while incorporating older experience.",
            "incumbent": prior.CURRENT,
            "mix_source": OLDER,
            "comparison_arms": {"shared_history": 1, "per_slot_history": 4},
            "weight_bounds": [0.0, UPPER],
            "regression_penalty": RIDGE,
            "loss_scales_win_top2_place": rank.LOSS_SCALES.tolist(),
            "fit_first": fit.race_date.min(),
            "fit_cutoff": TRAIN_THROUGH,
            "fit_races": fit.race_id.nunique(),
            "evaluation_first": EVALUATION_FIRST,
            "historical_evaluation_races": test.race_id.nunique(),
            "signed_original_morning_reused_races": original.race_id.nunique(),
            "dated_root_proof": source["report_sha"],
            "original_native_proof": original_native["report_sha"],
            "source_pins": dict(pins),
            "same_day_jra_odds_in_predictors": False,
            "new_independent_fields": 0,
        },
        "registration_sha",
    )
    registration = store.root / "registration.json"
    if registration.exists():
        c.require(c.read(registration) == plan, "DIRT_MIX_REGISTRATION_DRIFT")
    else:
        store.write_json(registration.name, plan)
    print("registered frozen history-slot study", plan["registration_sha"], flush=True)
    parameters, diagnostics = {}, {}
    for arm, width in plan["comparison_arms"].items():
        parameters[arm], diagnostics[arm] = _fit(fit, width)
        diagnostics[arm]["by_slot"] = parameters[arm].tolist()
    archive_output = _predict(test, parameters)
    saved = _predict(original, parameters)
    pd.testing.assert_frame_equal(
        saved, _predict(original.assign(**parent.ODDS_PROBES), parameters), check_exact=True
    )
    saved_file = store.write_parquet("saved-morning-raw.parquet", saved)
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fits": diagnostics,
                "archive_slices": {
                    name: {
                        reference: fitting.measure(part, reference=reference, arms=(*ARMS, OLDER))
                        for reference in ("current", "shared_history")
                    }
                    for name, part in (
                        ("all_2025_26", archive_output),
                        *archive_output.groupby(archive_output.race_date.str[:4]),
                    )
                },
                "original_morning": fitting.measure(saved, arms=(*ARMS, OLDER)),
                "archive_prediction_sha": c.file_sha(
                    store.write_parquet("archive-predictions.parquet", archive_output)
                ),
                "original_morning_sha": c.file_sha(saved_file),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    print("two fitted coefficient vectors complete; native replay starting", flush=True)
    corrected, result = _replay(saved, pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": result,
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", corrected)
                ),
                "untouched_turf_bitwise": True,
                "new_independent_fields": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
