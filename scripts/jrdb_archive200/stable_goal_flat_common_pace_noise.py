"""Learn race-level pace uncertainty around the actual flat probability models."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_oof_rank_residual as frame

c, flat, fitting, parent = frame.c, frame.flat, frame.fitting, frame.direct.parent
KEYS, HEADS, LABELS = frame.KEYS, frame.HEADS, frame.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-common-pace-noise-20261205-v1")
ARMS = ("current", "common_pace_noise")
STYLE = "form_first3f_frac_mean3"
SUPPORT = "form_surface_starts"
SLOT = np.array([1.0, 2 / 3, 1 / 3, 0.0])
LOSS_SCALE = np.array([2.0, 0.10, 0.14])
QUADRATURE_ORDER = 5
LIMIT = 0.80
RIDGE = 0.00005


def _cohort(rows):
    p = rows[[f"current_{head}" for head in HEADS]].to_numpy(float)
    return parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, p.T, strict=True)))
    )


def _loading(rows):
    observed = rows[STYLE].astype(float)
    known = rows[SUPPORT].astype(float).fillna(0).clip(lower=0)
    field_median = observed.groupby(rows.race_id, sort=False).transform("median")
    evidence = np.sqrt(known / (known + 3))
    profile = ((observed - field_median) * 4).clip(-1.5, 1.5).fillna(0) * evidence
    return profile.to_numpy(float)[:, None] * SLOT[None, :]


def _log_masses(probabilities):
    zeros = np.zeros(len(probabilities))
    masses = np.diff(np.column_stack((zeros, probabilities, 1 + zeros)), axis=1)
    c.require((masses >= -1e-12).all(), "GOAL_PACE_NOISE_MASS")
    return np.log(masses.clip(1e-13))


def _mixture(cohort, log_masses, design, scale):
    if scale == 0:
        return cohort.p.copy()
    nodes, weights = np.polynomial.hermite.hermgauss(QUADRATURE_ORDER)
    mass = sum(
        (weight / np.sqrt(np.pi))
        * frame.TRANSPORT._ranks(
            cohort, log_masses + scale * np.sqrt(2) * node * design
        )
        for node, weight in zip(nodes, weights, strict=True)
    )
    p = mass.cumsum(axis=1)[:, :3]
    flat.p.Panel.check(cohort, p)
    return p


def _fit(rows):
    panel = _cohort(rows)
    log_masses, design = _log_masses(panel.p), _loading(rows)
    totals = panel.measure(panel.p)[1].sum(axis=0)
    c.require((totals > 0).all(), "GOAL_PACE_NOISE_SCORE_SUPPORT")

    def loss(scale):
        target = _mixture(panel, log_masses, design, scale)
        values, _ = panel.measure(target)
        objective = (values.sum(axis=0) / totals / LOSS_SCALE).sum()
        return float(objective + RIDGE * scale**2)

    interior = minimize_scalar(
        loss, method="bounded", bounds=(0.0, LIMIT), options={"xatol": 0.002}
    )
    c.require(interior.success, "GOAL_PACE_NOISE_OPTIMIZER")
    score, best = min(
        (loss(0), 0.0), (loss(LIMIT), LIMIT), (float(interior.fun), float(interior.x))
    )
    return best, {"fit_score": score, "fit_evaluations": interior.nfev + 2}


def _forecast(rows, trained):
    panel = _cohort(rows)
    p = _mixture(panel, _log_masses(panel.p), _loading(rows), trained)
    return rows[[*KEYS, *LABELS, *[f"current_{head}" for head in HEADS]]].assign(
        **{f"common_pace_noise_{name}": p[:, i] for i, name in enumerate(HEADS)}
    )


def _check(rows):
    sample = rows.loc[rows.race_date.eq(rows.race_date.min())]
    panel = _cohort(sample)
    raw = _log_masses(panel.p)
    signal = _loading(sample)
    np.testing.assert_array_equal(_mixture(panel, raw, signal, 0), panel.p)
    expected = _mixture(panel, raw, signal, 0.4)
    np.testing.assert_allclose(
        expected, _mixture(panel, raw, -signal, 0.4), rtol=0, atol=5e-15
    )


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, frame.__file__, frame.TRANSPORT.__file__)
    }
    archives, originals, receipts = frame._cohorts(pins)
    config = parent.train.policy()
    windows = [
        parent.train.period(anchor, config)
        for anchor in parent.ANCHORS
        if anchor.isoformat() >= frame.FIRST_VALIDATION
    ]
    plan = c.seal(
        {
            "hypothesis": "A common tempo shock changes the relative prospects of early and late running styles. A race-level symmetric mixture can improve podium probabilities while preserving competition.",
            "mechanism": "Move relative rank-slot log masses in both directions of a single signed, race-level shock; integrate by fixed Gauss–Hermite quadrature and fit only its scale on prior out-of-fold probabilities.",
            "prior_style_field": STYLE,
            "prior_style_reliability_field": SUPPORT,
            "slot_loadings": SLOT.tolist(),
            "quadrature_points": QUADRATURE_ORDER,
            "sigma_bounds": [0, LIMIT],
            "fixed_loss_scale": LOSS_SCALE.tolist(),
            "scale_ridge": RIDGE,
            "heldout_gap_days": frame.LAG_DAYS,
            "windows": windows,
            "same_day_jra_odds_in_predictors": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    store.write_json("original-sources.json", c.seal(receipts, "receipt_sha"))
    results, scoring, detail = {}, {}, {}
    for surface, history in archives.items():
        _check(history)
        blocks = []
        for w in windows:
            stamp = w["anchor"]
            boundary = (
                date.fromisoformat(stamp) - timedelta(days=frame.LAG_DAYS)
            ).isoformat()
            learn = history.loc[history.race_date.le(boundary)]
            target = fitting._rows_for_fold(history, w)
            c.require(
                learn.race_id.nunique() >= frame.MIN_LEARN_RACES
                and learn.race_date.max() < target.race_date.min()
                and not learn.race_id.isin(originals[surface].race_id).any(),
                "GOAL_PACE_NOISE_CHRONOLOGY",
            )
            scale, optimization = _fit(learn)
            blocks.append(_forecast(target, scale))
            record = {
                **optimization,
                "scale": scale,
                "training_races": int(learn.race_id.nunique()),
                "training_through": learn.race_date.max(),
            }
            detail[f"{surface}:{stamp}"] = c.file_sha(
                store.write_json(f"fits/{surface}/{stamp}.json", record)
            )
            if w == windows[-1]:
                exact = _forecast(originals[surface], scale)
                altered = _forecast(
                    originals[surface].assign(**parent.ODDS_PROBES), scale
                )
                pd.testing.assert_frame_equal(exact, altered, check_exact=True)
            print(
                surface,
                stamp,
                "common race tempo scale fitted",
                round(scale, 6),
                flush=True,
            )
        archive = flat._order(pd.concat(blocks, ignore_index=True))
        for cohort, values in (("archive", archive), ("morning", exact)):
            key = f"{surface}-{cohort}"
            results[f"{key}.parquet"] = c.file_sha(
                store.write_parquet(f"{key}.parquet", values)
            )
            scoring[key] = fitting.measure(values, arms=ARMS)
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fit_files": detail,
                "files": results,
                "scores": scoring,
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    blocks = []
    for name, track in fitting.SURFACES.items():
        file = f"{name}-morning.parquet"
        blocks.append(
            flat.production._table(store.root / file, raw["files"][file], pins).assign(
                track_code=track
            )
        )
    rows = flat._order(pd.concat(blocks, ignore_index=True))
    tape, comparisons = replay.run(rows, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": comparisons,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", tape)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.command](args.output), flush=True)
