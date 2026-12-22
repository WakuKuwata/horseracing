"""Retain both flat surfaces while halving turf's rank-loss contribution for dirt."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_peer_noids_short_core_2023 as exact

reference = exact.reference
c, flat, parent = reference.c, reference.flat, reference.parent
peer, fitting, protocol = reference.peer, reference.fitting, reference.protocol
KEYS, LABELS, HEADS = reference.KEYS, reference.LABELS, reference.HEADS
CONTROL, CANDIDATE = reference.CANDIDATE, "peer_noids_turf_half_training"
ARMS = (CONTROL, CANDIDATE)
OUT = reference.OUT.with_name(
    "stable-goal-annual-dirt-peer-noids-soft-surface-20261205-v1"
)
RANKER = flat.refinement.rank
FLOOR = RANKER.race.PROFILE["hessian_floor"]
SURFACE_WEIGHTS = {1: 0.5, 2: 1.0}


def _surface_weights(rows):
    by_field = rows.groupby("race_id", sort=False).track_code.nunique()
    c.require(
        by_field.eq(1).all() and set(rows.track_code) == set(SURFACE_WEIGHTS),
        "DIRT_SOFT_SURFACE_REQUIRES_COMPLETE_POOLED_FIELDS",
    )
    return rows.track_code.map(SURFACE_WEIGHTS).to_numpy(float)


def _weight_objective(objective, field_weight):
    ranks, pooled_loss = objective

    def weighted(score, data):
        grad, hess = pooled_loss(score, data)
        # For weights ≤1, clamping after multiplication also correctly handles
        # entries at which the original objective had already applied the floor.
        return grad * field_weight, np.maximum(hess * field_weight, FLOOR)

    return ranks, weighted


def _base_objectives(learn, comparable, anchor):
    return {
        parent.adopted.CONTROL: flat.refinement._weighted_objective(
            learn, "reference_residual", None, anchor.year
        ),
        parent.adopted.MARGIN: parent.margin._objective(
            comparable, parent.margin.ARMS[parent.adopted.MARGIN]
        ),
    }


def _numerical_check():
    frame = pd.DataFrame(
        {
            "race_id": ["A"] * 4 + ["B"] * 5,
            "track_code": [1] * 4 + [2] * 5,
            "finish_order": [1, 2, 4, 3, 3, 1, 5, 4, 2],
            "distance": [1600.0] * 9,
            "training_finish_seconds": [
                93.2,
                93.4,
                94.2,
                93.8,
                95.5,
                94.7,
                96.2,
                95.9,
                94.8,
            ],
            "training_result_incident": [0] * 9,
        }
    )
    weight = _surface_weights(frame)
    ranks, counts, starts, layouts = RANKER._stage_layout(frame)
    data = SimpleNamespace(get_label=lambda: ranks)
    margin_target = parent.margin._targets(
        frame, counts, starts, layouts, parent.margin.ARMS[parent.adopted.MARGIN]
    )
    mass = np.array(flat.refinement.OBJECTIVES["reference_residual"], dtype=float)
    reference_target = tuple(
        (risk, label, w / mass.sum())
        for (risk, label), w in zip(layouts, mass, strict=True)
    )
    targets = {
        parent.adopted.CONTROL: reference_target,
        parent.adopted.MARGIN: margin_target,
    }
    f = np.array([-0.7, 0.4, -0.2, 1.1, -0.3, 0.4, 1.2, -0.8, 0.6])
    checks = {}
    for arm, original in _base_objectives(frame, frame, date(2023, 1, 1)).items():
        _, derivative = _weight_objective(original, weight)
        grad, hess = derivative(f, data)

        def nll(z):
            value = 0.0
            for risk, target, strength in targets[arm]:
                normalizers = [
                    logsumexp(z[start : start + size][risk[start : start + size]])
                    for start, size in zip(starts, counts, strict=True)
                ]
                value += np.sum(
                    weight * strength * target * (np.repeat(normalizers, counts) - z)
                )
            return value

        step = 1e-5 * np.eye(len(f))
        central = np.array([(nll(f + eps) - nll(f - eps)) / 2e-5 for eps in step])
        direct_hess = np.zeros_like(f)
        for risk, _, strength in targets[arm]:
            p = RANKER._stage_prob(f, risk, counts, starts)
            direct_hess += weight * strength * p * (1 - p)
        np.testing.assert_allclose(grad, central, rtol=0, atol=2e-10)
        np.testing.assert_allclose(
            hess, np.maximum(direct_hess, FLOOR), rtol=0, atol=1e-15
        )
        _, extreme_hess = derivative(120 * f, data)
        c.require(
            (extreme_hess >= FLOOR).all() and (extreme_hess == FLOOR).any(),
            "DIRT_SOFT_SURFACE_HESSIAN_FLOOR",
        )
        pooled_grad, pooled_hess = original[1](f, data)
        np.testing.assert_array_equal(grad[weight == 1], pooled_grad[weight == 1])
        np.testing.assert_array_equal(hess[weight == 1], pooled_hess[weight == 1])
        checks[arm] = float(np.max(np.abs(grad - central)))
    return checks


def _inputs(store):
    # Rebuild the frozen field and feature context in scratch. The exact 2023
    # peer study registration below binds that reconstruction back to its proof.
    with TemporaryDirectory(prefix="jrdb-dirt-soft-surface-") as scratch:
        base = reference._inputs(ArtifactStore(Path(scratch)))
    previous, training, held, signed, graph_plan, weights, config, specs, pins = base
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    pins[str(Path(exact.__file__).resolve())] = c.file_sha(exact.__file__)
    read, table = flat.production._doc, flat.production._table
    old = read(reference.OUT / "report.json", "report_sha", pins)
    c.require(
        old["report_sha"] == exact.REFERENCE_SHA
        and old["registration_sha"] == previous["registration_sha"]
        and old["same_day_jra_odds_mutation_bitwise"]
        and not old["saved_morning_used"],
        "DIRT_SOFT_SURFACE_FROZEN_CONTROL",
    )
    tapes = {
        name: table(
            reference.OUT / f"{name}.parquet", old["files"][f"{name}.parquet"], pins
        )
        for name in ("raw", "corrected")
    }
    spec = specs[CONTROL]
    windows = previous["chronological_folds"]
    known = exact._model_files(old, windows, spec, pins)
    census = {}
    for bounds in windows:
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        race_weight = _surface_weights(learn)
        census[bounds["anchor"]] = {
            "races_by_surface": {
                str(surface): int(count)
                for surface, count in learn.groupby("track_code")
                .race_id.nunique()
                .items()
            },
            "runners_by_surface": {
                str(surface): int(count)
                for surface, count in learn.track_code.value_counts().items()
            },
            "training_weight_sum": float(race_weight.sum()),
            "calibration_runners_unweighted": len(tune),
        }
    plan = c.seal(
        {
            "fixed_hypothesis": "Keep all turf and dirt races in both frozen peer/no-connection rank-model foundations, use full dirt stage loss and half turf stage loss to preserve transfer while emphasizing the in-domain fit.",
            "fixed_race_training_weights": {
                str(surface): weight for surface, weight in SURFACE_WEIGHTS.items()
            },
            "no_weight_renormalization": True,
            "fixed_calibration": "same combined unweighted 12-month rows, stage calibration, and .65 JRDB reference offset",
            "fixed_hessian_floor": FLOOR,
            "finite_difference_gradient_max_abs_gaps": _numerical_check(),
            "closest_existing_test": "Old turf study tested reverse normalized borrowing in different architecture. Dirt prior transfer study used turf/dirt together unweighted or dirt-only. No exact current two-component continuous dirt-training weights found.",
            "fixed_calendar": [protocol.START, protocol.STOP],
            "reuse": "2023 participated in unrelated research and the evaluation of the fixed peer/no-ID comparator. No score from this objective or weight was used to choose 2023 or .5.",
            "fixed_2023_control_report": exact.REFERENCE_SHA,
            "fixed_2023_correction_graph": previous["signed_2023_graph_sha"],
            "fixed_full_fields": previous["holdout_keys"],
            "folds": windows,
            "training_census": census,
            "same_day_jra_odds_in_prediction": False,
            "saved_morning_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        training,
        held,
        signed,
        graph_plan,
        weights,
        config,
        spec,
        known,
        tapes,
        pins,
    )


def _fit(store, plan, training, held, config, spec, known, old_raw, pins):
    training, held = peer._project_verified(training), peer._project_verified(held)
    parts, receipts = [], {}
    control_cols = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    for bounds in plan["folds"]:
        stamp = bounds["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        teacher = parent.margin._join_teacher(learn, pins)
        weights = _surface_weights(learn)
        old, files = known[stamp]
        models = {
            role: (lgb.Booster(model_file=str(path)), meta)
            for role, (path, meta) in files.items()
        }
        fitted = {
            role: parent.train._fit_flat(
                learn, tune, spec, anchor, objective=_weight_objective(loss, weights)
            )
            for role, loss in _base_objectives(learn, teacher, anchor).items()
        }
        c.require(
            learn.race_date.max() == old["training_last"]
            and tune.race_date.max() == old["calibration_last"]
            and all(
                model.num_trees() == models[role][0].num_trees()
                and meta["cat_maps"] == models[role][1]["cat_maps"]
                and meta["reference_offset"]
                == models[role][1]["reference_offset"]
                == 0.65
                for role, (model, meta) in fitted.items()
            ),
            "DIRT_SOFT_SURFACE_ONLY_OBJECTIVE_CHANGE",
        )
        batch = fitting._rows_for_fold(held, bounds)
        arms = {CONTROL: models, CANDIDATE: fitted}
        prediction = peer._predict(batch, arms)
        pd.testing.assert_frame_equal(
            prediction[control_cols],
            fitting._rows_for_fold(old_raw, bounds)[control_cols],
            check_dtype=False,
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            prediction,
            peer._predict(batch.assign(**parent.ODDS_PROBES), arms),
            check_exact=True,
        )
        stored = parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([model], meta) for role, (model, meta) in fitted.items()},
        )
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "bounds": bounds,
                "known_exact_control_fit": old["fit_sha"],
                "actual_candidate_fits": len(fitted),
                "training_census": plan["training_census"][stamp],
                "files": stored,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(prediction)
        print(stamp, "two race-weighted trees refit", flush=True)
    return flat._order(pd.concat(parts, ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan,
        training,
        held,
        signed,
        graph_plan,
        weights,
        config,
        spec,
        known,
        previous,
        pins,
    ) = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(
        store, plan, training, held, config, spec, known, previous["raw"], pins
    )
    with patch.object(reference, "ARMS", ARMS):
        corrected, parity = reference._correct(raw, signed, graph_plan, weights, pins)
    expected = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    pd.testing.assert_frame_equal(
        corrected[expected],
        previous["corrected"][expected],
        check_exact=True,
        check_dtype=False,
    )
    tapes = {
        label: store.write_parquet(f"{label}.parquet", data)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        label: fitting.measure(data, reference=CONTROL, arms=ARMS)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "frozen_control_report_sha": exact.REFERENCE_SHA,
                "all_three_raw_and_corrected_improved": all(
                    max(record["arms"][CANDIDATE]["delta"].values()) < 0
                    for record in scores.values()
                ),
                "scores": scores,
                "actual_candidate_refits": sum(
                    record["actual_candidate_fits"] for record in fits.values()
                ),
                "matched_control_before_after_bitwise": True,
                "correction_max_gaps_by_stage": parity,
                "same_day_jra_odds_mutation_bitwise": True,
                "saved_morning_used": False,
                "production_changed": False,
                "fit_receipts": {
                    stamp: report["fit_sha"] for stamp, report in fits.items()
                },
                "files": {p.name: c.file_sha(p) for p in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
