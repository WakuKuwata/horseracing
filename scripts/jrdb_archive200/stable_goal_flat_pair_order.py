"""Learn finishing comparisons between actual opponents in the same flat race."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-pair-order-20261205-v1")
ARMS = ("current", "additive_pair_order", "opponent_interactions")
TERMS = (
    "idm",
    "form_time_gap_km_mean3",
    "form_finish_frac_mean3",
    "form_first3f_frac_mean3",
    "form_last3f_frac_mean3",
    "workout_relative_index",
    "form_surface_starts",
    "form_last_distance_gap",
    "carried_weight",
    "ref_win",
)
OPPONENT_TERMS = ((3, 4), (5, 6), (1, 7), (2, 8))
WEIGHT, RIDGE = 0.25, 0.06


def _relative(rows):
    x = rows[list(TERMS)].apply(pd.to_numeric).astype(float)
    groups = x.groupby(rows.race_id, sort=False)
    mean, scale = groups.transform("mean"), groups.transform("std").clip(lower=1e-6)
    values = ((x - mean) / scale).fillna(0).clip(-3.0, 3.0)
    return values.to_numpy(np.float32)


def _edges(rows, interactions):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    signals = _relative(rows)
    edges = []
    for size in np.unique(sizes):
        left, right = np.triu_indices(size, 1)
        positions = starts[sizes == size, None]
        a, b = (positions + left).ravel(), (positions + right).ravel()
        one, other = signals[a], signals[b]
        x = one - other
        if interactions:
            x = np.column_stack(
                (
                    x,
                    *(
                        one[:, j] * other[:, k] - one[:, k] * other[:, j]
                        for j, k in OPPONENT_TERMS
                    ),
                )
            )
        edges.append((a, b, x, len(left)))
    return sizes, edges


def _fit_pairs(learn, interactions):
    _, edge = _edges(learn, interactions)
    finish = learn.finish_order.to_numpy(float, na_value=np.nan)
    design, target, weights = [], [], []
    for a, b, x, total in edge:
        comparable = (
            np.isfinite(finish[a]) & np.isfinite(finish[b]) & (finish[a] != finish[b])
        )
        design.append(x[comparable])
        target.append(finish[a[comparable]] < finish[b[comparable]])
        field_pairs = comparable.reshape(-1, total).sum(axis=1)
        per_pair = np.repeat(1 / np.maximum(field_pairs, 1), total)
        weights.append(per_pair[comparable])
    design, target, weights = map(np.concatenate, (design, target, weights))
    design = design.astype(np.float64)
    weights /= weights.sum()

    def objective(coefficients):
        margins = design @ coefficients
        loss = np.dot(weights, np.logaddexp(0, margins) - target * margins)
        delta = expit(margins) - target
        derivative = design.T @ (weights * delta)
        return float(
            loss + RIDGE / 2 * np.dot(coefficients, coefficients)
        ), derivative + RIDGE * coefficients

    fitted = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    c.require(fitted.success and np.isfinite(fitted.x).all(), "GOAL_FLAT_ORDER_FIT")
    return fitted.x, {"known_pairs": len(target), "optimum": float(fitted.fun)}


def _score(rows, coefficients, interactions):
    sizes, blocks = _edges(rows, interactions)
    sums = np.zeros(len(rows))
    for left, right, predictor, _ in blocks:
        probability = expit(predictor.astype(np.float64) @ coefficients)
        sums += np.bincount(left, weights=probability, minlength=len(rows))
        sums += np.bincount(right, weights=1 - probability, minlength=len(rows))
    rate = (sums / np.repeat(sizes - 1, sizes)).clip(1e-6, 1 - 1e-6)
    return logit(rate), sizes


def _forecast(rows, incumbent, side, fits):
    base = fitting._predict(rows, incumbent, side)
    rate = base[HEADS].to_numpy(float)
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], base, HEADS))
    outcome = rows[[*KEYS, *LABELS]].assign(
        **{f"current_{head}": rate[:, j] for j, head in enumerate(HEADS)}
    )
    for arm, details in fits.items():
        score, sizes = _score(rows, details["coefficients"], details["interactions"])
        forecast = flat.refinement._marginals(score, sizes, details["temperatures"])
        mixed = (1 - WEIGHT) * rate + WEIGHT * forecast
        flat.p.Panel.check(panel, mixed)
        outcome = outcome.assign(
            **{f"{arm}_{head}": mixed[:, j] for j, head in enumerate(HEADS)}
        )
    return outcome


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, fitting.__file__, replay.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    config = parent.train.policy()
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    incumbent = parent.earlier._models(pins)
    plan = c.seal(
        {
            "hypothesis": "Learning which runners beat each other directly can capture asymmetric pace/finish and fitness/experience interactions absent from additive race scores.",
            "matched_ablation": "Same training pair labels, weights and downstream calibration, removing only the opposing-runner interaction products.",
            "features": list(TERMS),
            "antisymmetric_interactions": [
                (TERMS[i], TERMS[j]) for i, j in OPPONENT_TERMS
            ],
            "labels": "All observed exclusive order pairs of ranked actual starters. Each race has equal total weight.",
            "probabilities": "Per-runner mean probability of outranking each opponent, decoded through a whole-field joint ranking distribution.",
            "fixed_blend": WEIGHT,
            "l2": RIDGE,
            "windows": windows,
            "evaluation_group": "All frozen retrospective fields and original mornings. Registered subgroup has at least half the field with >=3 prior exact surface runs.",
            "target_jra_win_or_place_odds_features": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)

    def load(n):
        path = f"{n}.parquet"
        return flat._order(table(fitting.OUT / path, source["files"][path], pins))

    training = load("training_full")
    archived = {side: load(f"{side}_archive_full") for side in fitting.SURFACES}
    exact = {side: load(f"{side}_original_morning") for side in fitting.SURFACES}
    blocks, saved, receipts = {side: [] for side in archived}, [], {}
    for w in windows:
        anchor = w["anchor"]
        learned, tune = parent.train._split(
            training, "flat", w, config, training.race_date.max()
        )
        receipt = {}
        for side, track in fitting.SURFACES.items():
            training_side = flat._order(learned.loc[learned.track_code.eq(track)])
            tune_side = flat._order(tune.loc[tune.track_code.eq(track)])
            specs = {}
            for name, interactions in zip(ARMS[1:], (False, True), strict=True):
                coefficients, evidence = _fit_pairs(training_side, interactions)
                tune_score, _ = _score(tune_side, coefficients, interactions)
                specs[name] = {
                    **evidence,
                    "coefficients": coefficients,
                    "interactions": interactions,
                    "temperatures": flat.refinement._temperatures(
                        tune_score, tune_side, "stage"
                    ),
                }
            values = fitting._rows_for_fold(archived[side], w)
            blocks[side].append(_forecast(values, incumbent[anchor], side, specs))
            receipt[side] = {
                "training_through": training_side.race_date.max(),
                "calibrated_through": tune_side.race_date.max(),
                "arms": {
                    name: {**data, "coefficients": data["coefficients"].tolist()}
                    for name, data in specs.items()
                },
            }
            if w == windows[-1]:
                rows = exact[side]
                original = _forecast(rows, incumbent[anchor], side, specs)
                pd.testing.assert_frame_equal(
                    original,
                    _forecast(
                        rows.assign(**parent.ODDS_PROBES),
                        incumbent[anchor],
                        side,
                        specs,
                    ),
                    check_exact=True,
                )
                saved.append(original.assign(track_code=track))
        receipts[anchor] = receipt
        store.write_json(f"fits/{anchor}.json", receipt)
        print(anchor, "paired order and opponent-interaction fits", flush=True)
    scores, files = {}, {}
    for side, parts in blocks.items():
        rows = flat._order(pd.concat(parts, ignore_index=True))
        pd.testing.assert_frame_equal(
            rows[KEYS], archived[side][KEYS], check_dtype=False
        )
        quality = (
            archived[side]
            .form_surface_starts.fillna(0)
            .ge(3)
            .groupby(rows.race_id)
            .transform("mean")
        )
        scores[side] = {
            cohort: {
                ref: fitting.measure(subset, reference=ref, arms=ARMS)
                for ref in ("current", "additive_pair_order")
            }
            for cohort, subset in (
                ("all", rows),
                ("rich_surface_form", rows.loc[quality.ge(0.5)].reset_index(drop=True)),
            )
        }
        files[side] = c.file_sha(store.write_parquet(f"{side}-archive.parquet", rows))
    saved = flat._order(pd.concat(saved, ignore_index=True))
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "actual_halfyear_pair_models": len(receipts) * 4,
                "paired_archive_scores": scores,
                "archive_prediction_sha": files,
                "saved_prediction_sha": c.file_sha(
                    store.write_parquet("saved-raw-predictions.parquet", saved)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    forecasts, report = replay.run(
        saved, ARMS, ("current", "additive_pair_order"), pins
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": report,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", forecasts)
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
