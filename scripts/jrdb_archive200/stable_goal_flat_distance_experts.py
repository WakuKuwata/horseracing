"""Test continuous distance specialization with full-field weighted rank refits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as protocol
from . import stable_goal_flat_candidate_replay as graph

c, flat, parent = protocol.c, protocol.flat, protocol.parent
KEYS, HEADS, LABELS = protocol.KEYS, protocol.HEADS, protocol.LABELS
OUT = protocol.OUT.with_name("stable-goal-flat-distance-experts-20261205-v1")
ANCHOR_METERS = (1200, 1750, 2350)
WIDTH_METERS = 375.0
OTHER_DISTANCE_FLOOR = 0.25
ARMS = ("current", "distance_experts")


def _weights(distance, center):
    density = np.exp(-0.5 * ((distance - center) / WIDTH_METERS) ** 2)
    raw = OTHER_DISTANCE_FLOOR + (1 - OTHER_DISTANCE_FLOOR) * density
    return raw / raw.mean()


def _attention(distance):
    anchors = np.asarray(ANCHOR_METERS)
    weight = np.column_stack(
        [np.interp(distance, anchors, basis) for basis in np.eye(len(anchors))]
    )
    np.testing.assert_allclose(weight.sum(axis=1), 1, atol=1e-14, rtol=0)
    return weight


def _weighted(original, weight):
    ranks, objective = original

    def loss(score, data):
        gradient, curvature = objective(score, data)
        return gradient * weight, curvature * weight

    return ranks, loss


def _fit(rows, window, contract, config, anchor, pins):
    fit, validation = parent.train._split(
        rows, "flat", window, config, rows.race_date.max()
    )
    teacher = parent.margin._join_teacher(fit, pins)
    objectives = {
        parent.adopted.CONTROL: flat.refinement._weighted_objective(
            fit, "reference_residual", None, anchor.year
        ),
        parent.adopted.MARGIN: parent.margin._objective(
            teacher, parent.margin.ARMS[parent.adopted.MARGIN]
        ),
    }
    distance = fit.distance.to_numpy(float)
    sizes = flat.refinement.odds.sizes_from_ids(fit.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    c.require(
        np.array_equal(distance, np.repeat(distance[starts], sizes))
        and np.isfinite(distance).all(),
        "GOAL_DISTANCE_EXPERTS_INCOMPLETE_FIELD",
    )
    result, receipts = {}, {}
    for center in ANCHOR_METERS:
        weights = _weights(distance, center)
        result[str(center)] = {
            name: parent.train._fit_flat(
                fit,
                validation,
                contract,
                anchor,
                objective=_weighted(objective, weights),
            )
            for name, objective in objectives.items()
        }
        receipts[str(center)] = {
            "minimum_weight": float(weights.min()),
            "maximum_weight": float(weights.max()),
            "effective_training_rows": float(
                weights.sum() ** 2 / np.square(weights).sum()
            ),
        }
    return result, {
        "train_through": fit.race_date.max(),
        "temperature_fit_through": validation.race_date.max(),
        "by_center": receipts,
    }


def _predict(rows, side, current, experts):
    base = protocol._predict(rows, current, side)
    gates = _attention(rows.distance.to_numpy(float))
    probability = np.zeros((len(rows), len(HEADS)))
    for index, center in enumerate(ANCHOR_METERS):
        prediction = protocol._predict(rows, experts[str(center)], side)
        pd.testing.assert_frame_equal(prediction[KEYS], base[KEYS], check_dtype=False)
        probability += gates[:, index, None] * prediction[HEADS].to_numpy(float)
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], base, HEADS))
    flat.p.Panel.check(panel, probability)
    return rows[[*KEYS, *LABELS]].assign(
        **{f"current_{head}": base[head].to_numpy() for head in HEADS},
        **{
            f"distance_experts_{head}": probability[:, i]
            for i, head in enumerate(HEADS)
        },
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m).resolve()): c.file_sha(m)
        for m in (__file__, protocol.__file__, graph.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(protocol.OUT / "inputs.json", "inputs_sha", pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    official = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, official["files"][teacher.name], pins)
    config, current = parent.train.policy(), parent.earlier._models(pins)
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    period = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "A runner's ranking patterns can be better estimated by giving more training weight to nearby distances and sharing strength smoothly between adjacent experts.",
            "prior_art_difference": "Changes the actual ranking and margin tree refits; fixed whole-race weights and continuous output sharing across neighboring distances, rather than a post-fit binary distance-segment residual.",
            "centers_m": list(ANCHOR_METERS),
            "kernel_width_m": WIDTH_METERS,
            "other_distance_weight_floor": OTHER_DISTANCE_FLOOR,
            "weights_unit": "whole race, normalized to the original training sum per center",
            "windows": period,
            "source_pins": pins,
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def load(label):
        name = f"{label}.parquet"
        return flat._order(table(protocol.OUT / name, source["files"][name], pins))

    history = load("training_full")
    cards = {side: load(f"{side}_archive_full") for side in protocol.SURFACES}
    morning = {side: load(f"{side}_original_morning") for side in protocol.SURFACES}
    blocks, saved, fit_receipts = {side: [] for side in cards}, [], {}
    for anchor, window in zip(parent.ANCHORS, period, strict=True):
        stamp = anchor.isoformat()
        experts, evidence = _fit(history, window, contract, config, anchor, pins)
        evidence["files"] = {}
        for center, fits in experts.items():
            evidence["files"].update(
                parent._weights_files(
                    store,
                    stamp,
                    center,
                    {key: ([model], spec) for key, (model, spec) in fits.items()},
                )
            )
        for side, track in protocol.SURFACES.items():
            target = protocol._rows_for_fold(cards[side], window)
            blocks[side].append(_predict(target, side, current[stamp], experts))
            if anchor == parent.ANCHORS[-1]:
                am = _predict(morning[side], side, current[stamp], experts)
                pd.testing.assert_frame_equal(
                    am,
                    _predict(
                        morning[side].assign(**parent.ODDS_PROBES),
                        side,
                        current[stamp],
                        experts,
                    ),
                    check_exact=True,
                )
                saved.append(am.assign(track_code=track))
        fit_receipts[stamp] = evidence
        store.write_json(f"folds/{stamp}/receipt.json", evidence)
        print(stamp, "three continuous distance experts fit", flush=True)
    archive = {
        side: flat._order(pd.concat(frames, ignore_index=True))
        for side, frames in blocks.items()
    }
    for side, data in archive.items():
        pd.testing.assert_frame_equal(data[KEYS], cards[side][KEYS], check_dtype=False)
    saved = flat._order(pd.concat(saved, ignore_index=True))
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "actual_rank_model_refits": 2 * len(period) * len(ANCHOR_METERS),
                "fits": fit_receipts,
                "raw_scores": {
                    side: protocol.measure(rows, arms=ARMS)
                    for side, rows in archive.items()
                },
                "raw_predictions_sha": {
                    side: c.file_sha(store.write_parquet(f"{side}-raw.parquet", rows))
                    for side, rows in archive.items()
                },
                "saved_predictions_sha": c.file_sha(
                    store.write_parquet("saved-raw.parquet", saved)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    outputs, native = graph.run(saved, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": native,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", outputs)
                ),
                "same_day_odds_mutation_bitwise": True,
                "new_independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
