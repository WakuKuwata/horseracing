"""Train a dirt ranker on matched full and deliberately masked JRDB history."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as native
from . import stable_goal_flat_direct_rank_mass as rank

c, flat, fitting, parent = rank.c, rank.flat, rank.fitting, rank.parent
KEYS, HEADS, LABELS = rank.KEYS, rank.HEADS, rank.LABELS
OUT = fitting.OUT.with_name("stable-goal-dirt-paired-consistency-20261205-v1")
VIEWS = ("full", "rank_only")
ARMS = ("current", "paired_supervised", "paired_consistency")
STRENGTHS = {"paired_supervised": 0.0, "paired_consistency": 0.4}


def _pair_gradient(masked, panel, weights, teacher, active):
    h, mass, slope = rank._forward(*masked, panel, weights)
    known = active > 0
    c.require(
        np.all(mass[known] > 0) and np.all(teacher[known] > 0),
        "DIRT_PAIRED_NONPOSITIVE_MASS",
    )
    factor = active[:, None] / active.sum()
    difference = np.log(teacher[known]) - np.log(mass[known])
    loss = np.sum(factor[known] * teacher[known] * difference)
    gradient = np.zeros_like(mass)
    gradient[known] = -factor[known] * teacher[known] / mass[known]
    score_gradient = rank.transport._pullback(panel, mass, gradient) * slope
    hidden_gradient = (score_gradient @ weights[-1].T) * (1 - h**2)
    values, _ = masked
    return loss, (
        values.T @ hidden_gradient,
        hidden_gradient.sum(axis=0),
        h.T @ score_gradient,
    )


def _active_runners(full, masked, sizes):
    changed = np.any(full[0] != masked[0], axis=1) | np.any(
        full[1] != masked[1], axis=1
    )
    fields = np.logical_or.reduceat(changed, rank.learning._starts(sizes))
    return np.repeat(np.where(fields, 1 / sizes, 0), sizes)


def _check_gradient(full, masked):
    sizes = flat.refinement.odds.sizes_from_ids(full.race_id.to_numpy())
    take = sizes[:6].sum()
    left, right = rank._fit_inputs(full.iloc[:take]), rank._fit_inputs(masked.iloc[:take])
    panel = rank._panel(sizes[:6])
    active = _active_runners(left, right, sizes[:6])
    c.require(active.any(), "DIRT_PAIRED_GRADIENT_MASK_INACTIVE")
    weights = rank._initial(left[0].shape[1])
    _, teacher, _ = rank._forward(*left, panel, weights)
    _, gradients = _pair_gradient(right, panel, weights, teacher, active)
    for i, index in enumerate(((2, 1), (5,), (6, 2))):
        delta = 1e-5
        origin = weights[i][index]
        weights[i][index] = origin + delta
        above = _pair_gradient(right, panel, weights, teacher, active)[0]
        weights[i][index] = origin - delta
        below = _pair_gradient(right, panel, weights, teacher, active)[0]
        weights[i][index] = origin
        np.testing.assert_allclose(
            (above - below) / (2 * delta), gradients[i][index], atol=1e-8
        )


def _fit(full, masked, strength):
    sizes = flat.refinement.odds.sizes_from_ids(full.race_id.to_numpy())
    starts = rank.learning._starts(sizes)
    left, right = rank._fit_inputs(full), rank._fit_inputs(masked)
    active = _active_runners(left, right, sizes)
    labels = rank._labels(full)
    weights = rank._initial(left[0].shape[1])
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    rng = np.random.default_rng(rank.learning.SEED)
    step = 0
    for _ in range(rank.EPOCHS):
        schedule = rng.permutation(len(sizes))
        for offset in range(0, len(sizes), rank.BATCH):
            fields = schedule[offset : offset + rank.BATCH]
            rows = rank.learning._selected(sizes, starts, fields)
            panel = rank._panel(sizes[fields])
            complete = tuple(values[rows] for values in left)
            sparse = tuple(values[rows] for values in right)
            observed = tuple(values[rows] for values in labels)
            full_loss, full_grad = rank._objective(*complete, panel, observed, weights)
            rank_loss, rank_grad = rank._objective(*sparse, panel, observed, weights)
            loss = 0.5 * (full_loss + rank_loss)
            direction = [0.5 * (a + b) for a, b in zip(full_grad, rank_grad, strict=True)]
            if strength and active[rows].any():
                # Freeze the full forecast for this step; KL only updates the masked branch.
                _, teacher, _ = rank._forward(*complete, panel, weights)
                divergence, gradients = _pair_gradient(
                    sparse, panel, weights, teacher, active[rows]
                )
                loss += strength * divergence
                direction = [
                    a + strength * b for a, b in zip(direction, gradients, strict=True)
                ]
            c.require(np.isfinite(loss), "DIRT_PAIRED_NONFINITE_LOSS")
            step += 1
            for i, gradient in enumerate(direction):
                momentum[i] = 0.9 * momentum[i] + 0.1 * gradient
                speed[i] = 0.999 * speed[i] + 0.001 * gradient**2
                first = momentum[i] / (1 - 0.9**step)
                second = speed[i] / (1 - 0.999**step)
                weights[i] -= rank.learning.STEP * first / (np.sqrt(second) + 1e-8)
    return weights, {
        "fit_races": len(sizes),
        "fit_rows": len(full),
        "first_label_date": full.race_date.min(),
        "last_label_date": full.race_date.max(),
        "changed_input_fields": int(np.count_nonzero(active[starts])),
        "updates": step,
    }


def _predict(rows, incumbent, fits):
    base = fitting._predict(rows, incumbent, "dirt")
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], base, HEADS))
    root = base[HEADS].to_numpy(float)
    values, offsets = rank._fit_inputs(rows)
    output = rows[[*KEYS, *LABELS]].assign(
        **{f"current_{name}": root[:, i] for i, name in enumerate(HEADS)}
    )
    for key, weights in fits.items():
        _, mass, _ = rank._forward(values, offsets, panel, weights)
        candidate = (1 - rank.learning.BLEND) * root + rank.learning.BLEND * mass.cumsum(
            axis=1
        )[:, :3]
        flat.p.Panel.check(panel, candidate)
        output = output.assign(
            **{f"{key}_{name}": candidate[:, i] for i, name in enumerate(HEADS)}
        )
    return output


def _join(source, pins, name):
    file = f"{name}.parquet"
    return flat._order(
        flat.production._table(fitting.OUT / file, source["files"][file], pins)
    )


def _archive_comparison(full, masked):
    pd.testing.assert_frame_equal(full[[*KEYS, *LABELS]], masked[[*KEYS, *LABELS]], check_dtype=False)
    values = {}
    for arm in ARMS:
        columns = [f"{arm}_{name}" for name in HEADS]
        gap = (full[columns] - masked[columns]).abs().mean()
        values[arm] = dict(zip(HEADS, gap.tolist(), strict=True))
    return values


def _original_native(saved, source, pins):
    turf = _join(source, pins, "turf_original_morning")
    _, witnesses, _ = native.replay._witnesses(pins)
    companion = flat._join(turf[[*KEYS, *LABELS]], witnesses["raw"], HEADS)
    for arm in ARMS:
        companion = companion.assign(
            **{f"{arm}_{name}": companion[name].to_numpy() for name in HEADS}
        )
    features = [*KEYS, *LABELS, *(f"{arm}_{name}" for arm in ARMS for name in HEADS)]
    fields = flat._order(
        pd.concat(
            [saved[features].assign(track_code=2), companion[features].assign(track_code=1)],
            ignore_index=True,
        )
    )
    result, report = native.run(fields, ARMS, ("current", "paired_supervised"), pins)
    turf = result.loc[result.track_code.eq(1)]
    for stage in ("raw", "corrected"):
        expected = turf[[f"{stage}_{native.replay.PUBLIC}_{h}" for h in HEADS]]
        for arm in ARMS:
            np.testing.assert_array_equal(
                turf[[f"{stage}_{arm}_{h}" for h in HEADS]].to_numpy(),
                expected.to_numpy(),
            )
    return result, report


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, rank.__file__, rank.transport.__file__, native.__file__)
    }
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    cycle = read(fitting.OUT / "registration.json", "registration_sha", pins)
    c.require(source["registration_sha"] == cycle["registration_sha"], "DIRT_PAIRED_PROJECTION")
    labeled = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    file = flat.SOURCE / "features.parquet"
    label_path = flat._checked_file(file, labeled["sources"][str(file)], pins)
    config, incumbent = parent.train.policy(), parent.earlier._models(pins)
    release, receipt = flat.production._active(pins)
    folds = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "Shared conditioning on paired observed vs broad formal-SED-masked histories improves original morning probability estimates.",
            "fixed_supervision": "Both arms receive both complete race views, 50% per view; same labels, optimizer, initialization and fixed epochs.",
            "teacher": "Rank-only branch fits detached full-view four-slot probabilities via KL, per changed field with equal weight per field.",
            "arms": STRENGTHS,
            "candidate_probability_blend": rank.learning.BLEND,
            "epochs": rank.EPOCHS,
            "seed": rank.learning.SEED,
            "native_release_sha": release["release_sha"],
            "native_activation_receipt_sha": receipt["receipt_sha"],
            "folds": folds,
            "pair_source_sha": source["inputs_sha"],
            "simulation": cycle["rank_only_simulation"],
            "training_dirt_fields": 17003,
            "archive_dirt_fields_per_view": 4880,
            "genuine_saved_morning_reused_fields": 60,
            "independent_final_fields": 0,
            "same_day_odds_in_predictors": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    path = store.root / "registration.json"
    if path.exists():
        c.require(c.read(path) == registration, "DIRT_PAIRED_REGISTRATION_DRIFT")
    else:
        store.write_json(path.name, registration)
    print("registered paired dirt comparison", registration["registration_sha"], flush=True)

    pairs = {
        view: _join(source, pins, f"training_{view}").loc[lambda rows: rows.track_code.eq(2)]
        for view in VIEWS
    }
    for view in VIEWS:
        pairs[view] = flat._order(pairs[view])
    pd.testing.assert_frame_equal(
        pairs["full"][[*KEYS, "finish_order"]],
        pairs["rank_only"][[*KEYS, "finish_order"]],
        check_dtype=False,
    )
    c.require(pairs["full"].race_id.nunique() == 17003, "DIRT_PAIRED_TRAINING_CENSUS")
    labels = pd.read_parquet(label_path, columns=[*KEYS, *LABELS])
    pairs["full"] = flat._join(pairs["full"], labels, LABELS)
    archive = {
        view: _join(source, pins, f"dirt_archive_{view}") for view in VIEWS
    }
    original = _join(source, pins, "dirt_original_morning")
    c.require(
        all(a.race_id.nunique() == 4880 for a in archive.values())
        and original.race_id.nunique() == 60
        and set(original.race_id).isdisjoint(pairs["full"].race_id),
        "DIRT_PAIRED_TEST_CENSUS",
    )
    _check_gradient(pairs["full"], pairs["rank_only"])
    by_view, records, saved = {view: [] for view in VIEWS}, {}, None
    for fold in folds:
        anchor = fold["anchor"]
        full, _ = parent.train._split(
            pairs["full"], "flat", fold, config, pairs["full"].race_date.max()
        )
        masked = pairs["rank_only"].loc[full.index]
        pd.testing.assert_frame_equal(full[KEYS], masked[KEYS], check_dtype=False)
        fits, evidence = {}, {}
        for arm, strength in STRENGTHS.items():
            fits[arm], evidence[arm] = _fit(full, masked, strength)
        file = store.write_json(
            f"weights/{anchor}.json",
            {arm: [weight.tolist() for weight in weights] for arm, weights in fits.items()},
        )
        records[anchor] = {"arms": evidence, "weights_sha": c.file_sha(file)}
        for view in VIEWS:
            target = fitting._rows_for_fold(archive[view], fold)
            by_view[view].append(_predict(target, incumbent[anchor], fits))
        if fold == folds[-1]:
            saved = _predict(original, incumbent[anchor], fits)
            pd.testing.assert_frame_equal(
                saved,
                _predict(original.assign(**parent.ODDS_PROBES), incumbent[anchor], fits),
                check_exact=True,
            )
        print(anchor, "two actual paired dirt refits", flush=True)
    outputs = {view: flat._order(pd.concat(parts, ignore_index=True)) for view, parts in by_view.items()}
    for view, frame in outputs.items():
        pd.testing.assert_frame_equal(frame[KEYS], archive[view][KEYS], check_dtype=False)
    saved_path = store.write_parquet("saved-morning-raw.parquet", saved)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "fits": records,
            "actual_halfyear_fits": 2 * len(records),
            "score": {
                name: {
                    ref: fitting.measure(rows, reference=ref, arms=ARMS)
                    for ref in ("current", "paired_supervised")
                }
                for name, rows in {**outputs, "original_morning": saved}.items()
            },
            "paired_archive_mean_absolute_difference": _archive_comparison(*outputs.values()),
            "archive_files": {
                view: c.file_sha(store.write_parquet(f"archive-{view}.parquet", frame))
                for view, frame in outputs.items()
            },
            "saved_morning_sha": c.file_sha(saved_path),
            "same_day_odds_mutation_bitwise": True,
        },
        "report_sha",
    )
    raw = store.write_json("raw-report.json", report)
    print("paired fits complete; exact morning native replay starting", flush=True)
    forecasts, native_report = _original_native(saved, source, pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": native_report,
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", forecasts)
                ),
                "untouched_turf_bitwise": True,
                "independent_final_fields": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
