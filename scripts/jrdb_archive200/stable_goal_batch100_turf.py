"""Run preregistered true Jan/Jul turf category trials against the deployed mix."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy import sparse
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_turf_category_paid_set as prior

annual, category, model, flat, frozen, c = (
    prior.annual,
    prior.category,
    prior.model,
    prior.flat,
    prior.frozen,
    prior.c,
)
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
OUT = annual.OUT.with_name("stable-goal-batch100-turf-20261205-v1")
SCREEN, CHALLENGE = "2024", "2025"
FIXED = ("raw", "corrected")
TRIALS = (
    (
        "absolute_ability",
        "Add absolute IDC/clock levels to within-field scale to distinguish objectively strong and weak turf fields",
    ),
    (
        "recent_clock_reversal",
        "Compare each horse's last and last-three turf-normalized clock to distinguish short-term improvement",
    ),
    (
        "sectional_reversal",
        "Compare recent opening and closing fraction with each horse's own longer profile",
    ),
    (
        "finish_reversal",
        "Compare recent finish fraction and stretch gain with own last-three profile",
    ),
    (
        "same_surface_transfer",
        "Represent last-start surface and same-surface evidence as continuous form confidence",
    ),
    (
        "clock_distance_transfer",
        "Gate last relative clock by distance transfer and expose remaining clock reliability",
    ),
    (
        "relative_traffic",
        "Add absolute early/late fraction displacements interacted with card field size",
    ),
    (
        "carried_weight_context",
        "Represent declared load compared with same age and sex peers, distinct from overall field weight",
    ),
    (
        "age_distance",
        "Expose official age and distance interaction in the category branch",
    ),
    (
        "gate_geometry",
        "Represent physical draw rail exposure and its interaction with registered distance and field size",
    ),
    (
        "class_transition_context",
        "Let class code interact with pre-race mature form indicators through a separate numeric group",
    ),
    (
        "short_rest_recovery",
        "Represent a smoothly decaying carryover from extremely recent racing, conditional on attained clock",
    ),
    (
        "layoff_evidence",
        "Distinguish recent missingness from genuinely long breaks, with turf evidence scale",
    ),
    (
        "trailing_finish_level",
        "Add signed preceding ordinal and trailing top-three frequency with a reliability transform",
    ),
    (
        "rival_sign_support",
        "Shrink net direct-vs-opposite rival evidence by its observed support and directional balance",
    ),
    (
        "rival_opponent_density",
        "Represent concentration of paired observations versus the fraction of the current field observed",
    ),
    (
        "rival_path_agreement",
        "Represent agreement between direct race comparisons and prior-follow bridge comparisons",
    ),
    (
        "pack_pressure_support",
        "Expose observed early pace support and pressure separate from individual hidden embedding",
    ),
    (
        "pace_gaps",
        "Add absolute top-of-field early-style concentration and pace separation",
    ),
    (
        "practice_finish_shape",
        "Add pre-race workout closing/overall contrast with its registered freshness",
    ),
    (
        "practice_evidence",
        "Treat missing workouts separately from group-level coverage and individual rest interaction",
    ),
    (
        "style_volatility",
        "Represent disagreement across prior style-neighbor evidence versus stable tactical flexibility",
    ),
    (
        "course_rider_interaction",
        "Learn a training-vocabulary crossed venue/rider effect in the category branch",
    ),
    (
        "pedigree_distance_context",
        "Learn sire-line by declared distance band using only the chronological training vocabulary",
    ),
    (
        "calendar_balanced_gradient",
        "Balance the learn objective by calendar-season racing density",
    ),
    (
        "field_size_balanced_gradient",
        "Balance the learn objective for underrepresented small and large fields",
    ),
    (
        "venue_balanced_gradient",
        "Balance learn objective by venue support without changing incoming probabilities or field gates",
    ),
    (
        "competitive_stage_gradient",
        "Give greater stage focus to close officially registered pre-race IDM gaps",
    ),
    (
        "formal_clock_gradient",
        "Give modestly more training influence to races with authenticated formal-clock coverage",
    ),
    (
        "runner_up_boundary",
        "Allocate explicit larger loss weight to the second finishing-position choice",
    ),
    (
        "context_form_reliability",
        "Attenuate learned opponent interaction when the field's formal run evidence is sparse",
    ),
    (
        "context_opponent_quality",
        "Pool opponents proportionally to signed pre-race IDM strength with bounded weights",
    ),
    (
        "context_centered_contrast",
        "Represent each hidden coordinate's deviation from its opponents within the field",
    ),
)


def _num(rows, name):
    return pd.to_numeric(rows[name], errors="coerce").to_numpy(float, na_value=np.nan)


def _race(rows, values, function):
    return (
        pd.Series(values)
        .groupby(rows.race_id.to_numpy(), sort=False)
        .transform(function)
        .to_numpy(float)
    )


def _cross(rows, name):
    if name == "course_rider_interaction":
        first, second = rows.venue_code, rows.jockey_id
    else:
        first = rows.sire_line
        second = pd.cut(rows.distance, [0, 1400, 1800, 2200, np.inf]).astype("string")
    return first.astype("string").str.cat(second.astype("string"), sep="|")


def _features(rows):
    def n(name):
        return _num(rows, name)

    def lag(name):
        return n("form_" + name + "_last") - n("form_" + name + "_mean3")

    idm, distance, age, days, size = (
        n(k) for k in ("idm", "distance", "age", "previous_days_ago", "field_size")
    )
    load, frame, early, late = (
        n(k)
        for k in (
            "carried_weight",
            "frame",
            "form_early_pos_frac_mean3",
            "form_last3f_frac_mean3",
        )
    )
    clock, weight, surface_starts = (
        n(k)
        for k in (
            "form_time_gap_km_mean3",
            "form_last_distance_gap",
            "form_surface_starts",
        )
    )
    turf_form = n("form_surface_top3_mean3")
    fit_count = np.log1p(np.maximum(surface_starts, 0))
    stretch = n("form_finish_gain_frac_mean3")
    gate = (frame - 4.5) / 4
    grouped = rows.assign(weight_source=load).groupby(
        ["race_id", "age", "sex_code"], dropna=False
    )["weight_source"]
    group_size = grouped.transform("count").to_numpy()
    group_mean = grouped.transform("mean").to_numpy()
    load_vs_other = np.where(
        group_size >= 3,
        (load - group_mean) * group_size / np.maximum(group_size - 1, 1),
        np.nan,
    )
    coverage = _race(rows, np.isfinite(clock).astype(float), "mean")
    recent = np.exp(-days / 21)
    travel = np.exp(-np.abs(weight) / 300)
    huge_rest = np.log1p(np.maximum(days - 90, 0))
    rival_net, rival_support = (
        n("field_prior_rival_net"),
        n("field_prior_rival_support"),
    )
    follow_rank, follow_support = (
        n("past_rival_follow_rank"),
        n("past_rival_follow_support"),
    )
    rival_ahead, rival_behind = (
        n("field_prior_rival_ahead"),
        n("field_prior_rival_behind"),
    )
    practice_index, practice_finish, practice_days = (
        n(k) for k in ("cyb_workout_index", "cyb_finish_index", "cha_workout_days_ago")
    )
    day_shape = n("early_observed_share")
    early_field_rank = (
        pd.Series(early)
        .groupby(rows.race_id.to_numpy(), sort=False)
        .rank(pct=True)
        .to_numpy()
    )
    early_fast = np.where(np.isfinite(early), early < 0.28, np.nan)
    same_surface = n("form_last_same_surface")
    cutoff_gap = n("relative_idm_gap")
    pos, pos_sd = n("previous_finish_order"), n("previous_top3_rate_last3_observed")
    tactical = np.column_stack(
        [n(f"past_style_tactical_flexibility_{i}") for i in range(4)]
    )
    neighbors = np.column_stack(
        [n(f"past_style_early_speed_neighbors_{i}") for i in range(3)]
    )
    return tuple(
        np.column_stack(group)
        for group in (
            (idm, clock, _race(rows, idm, "mean"), _race(rows, clock, "mean")),
            (lag("time_gap_km"), clock, lag("time_gap_km") * fit_count),
            (
                lag("first3f_frac"),
                lag("last3f_frac"),
                lag("last3f_frac") - lag("first3f_frac"),
            ),
            (lag("finish_frac"), lag("finish_gain_frac"), stretch),
            (
                same_surface,
                turf_form * np.sqrt(np.maximum(surface_starts, 0)),
                same_surface * clock,
            ),
            (n("form_time_gap_km_last") * travel, weight, travel * cutoff_gap),
            (early * np.log1p(size), late * np.log1p(size), stretch * np.log1p(size)),
            (load_vs_other, load_vs_other * (distance - 1600), group_size),
            (age, (age - 4) * (distance - 1600), (age - 4) * fit_count),
            (gate, gate * (distance - 1600), gate * np.log1p(size)),
            (
                n("grade_code") * idm,
                n("joken_code") * clock,
                n("grade_code") * fit_count,
            ),
            (recent * clock, recent * lag("time_gap_km"), np.minimum(days, 28)),
            (huge_rest, huge_rest * fit_count, np.isnan(days).astype(float)),
            (np.log1p(pos), pos_sd, pos_sd * np.sqrt(np.maximum(surface_starts, 0))),
            (
                rival_net * rival_support / (rival_support + 4),
                rival_ahead - rival_behind,
                rival_support,
            ),
            (
                rival_support / np.maximum(size - 1, 1),
                follow_support / np.maximum(size - 1, 1),
            ),
            (
                rival_net * (0.5 - follow_rank),
                np.minimum(rival_support, follow_support),
                follow_rank,
            ),
            (
                day_shape,
                n("early_pressure"),
                coverage * n("late_advantage_under_pressure"),
            ),
            (
                _race(rows, early_fast, "mean"),
                _race(rows, early, "std"),
                early_field_rank,
            ),
            (
                practice_finish - practice_index,
                practice_finish * np.exp(-practice_days / 14),
                practice_days,
            ),
            (
                n("workout_available_share"),
                practice_days * recent,
                np.isfinite(practice_index).astype(float),
            ),
            (
                np.ptp(tactical, axis=1),
                np.ptp(neighbors, axis=1),
                tactical[:, -1] - tactical[:, 0],
            ),
        )
    )


def _additional(learn, tune, held, index, name):
    if index < 22:
        first, second, third = learn[index], tune[index], held[index]
        # Freeze adequate train-only scaling while retaining NaN as explicit missing.
        means = np.nanmean(first, axis=0)
        sd = np.nanstd(first, axis=0)
        c.require(
            np.isfinite(means).all() and np.isfinite(sd).all() and np.any(sd > 0),
            f"TURF_BATCH_UNSUPPORTED_FEATURE: {name}",
        )

        def standardize(values):
            scaled = np.clip((values - means) / np.maximum(sd, 1e-10), -8, 8)
            return sparse.csr_matrix(
                np.column_stack((np.nan_to_num(scaled), ~np.isfinite(values)))
            )

        return tuple(standardize(values) for values in (first, second, third)), {
            "mean": means.tolist(),
            "scale": sd.tolist(),
        }
    if index < 24:
        exact = [
            x.fillna(category.MISSING_CATEGORY)
            for x in (learn[index], tune[index], held[index])
        ]
        counts = exact[0].value_counts()
        labels = {
            label: i
            for i, label in enumerate(
                sorted(counts.index[counts >= category.MIN_OBSERVATIONS])
            )
        }
        c.require(len(labels) > 2, f"TURF_BATCH_UNSUPPORTED_VOCAB: {name}")

        def indicator(values):
            columns = values.map(labels)
            present = columns.notna()
            return sparse.csr_matrix(
                (
                    np.ones(int(present.sum())),
                    (np.flatnonzero(present), columns[present].astype(int)),
                ),
                shape=(len(values), len(labels)),
            )

        return tuple(indicator(x) for x in exact), {"labels": labels}
    return (None, None, None), {}


def _memo(rows):
    return (*_features(rows), *(_cross(rows, name) for name, _ in TRIALS[22:24]))


def _plan_weights(rows, sizes, starts, name):
    w = np.ones((len(sizes), 3))
    if name == "calendar_balanced_gradient":
        month = rows.race_date.str[5:7].to_numpy()[starts]
        counts = pd.Series(month).map(pd.Series(month).value_counts()).to_numpy()
        w *= np.sqrt(np.median(counts) / counts)[:, None]
    elif name == "field_size_balanced_gradient":
        counts = pd.Series(sizes).map(pd.Series(sizes).value_counts()).to_numpy()
        w *= np.clip(np.sqrt(np.median(counts) / counts), 0.6, 1.7)[:, None]
    elif name == "venue_balanced_gradient":
        code = rows.venue_code.to_numpy()[starts]
        counts = pd.Series(code).map(pd.Series(code).value_counts()).to_numpy()
        w *= np.clip(np.sqrt(np.median(counts) / counts), 0.6, 1.7)[:, None]
    elif name == "competitive_stage_gradient":
        idm = _num(rows, "idm")
        gap = np.array(
            [
                max(
                    0.0,
                    np.ptp(
                        np.sort(
                            idm[start : start + size][
                                np.isfinite(idm[start : start + size])
                            ]
                        )[-2:]
                    ),
                )
                if np.isfinite(idm[start : start + size]).sum() >= 2
                else np.nan
                for size, start in zip(sizes, starts, strict=True)
            ]
        )
        tight = np.exp(-gap / 10)
        w[:, 0] = 0.9 + 0.2 * np.nan_to_num(tight, nan=0.5)
        w[:, 1:] = ((3 - w[:, 0]) / 2)[:, None]
    elif name == "formal_clock_gradient":
        measured = np.isfinite(_num(rows, "form_time_gap_km_mean3"))
        w *= (0.8 + 0.4 * np.add.reduceat(measured, starts) / sizes)[:, None]
    elif name == "runner_up_boundary":
        w[:] = (1, 1.3, 0.7)
    return w / w.mean()


def _peer_inputs(rows, name):
    if name == "context_form_reliability":
        form = np.isfinite(_num(rows, "form_time_gap_km_mean3")).astype(float)
        return np.column_stack(
            (np.ones(len(rows)), 0.5 + 0.5 * _race(rows, form, "mean"))
        )
    if name == "context_opponent_quality":
        idm = _num(rows, "idm_vs_field")
        scale = np.exp(0.5 * np.clip(np.nan_to_num(idm), -2, 2))
        return np.column_stack((scale, np.ones(len(rows))))
    return np.ones((len(rows), 2))


def _private(values, sizes, weights, name, context):
    if name not in {x[0] for x in TRIALS[-3:]}:
        private, peer, denom, margin = model._embedding(values, sizes, weights, True)
        return private, peer, denom, margin, private * peer
    matrix, bias, own, link = weights
    private = np.tanh(values @ matrix + bias)
    starts = model._starts(sizes)
    influence, assurance = context.T
    weighted = influence[:, None] * private
    total = np.repeat(np.add.reduceat(weighted, starts, axis=0), sizes, axis=0)
    denominator = (
        np.repeat(np.add.reduceat(influence, starts), sizes) - influence
    ).clip(min=1e-9)[:, None]
    peer = (total - weighted) / denominator
    center = private if name == "context_centered_contrast" else 0.0
    product = private * (peer - center) * assurance[:, None]
    return private, peer, denominator, private @ own + product @ link, product


def _objective(values, sizes, ranks, offset, weights, name, scale, context):
    private, peer, denominator, margin, product = _private(
        values, sizes, weights, name, context
    )
    starts = model._starts(sizes)
    u = margin + offset
    loss, dscore = 0.0, np.zeros(len(values))
    for stage in (1, 2, 3):
        winner = ranks == stage
        p = flat.refinement.rank._stage_prob(u, ranks >= stage, sizes, starts)
        w = np.repeat(scale[:, stage - 1], sizes)
        loss -= (w[winner] * np.log(p[winner])).sum()
        dscore += w * (p - winner)
    loss /= 3 * len(sizes)
    dscore /= 3 * len(sizes)
    _, _, own, link = weights
    influence, assurance = context.T
    own_gradient = peer - 2 * private if name == "context_centered_contrast" else peer
    back = dscore[:, None] * private * link * assurance[:, None] / denominator
    field = np.repeat(np.add.reduceat(back, starts, axis=0), sizes, axis=0)
    dh = dscore[:, None] * (own + link * own_gradient * assurance[:, None])
    dh += influence[:, None] * (field - back)
    dz = dh * (1 - np.square(private))
    grads = values.T @ dz, dz.sum(axis=0), private.T @ dscore, product.T @ dscore
    penalty = sum(np.square(w).sum() for w in weights)
    return loss + model.RIDGE * penalty / 2, [
        g + model.RIDGE * w for g, w in zip(grads, weights, strict=True)
    ]


def _gradient_check():
    x = np.random.default_rng(17)
    values, offset = x.normal(size=(9, 5)), x.normal(size=9)
    sizes, ranks = np.array([4, 5]), np.array([2, 1, 3, 4, 2, 5, 4, 3, 1])
    weights = model._initial(values.shape[1])
    weights[3] = x.normal(size=model.WIDTH)
    original = model._objective(values, sizes, ranks, offset, weights, True)
    ordinary = _objective(
        values, sizes, ranks, offset, weights, "", np.ones((2, 3)), np.ones((9, 2))
    )
    for old, new in zip(
        (original[0], *original[1]), (ordinary[0], *ordinary[1]), strict=True
    ):
        np.testing.assert_allclose(old, new, atol=2e-15, rtol=0)
    gaps = {}
    for name, _ in TRIALS[-3:]:
        context = x.uniform(0.5, 1.5, size=(9, 2))
        scale = x.uniform(0.5, 1.5, size=(2, 3))
        kwargs = name, scale, context
        grad = _objective(values, sizes, ranks, offset, weights, *kwargs)[1]
        maximum = 0.0
        for i, w in enumerate(weights):
            direction = x.normal(size=w.shape)
            direction /= np.linalg.norm(direction)
            pair = []
            for sign in (-1, 1):
                changed = weights.copy()
                changed[i] = w + sign * 1e-5 * direction
                pair.append(
                    _objective(values, sizes, ranks, offset, changed, *kwargs)[0]
                )
            maximum = max(
                maximum, abs(np.sum(grad[i] * direction) - (pair[1] - pair[0]) / 2e-5)
            )
        c.require(maximum < 1e-7, f"TURF_BATCH_DERIVATIVE: {name}")
        gaps[name] = maximum
    return gaps


def _attach(base, additional):
    return (
        base if additional is None else sparse.hstack((base, additional), format="csr")
    )


def _offset_repr(df, sizes, name, encoder, arrays):
    fitted = _private(arrays, sizes, encoder, name, _peer_inputs(df, name))[3]
    return fitted + flat.refinement._offset(df)


def _fit(fold, index, name):
    learn, tune, _ = fold["frames"]
    (add_train, add_tune, add_hold), extra_spec = _additional(
        *fold["memo"], index, name
    )
    matrix, calibration, hold = tuple(
        _attach(base, add)
        for base, add in zip(fold["base"], (add_train, add_tune, add_hold), strict=True)
    )
    weights = category._initial(fold["base"][0].shape[1], fold["vocab"][1])
    if add_train is not None:
        weights[0] = np.vstack(
            (weights[0], np.zeros((add_train.shape[1], model.WIDTH)))
        )
    ranks, sizes, starts, _ = fold["layout"]
    tone = _plan_weights(learn, sizes, starts, name)
    context = _peer_inputs(learn, name)
    offset = fold["offset"]
    rng = np.random.default_rng(model.SEED)
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    step = 0
    for _ in range(model.EPOCHS):
        race_order = rng.permutation(len(sizes))
        for left in range(0, len(sizes), model.BATCH):
            races = race_order[left : left + model.BATCH]
            rows = model._selected(sizes, starts, races)
            batch = matrix[rows].toarray()
            if index < 24:
                loss, grad = model._objective(
                    batch, sizes[races], ranks[rows], offset[rows], weights, True
                )
            else:
                loss, grad = _objective(
                    batch,
                    sizes[races],
                    ranks[rows],
                    offset[rows],
                    weights,
                    name,
                    tone[races],
                    context[rows],
                )
            c.require(np.isfinite(loss), f"TURF_BATCH_FIT_LOSS: {name}")
            step += 1
            for i, g in enumerate(grad):
                momentum[i] = 0.9 * momentum[i] + 0.1 * g
                speed[i] = 0.999 * speed[i] + 0.001 * g**2
                first = momentum[i] / (1 - 0.9**step)
                second = speed[i] / (1 - 0.999**step)
                weights[i] -= model.STEP * first / (np.sqrt(second) + 1e-8)
    c.require(step == fold["known"]["updates"], "TURF_BATCH_MATCHED_OPTIMIZER_BUDGET")
    temp_input = _offset_repr(tune, fold["sizes"][1], name, weights, calibration)
    temp = flat.refinement._temperatures(temp_input, tune, "stage")
    held = fold["frames"][2]
    pred = flat.refinement._marginals(
        _offset_repr(held, fold["sizes"][2], name, weights, hold),
        fold["sizes"][2],
        temp,
    )
    mutated = held.assign(
        **prior.parent.ODDS_PROBES,
        finish_order=999,
        win=True,
        top2=True,
        place=True,
        top3=True,
    )
    mutated_base = category._design(mutated, fold["features"], fold["vocab"])
    mutated_memo = _memo(mutated) if index < 24 else fold["memo"][2]
    _, _, mutated_extra = _additional(
        fold["memo"][0], fold["memo"][1], mutated_memo, index, name
    )[0]
    mutated_hold = _attach(mutated_base, mutated_extra)
    poisoned = flat.refinement._marginals(
        _offset_repr(mutated, fold["sizes"][2], name, weights, mutated_hold),
        fold["sizes"][2],
        temp,
    )
    np.testing.assert_array_equal(pred, poisoned)
    return pred, {
        "weights": [w.tolist() for w in weights],
        "temperatures": temp,
        "encoding": fold["vocab"],
        "extra_spec": extra_spec,
        "updates": step,
    }


def _setup():
    read, check = flat.production._doc, flat._checked_file
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (
            annual,
            category,
            model,
            prior,
            frozen,
            prior.history,
            prior.parent.train,
            flat.refinement,
            flat.refinement.rank,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    manifest, ancestry, stock, v13 = annual._ancestry(pins)
    targets, census, factorial = annual._frozen_inputs(pins, ancestry)
    prior_doc = read(annual.OUT / "report.json", "report_sha", pins)
    prior_path = check(
        annual.OUT / "historical-paired-predictions.parquet",
        prior_doc["prediction_tape_sha"],
        pins,
    )
    contract = read(category.OUT / "registration.json", "registration_sha", pins)
    neural = read(category.OUT / "raw-report.json", "report_sha", pins)
    source = read(prior.history.OUT / "inputs.json", "input_sha", pins)
    signed_source = read(
        prior.history.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        source["registration_sha"] == signed_source["registration_sha"]
        and neural["registration_sha"] == contract["registration_sha"],
        "TURF_BATCH_SOURCE_REGISTRATION",
    )
    raw_dir = prior.history.OUT
    paths = {
        name: check(raw_dir / name, source["files"][name], pins)
        for name in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    }
    windows = [
        rule
        for rule in contract["windows"]
        if rule["anchor"][:4] in (SCREEN, CHALLENGE)
    ]
    c.require(len(windows) == 4 and len(TRIALS) == 33, "TURF_BATCH_REQUIRED_SCOPE")
    known = {
        rule["anchor"]: c.read(
            check(
                category.OUT / f"fits/{rule['anchor']}.json",
                neural["fits"][rule["anchor"]]["model_sha"],
                pins,
            )
        )[prior.NEURAL_ARM]
        for rule in windows
    }
    origin = prior.fitting.projection.LEDGER
    official = read(origin / "report.json", "report_sha", pins)
    ledger = check(origin / "races.parquet", official["files"]["races.parquet"], pins)
    official_races = pd.read_parquet(
        ledger,
        columns=["race_date", "race_id"],
        filters=[
            ("race_date", ">=", "2024-01-01"),
            ("race_date", "<", "2026-01-01"),
            ("track_code", "=", 1),
        ],
    )
    for year in (SCREEN, CHALLENGE):
        census[year]["official_races"] = int(
            official_races.loc[
                official_races.race_date.str.startswith(year), "race_id"
            ].nunique()
        )
    return (
        pins,
        manifest,
        ancestry,
        stock,
        v13,
        targets,
        census,
        factorial,
        prior_doc,
        prior_path,
        contract,
        paths,
        windows,
        known,
    )


def _prepare_folds(year, target, archive, training, windows, known, contract):
    config = prior.parent.train.policy()
    c.require(
        contract["training_start"] == config["history_from"]["flat"] == "2016-01-01",
        "TURF_BATCH_TRAINING_WINDOW",
    )
    features, categories = (
        contract["added_rival_features"],
        contract["categorical_features"],
    )
    c.require(
        set(prior.parent.ODDS_PROBES).isdisjoint(
            (*features, *categories, *model.signals.TERMS)
        ),
        "TURF_BATCH_NO_SAME_DAY_MARKET",
    )
    joined = flat._join(
        target[[*KEYS, *LABELS]],
        archive,
        [col for col in archive if col not in {*KEYS, *LABELS}],
    )
    folds = {}
    for window in windows:
        stamp = window["anchor"]
        if stamp[:4] != year:
            continue
        learn, tune = prior.parent.train._split(
            training, "flat", window, config, training.race_date.max()
        )
        held = prior.fitting._rows_for_fold(joined, window)
        actual = prior.fitting._rows_for_fold(target, window)
        vocab = category._vocab(learn, categories)
        checkpoint = known[stamp]
        c.require(list(vocab) == checkpoint["encoding"], "TURF_BATCH_DEPLOYED_VOCAB")
        frame = learn, tune, held
        design = tuple(category._design(view, features, vocab) for view in frame)
        sizes = tuple(
            flat.refinement.odds.sizes_from_ids(view.race_id.to_numpy())
            for view in frame
        )
        root, reference = (
            annual._forecast(actual, arm) for arm in (frozen.LONG, frozen.BOTH)
        )
        category_probability = prior._project(
            held,
            [np.asarray(w) for w in checkpoint["weights"]],
            checkpoint["temperatures"],
            features,
            vocab,
        )
        gap = annual._assert_vectors(
            0.75 * root + 0.25 * category_probability, reference
        )
        layout = flat.refinement.rank._stage_layout(learn)
        np.testing.assert_array_equal(layout[1], sizes[0])
        folds[stamp] = {
            "frames": frame,
            "base": design,
            "memo": tuple(_memo(v) for v in frame),
            "vocab": vocab,
            "features": features,
            "sizes": sizes,
            "known": checkpoint,
            "root": root,
            "reference": reference,
            "gap": gap,
            "layout": layout,
            "offset": flat.refinement._offset(learn),
        }
    return folds


def _fit_year(store, prefix, registration, year, index, name, folds):
    paths, pairs = {}, []
    for stamp, fold in folds.items():
        held = fold["frames"][2]
        print(f"{prefix} {year} {stamp} fitting {name}", flush=True)
        alternative, learner = _fit(fold, index, name)
        c.require(
            not np.array_equal(alternative, fold["reference"]),
            "TURF_BATCH_CAT_MUST_CHANGE",
        )
        path = store.write_json(
            f"{prefix}/{stamp}.json",
            {"registration_sha": registration, **learner},
        )
        values = 0.75 * fold["root"] + 0.25 * alternative
        c.require(
            not np.array_equal(values, fold["reference"]),
            "TURF_BATCH_WEIGHTED_PATH_MUST_CHANGE",
        )
        view = held[[*KEYS, *LABELS]]
        pairs.append(
            annual._with_predictions(
                annual._with_predictions(view, fold["reference"], "raw_deployed"),
                values,
                "raw_candidate",
            )
        )
        learn, tune, held = fold["frames"]
        paths[stamp] = {
            "model_sha": c.file_sha(path),
            "updates": learner["updates"],
            "train_ends": learn.race_date.max(),
            "calibration_ends": tune.race_date.max(),
            "training_rows": len(learn),
            "calibration_rows": len(tune),
            "races": int(held.race_id.nunique()),
            "raw_rebuild_max_gap": fold["gap"],
        }
    return flat._order(pd.concat(pairs, ignore_index=True)), paths


def _evaluate(result, year, target, graph, expected, *, probe):
    sources, recent, form, cards, canonical = graph
    pd.testing.assert_frame_equal(
        target[[*KEYS, *LABELS]], result[[*KEYS, *LABELS]], check_dtype=False
    )
    np.testing.assert_array_equal(
        annual._forecast(result, "raw_deployed"),
        annual._forecast(expected, f"raw_{annual.CANDIDATE}"),
    )
    raw = annual._forecast(result, "raw_candidate")
    correction = sources[year]
    p, fallback, _ = annual._inject(
        target, correction, recent, form, cards, canonical[year], raw
    )
    c.require(
        all(not stage["held_by_race"] for stage in fallback.values()),
        "TURF_BATCH_CORRECTION_FALLBACK",
    )
    if probe:
        poison = prior.parent.ODDS_PROBES
        mutated, _, _ = annual._inject(
            target,
            {**correction, "card": correction["card"].assign(**poison)},
            recent,
            form,
            cards.assign(**poison),
            canonical[year],
            raw,
        )
        np.testing.assert_array_equal(p, mutated)
    result = annual._with_predictions(
        result,
        annual._forecast(expected, f"corrected_{annual.CANDIDATE}"),
        "corrected_deployed",
    )
    result = annual._with_predictions(result, p, "corrected_candidate")
    report = {stage: prior._score(result, stage) for stage in FIXED}
    return (
        result,
        report,
        {key: value["fields_changed"] for key, value in fallback.items()},
    )


def _correction_reference(targets, expected, graph):
    sources, recent, form, cards, canonical = graph
    parity = {}
    for year in (SCREEN, CHALLENGE):
        target = annual._year(targets, year)
        prior_rows = annual._year(expected, year)
        pd.testing.assert_frame_equal(
            target[[*KEYS, *LABELS]], prior_rows[[*KEYS, *LABELS]], check_dtype=False
        )
        raw = annual._forecast(prior_rows, f"raw_{annual.CANDIDATE}")
        correction = sources[year]
        fixed, fallback, _ = annual._inject(
            target, correction, recent, form, cards, canonical[year], raw
        )
        c.require(
            all(not stage["held_by_race"] for stage in fallback.values()),
            "TURF_BATCH_CORRECTION_REFERENCE_FALLBACK",
        )
        saved = annual._forecast(prior_rows, f"corrected_{annual.CANDIDATE}")
        gap = annual._assert_vectors(fixed, saved)
        np.testing.assert_array_equal(fixed, saved)
        poison = prior.parent.ODDS_PROBES
        mutated, _, _ = annual._inject(
            target,
            {**correction, "card": correction["card"].assign(**poison)},
            recent,
            form,
            cards.assign(**poison),
            canonical[year],
            raw,
        )
        np.testing.assert_array_equal(fixed, mutated)
        parity[year] = {
            "match_gap": gap,
            "quote_mutation_bitwise": True,
            "races": int(target.race_id.nunique()),
        }
    return parity


@threadpool_limits.wrap(limits=1)
def run(output, start=1, through=33, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        pins,
        manifest,
        ancestry,
        stock,
        v13,
        targets,
        census,
        factorial,
        past,
        past_path,
        contract,
        paths,
        windows,
        known,
    ) = _setup()
    derivative = _gradient_check()
    registered = c.seal(
        {
            "rounds": [
                {"number": i, "name": name, "hypothesis": hypothesis}
                for i, (name, hypothesis) in enumerate(TRIALS, 1)
            ],
            "source": "Exact deployed 75% long-v4, replacing only the genuinely refit 25% category PL probability branch. Same fixed incumbent, train dates, category dictionary rules, initial weights of retained predictor coordinates, optimizer budget, chronological temperature calibration and retrospective v16 graph.",
            "windows": windows,
            "years": [SCREEN, CHALLENGE],
            "census": census,
            "main_scope": "Full 2024 exact common official JRDB roster; 2025 untouched for candidate-specific selection within this campaign, with documented data reuse in older studies.",
            "progress_protocol": "One signed round receipt only after actual two fits and full paired correction. Challenge two additional actual fits on 2025 for 2024 all-six signs only. Failed executions appear in separate receipts and do not count as completed.",
            "primary_screen": "Loss delta (candidate minus exact deployed) must be negative for winner NLL, top-2 Brier and official paid-place Brier both before and after correction.",
            "readiness": "No saved-morning performance or automatic promotion. Confirmers require actual latest-vintage native technical and separate release review.",
            "source_pins": dict(pins),
            "deployed_report_sha": past["report_sha"],
            "factorial_report_sha": factorial["report_sha"],
            "correction_stock_report_sha": stock["report_sha"],
            "numerical_gradient_max_abs_gap": derivative,
        },
        "registration_sha",
    )
    registration = registered["registration_sha"]
    plan = store.write_json("registration.json", registered)
    print(plan, registration, flush=True)
    if register_only:
        return plan
    training = pd.read_parquet(paths["long-rival-training.parquet"])
    training = flat._order(
        training.loc[training.track_code.eq(1) & training.race_date.ge("2016-01-01")]
    )
    archive = pd.read_parquet(
        paths["turf-archive-paired-inputs.parquet"],
        filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", "2026-01-01")],
    )
    expected = pd.read_parquet(past_path)
    folds = {
        SCREEN: _prepare_folds(
            SCREEN,
            annual._year(targets, SCREEN),
            archive,
            training,
            windows,
            known,
            contract,
        )
    }
    sources, recent, form, cards = annual._annual_reference(
        manifest, ancestry, v13, pins
    )
    graph = sources, recent, form, cards, annual._public_roots(pins)
    parity = _correction_reference(targets, expected, graph)
    graph_file = store.write_json(
        "correction-reference.json",
        c.seal(
            {
                "registration_sha": registration,
                "parity": parity,
                "source_pins": dict(pins),
            },
            "reference_sha",
        ),
    )
    print(
        "Turf category Jan/Jul production control and both annual graphs verified",
        flush=True,
    )
    for i in range(start, through + 1):
        name, hypothesis = TRIALS[i - 1]
        prefix = f"rounds/{i:02}"
        if store.path(f"{prefix}/report.json").is_file():
            continue
        reports, artifacts = {}, {}
        for year in (SCREEN, CHALLENGE):
            if year != SCREEN and not all(
                v["all_three"] for v in reports[SCREEN].values()
            ):
                break
            if year not in folds:
                folds[year] = _prepare_folds(
                    year,
                    annual._year(targets, year),
                    archive,
                    training,
                    windows,
                    known,
                    contract,
                )
            result, fits = _fit_year(
                store, prefix, registration, year, i - 1, name, folds[year]
            )
            result, reports[year], affected = _evaluate(
                result,
                year,
                annual._year(targets, year),
                graph,
                annual._year(expected, year),
                probe=(i == 1 or year == CHALLENGE),
            )
            path = store.write_parquet(f"{prefix}/historical-{year}.parquet", result)
            artifacts[year] = {
                "tape_sha": c.file_sha(path),
                "fits": fits,
                "active_correction_races": affected,
            }
        verified = CHALLENGE in reports and all(
            m["all_three"] for m in reports[CHALLENGE].values()
        )
        status = (
            "confirmed_historical"
            if verified
            else ("failed_confirmation" if CHALLENGE in reports else "failed_screen")
        )
        summary = c.seal(
            {
                "registration_sha": registration,
                "correction_reference_file_sha": c.file_sha(graph_file),
                "number": i,
                "name": name,
                "hypothesis": hypothesis,
                "status": status,
                "actual_fits": sum(len(rec["fits"]) for rec in artifacts.values()),
                "years": reports,
                "artifacts": artifacts,
                "raw_odds_and_label_mutation_bitwise": True,
                "correction_uses_same_pinned_quote_invariant_graph": True,
                "production_changed": False,
                "saved_morning_performance_used": False,
            },
            "report_sha",
        )
        store.write_json(f"{prefix}/report.json", summary)
        print(
            i,
            name,
            status,
            {
                year: {
                    stage: {
                        head: cell["delta"] for head, cell in scores["metrics"].items()
                    }
                    for stage, scores in metrics.items()
                }
                for year, metrics in reports.items()
            },
            flush=True,
        )
    paths = sorted(output.glob("rounds/*/report.json"))
    evidence = {
        path.parent.name: flat.production._doc(path, "report_sha", {}) for path in paths
    }
    if len(evidence) != len(TRIALS):
        return plan
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration,
                "completed": len(evidence),
                "actual_fits": sum(rec["actual_fits"] for rec in evidence.values()),
                "candidates": {
                    num: {
                        "name": rec["name"],
                        "status": rec["status"],
                        "report_sha": rec["report_sha"],
                    }
                    for num, rec in evidence.items()
                },
                "historically_confirmed": [
                    num
                    for num, rec in evidence.items()
                    if rec["status"] == "confirmed_historical"
                ],
                "publication_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--through", type=int, default=33)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.start <= args.through <= len(TRIALS):
        parser.error("invalid round range")
    print(
        run(
            args.output.resolve(),
            args.start,
            args.through,
            register_only=args.register_only,
        ),
        flush=True,
    )
