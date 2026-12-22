"""Freeze a second 33-trial turf campaign with true chronological category refits."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy import sparse
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_goal_batch100_turf as first
from . import stable_goal_batch100_turf_latest as latest

annual, category, model, flat, c = (
    first.annual,
    first.category,
    first.model,
    first.flat,
    first.c,
)
KEYS, HEADS, LABELS = first.KEYS, first.HEADS, first.LABELS
OUT = first.OUT.with_name("stable-goal-batch100-turf-round2-20261205-v2")
ORIGINAL_REGISTRATION = (
    OUT.with_name(OUT.name.removesuffix("v2") + "v1") / "registration.json"
)
TRIALS = (
    (
        "remove_actor_ids",
        "Remove learned rider and trainer identities together inside the turf category branch",
    ),
    (
        "remove_lineage_ids",
        "Remove learned sire and damsire category identities while retaining observed past performance",
    ),
    (
        "remove_learned_reference",
        "Remove the learned JRDB same-race reference contrast while retaining the signed 0.65 JRDB reference offset",
    ),
    (
        "remove_workout_channel",
        "Remove workout-relative signal and its absence bit from the category branch",
    ),
    (
        "remove_direct_rivals",
        "Remove direct opponents' relation features while retaining the indirect common-rival channel",
    ),
    (
        "remove_follow_rivals",
        "Remove indirect follow/common-rival results while retaining direct prior matchups",
    ),
    (
        "remove_style_neighbors",
        "Remove the category branch's style-neighbor terms while leaving their frozen contribution in the long model",
    ),
    (
        "frequency_shrunk_categories",
        "Shrink every learnt category participation by chronological count, retaining the same vocabulary",
    ),
    (
        "robust_rival_quantiles",
        "Replace standardized rival/style contrasts with within-field median and interquartile scaling",
    ),
    (
        "prior_form_ordinals",
        "Use within-race ordinal percentiles instead of standardized clock and form levels in the basic form block",
    ),
    (
        "actor_dropout_regularization",
        "Randomly blank each learner exposure of historical rider or trainer identity with fixed independent seeded dropout",
    ),
    (
        "half_life_history",
        "Give complete race losses a four-year smooth exponential recency half-life",
    ),
    (
        "fixed_five_year_support",
        "Restrict ordered gradients to the last five years of the training window while retaining existing vocabulary and update schedule",
    ),
    (
        "repeat_horse_support",
        "Temper recurrent horses' cumulative influence through chronological start frequency in the learning roster",
    ),
    (
        "distance_venue_cell_support",
        "Reweight joint course and distance-band support, preserving every training field",
    ),
    (
        "first_turf_signal_support",
        "Give more learn influence to fields with high proportions of runners with little documented turf history",
    ),
    (
        "juvenile_support",
        "Give additional learn influence to juveniles-only fields without changing their serving scope",
    ),
    (
        "class_support",
        "Balance signed race-class frequencies through capped inverse-square-root race weights",
    ),
    (
        "incomplete_finisher_support",
        "Moderate earlier whole-race learning weight when official ordinal labels leave a non-finisher unclassified",
    ),
    (
        "uniform_stage_smoothing",
        "Mix a small uniform choice mass into each conditional ordered-stage target",
    ),
    (
        "adjacent_promotion_smoothing",
        "Share a small portion of stage credit with the actually adjacent next runner when classified",
    ),
    (
        "conditional_brier_stage",
        "Blend conditional Brier and log loss at each ordered stage",
    ),
    (
        "spherical_win_stage",
        "Blend spherical probability score into the winner stage while keeping later stages unchanged",
    ),
    (
        "fourth_finisher_auxiliary",
        "Learn an additional conditional fourth choice where a unique classified fourth runner is known",
    ),
    (
        "middle_tail_pairwise",
        "Add pairwise evidence from classified middle positions versus the classified late tail",
    ),
    (
        "winner_tail_pairwise",
        "Add pairwise evidence separating the actual winner from classified runners finishing fourth or later",
    ),
    (
        "podium_middle_pairwise",
        "Add pairwise evidence separating the three podium finishers from the classified middle group",
    ),
    (
        "bounded_easy_stage_log",
        "Blend robust generalized cross-entropy with the ordered log loss to discount severely implausible outcomes",
    ),
    (
        "conditional_entropy_regularization",
        "Penalize extreme conditional stage probabilities through entropy regularization",
    ),
    (
        "full_ordinal_soft_target",
        "Add a separate complete-race exponential rank soft distribution over classified finishers",
    ),
    (
        "hard_stage_focal",
        "Blend a fixed focal stage loss to emphasize difficult assigned top-three choices",
    ),
    (
        "reference_residual_dispersion",
        "Penalize large within-race learned residual dispersion around the fixed reference prior",
    ),
    (
        "idm_contender_pairwise",
        "Use higher-IDM classified challengers for auxiliary comparisons to actual podium finishers",
    ),
)


def _columns(features, vocab, name):
    codes, width = vocab
    core = len(model.signals.TERMS)
    block = 2 * core + 5
    numeric = block + 2 * len(features)

    def categories(keys):
        return [numeric + value for key in keys for value in codes[key].values()]

    if name in {"remove_actor_ids", "actor_dropout_regularization"}:
        return categories(("jockey_id", "trainer_id"))
    if name == "remove_lineage_ids":
        return categories(("sire_line", "damsire_line"))
    term = {
        "remove_learned_reference": "ref_win",
        "remove_workout_channel": "workout_relative_index",
    }.get(name)
    if term:
        j = model.signals.TERMS.index(term)
        return [j, j + core]
    prefix = {
        "remove_direct_rivals": "field_prior_rival_",
        "remove_follow_rivals": "past_rival_follow_",
        "remove_style_neighbors": "past_style_",
    }.get(name)
    if prefix:
        actual = [j for j, item in enumerate(features) if item.startswith(prefix)]
        return [block + j + half * len(features) for j in actual for half in (0, 1)]
    return []


def _category_scale(learn, vocab):
    bearing, width = vocab
    prior = np.empty(width)
    for name, dictionary in bearing.items():
        count = (
            learn[name]
            .astype("string")
            .fillna(category.MISSING_CATEGORY)
            .value_counts()
        )
        for key, index in dictionary.items():
            support = count[key]
            prior[index] = np.sqrt(support / (support + 200))
    return prior


def _design(rows, base, features, vocab, name, scale):
    columns = _columns(features, vocab, name)
    if columns and name != "actor_dropout_regularization":
        keep = np.ones(base.shape[1])
        keep[columns] = 0
        return base.multiply(keep).tocsr()
    if name == "frequency_shrunk_categories":
        return base.multiply(np.r_[np.ones(base.shape[1] - len(scale)), scale]).tocsr()
    if name == "robust_rival_quantiles":
        dense = rows[features].astype(float)
        groups = dense.groupby(rows.race_id, sort=False)
        denominator = groups.transform("quantile", q=0.75) - groups.transform(
            "quantile", q=0.25
        )
        robust = (
            ((dense - groups.transform("median")) / denominator.clip(lower=1e-6))
            .clip(-3, 3)
            .fillna(0)
        )
        block = 2 * len(model.signals.TERMS) + 5
        return sparse.hstack(
            (
                base[:, :block],
                sparse.csr_matrix(robust),
                base[:, block + len(features) :],
            ),
            format="csr",
        )
    if name == "prior_form_ordinals":
        terms = [x for x in model.signals.TERMS if x != "ref_win"]
        ordinal = (
            rows[terms].astype(float).groupby(rows.race_id, sort=False).rank(pct=True)
        )
        current = base[:, : len(model.signals.TERMS)].toarray()
        for key in terms:
            i = model.signals.TERMS.index(key)
            current[:, i] = (3 * (ordinal[key] - 0.5)).fillna(0)
        return sparse.hstack(
            (sparse.csr_matrix(current), base[:, len(model.signals.TERMS) :]),
            format="csr",
        )
    return base


def _weight(learn, ranks, sizes, starts, name):
    w = np.ones(len(sizes))
    day = pd.to_datetime(learn.race_date.iloc[starts])
    ages = first._num(learn, "age")
    if name == "half_life_history":
        w = 2 ** (-((day.max() - day).dt.days.to_numpy() / (4 * 365.25)))
    elif name == "fixed_five_year_support":
        w = day.ge(day.max() - pd.DateOffset(years=5)).to_numpy(float)
    elif name == "repeat_horse_support":
        counts = learn.horse_id.map(learn.horse_id.value_counts()).to_numpy(float)
        w = np.add.reduceat(np.clip(1 / np.sqrt(counts), 0.3, 1), starts) / sizes
    elif name == "distance_venue_cell_support":
        band = pd.cut(
            learn.distance.iloc[starts], [0, 1400, 1800, 2200, np.inf]
        ).astype("string")
        key = (
            learn.venue_code.iloc[starts]
            .astype("string")
            .str.cat(band, sep="|")
            .fillna("<missing>")
        )
        count = key.map(key.value_counts()).to_numpy(float)
        w = np.clip(np.sqrt(np.median(count) / count), 0.65, 1.55)
    elif name == "first_turf_signal_support":
        observed = first._num(learn, "form_surface_starts")
        limited = np.isfinite(observed) & (observed <= 1)
        w = 0.8 + 0.5 * np.add.reduceat(limited, starts) / sizes
    elif name == "juvenile_support":
        w = 1 + 0.30 * np.logical_and.reduceat(ages == 2, starts)
    elif name == "class_support":
        labels = learn.joken_code.iloc[starts].astype("string").fillna("<missing>")
        counts = labels.map(labels.value_counts()).to_numpy(float)
        w = np.clip(np.sqrt(np.median(counts) / counts), 0.65, 1.55)
    elif name == "incomplete_finisher_support":
        complete = np.logical_and.reduceat(ranks <= np.repeat(sizes, sizes), starts)
        w = np.where(complete, 1.0, 0.55)
    c.require(
        np.isfinite(w).all()
        and w.mean() > 0
        and not np.array_equal(w, np.ones(len(sizes))),
        f"TURF_ROUND2_WEIGHT_NOT_EFFECTIVE: {name}",
    )
    return w / w.mean()


def _pair_term(u, ranks, sizes, starts, idm, name):
    loss, gradient = 0.0, np.zeros(len(u))
    for size in np.unique(sizes):
        ids = starts[sizes == size, None] + np.arange(size)
        result, score = ranks[ids], u[ids]
        known = result <= size
        if name == "middle_tail_pairwise":
            winner, loser = (result >= 4) & (result <= 7), (result >= 8) & known
        elif name == "winner_tail_pairwise":
            winner, loser = result == 1, (result >= 4) & known
        else:
            winner, loser = result <= 3, (result >= 4) & known
            if name == "podium_middle_pairwise":
                loser &= result <= 7
            else:
                order = np.argsort(
                    np.argsort(-idm[ids], axis=1, kind="stable"), axis=1, kind="stable"
                )
                loser &= order < 5
        include = winner[:, :, None] & loser[:, None, :]
        denom = include.sum(axis=(1, 2)).clip(min=1)[:, None, None]
        gap = score[:, :, None] - score[:, None, :]
        loss += (np.logaddexp(0, -gap) * include / denom).sum()
        d = -expit(-gap) * include / denom
        gradient[ids] += d.sum(axis=2) - d.sum(axis=1)
    return loss, gradient


def _stage_terms(u, ranks, sizes, starts, weight, name, idm):
    loss, grad = 0.0, np.zeros(len(u))
    w = np.repeat(weight, sizes)
    repeats = np.repeat(np.arange(len(sizes)), sizes)
    for stage in (1, 2, 3):
        winner = ranks == stage
        remaining = ranks >= stage
        p = flat.refinement.rank._stage_prob(u, remaining, sizes, starts)
        if name == "uniform_stage_smoothing":
            uniform = remaining / np.repeat(np.add.reduceat(remaining, starts), sizes)
            hit = 0.96 * winner + 0.04 * uniform
            loss -= (w[remaining] * hit[remaining] * np.log(p[remaining])).sum()
            grad += w * (p - hit)
            continue
        if name == "adjacent_promotion_smoothing":
            next_rank = ranks == stage + 1
            clean = np.add.reduceat(next_rank, starts) == 1
            soften = 0.08 * np.repeat(clean, sizes)
            hit = (1 - soften) * winner + soften * next_rank
            loss -= (w[remaining] * hit[remaining] * np.log(p[remaining])).sum()
            grad += w * (p - hit)
            continue

        if name in ("bounded_easy_stage_log", "hard_stage_focal"):
            win_p = p[winner]
            if name == "bounded_easy_stage_log":
                factor = 0.65 + 0.35 * win_p**0.35
                value = -0.65 * np.log(win_p) + 0.35 * (1 - win_p**0.35) / 0.35
            else:
                factor = 0.65 + 0.35 * ((1 - win_p) - win_p * np.log(win_p))
                value = -(0.65 + 0.35 * (1 - win_p)) * np.log(win_p)
            loss += (weight * value).sum()
            grad += w * factor[repeats] * (p - winner)
            continue

        loss -= (w[winner] * np.log(p[winner])).sum()
        grad += w * (p - winner)
        if name == "conditional_brier_stage":
            diff = p - winner
            extra_g = 2 * diff
            extra_loss = diff**2
        elif name == "spherical_win_stage" and stage == 1:
            norm = np.sqrt(np.add.reduceat(p**2, starts))[repeats]
            selected = p[winner][repeats]
            extra_g = -winner.astype(float) / norm + selected * p / norm**3
            extra_loss = winner * (1 - p / norm)
        elif name == "conditional_entropy_regularization":
            allowed_n = np.add.reduceat(remaining, starts)[repeats]
            extra_g = np.log(np.clip(p, 1e-250, 1) * allowed_n)
            extra_loss = p * extra_g
        else:
            continue
        loss += 0.15 * (extra_loss * w).sum()
        centered = extra_g - np.add.reduceat(extra_g * p, starts)[repeats]
        grad += 0.15 * w * p * centered

    if name == "fourth_finisher_auxiliary":
        hit = ranks == 4
        valid = (np.add.reduceat(hit, starts) == 1) & (sizes >= 5)
        selected = np.repeat(valid, sizes)
        p = flat.refinement.rank._stage_prob(u, (ranks >= 4) | ~selected, sizes, starts)
        loss -= 0.35 * np.log(p[hit & selected]).sum()
        grad += 0.35 * (p - hit) * selected
    elif name in {
        "middle_tail_pairwise",
        "winner_tail_pairwise",
        "podium_middle_pairwise",
        "idm_contender_pairwise",
    }:
        part, derivative = _pair_term(u, ranks, sizes, starts, idm, name)
        loss += 0.35 * part
        grad += 0.35 * derivative
    elif name == "full_ordinal_soft_target":
        known = ranks <= np.repeat(sizes, sizes)
        soft = np.exp(-(ranks.astype(float) - 1) / 2) * known
        soft /= np.add.reduceat(soft, starts)[repeats]
        p = flat.refinement.rank._stage_prob(u, np.ones(len(u), bool), sizes, starts)
        loss -= 0.35 * np.sum(soft * np.log(p))
        grad += 0.35 * (p - soft)
    return loss / (3 * len(sizes)), grad / (3 * len(sizes))


def _objective(values, sizes, ranks, offset, weights, name, weight):
    hidden, peer, denom, latent = model._embedding(values, sizes, weights, True)
    starts = model._starts(sizes)
    loss, grad = _stage_terms(
        latent + offset, ranks, sizes, starts, weight, name, values[:, 0]
    )
    if name == "reference_residual_dispersion":
        centered = latent - np.repeat(np.add.reduceat(latent, starts) / sizes, sizes)
        normalizer = np.repeat(sizes, sizes) * len(sizes)
        loss += 0.02 * np.sum(centered**2 / normalizer)
        grad += 0.04 * centered / normalizer
    _, _, own, interaction = weights
    back = grad[:, None] * hidden * interaction / denom
    field = np.repeat(np.add.reduceat(back, starts, axis=0), sizes, axis=0)
    dz = (grad[:, None] * (own + peer * interaction) + field - back) * (1 - hidden**2)
    derivatives = (
        values.T @ dz,
        dz.sum(axis=0),
        hidden.T @ grad,
        (hidden * peer).T @ grad,
    )
    loss += model.RIDGE * sum(np.square(w).sum() for w in weights) / 2
    return loss, [
        delta + model.RIDGE * w for delta, w in zip(derivatives, weights, strict=True)
    ]


def _gradient_check():
    rng = np.random.default_rng(94)
    sizes = np.array([5, 9])
    data = rng.normal(size=(14, 6))
    ranks = np.r_[rng.permutation(np.arange(1, 6)), rng.permutation(np.arange(1, 10))]
    offset = rng.normal(size=len(data))
    weights = model._initial(data.shape[1])
    weights[3] = rng.normal(size=model.WIDTH)
    baseline = model._objective(data, sizes, ranks, offset, weights, True)
    actual = _objective(
        data, sizes, ranks, offset, weights, "control", np.ones(len(sizes))
    )
    for expected, got in zip(
        (baseline[0], *baseline[1]), (actual[0], *actual[1]), strict=True
    ):
        np.testing.assert_allclose(expected, got, atol=1e-14, rtol=0)
    errors = {}
    for name, _ in TRIALS[19:]:
        args = data, sizes, ranks, offset
        values = _objective(*args, weights, name, np.ones(len(sizes)))
        err = []
        for i, w in enumerate(weights):
            direction = rng.normal(size=w.shape)
            direction /= np.linalg.norm(direction)
            pair = []
            for sign in (-1, 1):
                temp = weights.copy()
                temp[i] = w + sign * 1e-5 * direction
                pair.append(_objective(*args, temp, name, np.ones(len(sizes)))[0])
            err.append(
                abs((pair[1] - pair[0]) / 2e-5 - np.sum(direction * values[1][i]))
            )
        c.require(max(err) < 5e-7, f"TURF_ROUND2_GRADIENT: {name}: {err}")
        errors[name] = max(err)
    return errors


def _predict(rows, arrays, sizes, weights, temperatures):
    utility = model._embedding(arrays, sizes, weights, True)[3]
    return flat.refinement._marginals(
        utility + flat.refinement._offset(rows), sizes, temperatures
    )


def _full_ranks(learn, capped, sizes):
    raw = learn.finish_order.to_numpy(float, na_value=np.nan)
    valid = np.isfinite(raw) & (raw >= 1) & (raw <= np.repeat(sizes, sizes))
    ranks = np.where(valid, raw, 999).astype(np.int16)
    np.testing.assert_array_equal(np.minimum(ranks, 4), capped)
    c.require(
        np.any((ranks > 4) & (ranks < 999)), "TURF_ROUND2_CLASSIFIED_TAIL_REQUIRED"
    )
    return ranks


def _fit(fold, index, name):
    frames, features, vocab = fold["frames"], fold["features"], fold["vocab"]
    learn, tune, held = frames
    scale = (
        _category_scale(learn, vocab) if name == "frequency_shrunk_categories" else []
    )
    design = tuple(
        _design(rows, base, features, vocab, name, scale)
        for rows, base in zip(frames, fold["base"], strict=True)
    )
    matrix, calibrating, held_design = design
    capped, sizes, starts, _ = fold["layout"]
    ranks = _full_ranks(learn, capped, sizes)
    race_weight = (
        _weight(learn, ranks, sizes, starts, name)
        if 11 <= index < 19
        else np.ones(len(sizes))
    )
    dropout_cols = (
        _columns(features, vocab, name)
        if name == "actor_dropout_regularization"
        else []
    )
    weights = category._initial(matrix.shape[1], vocab[1])
    optimizer = np.random.default_rng(model.SEED)
    dropout_rng = np.random.default_rng(model.SEED + 231)
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    step = 0
    for _ in range(model.EPOCHS):
        races = optimizer.permutation(len(sizes))
        for pos in range(0, len(races), model.BATCH):
            field_ids = races[pos : pos + model.BATCH]
            ids = model._selected(sizes, starts, field_ids)
            data = matrix[ids].toarray()
            if dropout_cols:
                drop = dropout_rng.random(len(data)) < 0.25
                data[np.ix_(drop, dropout_cols)] = 0
            if index < 11:
                loss, gradient = model._objective(
                    data,
                    sizes[field_ids],
                    ranks[ids],
                    fold["offset"][ids],
                    weights,
                    True,
                )
            else:
                loss, gradient = _objective(
                    data,
                    sizes[field_ids],
                    ranks[ids],
                    fold["offset"][ids],
                    weights,
                    name,
                    race_weight[field_ids],
                )
            c.require(np.isfinite(loss), f"TURF_ROUND2_NONFINITE: {name}")
            step += 1
            for j, derivative in enumerate(gradient):
                momentum[j] = 0.9 * momentum[j] + 0.1 * derivative
                speed[j] = 0.999 * speed[j] + 0.001 * derivative**2
                first_moment = momentum[j] / (1 - 0.9**step)
                second_moment = speed[j] / (1 - 0.999**step)
                weights[j] -= (
                    model.STEP * first_moment / (np.sqrt(second_moment) + 1e-8)
                )
    c.require(
        step == fold["known"]["updates"], f"TURF_ROUND2_MATCHED_UPDATE_COUNT: {name}"
    )
    latent = model._embedding(calibrating, fold["sizes"][1], weights, True)[3]
    temperatures = flat.refinement._temperatures(
        latent + flat.refinement._offset(tune), tune, "stage"
    )
    p = _predict(held, held_design, fold["sizes"][2], weights, temperatures)
    poisoned = held.assign(
        **first.prior.parent.ODDS_PROBES,
        finish_order=999,
        win=True,
        top2=True,
        top3=True,
        place=True,
    )
    recreated = _design(
        poisoned,
        category._design(poisoned, features, vocab),
        features,
        vocab,
        name,
        scale,
    )
    np.testing.assert_array_equal(
        p, _predict(poisoned, recreated, fold["sizes"][2], weights, temperatures)
    )
    return p, {
        "weights": [w.tolist() for w in weights],
        "temperatures": temperatures,
        "encoding": vocab,
        "scale": list(scale),
        "updates": step,
        "effective_train_fields": int(np.count_nonzero(race_weight)),
        "training_weight_range": [float(race_weight.min()), float(race_weight.max())],
    }


def _native_proof(native, contract, learner, name):
    rows, sizes, deployed, category_probability, receipt = native
    features = contract["added_rival_features"]
    vocab = learner["encoding"]
    weights = [np.asarray(w) for w in learner["weights"]]

    def calculate(data):
        design = _design(
            data,
            category._design(data, features, vocab),
            features,
            vocab,
            name,
            np.asarray(learner["scale"]),
        )
        return _predict(data, design, sizes, weights, learner["temperatures"])

    clean = rows.drop(
        columns=[
            "finish_order",
            "win",
            "top2",
            "top3",
            "place",
            "place_training_eligible",
        ],
        errors="ignore",
    )
    p = calculate(clean)
    poisoned = clean.assign(
        **first.prior.parent.ODDS_PROBES,
        finish_order=999,
        win=True,
        top2=True,
        top3=True,
        place=True,
        place_training_eligible=True,
    )
    np.testing.assert_array_equal(p, calculate(poisoned))
    candidate = deployed + 0.25 * (p - category_probability)
    latest.runtime.graph.native.Field(rows, deployed).check(candidate)
    difference = float(np.max(np.abs(candidate - deployed)))
    c.require(difference > 0, f"TURF_ROUND2_NATIVE_NO_CHANGE: {name}")
    return {
        **receipt,
        "same_day_quote_and_outcome_mutation_bitwise": True,
        "max_probability_change": difference,
        "candidate_probability_sha": c.digest(candidate.tolist()),
    }


def _latest_scope(pins, contract):
    read, check = flat.production._doc, flat._checked_file
    with latest._extended_calendar():
        manifest, ancestry, stock, v13 = annual._ancestry(pins)
        all_targets, census, _ = annual._frozen_inputs(pins, ancestry)
    target = annual._year(all_targets, latest.YEAR)
    windows = [w for w in contract["windows"] if w["anchor"].startswith(latest.YEAR)]
    neural = read(category.OUT / "raw-report.json", "report_sha", pins)
    known = {
        w["anchor"]: c.read(
            check(
                category.OUT / f"fits/{w['anchor']}.json",
                neural["fits"][w["anchor"]]["model_sha"],
                pins,
            )
        )[first.prior.NEURAL_ARM]
        for w in windows
    }
    evidence = read(latest.OUT / "coverage.json", "coverage_sha", pins)
    c.require(
        len(windows) == 2
        and target.race_id.nunique()
        == evidence["exact_correction_witness_races"]
        == 1362,
        "TURF_ROUND2_LATEST_SCOPE",
    )
    scope = {
        **census[latest.YEAR],
        "official_races_in_fixed_period": evidence["official_settled_races"],
        "start_inclusive": latest.START,
        "end_exclusive": latest.END,
        "coverage_sha": evidence["coverage_sha"],
        "race_ids": sorted(target.race_id.unique()),
        "stock_report_sha": stock["report_sha"],
    }
    return windows, known, target, scope, manifest, ancestry, v13


def _latest_reference(target, source, history, form, cards, canonical, ancestry):
    official = flat._join(
        target[KEYS], annual._year(ancestry["v16"], latest.YEAR), HEADS
    )
    raw = annual._forecast(flat._join(target[KEYS], canonical, HEADS))
    benchmark, fallout, _ = annual._inject(
        target, source, history, form, cards, canonical, raw
    )
    c.require(
        all(not step["held_by_race"] for step in fallout.values()),
        "TURF_ROUND2_LATEST_AA_FALLBACK",
    )
    gap = annual._assert_vectors(benchmark, annual._forecast(official))
    base = annual._forecast(target, first.frozen.BOTH)
    projected, rejections, _ = annual._inject(
        target, source, history, form, cards, canonical, base
    )
    c.require(
        all(not step["held_by_race"] for step in rejections.values()),
        "TURF_ROUND2_LATEST_DEPLOYED_FALLBACK",
    )
    expected = annual._with_predictions(
        annual._with_predictions(
            target[[*KEYS, *LABELS]], base, f"raw_{annual.CANDIDATE}"
        ),
        projected,
        f"corrected_{annual.CANDIDATE}",
    )
    return expected, gap


@threadpool_limits.wrap(limits=1)
def run(output, start, through, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        pins,
        _,
        _,
        stock,
        _,
        targets,
        census,
        incumbent,
        dated,
        past_path,
        contract,
        paths,
        main_windows,
        known,
    ) = first._setup()
    for module in (
        latest,
        latest.runtime,
        latest.runtime.projection,
        latest.runtime.graph,
    ):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    windows26, known26, target26, scope26, manifest, ancestry, v13 = _latest_scope(
        pins, contract
    )
    windows = [*main_windows, *windows26]
    known.update(known26)
    verification = _gradient_check()
    initial = flat.production._doc(ORIGINAL_REGISTRATION, "registration_sha", pins)
    previous_names = {name for name, _ in first.TRIALS}
    c.require(
        len(TRIALS) == 33
        and not previous_names.intersection(name for name, _ in TRIALS),
        "TURF_ROUND2_DISTINCT_NAMES",
    )
    registration = c.seal(
        {
            "rounds": [
                {"number": i, "name": name, "hypothesis": description}
                for i, (name, description) in enumerate(TRIALS, 1)
            ],
            "scope": {**census, "2026": scope26},
            "periods": windows,
            "benchmark": "Exact current source-pure 75% long v4 + 25% dated category PL. Candidate only refits the category branch. Existing corrections and specialists are shared.",
            "eligibility": "2024 signed exact official common graph and six lower-error signs. Repeat on fixed 2025 only for eligible variants, then exact 2026 for those repeating all six in 2025. No 2025/26 outcome is used in candidate definitions or fit to earlier arms.",
            "decision": "Record directions and unadjusted paired-day confidence intervals. A prescreen or latest-window sign is evidence for consideration; production is outside this workflow.",
            "support_limits": "Prior research used these years. They are newly unused in selecting these fixed candidate definitions. 2026 ends at last signed correction witness and is partial-calendar-year.",
            "learner": "Uniform budget, epochs and calendar anchors. For cohort variants training gradient weights change, including zero-weight old races in the 5y truncation. Temperature calibration queues and the long-75 branch are unchanged.",
            "odds": "Same-day JRA quotes do not enter probability fits. Paired quote and target-label mutation invariance checked at raw held projection and saved morning predictor. Same prospective JRDB source constraints retained.",
            "stage_loss_gradient_checks": verification,
            "previous_unscored_registration_sha": initial["registration_sha"],
            "full_ordinal_reconciliation": "Use signed full finish_order for fourth and later stages, with exact identity of the original top-three masks. Unclassified ranks remain outside classified auxiliary sets. The prior launch stopped before model training or holdout scores.",
            "deployed_report_sha": dated["report_sha"],
            "deployed_factorial_sha": incumbent["report_sha"],
            "stock_v16_report_sha": stock["report_sha"],
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    stamp = registration["registration_sha"]
    plan = store.write_json("registration.json", registration)
    print(plan, stamp, flush=True)
    if register_only:
        return plan
    expected = pd.read_parquet(past_path)
    training = flat._order(
        pd.read_parquet(
            paths["long-rival-training.parquet"],
            filters=[("track_code", "=", 1), ("race_date", ">=", "2016-01-01")],
        )
    )
    archive = pd.read_parquet(
        paths["turf-archive-paired-inputs.parquet"],
        filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", latest.END)],
    )
    exact = {
        year: annual._year(targets, year) for year in (first.SCREEN, first.CHALLENGE)
    }
    exact[latest.YEAR] = target26
    expected_year = {
        year: annual._year(expected, year) for year in (first.SCREEN, first.CHALLENGE)
    }
    folds = {
        first.SCREEN: first._prepare_folds(
            first.SCREEN,
            exact[first.SCREEN],
            archive,
            training,
            windows,
            known,
            contract,
        ),
    }
    with latest._extended_calendar():
        source, history, form, cards = annual._annual_reference(
            manifest, ancestry, v13, pins
        )
    canonical = annual._public_roots(pins)
    graph = source, history, form, cards, canonical
    a_a = first._correction_reference(targets, expected, graph)
    expected_year[latest.YEAR], gap = _latest_reference(
        target26,
        source[latest.YEAR],
        history,
        form,
        cards,
        canonical[latest.YEAR],
        ancestry,
    )
    graph_receipt = store.write_json(
        "correction-reference.json",
        c.seal(
            {
                "registration_sha": stamp,
                "2024-25": a_a,
                "2026_signed_stock_aa_gap": gap,
                "races": target26.race_id.nunique(),
                "source_pins": dict(pins),
            },
            "reference_sha",
        ),
    )
    native = None
    with patch.object(first, "_fit", _fit):
        for number in range(start, through + 1):
            prefix = f"rounds/{number:02}"
            if store.path(f"{prefix}/report.json").is_file():
                continue
            index = number - 1
            name, hypothesis = TRIALS[index]
            scores, artifacts = {}, {}
            native_proof = None
            for year in (first.SCREEN, first.CHALLENGE, latest.YEAR):
                if scores and not all(
                    item["all_three"] for item in list(scores.values())[-1].values()
                ):
                    break
                if year not in folds:
                    folds[year] = first._prepare_folds(
                        year, exact[year], archive, training, windows, known, contract
                    )
                result, fits = first._fit_year(
                    store, prefix, stamp, year, index, name, folds[year]
                )
                result, scores[year], activity = first._evaluate(
                    result,
                    year,
                    exact[year],
                    graph,
                    expected_year[year],
                    probe=(number == 1 or year != first.SCREEN),
                )
                path = store.write_parquet(
                    f"{prefix}/historical-{year}.parquet", result
                )
                artifacts[year] = {
                    "tape_sha": c.file_sha(path),
                    "fits": fits,
                    "active_correction_races": activity,
                }
                if year == latest.YEAR:
                    if native is None:
                        native = latest._prepare_native(pins)
                    fit = flat._checked_file(
                        store.path(f"{prefix}/2026-07-01.json"),
                        fits["2026-07-01"]["model_sha"],
                        pins,
                    )
                    native_proof = _native_proof(native, contract, c.read(fit), name)
            decision = (
                "confirmed_all_three_windows"
                if latest.YEAR in scores
                and all(item["all_three"] for item in scores[latest.YEAR].values())
                else "failed_2026"
                if latest.YEAR in scores
                else "failed_2025"
                if first.CHALLENGE in scores
                else "failed_2024"
            )
            result = c.seal(
                {
                    "registration_sha": stamp,
                    "round": number,
                    "name": name,
                    "hypothesis": hypothesis,
                    "correction_reference_file_sha": c.file_sha(graph_receipt),
                    "status": decision,
                    "actual_fits": sum(
                        len(record["fits"]) for record in artifacts.values()
                    ),
                    "years": scores,
                    "artifacts": artifacts,
                    "native": native_proof,
                    "raw_quote_and_label_mutation_bitwise": True,
                    "production_changed": False,
                },
                "report_sha",
            )
            store.write_json(f"{prefix}/report.json", result)
            print(
                number,
                name,
                decision,
                {
                    year: {
                        stage: {
                            head: cell["delta"]
                            for head, cell in values["metrics"].items()
                        }
                        for stage, values in layers.items()
                    }
                    for year, layers in scores.items()
                },
                flush=True,
            )
    output_refs = {
        p.parent.name: flat.production._doc(p, "report_sha", {})
        for p in sorted(output.glob("rounds/*/report.json"))
    }
    if len(output_refs) < len(TRIALS):
        return plan
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": stamp,
                "rounds": len(output_refs),
                "actual_fits": sum(x["actual_fits"] for x in output_refs.values()),
                "confirmed": [
                    i
                    for i, x in output_refs.items()
                    if x["status"] == "confirmed_all_three_windows"
                ],
                "reports": {
                    i: {
                        "report_sha": x["report_sha"],
                        "name": x["name"],
                        "status": x["status"],
                        "actual_fits": x["actual_fits"],
                    }
                    for i, x in output_refs.items()
                },
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--through", type=int, default=len(TRIALS))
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
