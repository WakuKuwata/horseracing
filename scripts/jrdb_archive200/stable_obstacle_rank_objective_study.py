"""Compare odds-free obstacle ranking losses with coherent per-field probabilities."""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_obstacle_reliability_morning_replay as replay

v1, ref, common = replay.baseline, replay.frozen, replay.common
FAMILIES = ("pair_full", "pair_top3", "pair_adjacent", "list_soft", "lambda", "binary")
OLD_FIT = (2009, 2010, 2011, 2012, 2013)
OLD_CHECK = (2015, 2016, 2017)
HOLDOUT = (2024, 2025, 2026)


def geometry(rows):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    return sizes, starts


def pair_objective(ranks, sizes, starts, family):
    preferred, other, weights = [], [], []
    for size, start in zip(sizes, starts, strict=True):
        i, j = np.where(ranks[start:start + size, None] < ranks[None, start:start + size])
        if family == "pair_top3":
            keep = ranks[start + i] <= 3
            i, j = i[keep], j[keep]
        weight = np.ones(len(i))
        if family == "pair_adjacent":
            rank_i, rank_j = ranks[start + i], ranks[start + j]
            weight = 1 / np.sqrt(rank_i * np.maximum(rank_j - rank_i, 1))
        preferred.append(i + start)
        other.append(j + start)
        weights.append(2 * weight / weight.sum())
    a, b, w = map(np.concatenate, (preferred, other, weights))

    def objective(scores, source):
        common.require(np.array_equal(source.get_label(), ranks), "OBSTACLE_OBJECTIVE_PAIR_LABELS")
        tail = expit(scores[b] - scores[a])
        g = w * tail
        h = g * (1 - tail)
        grad = np.bincount(b, weights=g, minlength=len(scores)) - np.bincount(a, weights=g, minlength=len(scores))
        curvature = np.bincount(a, weights=h, minlength=len(scores)) + np.bincount(b, weights=h, minlength=len(scores))
        return grad, np.maximum(curvature, 1e-7)

    return objective


def list_objective(ranks, sizes, starts):
    weight = np.exp(-.85 * (ranks - 1))
    target = weight / np.repeat(np.add.reduceat(weight, starts), sizes)

    def objective(scores, source):
        common.require(np.array_equal(source.get_label(), ranks), "OBSTACLE_OBJECTIVE_LIST_LABELS")
        p = v1.ranking.race.probabilities(scores, sizes)
        return p - target, np.maximum(p * (1 - p), 1e-7)

    return objective


def learn(train, family, leaves, rounds):
    ranks, sizes, starts, _ = v1.ranking._stage_layout(train)
    x = v1._matrix(train, v1.inputs.FEATURES)
    features = list(v1.inputs.FEATURES)
    pars = {**v1.ranking.PARAMS, "num_leaves": leaves, "min_data_in_leaf": 55, "lambda_l2": 10.0}
    if family == "binary":
        return [lgb.train({**pars, "objective": "binary"}, lgb.Dataset(x, label=ranks <= k, feature_name=features),
                          num_boost_round=rounds) for k in (1, 2, 3)]
    y, group = ranks, None
    if family == "lambda":
        y, group = np.maximum(4 - ranks, 0), sizes.tolist()
        pars.update(objective="lambdarank", label_gain=[0, 1, 2, 4], lambdarank_truncation_level=4)
    elif family == "list_soft":
        pars["objective"] = list_objective(ranks, sizes, starts)
    else:
        field_size = np.repeat(sizes, sizes)
        finish = train.finish_order.to_numpy(dtype=float, na_value=np.nan)
        y = np.where(np.isfinite(finish), finish, field_size + 1).astype(int)
        common.require((y >= 1).all() and (y <= field_size + 1).all(), "OBSTACLE_OBJECTIVE_FINISH_RANKS")
        pars["objective"] = pair_objective(y, sizes, starts, family)
    return [lgb.train(pars, lgb.Dataset(x, label=y, group=group, feature_name=features), num_boost_round=rounds)]


def raw(models, rows):
    x = v1._matrix(rows, v1.inputs.FEATURES)
    values = [m.predict(x, raw_score=True, num_threads=1) for m in models]
    return np.repeat(values[0][:, None], 3, axis=1) if len(values) == 1 else np.column_stack(values)


def stages(values, sizes, starts):
    probs = np.column_stack([v1.ranking.race.probabilities(values[:, k], sizes) for k in range(3)])
    result = np.empty_like(probs)
    for size in np.unique(sizes):
        i = starts[sizes == size, None] + np.arange(size)
        first, second, third = probs[i].transpose(2, 0, 1)
        diagonal = np.eye(size, dtype=bool)
        pair = first[:, :, None] * second[:, None, :] / np.maximum(1 - second[:, :, None], 1e-15)
        pair[:, diagonal] = 0
        two = first + pair.sum(axis=1)
        pair /= np.maximum(1 - third[:, :, None] - third[:, None, :], 1e-15)
        three = two + third * (pair.sum(axis=(1, 2))[:, None] - pair.sum(axis=1) - pair.sum(axis=2))
        result[i] = np.stack([first, two, three], axis=-1)
    return result.clip(0, 1)


def cumulative(values, sizes, starts):
    p = np.arange(1, 4)[None, :] / np.repeat(sizes, sizes)[:, None]
    view = SimpleNamespace(p=p, rows_by_size={n: starts[sizes == n, None] + np.arange(n) for n in np.unique(sizes)},
                           mass=np.diff(np.column_stack([np.zeros(len(p)), p, np.ones(len(p))]), axis=1))
    return replay.probe.Panel._balanced(view, np.column_stack([np.cumsum(values[:, ::-1], axis=1)[:, ::-1], np.zeros(len(p))]))


def calibrate(raw_tune, rows, mode):
    if mode in ("shared", "staged"):
        return np.asarray(v1.v7._temperatures(raw_tune[:, 0], rows, mode)) ** -1
    _, sizes, starts, targets = v1.ranking._stage_layout(rows)
    if mode == "separate":
        out = []
        for column, (risk, observed) in zip(raw_tune.T, targets, strict=True):
            def loss(scale):
                p = v1.ranking._stage_prob(column * scale, risk, sizes, starts)
                return -np.log(np.maximum(p[observed], 1e-15)).mean()

            fit = minimize_scalar(loss, bounds=(.15, 4), method="bounded")
            common.require(fit.success, "OBSTACLE_OBJECTIVE_HEAD_CALIBRATION")
            out.append(fit.x)
        return np.asarray(out)
    layout = v1.labels._fast_layout(rows)
    base = v1.labels._scores(v1._uniform(rows), layout)

    def loss(scale):
        p = cumulative(raw_tune * scale, sizes, starts)
        report = v1.labels._scores(p, layout)
        return sum(report[m] / base[m] for m in v1.METRICS)

    fit = minimize_scalar(loss, bounds=(.05, 1.5), method="bounded")
    common.require(fit.success, "OBSTACLE_OBJECTIVE_ORDINAL_CALIBRATION")
    return np.full(3, fit.x)


def predict(values, test, scales, mode):
    sizes, starts = geometry(test)
    p = (cumulative if mode == "ordinal" else stages)(values * scales, sizes, starts)
    view = SimpleNamespace(p=p, starts=starts)
    replay.probe.Panel.check(view, p)
    return p


def settings():
    rules = []
    for family, window, (leaves, rounds) in product(FAMILIES, ("all", "recent"), ((7, 70), (13, 115))):
        modes = ("separate", "ordinal") if family == "binary" else ("shared", "staged")
        rules.extend(dict(family=family, window=window, leaves=leaves, rounds=rounds, mode=mode, share=share)
                     for mode, share in product(modes, (.125, .25, .5, 1.)))
    return {common.digest(rule): rule for rule in rules}


def panel_stream(archive, test, year, cutoff, base, anchor, c7_coef, rules):
    incumbent = replay.apply_frozen_overlay(test, base, c7_coef, anchor["share"], anchor["family"])
    data, fit_cache, scale_cache = {}, {}, {}
    for identifier, rule in rules.items():
        family, window, leaves, rounds, mode, share = (rule[k] for k in ("family", "window", "leaves", "rounds", "mode", "share"))
        if window not in data:
            data[window] = v1._training(archive, year, cutoff, window)
        train, tune = data[window]
        common.require(train.race_date.max() < tune.race_date.min() <= tune.race_date.max() < test.race_date.min(),
                       "OBSTACLE_OBJECTIVE_TRAIN_TIME")
        key = (family, window, leaves, rounds)
        if key not in fit_cache:
            models = learn(train, family, leaves, rounds)
            fit_cache[key] = raw(models, tune), raw(models, test)
        raw_tune, raw_test = fit_cache[key]
        if (key, mode) not in scale_cache:
            scale_cache[key, mode] = predict(raw_test, test, calibrate(raw_tune, tune, mode), mode)
        yield identifier, (1 - share) * incumbent + share * scale_cache[key, mode], incumbent


def historical(archive, release, evidence, year):
    frame, base, _ = ref._historical(archive, release, evidence, year)
    return frame, base, date.fromisoformat(frame.race_date.min())


def old_c7(archive, release, evidence, anchor):
    vintages = [historical(archive, release, evidence, y) for y in OLD_FIT]
    panel = ref._panel(pd.concat([x[0] for x in vintages], ignore_index=True), np.concatenate([x[1] for x in vintages]))
    weights = 1 / panel.sizes[panel.races] if anchor["focus"] == "field" else np.ones(len(panel.p))
    return ref.adjustment._fit(panel, ref._design(panel)[anchor["family"]], weights, anchor["penalty"])


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, source = ref._paths(pins)
    v1._verified_release(v1.ROOT, release)
    prior, anchor, slopes = replay._recipe(pins)
    archive, _ = v1._dataset_rows(ref.DATA, source)
    rules = settings()
    registration = common.seal({
        "source_pins": pins, "data_sha": source["manifest_sha"], "release_sha": release["release_sha"],
        "c7_selection_sha": prior["selection_sha"], "rules": rules, "same_day_odds_used": False,
        "selection_year": 2023, "check_years": list(HOLDOUT), "old_check_years": list(OLD_CHECK), "old_c7_fit_years": list(OLD_FIT),
        "scope": "Per family pick least worst and least mean relative 2023 loss against c7. Fixed settings evaluated on reconstructed 2024–26, saved official morning, and older years with all coefficients fit to earlier data. Recent outcomes were used in other studies.",
    }, "registration_sha")
    store.write_json("registration.json", registration)

    frame, base, cutoff = historical(archive, release, evidence, 2023)
    layout = v1.labels._fast_layout(frame)
    trials = list(panel_stream(archive, frame, 2023, cutoff, base, anchor, slopes, rules))
    dev_c7 = v1.labels._scores(trials[0][2], layout)
    dev = {k: v1.labels._scores(p, layout) for k, p, _ in trials}
    distinct = len({p.round(12).tobytes() for _, p, _ in trials})

    def relative(k):
        return [dev[k][name] / dev_c7[name] - 1 for name in v1.METRICS]

    picked = []
    for family in FAMILIES:
        keys = [k for k, r in rules.items() if r["family"] == family]
        picked.extend((min(keys, key=lambda k: (max(relative(k)), sum(relative(k)), k)),
                       min(keys, key=lambda k: (sum(relative(k)), max(relative(k)), k))))
    selected = {k: rules[k] for k in dict.fromkeys(picked)}
    selection = common.seal({"registration_sha": registration["registration_sha"], "chosen": selected,
                             "c7": dev_c7, "development": dev}, "selection_sha")
    store.write_json("selection.json", selection)
    print(len(rules), "variations;", len(selected), "frozen", flush=True)

    def check(test, base, predictions):
        controls = {"v1": base, "c7": predictions[0][2]}
        return test, controls, {k: p for k, p, _ in predictions}

    def score(frame, controls, predictions):
        return {k: v1._quality(frame, p, controls) for k, p in predictions.items()}

    def chronological(year, coef):
        print(year, "replay", flush=True)
        frame, base, cutoff = historical(archive, release, evidence, year)
        forecasts = list(panel_stream(archive, frame, year, cutoff, base, anchor, coef, selected))
        controls = check(frame, base, forecasts)
        if year in HOLDOUT:
            expected = prior["results"][str(year)]["trials"][anchor["id"]]["prediction_sha"]
            common.require(hashlib.sha256(controls[1]["c7"].round(12).tobytes()).hexdigest() == expected,
                           "OBSTACLE_OBJECTIVE_C7_VINTAGE")
        return controls

    def pooled(panels):
        return (pd.concat([rows for rows, _, _ in panels], ignore_index=True),
                {base: np.concatenate([c[base] for _, c, _ in panels]) for base in ("v1", "c7")},
                {key: np.concatenate([p[key] for _, _, p in panels]) for key in selected})

    panels = [chronological(y, slopes) for y in HOLDOUT]
    older_slopes = old_c7(archive, release, evidence, anchor)
    older = [chronological(y, older_slopes) for y in OLD_CHECK]
    result = {str(year): score(*panel) for year, panel in zip((*HOLDOUT, *OLD_CHECK), (*panels, *older), strict=True)}
    result["pooled"] = score(*pooled(panels))
    result["older_pooled"] = score(*pooled(older))

    morning = pd.read_parquet(v1._manifest_file(ref.DATA, source, "morning-features.parquet"))
    morning = morning.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    booster = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    base = v1._probabilities(booster, morning, spec)
    replay_report = v1._read(ref.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1" / "report.json", "replay_sha")
    common.require(hashlib.sha256(base.tobytes()).hexdigest() == replay_report["v1_values_sha256"], "OBSTACLE_OBJECTIVE_V1_MORNING")
    effective = date.fromisoformat(evidence["deployment_requested_date"])
    predictions = list(panel_stream(archive, morning, effective.year + 1, effective, base, anchor, slopes, selected))
    common.require(hashlib.sha256(predictions[0][2].round(12).tobytes()).hexdigest() ==
                   replay_report["all_six_fields"]["prediction_sha"], "OBSTACLE_OBJECTIVE_C7_MORNING")
    official, settlement = replay._outcomes(source, pins)
    settled = morning.merge(official, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(len(settled) == 65 and settled.race_id.nunique() == 6, "OBSTACLE_OBJECTIVE_MORNING_ROSTER")
    result["morning"] = score(*check(settled, base, predictions))
    delta = {
        key: {period: {base: {m: block[key]["metrics"]["candidate"][m] - block[key]["metrics"][base][m]
                             for m in v1.METRICS} for base in ("v1", "c7")}
              for period, block in result.items()} for key in selected
    }
    return store.write_json("report.json", common.seal({
        "registration_sha": registration["registration_sha"], "selection_sha": selection["selection_sha"],
        "source_settlement_sha": settlement["manifest_sha"], "searched": len(rules), "distinct": distinct,
        "selected": selected, "delta": delta, "result": result,
        "recent_all_three": [k for k, d in delta.items() if all(max(d[s]["c7"].values()) < 0 for s in ("pooled", "morning"))],
        "every_period_all_three": [k for k, d in delta.items() if all(max(row["c7"].values()) < 0 for row in d.values())],
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
