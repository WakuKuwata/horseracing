"""Test fixed dirt partial pooling with date-safe destination reliability."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_flat_surface_pooling as pool
from . import stable_v12_v4_frozen_checks as frozen

p, c, base = pool.p, pool.c, pool.base
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
PLAN = p.ROOT / "stable-v12-v4-fixed-followup-20261202-v1/frozen-comparison.json"
META = ("venue_code", "distance", "joken_code")
POOL, INCUMBENT = "frozen_pooling", "incumbent_v12"
WINDOWS = (("2024-01-01", "2024-04-01"), ("2024-04-01", pool.CUTOFF))
BANDWIDTH = 200.0
SUPPORT_PRIORS = {
    "trip": (25, 75, 150),
    "venue_trip": (8, 20, 40),
    "venue_trip_class": (4, 12, 25),
}
PROFILES = ("temporal_agreement", "venue_trip_and_temporal")
CONTROL = ("uniform", "equal_mean_by_family")
RULES = {
    POOL: {"family": POOL},
    INCUMBENT: {"family": INCUMBENT},
    **{f"uniform_{w:g}": {"family": "uniform", "weight": w} for w in (0.25, 0.5, 0.75)},
    **{
        f"{key}_{prior}": {"family": key, "prior_races": prior}
        for key, priors in SUPPORT_PRIORS.items()
        for prior in priors
    },
    **{
        f"{key}_floor_{floor:g}": {
            "family": key,
            "floor": floor,
            **({"prior_races": 20} if key == "venue_trip_and_temporal" else {}),
        }
        for key, floor in product(PROFILES, (0.0, 0.25, 0.5))
    },
}
FAMILIES = (*SUPPORT_PRIORS, *PROFILES, "uniform")


def _race_meta(panel, source):
    card = panel.rows[KEYS].merge(source, on=KEYS, validate="one_to_one")
    np.testing.assert_array_equal(
        card[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object)
    )
    values = card[list(META)].to_numpy(object)
    np.testing.assert_array_equal(values, values[panel.starts][panel.races])
    c.require(not card[list(META)].isna().any().any(), "DIRT_CONFIDENCE_MISSING_ROUTE")
    c.require(card.distance.gt(0).all(), "DIRT_CONFIDENCE_BAD_TRIP")
    return card.iloc[panel.starts][["race_id", "race_date", *META]].reset_index(
        drop=True
    )


def _meta_sources(pins):
    archive = p.forecast.dirt.t.HISTORY
    saved = p.forecast.c.REPLAY.with_name("morning-features.parquet")
    for path in (archive, saved):
        c.require(c.file_sha(path) == pins[str(path)], "DIRT_CONFIDENCE_SOURCE")
    columns = [*KEYS, *META]
    return (
        pd.read_parquet(
            archive,
            columns=columns,
            filters=[("race_date", ">=", "2024-01-01"), ("track_code", "==", 2)],
        ),
        pd.read_parquet(saved, columns=columns, filters=[("track_code", "==", 2)]),
    )


class Support:
    def __init__(self, train):
        self.venue = train.venue_code.to_numpy(int)
        self.trip = train.distance.to_numpy(float)
        self.class_code = train.joken_code.to_numpy(str)

    def project(self, races):
        trip = races.distance.to_numpy(float)
        venue = races.venue_code.to_numpy(int)
        class_code = races.joken_code.to_numpy(str)
        kernel = np.exp(-0.5 * ((trip[:, None] - self.trip[None, :]) / BANDWIDTH) ** 2)
        same_venue = venue[:, None] == self.venue[None, :]
        same_class = class_code[:, None] == self.class_code[None, :]
        return {
            "trip": kernel.sum(axis=1),
            "venue_trip": (kernel * same_venue).sum(axis=1),
            "venue_trip_class": (kernel * same_venue * same_class).sum(axis=1),
        }


def _fit_early_periods(learning, archive, recipe):
    key = tuple(recipe[k] for k in ("family", "model", "penalty"))
    output = []
    for start, end in WINDOWS:
        panel = pool._cut(learning, (learning.days >= start) & (learning.days < end))
        x, track, trip = pool._features(panel, archive)
        ratio = {code: float(np.mean(track == code)) for code in p.SURFACES.values()}
        design = pool._model_matrix(x[key[0]], track, trip, key[1], ratio)
        output.append((pool.residual._fit(panel, design, key[2]), ratio))
    return output


def _feature_set(panel, shape, route_meta, support, recipe, temporal):
    supports = support.project(route_meta)
    x, track, trip = shape
    one, two = [
        panel._balanced(
            pool._model_matrix(x[recipe["family"]], track, trip, recipe["model"], ratio)
            @ coef
        )
        - panel.p
        for coef, ratio in temporal
    ]
    abs_sum = np.add.reduceat(
        np.abs(one).sum(axis=1) + np.abs(two).sum(axis=1), panel.starts
    )
    disagreement = np.add.reduceat(np.abs(one - two).sum(axis=1), panel.starts)
    overlap = (abs_sum - disagreement) / np.maximum(abs_sum, 1e-15)
    return {**supports, "temporal_agreement": overlap.clip(0, 1)}


def _weights(features, rule, n):
    family = rule["family"]
    if family in (POOL, INCUMBENT, *CONTROL):
        return np.full(n, rule.get("weight", float(family == POOL)))
    if family in SUPPORT_PRIORS:
        support = features[family]
        return support / (support + rule["prior_races"])
    agreement = features["temporal_agreement"]
    weight = rule["floor"] + (1.0 - rule["floor"]) * agreement
    if family == "venue_trip_and_temporal":
        support = features["venue_trip"]
        weight = weight * support / (support + rule["prior_races"])
    return weight


def _predict(panel, parent, weights):
    c.require((weights >= 0).all() and (weights <= 1).all(), "DIRT_CONFIDENCE_WEIGHT")
    if (weights == 1).all():
        return parent
    if (weights == 0).all():
        return panel.p
    probability = panel.p + weights[panel.races, None] * (parent - panel.p)
    panel.check(probability)
    return probability


def _score(panel, probability, scope):
    result = pool.scores._score(panel, probability, scope, detail=True)
    if not scope.any():
        return result
    y = panel.rows.win.to_numpy(bool)
    delta = np.square(probability[:, 0] - y) - np.square(panel.p[:, 0] - y)
    race_sum = np.add.reduceat(delta, panel.starts)[scope]
    days = panel.days[scope]
    eligible = panel.sizes[scope]
    _, day_index = np.unique(days, return_inverse=True)
    numerator = np.bincount(day_index, weights=race_sum)
    denominators = np.bincount(day_index, weights=eligible)
    count = len(numerator)
    if count > 1:
        index = np.random.default_rng(20261203).integers(count, size=(8000, count))
        result["runner_win_brier_paired_day95"] = np.quantile(
            numerator[index].sum(axis=1) / denominators[index].sum(axis=1),
            [0.025, 0.975],
        ).tolist()
    return result


def _cohorts(panel, period, extra, matched):
    full = np.ones(len(panel.sizes), bool)
    if period == "morning":
        return {
            "morning_all": full,
            "morning_original": ~extra,
            "morning_additional": extra,
        }
    fields = panel.rows.race_id.iloc[panel.starts]
    eligible = fields.isin(matched["dirt", period]).to_numpy(bool)
    assert eligible.sum() == len(matched["dirt", period])
    return {period: full, f"{period}_matched": eligible}


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, frozen.__file__, pool.__file__)
    }
    plan = base.audit._sealed(PLAN, "plan_sha", pins)
    reference = base.audit._sealed(frozen.POOLING / "report.json", "report_sha", pins)
    prior = plan["dirt"]
    identifier = frozen.FLAT_RULE
    recipe = prior["rule"]
    c.require(
        prior["rule_sha"] == c.digest(recipe) == identifier
        and reference["results"]["dirt"]["fixed"][identifier] == recipe,
        "DIRT_CONFIDENCE_ANCHOR_RULE",
    )
    flat, _, panels, added, matched = pool.panels._data(pins)
    c.require(
        flat["release_sha"] == prior["release_sha"] == reference["v12_release_sha"],
        "DIRT_CONFIDENCE_RELEASE",
    )
    archive, saved = pool._sources(pins)
    historical_meta, saved_meta = _meta_sources(pins)
    parent_key = tuple(recipe[k] for k in ("family", "model", "penalty"))
    weights = {(parent_key): np.asarray(prior["coefficient_matrix"])}
    ratios = {int(k): v for k, v in prior["training_surface_share"].items()}

    fields_2024 = pool._combined(panels, "2024")
    learn = pool._cut(fields_2024, fields_2024.days < pool.CUTOFF)
    dirt_2024 = panels["dirt"]["2024"]
    support_sample = pool._cut(dirt_2024, dirt_2024.days < pool.CUTOFF)
    support = Support(_race_meta(support_sample, historical_meta))
    temporal = _fit_early_periods(learn, archive, recipe)
    store = ArtifactStore(output.resolve())
    registration = c.seal(
        {
            "source_sha": pins,
            "v12_release_sha": flat["release_sha"],
            "frozen_parent": identifier,
            "routes_from_before": pool.CUTOFF,
            "development": [pool.CUTOFF, "2024-12-31"],
            "holdouts": ["2025", "2026", "saved morning (original and additional)"],
            "distance_bandwidth_m": BANDWIDTH,
            "temporal_fit_windows": WINDOWS,
            "primary": list(METRICS),
            "diagnostic": "runner_win_brier",
            "same_day_odds_used": False,
            "rules": RULES,
            "selection": "One rule per family by H2-2024 worst relative primary loss. Uniform controls with development mean transfers are frozen separately.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def inputs(panel, raw, route):
        shape = pool._features(panel, raw)
        meta = _race_meta(panel, route)
        features = _feature_set(panel, shape, meta, support, recipe, temporal)
        _, parent = next(
            pool._forecast(panel, shape, {identifier: recipe}, weights, ratios)
        )
        return parent, features, meta

    dev = pool._cut(dirt_2024, dirt_2024.days >= pool.CUTOFF)
    pdv, dv_features, _ = inputs(dev, archive, historical_meta)
    all_dev = np.ones(len(dev.sizes), bool)
    board = {}
    for k, v in RULES.items():
        blend = _weights(dv_features, v, len(dev.sizes))
        board[k] = {
            **pool.scores._score(dev, _predict(dev, pdv, blend), all_dev),
            "mean_weight": float(blend.mean()),
        }
    chosen = {
        family: min(
            [k for k, v in RULES.items() if v["family"] == family],
            key=lambda k: (board[k]["worst_relative"], k),
        )
        for family in FAMILIES
    }
    fixed = {k: RULES[k] for k in (INCUMBENT, POOL, *sorted(chosen.values()))}
    for family, k in chosen.items():
        if family != "uniform":
            fixed[f"equal_mean_{k}"] = {
                "family": "equal_mean_by_family",
                "weight": board[k]["mean_weight"],
            }
    selection = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "fixed": fixed,
            "selected_by_family": chosen,
            "development_scores": board,
            "development_races": len(dev.sizes),
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)

    reports, vectors, reliability = {}, [], {}
    source_vectors = base.audit._table(
        frozen.POOLING / "dirt-morning-vectors.parquet",
        reference["results"]["dirt"]["morning_prediction_sha"],
        pins,
    ).loc[lambda frame: frame.candidate.eq(identifier)]
    for period in ("2025", "2026", "morning"):
        saved_cohort = period == "morning"
        panel = panels["dirt"][period]
        parent, features, meta = inputs(
            panel,
            saved if saved_cohort else archive,
            saved_meta if saved_cohort else historical_meta,
        )
        groups = _cohorts(panel, period, added["dirt"], matched)
        if saved_cohort:
            np.testing.assert_array_equal(
                panel.rows[KEYS].to_numpy(object), source_vectors[KEYS].to_numpy(object)
            )
            np.testing.assert_array_equal(panel.p, base._p(source_vectors, "base"))
            np.testing.assert_array_equal(parent, base._p(source_vectors, "candidate"))
            market_shock = saved.assign(win_odds=1.01, place_low=99.0, place_high=999.0)
            shock_parent, shock_features, _ = inputs(panel, market_shock, saved_meta)
            np.testing.assert_array_equal(parent, shock_parent)
            for name in features:
                np.testing.assert_array_equal(features[name], shock_features[name])
        for k, rule in fixed.items():
            blend = _weights(features, rule, len(meta))
            prediction = _predict(panel, parent, blend)
            if k == POOL:
                np.testing.assert_array_equal(prediction, parent)
            if k == INCUMBENT:
                np.testing.assert_array_equal(prediction, panel.p)
            for key, mask in groups.items():
                reports.setdefault(key, {})[k] = {
                    **_score(panel, prediction, mask),
                    "mean_weight": float(blend[mask].mean()),
                }
            if saved_cohort:
                vectors.append(
                    panel.rows[KEYS].assign(
                        candidate=k,
                        weight=blend[panel.races],
                        **{
                            f"{tag}_{head}": value[:, col]
                            for tag, value in (
                                ("base", panel.p),
                                ("candidate", prediction),
                            )
                            for col, head in enumerate(HEADS)
                        },
                    )
                )
        reliability[period] = {
            key: {
                name: np.quantile(vals[mask], [0.0, 0.5, 1.0]).tolist()
                for name, vals in features.items()
            }
            for key, mask in groups.items()
        }
    qualifying = [
        k
        for k in chosen.values()
        if all(max(card[k]["delta"].values()) < 0 for card in reports.values())
    ]
    held_predictions = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
    )
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "selection_sha": selection["selection_sha"],
                    "registration_sha": registration["registration_sha"],
                    "v12_release_sha": flat["release_sha"],
                    "frozen_parent": identifier,
                    "same_day_odds_used": False,
                    "source_sha": pins,
                    "reviewed_settings": len(RULES),
                    "selected_by_family": chosen,
                    "fixed": fixed,
                    "qualification_all_three_in_every_cohort": qualifying,
                    "qualification_all_four_in_every_cohort": [
                        k
                        for k in qualifying
                        if all(
                            z[k]["runner_win_brier_delta"] < 0 for z in reports.values()
                        )
                    ],
                    "reports": reports,
                    "reliability_quantiles": reliability,
                    "verified_exact_saved_parent_and_incumbent": True,
                    "saved_market_mutation_invariant": True,
                    "morning_vectors_sha": c.file_sha(held_predictions),
                    "limitations": [
                        "Original and later-recovered saved rounds reuse dates considered in earlier experiments.",
                        "Support uses observed route metadata in signed earlier H1 data. Temporal agreement uses refits on disjoint early windows and is not a causal effect estimate.",
                    ],
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
