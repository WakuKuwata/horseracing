"""Compare pairwise and hybrid ranking losses against the adopted obstacle foundation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_hurdle_base_improvements as prior

window, base, finalist, training = (
    prior.previous,
    prior.base,
    prior.finalist,
    prior.training,
)
baseline, common = prior.baseline, prior.common
KEYS, LABELS, HEADS, CONTROL = prior.KEYS, prior.LABELS, prior.HEADS, prior.REFERENCE
OUT = baseline.ref.ROOT / "stable-hurdle-pairwise-hybrid-study-20261203-v1"
ARMS = {
    "full_order_25": ("full", 0.25),
    "full_order_50": ("full", 0.50),
    "close_finish_35": ("near", 0.35),
    "winner_and_runner_up_35": ("top_two", 0.35),
    "official_depth_35": ("paid", 0.35),
    "finished_only_35": ("completed", 0.35),
    "official_depth_65": ("paid", 0.65),
}


def _pairs(rows, method):
    """Extract only within-race comparisons and normalize the total weight per race."""
    sizes, _, _, _, paid_index, paid_slot = training.labels._fast_layout(rows)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    finish = rows.finish_order.to_numpy(float, na_value=np.inf)
    paid_depth = np.zeros(len(rows), dtype=int)
    paid_depth[paid_index] = paid_slot + 1
    left, right, weights = [], [], []
    for size in np.unique(sizes):
        whole = starts[sizes == size, None] + np.arange(size)
        ranks = finish[whole]
        ahead, behind = ranks[:, :, None], ranks[:, None, :]
        ordered = ahead < behind
        if method == "near":
            ordered &= (behind <= ahead + 2) & (ahead <= 5)
        elif method == "top_two":
            ordered &= ahead <= 2
        elif method == "paid":
            depth = paid_depth[whole][:, :1, None]
            ordered &= (ahead == 1) | ((ahead <= depth) & (behind > depth))
        elif method == "completed":
            ordered &= np.isfinite(behind)
        field, i, j = np.where(ordered)
        weight = np.ones(len(field))
        if method == "paid":
            weight += ((ahead <= depth) & (behind > depth))[field, i, j]
        norm = np.bincount(field, weights=weight, minlength=len(whole))
        common.require((norm > 0).all(), "HURDLE_HYBRID_EMPTY_PAIR_RACE")
        left.append(whole[field, i])
        right.append(whole[field, j])
        weights.append(weight / norm[field])
    return tuple(np.concatenate(parts) for parts in (left, right, weights))


def _pair_derivatives(logit, pair):
    left, right, weight = pair
    q = expit(logit[right] - logit[left])
    grad = weight * q
    curvature = grad * (1 - q)
    n = len(logit)
    return (
        np.bincount(right, weights=grad, minlength=n)
        - np.bincount(left, weights=grad, minlength=n),
        np.bincount(right, weights=curvature, minlength=n)
        + np.bincount(left, weights=curvature, minlength=n),
    )


def _fit(learn, tune, recipe, numeric, method, alpha):
    ranking = training.ranking
    ranks, sizes, starts, observations = ranking._stage_layout(learn)
    pairs = _pairs(learn, method)
    stages = np.asarray(recipe["stage_weights"], dtype=float)
    stages /= stages.sum()

    def objective(logit, dataset):
        common.require(
            np.array_equal(dataset.get_label(), ranks), "HURDLE_HYBRID_LABEL_ORDER"
        )
        gradient, hessian = _pair_derivatives(logit, pairs)
        gradient *= alpha
        hessian *= alpha
        for (risk, observed), weight in zip(observations, stages, strict=True):
            p = ranking._stage_prob(logit, risk, sizes, starts)
            scale = (1 - alpha) * weight
            gradient += scale * (p - observed)
            hessian += scale * p * (1 - p)
        return gradient, np.maximum(hessian, ranking.race.PROFILE["hessian_floor"])

    model = lgb.train(
        {
            **ranking.PARAMS,
            "objective": objective,
            "num_leaves": recipe["leaves"],
            "min_data_in_leaf": 55,
            "lambda_l2": 10.0,
        },
        lgb.Dataset(
            training._matrix(learn, numeric), label=ranks, feature_name=numeric
        ),
        num_boost_round=recipe["trees"],
    )
    score = model.predict(
        training._matrix(tune, numeric), raw_score=True, num_threads=1
    )
    temperatures = training.v7._temperatures(score, tune, "shared")
    return (
        model,
        {
            "numeric": numeric,
            "temperatures": temperatures,
            "pair_target": method,
            "pair_loss_fraction": alpha,
        },
        len(pairs[0]),
    )


def _forecast(cohort, rows, known, models):
    baseline._align(rows, known, [*KEYS, *LABELS])
    output = known[
        [
            *KEYS,
            *LABELS,
            "cohort",
            *(
                f"{name}_{head}"
                for name in (CONTROL, "production_v7")
                for head in HEADS
            ),
        ]
    ].reset_index(drop=True)
    anchor = np.asarray(
        [window._anchor(date.fromisoformat(day), 6) for day in rows.race_date]
    )
    columns = {}
    for name in ARMS:
        output_probability = np.empty((len(rows), len(HEADS)))
        for period in np.unique(anchor):
            take = anchor == period
            subset = rows.loc[take]
            model, spec = models[period, name]
            p = training._probabilities(model, subset, spec)
            output_probability[take] = p
            if cohort == "morning":
                altered = subset.assign(**baseline.deployed.PRICE_MUTATION)
                np.testing.assert_array_equal(
                    p, training._probabilities(model, altered, spec)
                )
        columns.update(
            {
                f"{name}_{head}": v
                for head, v in zip(HEADS, output_probability.T, strict=True)
            }
        )
    return output.assign(**columns)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    files = (
        __file__,
        prior.__file__,
        window.__file__,
        base.__file__,
        finalist.__file__,
        training.__file__,
        training.ranking.__file__,
    )
    pins = {str(Path(f).resolve()): common.file_sha(Path(f)) for f in files}
    read = baseline.risk.reference._read
    registered = read(window.OUT / "registration.json", "registration_sha", pins)
    original = read(window.OUT / "report.json", "report_sha", pins)
    control = baseline.risk.reference._parquet(
        window.OUT / "predictions.parquet", original["predictions_sha"], pins
    )
    archive, morning, _, recipe, release, receipts = base._load_data(pins)
    common.require(
        original["registration_sha"] == registered["registration_sha"]
        and release["v7_release_sha"] == registered["control"]
        and registered["recipe"] == recipe
        and receipts == original["morning_receipts"],
        "HURDLE_HYBRID_SIGNED_FOUNDATION",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    numeric = registered["fixed_features"]
    common.require(
        all("odds" not in name.lower() and name not in LABELS for name in numeric),
        "HURDLE_HYBRID_INPUT_FEATURE",
    )
    registration = common.seal(
        {
            "inputs": pins,
            "control": CONTROL,
            "control_report_sha": original["report_sha"],
            "features": numeric,
            "arms": ARMS,
            "fixed_tree_parameters": recipe,
            "same_day_jra_odds_in_input": False,
            "morning_receipts": receipts,
            "selection": "all three point improvements versus unchanged halfyear base on 2024–25; 2026 and AM assessed separately",
            "previous_research_also_scored_these_dates": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    models, fits = {}, {}
    for anchor in window.ANCHORS:
        (learn, tune), fold = prior._partitions(archive, anchor)
        common.require(
            fold == registered["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_HYBRID_HALF_YEAR_WINDOW",
        )
        fits[str(anchor)] = {"time_split": fold, "models": {}}
        for name, (method, fraction) in ARMS.items():
            model, spec, n_pairs = _fit(learn, tune, recipe, numeric, method, fraction)
            path = store.write_bytes(
                f"models/{anchor}/{name}/model.txt", model.model_to_string().encode()
            )
            config = store.write_json(f"models/{anchor}/{name}/model-inputs.json", spec)
            fits[str(anchor)]["models"][name] = {
                "model_sha": common.file_sha(path),
                "spec_sha": common.file_sha(config),
                "tree_count": model.current_iteration(),
                "comparisons": n_pairs,
            }
            models[anchor, name] = lgb.Booster(model_file=str(path)), spec
        print(anchor, len(ARMS), flush=True)

    cohorts = {
        str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
        for year in base.YEARS
    }
    cohorts["morning"] = morning
    tapes = pd.concat(
        [
            _forecast(name, rows, control.loc[control.cohort.eq(name)], models)
            for name, rows in cohorts.items()
        ],
        ignore_index=True,
    )
    tape_path = store.write_parquet("predictions.parquet", tapes)

    def score(periods):
        sample = tapes.loc[tapes.cohort.isin(periods)]
        forecasts = {
            name: sample[[f"{name}_{h}" for h in HEADS]].to_numpy(float)
            for name in ("production_v7", CONTROL, *ARMS)
        }
        return window._score(sample, forecasts, [(n, CONTROL) for n in ARMS])

    def improves(name, result):
        return all(
            metric["delta"] < 0
            for metric in result["paired_policy_deltas"][
                f"{name}__vs__{CONTROL}"
            ].values()
        )

    dev = score(("2024", "2025"))
    shortlist = [name for name in ARMS if improves(name, dev)]
    selected = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "candidate_names": shortlist,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    separate = {cohort: score((cohort,)) for cohort in cohorts}
    confirmed = [
        name
        for name in shortlist
        if all(improves(name, separate[p]) for p in ("2026", "morning"))
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "candidate_count": len(ARMS),
                "actual_refits": len(ARMS) * len(window.ANCHORS),
                "development": dev,
                "periods": separate,
                "confirmed": confirmed,
                "fits": fits,
                "predictions_sha": common.file_sha(tape_path),
                "saved_morning_odds_mutation_invariant": True,
                "source_report_sha": original["report_sha"],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
