"""Test whether result-only auxiliary teachers improve signed JRDB forecasts."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_obstacle_clock_release as jump_clock
from . import stable_obstacle_v4_risk_transfer as jump_ref
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_balanced_objective as objective
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores

p, c, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
SPLIT = "2024-07-01"
REFERENCE = "2023-01-01"
WIDTH = 8
SEED = 81403
REGULARIZATION = 0.09
ITERATIONS = 500
SHARES = (0.15, 0.35, 0.55)
WEIGHTS = (0.25, 0.75)
FLAT_TEACHERS = ("margin", "route_clock", "clock_and_margin")
JUMP_TEACHERS = (*FLAT_TEACHERS, "completion", "clock_margin_completion")
AUXILIARY = ("margin", "route_clock", "completion")
SURFACE_CODES = {"turf": 1, "dirt": 2, "obstacle": 3}
TARGETS = {
    "rank_only": (),
    "margin": (0,),
    "route_clock": (1,),
    "clock_and_margin": (0, 1),
    "completion": (2,),
    "clock_margin_completion": (0, 1, 2),
}


def _source_results(pins):
    path = baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    c.require(
        str(path) in pins and c.file_sha(path) == pins[str(path)],
        "AUXILIARY_FLAT_SOURCE_PIN",
    )
    flat = pd.read_parquet(
        path,
        columns=[*KEYS, "track_code", "distance", "finish_time", "abnormal_code"],
        filters=[("race_date", ">=", REFERENCE), ("race_date", "<", SPLIT)],
    )
    flat = flat.loc[flat.track_code.isin((1, 2))].copy()
    flat["finished"] = flat.abnormal_code.eq(0)
    flat["completion"] = np.nan
    release_path = jump_clock.release_path(baseline.ROOT)
    release = audit._sealed(release_path, "release_sha", pins)
    clock_path = release_path.with_name("clock-history.parquet")
    c.require(
        c.file_sha(clock_path) == release["files"][clock_path.name],
        "AUXILIARY_JUMP_CLOCK_PIN",
    )
    pins[str(clock_path)] = release["files"][clock_path.name]
    clocks = pd.read_parquet(
        clock_path, columns=["race_date", "race_id", "horse_id", "seconds"]
    )
    dataset_path = jump_ref.ref.DATA / "manifest.json"
    dataset = audit._sealed(dataset_path, "manifest_sha", pins)
    history_path = jump_ref.v1._manifest_file(
        jump_ref.ref.DATA, dataset, "history.parquet"
    )
    pins[str(history_path)] = c.file_sha(history_path)
    jumps = pd.read_parquet(
        history_path,
        columns=[*KEYS, "track_code", "distance", "result_status"],
        filters=[
            ("race_date", ">=", REFERENCE),
            ("race_date", "<", SPLIT),
            ("track_code", "==", 3),
        ],
    )
    jumps = jumps.merge(
        clocks,
        how="left",
        on=["race_date", "race_id", "horse_id"],
        validate="one_to_one",
    ).rename(columns={"seconds": "finish_time"})
    jumps["finished"] = jumps.result_status.eq("finished")
    eligible = jumps.result_status.isin(("finished", "stopped"))
    jumps["completion"] = jumps.finished.astype(float).where(eligible)
    columns = [*KEYS, "track_code", "distance", "finish_time", "finished", "completion"]
    result = pd.concat([flat[columns], jumps[columns]], ignore_index=True)
    c.require(
        not result.duplicated(KEYS).any()
        and result.race_date.lt(SPLIT).all()
        and result.race_date.ge(REFERENCE).all(),
        "AUXILIARY_RESULTS_CHRONOLOGY",
    )
    return result


def _teacher_values(panel, output, surface):
    rows = output.loc[output.track_code.eq(SURFACE_CODES[surface])].copy()
    rows["venue"] = rows.race_id.str[4:6]
    rows["distance_band"] = rows.distance // 300
    rate = (1000 * rows.finish_time / rows.distance).where(rows.finished)
    lower, upper = (45, 160) if surface == "obstacle" else (45, 100)
    rows["rate"] = rate.where(rate.between(lower, upper))
    reference = rows.loc[rows.race_date.lt("2024-01-01")].copy()
    learned = rows.loc[rows.race_date.ge("2024-01-01")].copy()
    c.require(
        reference.race_date.max() < learned.race_date.min()
        and learned.race_date.max() < SPLIT,
        "AUXILIARY_TARGET_REFERENCE_ORDER",
    )
    # Work with the full prior field, not just the aligned evaluation roster.
    within = learned.groupby("race_id").rate.transform("median")
    scale = 3.0 if surface == "obstacle" else 1.5
    learned["margin"] = np.clip((within - learned.rate) / scale, -4, 4)
    route_baseline = pd.Series(reference.rate.median(), index=learned.index)
    for by in (["distance_band"], ["distance"], ["venue", "distance"]):
        prior = reference.groupby(by).rate.agg(["median", "count"])
        prior = prior.loc[prior["count"].ge(20), ["median"]]
        level = learned[by].join(prior, on=by)["median"]
        route_baseline = level.fillna(route_baseline)
    learned["route_clock"] = np.clip((route_baseline - learned.rate) / scale, -4, 4)
    aligned = panel.rows[KEYS].merge(
        learned[[*KEYS, *AUXILIARY]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    np.testing.assert_array_equal(aligned[KEYS], panel.rows[KEYS])
    y = aligned[list(AUXILIARY)].to_numpy(float)
    coverage = {
        name: int(np.isfinite(y[:, i]).sum()) for i, name in enumerate(AUXILIARY)
    }
    c.require(
        min(coverage["route_clock"], coverage["margin"]) >= 0.85 * len(y)
        and (
            surface != "obstacle"
            or (
                coverage["completion"] >= 0.85 * len(y)
                and np.count_nonzero(y[:, 2] == 0) >= 5
            )
        ),
        "AUXILIARY_TRAIN_LABEL_COVERAGE",
    )
    return y, {
        "train_rows": len(y),
        "reference_clock_rows": int(reference.rate.notna().sum()),
        "valid_teacher_rows": coverage,
        "completion_stopped": int(np.count_nonzero(y[:, 2] == 0)),
    }


def _design(panel):
    # Allowlist inside the shared helper: baseline probabilities, field sizes and
    # deterministic ordering by horse number. Result labels never enter this map.
    data = scores._features(panel)[0]["joint"]
    c.require(np.isfinite(data).all(), "AUXILIARY_NONFINITE_DESIGN")
    return data


def _split(theta, width):
    left = WIDTH * width
    rank = left + 4 * WIDTH
    return (
        theta[:left].reshape(width, WIDTH),
        theta[left:rank].reshape(WIDTH, 4),
        theta[rank:].reshape(WIDTH, len(AUXILIARY)),
    )


def _fitting_inputs(panel, x, targets, family, strength):
    heads = TARGETS[family]
    center = np.nanmean(targets[:, :2], axis=0)
    arrays = {}
    for head in heads:
        good = np.isfinite(targets[:, head])
        y = targets[good, head]
        if head == 2:
            intercept = np.log(y.mean() / (1 - y.mean()))
            # Report the ordinary completion label while rescaling its training
            # loss to have the same magnitude as the continuous teacher losses.
            offset = intercept
            norm = max(np.logaddexp(0, intercept) - y.mean() * intercept, 1e-8)
        else:
            y = y - center[head]
            offset = 0.0
            norm = max(np.square(y).mean() / 2, 1e-8)
        arrays[head] = good, y, offset, strength / (len(heads) * norm * len(y))
    target_rank = scores._labels(panel)
    ranks_weight = objective._weight(panel, target_rank, "runner_calibrated")
    reference = np.log(np.maximum(panel.mass, 1e-16))

    def loss(theta):
        encoder, rank_head, teacher_head = _split(theta, x.shape[1])
        latent = np.tanh(x @ encoder)
        mass = objective._ranks(panel, reference + latent @ rank_head)
        value, grad = objective._loss(panel, mass, target_rank, ranks_weight)
        grad_rank = objective._pullback(panel, mass, grad)
        grad_teacher = np.zeros((len(x), len(AUXILIARY)))
        for head, (good, y, offset, scale) in arrays.items():
            z = offset + latent[good] @ teacher_head[:, head]
            if head == 2:
                value += scale * (np.logaddexp(0, z) - y * z).sum()
                grad_teacher[good, head] = scale * (expit(z) - y)
            else:
                difference = z - y
                value += 0.5 * scale * (difference @ difference)
                grad_teacher[good, head] = scale * difference
        grad_hidden = grad_rank @ rank_head.T + grad_teacher @ teacher_head.T
        grad_all = np.concatenate(
            [
                (x.T @ (grad_hidden * (1 - np.square(latent)))).ravel(),
                (latent.T @ grad_rank).ravel(),
                (latent.T @ grad_teacher).ravel(),
            ]
        )
        return (
            value + 0.5 * REGULARIZATION * (theta @ theta),
            grad_all + REGULARIZATION * theta,
        )

    return loss


def _train(panel, x, targets, models):
    # Same deterministic starting point, total weights, convergence tolerances,
    # dimensions and rank loss for every auxiliary setting and rank-only control.
    rng = np.random.default_rng(SEED)
    initial = rng.normal(0, 0.06, WIDTH * (x.shape[1] + 4 + len(AUXILIARY)))
    fits, diagnostics = {}, {}
    for family, strength in models:
        loss = _fitting_inputs(panel, x, targets, family, strength)
        direction = rng.normal(size=initial.shape)
        direction /= np.linalg.norm(direction)
        epsilon = 1e-5
        actual = (
            loss(initial + epsilon * direction)[0]
            - loss(initial - epsilon * direction)[0]
        ) / (2 * epsilon)
        gradient_error = float(abs(actual - loss(initial)[1] @ direction))
        c.require(gradient_error <= 1e-7, "AUXILIARY_GRADIENT_AUDIT")
        fitted = minimize(
            loss,
            initial,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": ITERATIONS, "ftol": 1e-10, "gtol": 5e-6},
        )
        c.require(
            fitted.success and np.isfinite(fitted.x).all(),
            f"AUXILIARY_OPTIMIZER_{family}_{strength}: {fitted.message}",
        )
        encoder, rank_head, _ = _split(fitted.x, x.shape[1])
        fits[family, strength] = encoder, rank_head
        diagnostics[f"{family}/{strength}"] = {
            "iterations": int(fitted.nit),
            "max_abs_gradient": float(np.abs(fitted.jac).max()),
            "directional_gradient_absolute_error": gradient_error,
        }
    return fits, diagnostics


def _predict(panel, x, fit, share):
    encoder, rank_head = fit
    probability = panel.p + share * (
        panel._balanced(np.tanh(x @ encoder) @ rank_head) - panel.p
    )
    panel.check(probability)
    return probability


def _configuration(surface):
    teachers = JUMP_TEACHERS if surface == "obstacle" else FLAT_TEACHERS
    fits = [("rank_only", 0.0), *product(teachers, WEIGHTS)]
    return fits, {
        c.digest((family, weight, share)): (family, weight, share)
        for (family, weight), share in product(fits, SHARES)
    }


def _compare(panel, prediction, control, scope, detail=True):
    matched = baseline._panel(panel.rows, control)
    return scores._score(matched, prediction, scope, detail=detail)


def _check_inference_sources(panel, transforms, chosen, fits):
    # The positive baseline probabilities are held fixed. Replace settlement
    # columns and append counterfeit quote fields to detect any dependence.
    # The scoring targets remain in the original panel for evaluation only.
    data = _design(panel)
    columns = ["finish_order", "win", "top2", "top3", "place"]
    saved_rows = panel.rows
    altered = saved_rows.assign(
        **{name: np.nan for name in columns}, win_odds=999.0, place_odds=777.0
    )
    panel.rows = altered
    try:
        shocked = _design(panel)
        np.testing.assert_array_equal(data, shocked)
        for family, weight, share in chosen.values():
            fit = fits[family, weight]
            np.testing.assert_array_equal(
                _predict(panel, transforms(data), fit, share),
                _predict(panel, transforms(shocked), fit, share),
            )
    finally:
        panel.rows = saved_rows


def _matched_fields(pins, flat, jump):
    root = p.ROOT / "stable-morning-matched-diagnostics-20261202-v2"
    match = audit._sealed(root / "report.json", "report_sha", pins)
    c.require(
        match["flat_release_sha"] == flat["release_sha"]
        and match["obstacle_release_sha"] == jump["release_sha"],
        "AUXILIARY_MATCHED_MODELS",
    )
    rows = audit._table(root / "matched-fields.parquet", match["match_pairs_sha"], pins)
    return rows.loc[rows.stage.eq("input_coverage")]


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module)): c.file_sha(Path(module))
        for module in (__file__, baseline.__file__, scores.__file__, objective.__file__)
    }
    flat, jump, panels = baseline._baselines(pins)
    results_only = _source_results(pins)
    matches = _matched_fields(pins, flat, jump)
    additional = {}
    for surface in ("turf", "dirt"):
        panels[surface]["morning"], _, additional[surface], _ = morning.load(
            surface, pins
        )
    registration = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": jump["release_sha"],
            "same_day_odds_used": False,
            "inputs": "Only signed incumbent probabilities, field size and pre-race horse number.",
            "chronology": "2023 route par, H1 2024 fit, H2 2024 freeze one per teacher, 2025/2026 and saved mornings for evaluation.",
            "route_teacher": "2023 prior median seconds/km by surface and distance; use venue+distance with at least 20 verified runners.",
            "margin_teacher": "Relative to the completed field median seconds/km, from finalized JRDB clocks, label only.",
            "completion_teacher": "Official obstacle finished/stopped code, disqualifications excluded from this teacher only.",
            "model": {
                "width": WIDTH,
                "seed": SEED,
                "l2": REGULARIZATION,
                "max_optimizer_iterations": ITERATIONS,
                "fit_share": objective.SHARE,
            },
            "teachers": AUXILIARY,
            "weights": WEIGHTS,
            "prediction_shares": SHARES,
            "full_recipe_book": {
                surface: _configuration(surface)[1] for surface in panels
            },
            "source_sha": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    for surface, panel_bucket in panels.items():
        original = panel_bucket["2024"]
        learn = scores._subset(original, original.days < SPLIT)
        dev = scores._subset(original, original.days >= SPLIT)
        c.require(learn.days.max() < dev.days.min(), "AUXILIARY_FIT_CHRONOLOGY")
        x = _design(learn)
        mean, std = x.mean(axis=0), x.std(axis=0)

        def transform(data):
            return np.clip((data - mean) / np.maximum(std, 0.10), -5, 5)

        teachers, coverage = _teacher_values(learn, results_only, surface)
        models, book = _configuration(surface)
        fits, fit_diagnostics = _train(learn, transform(x), teachers, models)
        ready = transform(_design(dev))
        dev_scope = np.ones(len(dev.sizes), bool)
        controls = {
            share: _predict(dev, ready, fits["rank_only", 0.0], share)
            for share in SHARES
        }
        score_dev = {}
        for key, (family, weight, share) in book.items():
            prediction = _predict(dev, ready, fits[family, weight], share)
            score_dev[key] = {
                "vs_production": scores._score(dev, prediction, dev_scope),
                "vs_rank_only_matched_share": _compare(
                    dev, prediction, controls[share], dev_scope, detail=False
                ),
            }
        locked = {}
        for family in dict.fromkeys(family for family, _ in models):
            candidates = (key for key, rule in book.items() if rule[0] == family)
            best = min(
                candidates,
                key=lambda key: (
                    score_dev[key]["vs_production"]["worst_relative"],
                    key,
                ),
            )
            locked[best] = book[best]
        selection = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "surface": surface,
                "fit_label_coverage": coverage,
                "fit_diagnostics": fit_diagnostics,
                "fit_first": learn.days.min(),
                "fit_last": learn.days.max(),
                "fit_races": len(learn.sizes),
                "selection_first": dev.days.min(),
                "selection_last": dev.days.max(),
                "board": score_dev,
                "selected": locked,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        evaluated, frames = {}, []
        for name in ("2025", "2026", "morning"):
            panel = panel_bucket[name]
            if name == "morning":
                _check_inference_sources(panel, transform, locked, fits)
            ready = transform(_design(panel))
            all_races = np.ones(len(panel.sizes), bool)
            scopes = {"morning_all" if name == "morning" else name: all_races}
            if name == "morning" and surface in additional:
                scopes["morning_original"] = ~additional[surface]
                scopes["morning_additional"] = additional[surface]
            elif name != "morning":
                ids = matches.loc[
                    matches.surface.eq(surface)
                    & matches.historical_date.str.startswith(name),
                    "historical_race_id",
                ]
                use = panel.rows.race_id.iloc[panel.starts].isin(ids).to_numpy(bool)
                c.require(
                    use.sum() == ids.nunique() and use.any(), "AUXILIARY_MATCHED_IDS"
                )
                scopes[f"{name}_matched"] = use
            controls = {
                share: _predict(panel, ready, fits["rank_only", 0.0], share)
                for share in SHARES
            }
            for key, (family, weight, share) in locked.items():
                prediction = _predict(panel, ready, fits[family, weight], share)
                for scope, mask in scopes.items():
                    evaluated.setdefault(scope, {})[family] = {
                        "vs_production": scores._score(
                            panel, prediction, mask, detail=True
                        ),
                        "vs_rank_only_matched_share": _compare(
                            panel, prediction, controls[share], mask
                        ),
                    }
                if name == "morning":
                    frame = panel.rows[[*KEYS, *p.forecast.LABELS]].assign(
                        family=family
                    )
                    if surface in additional:
                        frame["extension"] = additional[surface][panel.races]
                    for label, values in (
                        ("production", panel.p),
                        ("rank_only", controls[share]),
                        ("candidate", prediction),
                    ):
                        for position, head in enumerate(HEADS):
                            frame[f"{label}_{head}"] = values[:, position]
                    frames.append(frame)
        covered = ("2025", "2026", "morning_all")
        all_cohorts = tuple(evaluated)
        pass_counts = {
            anchor: [
                family
                for family, _ in models
                if family != "rank_only"
                and all(
                    all(
                        evaluated[period][family][anchor]["delta"][metric] < 0
                        for metric in METRICS
                    )
                    for period in covered
                )
            ]
            for anchor in ("vs_production", "vs_rank_only_matched_share")
        }
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(frames)
        )
        results[surface] = {
            "screened_settings": len(book),
            "selection_sha": selection["selection_sha"],
            "chosen_rules": locked,
            "scores": evaluated,
            "primary_improvement_all_main_cohorts": {
                name: sorted(set(items)) for name, items in pass_counts.items()
            },
            "primary_improvement_all_cohorts_both_anchors": sorted(
                family
                for family in set(pass_counts["vs_production"])
                & set(pass_counts["vs_rank_only_matched_share"])
                if all(
                    evaluated[scope][family][anchor]["delta"][metric] < 0
                    for scope, anchor, metric in product(
                        all_cohorts,
                        ("vs_production", "vs_rank_only_matched_share"),
                        METRICS,
                    )
                )
            ),
            "saved_morning_result_and_quote_mutation_invariant": True,
            "morning_vectors_sha": c.file_sha(path),
        }
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": jump["release_sha"],
            "same_day_odds_used": False,
            "limits": [
                "These are auxiliary teachers for a residual prediction model with only signed incumbent probabilities as signals, not a full v12/v4 retrain.",
                "Previously used morning fields are timing and generalization checks, not prospective evidence.",
                "A negative difference indicates lower loss.",
            ],
            "results": results,
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    print(path, report["report_sha"], flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
