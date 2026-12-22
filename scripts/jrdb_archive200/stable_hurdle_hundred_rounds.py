"""Run a resumable walk-forward campaign of coherent obstacle probability models."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_hurdle_locked_candidate_replay as replay
from . import stable_hurdle_ten_rounds as prior

c, training, window = prior.c, prior.training, prior.window
KEYS, LABELS, HEADS, BASE = prior.KEYS, prior.LABELS, prior.HEADS, prior.CONTROL
OUT = prior.OUT.with_name("stable-hurdle-hundred-rounds-20261203-v1")
YEARS = tuple(range(2016, 2027))
ANCHORS = tuple(date(y, m, 1) for y in YEARS for m in (1, 7))
EVAL_PERIODS = ("2019-20", "2021-22", "2023", "2024", "2025", "2026", "morning")
HOLDOUTS = ("2019-20", "morning")
BLENDS = (0.30, 0.55)
BLOCKS = {
    "new_hurdler_transfer": (
        "jump_starts",
        "flat_rank_score3",
        "goal_cross_race_form_transfer",
        "rival_flat_form_margin",
    ),
    "course_clock_support": (
        "sed_course_clock",
        "sed_course_support",
        "goal_route_and_clock_support",
        "goal_route_offset",
    ),
    "rider_trainer_agreement": (
        "goal_coach_rider_agreement",
        "goal_coach_rider_gap",
        "goal_coach_rider_min",
        "goal_trainer_newcomer_transfer",
    ),
    "pace_conversion": (
        "sed_early_position",
        "sed_late_position",
        "sed_passing_gain",
        "sed_passing_support",
    ),
    "trip_switch": (
        "goal_trip_change_fatigue",
        "goal_transfer_unknown",
        "goal_rider_route_transfer",
        "relative_recent_route_quality",
    ),
    "stable_recent_form": (
        "jump_rank_score3",
        "recent_hurdle_quality",
        "recent_route_completion",
        "recent_route_top3",
    ),
    "workout_recovery": ("chokyo_index", "kyusha_index", "jump_days", "flat_days"),
    "opposition_form_conflict": (
        "goal_rank_clock_disagreement",
        "goal_field_strength_width",
        "goal_field_clock_agreement",
        "goal_field_route_spread",
    ),
    "mixed_data_availability": (
        "goal_source_coverage",
        "goal_field_source_coverage",
        "goal_weak_support_alternate_form",
        "goal_field_experienced",
    ),
    "physical_matchup": (
        "relative_age",
        "relative_weight",
        "post_fraction",
        "jump_last_distance_delta",
    ),
}
PROFILES = (
    ("broad_equal", 3, (1, 1, 1), "ordinary", 1.25),
    ("recent_equal", 2, (1, 1, 1), "ordinary", 1.25),
    ("low_sample_shrinkage", 3, (1, 1, 1), "ordinary", 3.75),
    ("winner_detail", 3, (2, 1, 1), "ordinary", 1.45),
    ("runner_up_detail", 3, (1, 2, 1), "ordinary", 1.45),
    ("payout_depth", 3, (1, 1.25, 1.55), "ordinary", 1.45),
    ("nonlinear_form", 3, (1, 1, 1), "curve", 2.15),
    ("uncertain_field", 3, (1, 1, 1), "uncertainty", 2.15),
    ("open_race_interaction", 3, (1, 1, 1), "class", 2.15),
    ("learner_interaction", 3, (1, 1, 1), "debut", 2.15),
)


def designs():
    for name, years, weights, interaction, l2 in PROFILES:
        for block, columns in BLOCKS.items():
            yield {
                "block": block,
                "columns": columns,
                "profile": name,
                "years": years,
                "stage_weights": weights,
                "interaction": interaction,
                "l2": l2,
            }


def _load_cache(store):
    cache = store.root / "input-cache.json"
    path = store.root / "input-cache.parquet"
    if cache.exists():
        doc = c.sealed(c.read(cache), "cache_sha")
        c.require(
            doc["projection_sha"] == c.file_sha(path)
            and doc["sources"][str(Path(__file__).resolve())] == c.file_sha(__file__),
            "HURDLE_100_CACHE",
        )
        return pd.read_parquet(path), doc
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            prior.__file__,
            replay.__file__,
            training.__file__,
            window.__file__,
        )
    }
    archive, morning, recipe, design, old, known, installed, receipts = prior._source(
        pins
    )
    _, _, last = replay._locks(pins)
    early = prior.baseline.risk.reference._read(
        replay.OUT / "report.json", "report_sha", pins
    )
    older_path = replay.OUT / "historical-predictions.parquet"
    older = prior.baseline.risk.reference._parquet(
        older_path, early["predictions"][older_path.name], pins
    )
    earlier = pd.concat(
        [older, last.loc[last.cohort.eq("2023")], known], ignore_index=True
    )
    archive, _ = prior._prepare(archive)
    morning, _ = prior._prepare(morning)
    target = pd.concat(
        [
            archive.loc[archive.race_date.ge("2016-01-01")].assign(
                cohort=lambda x: x.race_date.str[:4]
            ),
            morning.assign(cohort="morning"),
        ],
        ignore_index=True,
    )
    needed = {f for v in BLOCKS.values() for f in v} | {
        "open_race",
        "jump_starts",
        "field_size",
    }
    anchor = target.race_date.map(prior._anchor)
    baseline = np.empty((len(target), len(HEADS)))
    checks, models = {}, {}
    for cutoff in ANCHORS:
        ids = anchor.eq(cutoff)
        rows = target.loc[ids]
        if cutoff.year >= 2021:
            store_rows = rows[KEYS].merge(
                earlier[[*KEYS, *(f"{BASE}_{h}" for h in HEADS)]],
                on=KEYS,
                how="left",
                validate="one_to_one",
            )
            p = replay._array(store_rows, BASE)
            c.require(np.isfinite(p).all(), "HURDLE_100_PINNED_BASE_ROWS")
        else:
            fold = window._fold(archive, cutoff, None)
            fit = archive.loc[
                archive.race_date.between(fold["fit_first"], fold["fit_last"])
            ]
            tune = archive.loc[
                archive.race_date.between(
                    fold["calibration_first"], fold["calibration_last"]
                )
            ]
            model, spec = training._model(fit, tune, recipe, design["fixed_features"])
            p = training._probabilities(model, rows, spec)
            models[str(cutoff)] = prior._persist_fit(
                store, "original_base", cutoff, model, spec
            )
            checks[str(cutoff)] = fold
        baseline[ids] = p
    odds_proof, _ = prior._prepare(
        morning.assign(**prior.baseline.deployed.PRICE_MUTATION)
    )
    pd.testing.assert_frame_equal(
        morning[list(sorted(needed))],
        odds_proof[list(sorted(needed))],
        check_exact=True,
    )
    c.require(
        not any("odds" in name for name in needed)
        and not needed.intersection(KEYS + LABELS),
        "HURDLE_100_INPUT_CONTRACT",
    )
    tape = target[[*KEYS, *LABELS, "cohort", "finish_order", *sorted(needed)]].assign(
        **{f"{BASE}_{name}": baseline[:, i] for i, name in enumerate(HEADS)}
    )
    output = store.write_parquet("input-cache.parquet", tape)
    receipt = c.seal(
        {
            "sources": pins,
            "control_sha": old["report_sha"],
            "projection_sha": c.file_sha(output),
            "fixed_fixture_folds": checks,
            "fixed_fixture_models": models,
            "morning_receipts": receipts,
            "same_day_odds_columns_mutation_invariant": True,
            "production_control_cohorts": sorted(installed.cohort.unique().tolist()),
        },
        "cache_sha",
    )
    store.write_json("input-cache.json", receipt)
    return tape, receipt


def _groups(rows):
    sizes = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    return sizes, starts


def _design(rows, specification):
    features = rows[list(specification["columns"])].to_numpy(float, na_value=np.nan)
    sizes, starts = _groups(rows)
    observed = np.isfinite(features)
    total = np.add.reduceat(np.where(observed, features, 0), starts, axis=0)
    count = np.add.reduceat(observed.astype(float), starts, axis=0)
    mean = total / count.clip(min=1)
    matrix = np.where(observed, features - np.repeat(mean, sizes, axis=0), 0)
    style = specification["interaction"]
    if style == "curve":
        squares = np.sign(matrix) * np.sqrt(np.abs(matrix))
        matrix = np.column_stack((matrix, squares))
    elif style == "uncertainty":
        spread = np.sqrt(
            np.add.reduceat(matrix * matrix, starts, axis=0) / sizes[:, None]
        )
        matrix = np.column_stack((matrix, matrix * np.repeat(spread, sizes, axis=0)))
    elif style == "class":
        open_race = rows.open_race.fillna(0).to_numpy(float)
        matrix = np.column_stack((matrix, matrix * open_race[:, None]))
    elif style == "debut":
        new = rows.jump_starts.fillna(0).lt(2).to_numpy(float)
        matrix = np.column_stack((matrix, matrix * new[:, None]))
    return matrix


def _fit(rows, features, parent, scenario):
    _, sizes, starts, stages = training.ranking._stage_layout(rows)
    offset = np.log(parent[:, 0].clip(1e-15))
    scale = np.sqrt(np.mean(features * features, axis=0)).clip(min=1e-7)
    design = (features / scale).clip(-5, 5)
    weights = np.asarray(scenario["stage_weights"], dtype=float)
    positions = np.repeat(sizes, sizes)
    by_head = np.broadcast_to(weights[:, None], (3, len(offset))).copy()
    if scenario["profile"] == "payout_depth":
        by_head[1, positions <= 7] *= 1.2
        by_head[2, positions <= 7] *= 0.35
    by_head /= by_head.sum(axis=0)
    penalty = scenario["l2"]

    def loss(beta):
        score = offset + design @ beta
        gradient = np.zeros(len(offset))
        value = 0.0
        for (risk, won), w in zip(stages, by_head, strict=True):
            p = training.ranking._stage_prob(score, risk, sizes, starts)
            value -= w[won] @ np.log(p[won].clip(1e-15))
            gradient += w * (p - won)
        n = len(sizes)
        return value / n + 0.5 * penalty * (
            beta @ beta
        ), design.T @ gradient / n + penalty * beta

    fitted = minimize(
        loss,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 50, "ftol": 1e-12},
    )
    c.require(fitted.success and np.isfinite(fitted.x).all(), "HURDLE_100_FIT")
    return fitted.x, scale


def _predict(rows, features, parent, beta, scale):
    scores = np.log(parent[:, 0].clip(1e-15)) + (features / scale).clip(-5, 5) @ beta
    sizes, starts = _groups(rows)
    alternative = training.v7._marginals(scores, sizes, [1, 1, 1])
    c.require(
        np.allclose(
            np.add.reduceat(alternative, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0
        )
        and (np.diff(alternative, axis=1) >= -1e-12).all(),
        "HURDLE_100_COHERENCE",
    )
    return alternative


def _experiment(tape, parent, scenario):
    features = _design(tape, scenario)
    folds, values = {}, parent.copy()
    year = tape.race_date.str[:4].astype(int)
    anchors = tape.race_date.map(prior._anchor)
    for anchor in ANCHORS:
        if anchor.year <= 2016:
            continue
        end = (anchor - pd.Timedelta(days=8)).isoformat()
        train = (
            tape.race_date.ge(f"{anchor.year - scenario['years']}-01-01")
            & tape.race_date.le(end)
            & tape.cohort.ne("morning")
        )
        target = anchors.eq(anchor)
        c.require(
            train.any()
            and target.any()
            and (year[train] <= anchor.year).all()
            and tape.race_date[train].max() < tape.race_date[target].min(),
            "HURDLE_100_WALK_FORWARD",
        )
        beta, scale = _fit(tape.loc[train], features[train], parent[train], scenario)
        values[target] = _predict(
            tape.loc[target], features[target], parent[target], beta, scale
        )
        folds[str(anchor)] = {
            "fit_first": tape.race_date[train].min(),
            "fit_through": tape.race_date[train].max(),
            "races": int(tape.race_id[train].nunique()),
            "coefficient": beta.tolist(),
            "scale": scale.tolist(),
        }
    return values, folds


def _panels(tape):
    cohort = tape.cohort
    groups = {
        "2019-20": ("2019", "2020"),
        "2021-22": ("2021", "2022"),
        **{k: (k,) for k in (*map(str, range(2023, 2027)), "morning")},
    }
    return {
        label: (mask, tape.loc[mask])
        for label, selection in groups.items()
        if (mask := cohort.isin(selection)).any()
    }


def _scores(panels, candidate, parent):
    scores = {}
    for key, (mask, rows) in panels.items():
        scores[key] = replay._score(rows, candidate[mask], parent[mask])
    return scores


def _rank(values):
    return max(
        v["delta"] / v["reference"]
        for k in ("2024", "2025")
        for v in values[k]["metrics"].values()
    )


def _resume(store, number, previous, registered, tape, base, forecasts):
    folder = store.root / f"round-{number:03d}"
    path = folder / "report.json"
    if not path.is_file():
        return None
    current = c.sealed(c.read(path), "report_sha")
    c.require(
        current["previous_report_sha"] == previous
        and current["registration_sha"] == registered
        and current["reference"] == base
        and current["round"] == number,
        "HURDLE_100_RESUME_CHAIN",
    )
    applied = forecasts
    if current["next_reference"] != base:
        model = folder / "adopted-probabilities.parquet"
        c.require(
            current["adopted_prediction_sha"] == c.file_sha(model),
            "HURDLE_100_ADOPTED_BYTES",
        )
        saved = pd.read_parquet(model)
        prior.baseline._align(tape, saved)
        applied = replay._array(saved, current["next_reference"])
    return current, applied, path


@threadpool_limits.wrap(limits=1)
def run(output, end_round):
    store = ArtifactStore(output.resolve())
    tape, cache = _load_cache(store)
    scenarios = tuple(designs())
    c.require(
        len(scenarios) == 100
        and 1 <= end_round <= 100
        and len(set(map(c.digest, scenarios))) == 100,
        "HURDLE_100_DESIGN_COUNT",
    )
    panels = _panels(tape)
    c.require(tuple(panels) == EVAL_PERIODS, "HURDLE_100_EVALUATION_COVERAGE")
    registered = c.seal(
        {
            "cache_sha": cache["cache_sha"],
            "control": BASE,
            "hypotheses": scenarios,
            "blend_weights": BLENDS,
            "verified_result_lag_days": 8,
            "development_and_rolling_confirmation": [
                p for p in EVAL_PERIODS if p not in HOLDOUTS
            ],
            "hypothesis_selection_excluded_periods": HOLDOUTS,
            "morning_snapshot_reused": True,
            "same_day_jra_odds_used": False,
            "selection": "Rank on 2024/25 only; each development and rolling confirmation period must improve all three versus its round's experimental foundation.",
            "earlier_holdout": "2019/20 and saved morning are scored only once, after the final candidate is sealed.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    original = replay._array(tape, BASE)
    current = original
    working_panels = {k: v for k, v in panels.items() if k not in HOLDOUTS}
    base, previous, chunks, chain = BASE, registered["registration_sha"], [], []
    for number, design in enumerate(scenarios[:end_round], 1):
        if resume := _resume(
            store, number, previous, registered["registration_sha"], tape, base, current
        ):
            report, current, path = resume
        else:
            forecast, fits = _experiment(tape, current, design)
            probabilities = {
                f"round_{number:03d}_mix_{int(weight * 100)}": current
                + weight * (forecast - current)
                for weight in BLENDS
            }
            evaluations = {
                name: _scores(working_panels, p, current)
                for name, p in probabilities.items()
            }
            chosen = sorted(evaluations, key=lambda n: (_rank(evaluations[n]), n))
            eligible = [
                n
                for n in chosen
                if all(v["all_three_improved"] for v in evaluations[n].values())
            ]
            next_base = eligible[0] if eligible else base
            folder = f"round-{number:03d}"
            artifact = None
            if eligible:
                current = probabilities[next_base]
                path = store.write_parquet(
                    f"{folder}/adopted-probabilities.parquet",
                    replay._pack(tape, {next_base: current}),
                )
                artifact = c.file_sha(path)
            report = c.seal(
                {
                    "registration_sha": registered["registration_sha"],
                    "previous_report_sha": previous,
                    "round": number,
                    "reference": base,
                    "proposal": design,
                    "fits": fits,
                    "evaluations": evaluations,
                    "ordered": chosen,
                    "qualified": eligible,
                    "next_reference": next_base,
                    "adopted_prediction_sha": artifact,
                },
                "report_sha",
            )
            path = store.write_json(f"{folder}/report.json", report)
            print(
                number,
                design["block"],
                design["profile"],
                "->",
                next_base,
                "gates",
                eligible,
                flush=True,
            )
        if report["next_reference"] != base:
            chain.append(
                {"before": base, "after": report["next_reference"], "round": number}
            )
        base, previous = report["next_reference"], report["report_sha"]
        chunks.append(
            {
                "path": str(path.relative_to(store.root)),
                "sha256": c.file_sha(path),
                "report_sha": previous,
            }
        )
    if end_round == 100:
        locked = c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "last_round_report_sha": previous,
                "final_training_reference": base,
                "adoption_chain": chain,
                "candidate_locked_before_holdout_scoring": True,
            },
            "lock_sha",
        )
        store.write_json("final-chain-lock.json", locked)
        confirmation = _scores(
            {k: v for k, v in panels.items() if k in HOLDOUTS}, current, original
        )
        return store.write_json(
            "report.json",
            c.seal(
                {
                    "registration_sha": registered["registration_sha"],
                    "completed_rounds": 100,
                    "trained_prediction_variants": 200,
                    "semiannual_fits": sum(
                        len(c.read(store.root / x["path"])["fits"]) for x in chunks
                    ),
                    "rounds": chunks,
                    "experimental_adoption_chain": chain,
                    "final_experimental_reference": base,
                    "final_chain_lock_sha": locked["lock_sha"],
                    "locked_confirmation_vs_adopted": confirmation,
                    "confirmed_for_training_adoption": bool(chain)
                    and all(x["all_three_improved"] for x in confirmation.values()),
                    "production_activation_performed": False,
                },
                "report_sha",
            ),
        )
    return store.root / chunks[-1]["path"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--end-round", type=int, default=100)
    args = parser.parse_args()
    print(run(args.output, args.end_round), flush=True)
