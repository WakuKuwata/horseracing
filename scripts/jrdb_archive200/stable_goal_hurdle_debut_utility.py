"""Learn a hurdle-debut-only score increment on pre-anchor forward predictions."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_transfer as prior
from . import stable_hurdle_hundred_rounds as forward


c, study, training, deploy = prior.c, prior.study, prior.training, prior.deploy
KEYS, CONTROL = prior.KEYS, prior.CONTROL
OUT = study.OUT.with_name("stable-goal-hurdle-debut-utility-20261205-v1")
CANDIDATE = "known_debutant_flat_utility"
WARMUP_FIRST = "2017-01-01"
RESULT_EMBARGO_DAYS = 8
PENALTY = 0.32
LIKELIHOOD = {
    "stage_weights": (1.0, 1.0, 1.0),
    "profile": "first_obstacle_start_only",
    "l2": PENALTY,
}


def _warmup(archive, events, pins):
    source = prior._read(forward.OUT / "input-cache.json", "cache_sha", pins)
    registration = prior._read(
        forward.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        registration["cache_sha"] == source["cache_sha"]
        and registration["verified_result_lag_days"] == RESULT_EMBARGO_DAYS
        and source["same_day_odds_columns_mutation_invariant"],
        "HURDLE_DEBUT_WARMUP_CONTRACT",
    )
    probabilities = [f"{CONTROL}_{h}" for h in prior.HEADS]
    saved = prior._table(
        forward.OUT / "input-cache.parquet",
        source["projection_sha"],
        pins,
        [*KEYS, "cohort", *probabilities],
    )
    eligible = saved.loc[saved.cohort.ne("morning") & saved.race_date.ge(WARMUP_FIRST)]
    rows = archive.merge(
        eligible[[*KEYS, *probabilities]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    c.require(
        len(rows) == len(eligible)
        and not rows.duplicated(KEYS).any()
        and rows.race_date.is_monotonic_increasing,
        "HURDLE_DEBUT_WARMUP_ROSTER",
    )
    return prior._project(rows, events), source["cache_sha"]


def _design(rows):
    known_debut = rows.jump_starts.eq(0).fillna(False).to_numpy(bool)
    evidence = rows.flat_transfer_turf_support.gt(
        0
    ) | rows.flat_transfer_dirt_support.gt(0)
    eligible = known_debut & evidence.to_numpy(bool)
    change = rows[list(prior.FEATURES)].to_numpy(float) * eligible[:, None]
    field = rows.race_id.isin(set(rows.loc[eligible, "race_id"])).to_numpy(bool)
    c.require(
        np.isfinite(change).all()
        and not np.any(change[~eligible])
        and (field >= eligible).all(),
        "HURDLE_DEBUT_UNSCOPED_UTILITY",
    )
    return change, eligible, field


def _adjust(rows, incumbent, design, field, coefficients, scale):
    prediction = incumbent.copy()
    if field.any():
        supported = rows.loc[field]
        base = incumbent[field]
        control_pl = forward._predict(
            supported,
            design[field],
            base,
            np.zeros_like(coefficients),
            scale,
        )
        np.testing.assert_allclose(control_pl, base, atol=1e-12, rtol=0)
        prediction[field] = forward._predict(
            supported, design[field], base, coefficients, scale
        )
    np.testing.assert_array_equal(prediction[~field], incumbent[~field])
    return prediction


def _train_forecast(warm, rows, incumbent):
    design, _, tune_field = _design(warm)
    target, eligible, changing = _design(rows)
    event = rows.race_date.map(study.prior._anchor)
    base_oof = prior.replay.old._array(warm, CONTROL)
    candidate = incumbent.copy()
    weights = {}
    for anchor in sorted(event.unique()):
        end = (anchor - timedelta(days=RESULT_EMBARGO_DAYS)).isoformat()
        train = warm.race_date.le(end).to_numpy(bool) & tune_field
        apply = event.eq(anchor).to_numpy(bool)
        fit = warm.loc[train]
        c.require(
            not fit.empty and fit.race_date.max() < rows.loc[apply, "race_date"].min(),
            "HURDLE_DEBUT_TRAINING_CUTOFF",
        )
        beta, scale = forward._fit(fit, design[train], base_oof[train], LIKELIHOOD)
        candidate[apply] = _adjust(
            rows.loc[apply],
            incumbent[apply],
            target[apply],
            changing[apply],
            beta,
            scale,
        )
        repriced = rows.loc[apply].assign(**deploy.PRICE_MUTATION)
        price_design, price_runners, price_fields = _design(repriced)
        np.testing.assert_array_equal(price_runners, eligible[apply])
        np.testing.assert_array_equal(
            candidate[apply],
            _adjust(
                repriced, incumbent[apply], price_design, price_fields, beta, scale
            ),
        )
        weights[str(anchor)] = {
            "train_start": fit.race_date.min(),
            "train_through": fit.race_date.max(),
            "train_races": int(fit.race_id.nunique()),
            "coefficient": beta.tolist(),
            "scale": scale.tolist(),
            "eligible_evaluation_races": int(
                rows.loc[apply & changing, "race_id"].nunique()
            ),
            "eligible_evaluation_runners": int((apply & eligible).sum()),
        }
        print(
            CANDIDATE,
            anchor,
            weights[str(anchor)]["eligible_evaluation_races"],
            flush=True,
        )
    np.testing.assert_array_equal(candidate[~changing], incumbent[~changing])
    return candidate, weights, changing


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (prior, forward, study, training, deploy)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    archive, rows, reference, origin, morning_ids, recipe, source, events = prior._load(
        pins
    )
    warm, source_warmup = _warmup(archive, events, pins)
    saved = rows.race_id.isin(morning_ids)
    actual_rows = rows.loc[saved].reset_index(drop=True)
    projected_morning, cards, available = prior._saved_input(
        actual_rows, events, source, pins
    )
    projected = prior._project(rows, events)
    study.prior.baseline._align(projected.loc[saved], projected_morning)
    feature = list(prior.FEATURES)
    projected.loc[saved, feature] = projected_morning[feature].to_numpy()
    _, _, affected = _design(projected)
    year = rows.race_date.str[:4]
    panels = {
        "all_366_reused": rows.race_date.notna(),
        **{y: year.eq(y) for y in ("2023", "2024", "2025", "2026")},
        "eligible_debutant_fields_reused": affected,
        "other_fields_reused": ~affected,
        "saved_morning_reused": saved,
    }
    plan = c.seal(
        {
            "hypothesis": "Adjust first-time hurdle entrants on flat surface, destination course, pace endurance and flat completion evidence only. Preserve the base model when no entrant qualifies.",
            "data": pins.copy(),
            "warmup_cache_sha": source_warmup,
            "warmup_start": WARMUP_FIRST,
            "strict_cutoff_days": RESULT_EMBARGO_DAYS,
            "adopted_base": recipe["adopted_witness_sha"],
            "eligibility": "Verified jump_starts equals zero and observed JRDB flat-course evidence",
            "covariates": list(prior.FEATURES),
            "training_rule": LIKELIHOOD,
            "reused_panel_race_ids": {
                key: sorted(set(rows.race_id[mask])) for key, mask in panels.items()
            },
            "independent_final_race_ids": [],
            "same_day_odds_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    incumbent = prior.replay.old._array(reference, CONTROL)
    candidate, fits, did_change = _train_forecast(warm, projected, incumbent)
    np.testing.assert_array_equal(did_change, affected)
    raw = {CONTROL: incumbent, CANDIDATE: candidate}
    scoring = {
        key: study._score(rows.loc[mask], candidate[mask], incumbent[mask])
        for key, mask in panels.items()
        if mask.any()
    }
    model_path = store.write_json("coefficients.json", fits)
    raw_path = store.write_parquet("raw-predictions.parquet", study._frame(rows, raw))
    replayed, release_sha = prior._correct(
        {CONTROL: incumbent[saved], prior.CANDIDATE: candidate[saved]},
        actual_rows,
        cards,
        origin,
        pins,
    )
    corrected = {
        name.replace(prior.CANDIDATE, CANDIDATE): value
        for name, value in replayed.items()
    }
    unchanged = ~affected[saved]
    np.testing.assert_array_equal(
        corrected[f"{CONTROL}_v7"][unchanged], corrected[f"{CANDIDATE}_v7"][unchanged]
    )
    comparison = {
        name: study._score(actual_rows, corrected[f"{CANDIDATE}_v7"], corrected[name])
        for name in (f"{CONTROL}_v7", "production_v7")
    }
    morning_path = store.write_parquet(
        "saved-morning-predictions.parquet",
        study._frame(
            actual_rows, {**{n: p[saved] for n, p in raw.items()}, **corrected}
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fixed_hypotheses_tested": 1,
                "actual_half_year_likelihood_refits": len(fits),
                "tracked_fits": fits,
                "raw": scoring,
                "noneligible_fields_bitwise_before_correction": True,
                "saved_morning": {
                    "release_sha": release_sha,
                    "installed_v7_exactly_reproduced": True,
                    "noneligible_fields_bitwise_after_correction": True,
                    "source_receipts": available,
                    "comparisons": comparison,
                },
                "same_day_odds_mutation_bitwise": True,
                "independent_final_races": 0,
                "disposition": "No new final evidence; improvements must be independently verified before adoption",
                "deployment_changed": False,
                "source_hashes": pins,
                "files": {
                    p.name: c.file_sha(p) for p in (model_path, raw_path, morning_path)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
