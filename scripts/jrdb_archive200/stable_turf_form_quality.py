"""Test additional pre-race JRDB form and support features against deployed turf probabilities."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_turf_training_weights as fit

ensemble, c, common, lite = fit.ensemble, fit.c, fit.common, fit.lite
a, rank, refine, metrics = fit.a, fit.rank, fit.refine, fit.METRICS
ANCHOR = fit.ANCHOR
BANDS = fit.BANDS
PANELS = (
    "coverage",
    "progression",
    "profile_conflict",
    "workout_support",
    "pace_shift",
    "combined",
)
GATES = ("all_turf", *BANDS, "mixed_history", "partial_workouts")


def _features(rows):
    race = rows.race_id
    history = rows.previous_days_ago.notna()
    starts = rows.form_surface_starts.astype(float)
    duration = np.log1p(rows.previous_days_ago.astype(float).clip(lower=0))
    gap = rows.form_last_distance_gap.astype(float) / 1000
    surface = rows.form_last_same_surface.astype(float)
    workout = rows.cyb_workout_index.astype(float)
    clock = rows.form_time_gap_km_mean3.astype(float)
    recent = rows.form_time_gap_km_last.astype(float)
    early = rows.form_early_pos_frac_mean3.astype(float)
    recent_early = rows.form_early_pos_frac_last.astype(float)
    late = rows.form_last3f_frac_mean3.astype(float)
    recent_late = rows.form_last3f_frac_last.astype(float)
    finish = rows.form_finish_frac_mean3.astype(float)
    recent_finish = rows.form_finish_frac_last.astype(float)
    reliability = starts / (starts + 3)
    coverage = history.groupby(race).transform("mean")
    early_coverage = early.notna().groupby(race).transform("mean")
    workout_coverage = workout.notna().groupby(race).transform("mean")
    prior_confidence = reliability * np.exp(-gap.clip(lower=0))
    dispersion = rows.relative_idm_spread.astype(float)

    def percentile(value):
        return value.groupby(race, sort=False).rank(pct=True)

    strength = rows.relative_idm_rank.astype(float)
    ground_speed = percentile(-clock)
    ending = percentile(-late)
    track_record = percentile(-finish)
    workout_rank = percentile(workout)
    pace_expected = rows.early_fast_share.astype(float)
    assist = {
        "coverage": {
            "quality_career_coverage": coverage,
            "quality_early_coverage": early_coverage,
            "quality_prior_distance_confidence": prior_confidence,
            "quality_idm_when_limited": strength * (1 - coverage),
            "quality_clock_with_support": clock * reliability,
            "quality_track_finish_with_support": track_record * reliability,
            "quality_surface_switch_distance": (1 - surface) * gap,
        },
        "progression": {
            "quality_form_clock_delta": recent - clock,
            "quality_form_finish_delta": recent_finish - finish,
            "quality_form_late_delta": recent_late - late,
            "quality_clock_change_by_rest": (recent - clock) / (1 + duration),
            "quality_finish_disagreement_by_trip": (recent_finish - finish) * gap,
            "quality_clock_relative_to_typical_distance": (recent - clock)
            * prior_confidence,
        },
        "profile_conflict": {
            "quality_idm_minus_pace_clock": strength - ground_speed,
            "quality_idm_minus_track_finish": strength - track_record,
            "quality_clock_minus_ending": ground_speed - ending,
            "quality_clock_finish_agreement": ground_speed * track_record,
            "quality_idm_clock_conflict_relative_spread": (
                strength - ground_speed
            ).abs()
            * dispersion,
            "quality_new_course_rank_conflict": (strength - track_record) * gap,
        },
        "workout_support": {
            "quality_workout_coverage": workout_coverage,
            "quality_workout_clock_disagreement": workout_rank - ground_speed,
            "quality_workout_idm_disagreement": workout_rank - strength,
            "quality_fitness_rank_after_layoff": workout_rank * duration,
            "quality_workout_when_unknown": workout_rank * (1 - coverage),
            "quality_race_workout_disagreement_by_rest": (workout_rank - ground_speed)
            * duration,
        },
        "pace_shift": {
            "quality_early_change": recent_early - early,
            "quality_late_change_with_pace": (recent_late - late) * pace_expected,
            "quality_early_change_with_pace": (recent_early - early) * pace_expected,
            "quality_early_position_clock_conflict": (
                percentile(-early) - ground_speed
            ),
            "quality_late_finish_conflict_with_pace": (ending - track_record)
            * pace_expected,
            "quality_early_change_by_draw": (recent_early - early)
            * (rows.horse_number - 1)
            / (rows.field_size - 1),
        },
    }
    features = {k: list(v) for k, v in assist.items()}
    features["combined"] = [name for values in features.values() for name in values]
    return rows.assign(
        **{name: value for panel in assist.values() for name, value in panel.items()}
    ), features


def _plans():
    specifications = {
        f"{panel}-{stage}": {
            "name": f"{panel}-{stage}",
            "panel": panel,
            "stage": None if stage == "place" else "top2",
        }
        for panel, stage in product(PANELS, ("place", "top2"))
    }
    trials = [
        {
            "model": key,
            "family": spec["panel"],
            "gate": gate,
            "trees": trees,
            "weight": w,
        }
        for (key, spec), gate, trees, w in product(
            specifications.items(), GATES, (35, 50, 70), (0.25, 0.50, 0.75, 1.0)
        )
    ]
    return specifications, [{**t, "id": common.digest(t)} for t in trials]


def _gate(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    gates = lite._masks(rows, sizes)
    history = rows.quality_career_coverage.to_numpy(dtype=float)[starts]
    workout = rows.quality_workout_coverage.to_numpy(dtype=float)[starts]
    gates["mixed_history"] = (history >= 0.25) & (history <= 0.85)
    gates["partial_workouts"] = (workout >= 0.25) & (workout <= 0.85)
    return gates


def _score(rows, forecasts, specialists, trials, *, stamp, store):
    labels = refine.prev._fast_layout(rows)
    sizes = labels[0]
    gate = _gate(rows, sizes)
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    baseline, active = forecasts["production"], forecasts[ANCHOR]
    anchor = ensemble._metrics(active, labels)
    totals = a._summarize(anchor)
    board = []
    for t in trials:
        field = gate[t["gate"]]
        mask = np.repeat(field, sizes)
        raw = specialists[t["model"]][t["trees"]]
        candidate = 0.60 * baseline[mask] + 0.40 * raw[mask]
        values = active.copy()
        values[mask] += t["weight"] * (candidate - active[mask])
        ensemble._probability_contract(values, sizes)
        errors = ensemble._metrics(values, labels)
        scores = a._summarize(errors)
        record = {
            **t,
            "applied_races": int(field.sum()),
            "applied_days": len(set(days[field])),
            "delta": {m: scores[m] - totals[m] for m in metrics},
            "metrics": scores,
            "prediction_sha": c._hash(values),
        }
        if stamp != "2024":
            record["paired_day95"] = ensemble._day_interval(errors, anchor, days)
        if stamp in ("2026", "saved_morning"):
            path = store.write_parquet(
                f"{stamp}/predictions/{t['id']}.parquet",
                rows[c.KEYS].assign(
                    **dict(zip(rank.PREDICTIONS, values.T, strict=True))
                ),
            )
            record["file_sha"] = common.file_sha(path)
        board.append(record)
    return {"races": len(sizes), "baseline": totals, "trials": board}


def _select(board, trials):
    candidates = {t["id"]: t for t in trials}
    eligible = [
        t
        for t in board["trials"]
        if t["applied_races"] >= 100 and t["applied_days"] >= 20
    ]
    picks = {
        key: min(
            (t for t in eligible if t["family"] == key),
            key=lambda t: (
                max(t["delta"][m] / board["baseline"][m] for m in metrics),
                t["id"],
            ),
        )["id"]
        for key in PANELS
    }
    for key in metrics:
        picks[key] = min(eligible, key=lambda t: (t["delta"][key], t["id"]))["id"]
    return common.seal(
        {
            "by_family_or_metric": picks,
            "candidates": [candidates[k] for k in dict.fromkeys(picks.values())],
        },
        "selection_sha",
    )


def _rounds(trials):
    return {
        key: {t["trees"] for t in trials if t["model"] == key}
        for key in sorted({t["model"] for t in trials})
    }


def _project(rows, path, checkpoints):
    return fit._project(
        rows,
        common.read(path / "inputs.json"),
        lgb.Booster(model_file=str(path / "model.txt")),
        checkpoints,
    )


def run(output):
    store = ArtifactStore(output.resolve())
    axes, native, release_path, base, refs, snapshots, selection, prior = (
        ensemble._load_history()
    )
    active = serving.surface_activation(ensemble.ROOT, now=datetime.now(UTC))
    active_path = serving.turf_release_path(ensemble.ROOT)
    turf = c._sealed(active_path, "release_sha")
    c.REQUIRE(
        active
        and active["turf_release_sha"] == turf["release_sha"]
        and turf["base_release_sha"] == base["release_sha"]
        and turf["recipe"] == ANCHOR
        and turf["weight"] == 0.40,
        "TURF_QUALITY_ANCHOR_CHANGED",
    )
    original = next(t for t in selection["candidates"] if t["id"] == ANCHOR)
    enriched, groups = _features(axes)
    designs, universe = _plans()
    for p in (
        Path(__file__),
        Path(fit.__file__),
        active_path,
        serving.surface_activation_path(ensemble.ROOT),
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(p)] = common.file_sha(p)
    registration = common.seal(
        {
            "active_release_sha": active["release_sha"],
            "anchor": ANCHOR,
            "source_pins": refs,
            "additional_features": groups,
            "designs": designs,
            "trials": universe,
            "validation": "Choose in 2024 only. Replay the same whole-race cohorts in 2025, 2026 and saved morning. Train through Y−2 only.",
            "input": "Existing JRDB past form, race card and workout fields before the morning cutoff. No same-race JRA market.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    years = axes.race_date.str[:4].astype(int)
    board, trials = {}, universe
    for year in (2024, 2025, 2026):
        train = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        test = axes.loc[years.eq(year)].reset_index(drop=True)
        sizes = refine.prev._fast_layout(test)[0]
        baseline, scores = snapshots[year]
        forecasts = ensemble._trained(
            year,
            train,
            test,
            native,
            [original],
            baseline,
            scores,
            sizes,
            lite._masks(test, sizes),
            1,
            prior,
        )
        del train, test
        train = enriched.loc[
            years.between(2016, year - 2) & enriched.track_code.eq(1)
        ].reset_index(drop=True)
        rows, projected = fit._slice(
            enriched.loc[years.eq(year)].reset_index(drop=True), forecasts
        )
        specialist, training = {}, {}
        for key, trees in _rounds(trials).items():
            recipe = designs[key]
            spec = {**native, "numeric": native["numeric"] + groups[recipe["panel"]]}
            specialist[key], training[key] = fit._fit(
                train,
                rows,
                spec,
                recipe,
                year,
                trees,
                store.root / "2026/models" if year == 2026 else None,
            )
            print(year, key, flush=True)
        stamp = str(year)
        result = _score(rows, projected, specialist, trials, stamp=stamp, store=store)
        result["training"] = training
        store.write_json(f"{stamp}/results.json", result)
        board[stamp] = result
        if year == 2024:
            frozen = _select(result, universe)
            store.write_json("selection.json", frozen)
            trials = frozen["candidates"]

    rows, forecasts, evidence = ensemble._morning(release_path, [original], prior)
    rows, projected = fit._slice(rows, forecasts)
    rows, _ = _features(rows)
    specialist = {
        key: _project(rows, store.root / "2026/models" / key, trees)
        for key, trees in _rounds(trials).items()
    }
    saved = _score(
        rows, projected, specialist, trials, stamp="saved_morning", store=store
    )
    store.write_json("saved_morning/results.json", saved)
    comparisons = (board["2025"], board["2026"], saved)
    passed = set.intersection(
        *[
            {t["id"] for t in p["trials"] if max(t["delta"].values()) < 0}
            for p in comparisons
        ]
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": frozen["selection_sha"],
                "attempts": len(universe),
                "fit_designs": len(designs),
                "frozen": len(trials),
                "distinct_development_forecasts": len(
                    {r["prediction_sha"] for r in board["2024"]["trials"]}
                ),
                "replays": {year: board[year] for year in ("2025", "2026")},
                "saved_morning": saved,
                "morning_evidence": evidence,
                "all_three_in_every_cohort": sorted(passed),
                "fresh_future_holdout": False,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--output", type=Path, required=True)
    print(run(cmd.parse_args().output), flush=True)
