"""Refit both flat foundations with a JRDB reference prior conditioned on form coverage."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_inputs as inputs
from . import stable_goal_availability_train as training

flat, c, parent = training.flat, training.c, training.parent
KEYS, HEADS, LABELS = training.KEYS, training.HEADS, training.LABELS
ARMS = ("fixed_ref65", "form_conditioned_ref")
OUT = inputs.OUT.with_name("stable-goal-flat-form-conditioned-reference-20261204-v2")
SLOPE, BASE, SATURATE = 0.35, 0.65, 8
FIXED_OFFSET = flat.refinement._offset
FORM_FIELDS = (
    "form_surface_starts",
    "form_time_gap_km_mean3",
    "form_last3f_frac_mean3",
)


def _coverage(rows):
    n = rows.form_surface_starts.to_numpy(float, na_value=np.nan)
    observed = rows[list(FORM_FIELDS[1:])].notna().to_numpy().mean(axis=1)
    runner = np.log1p(np.nan_to_num(n, nan=0).clip(0, SATURATE)) / np.log1p(SATURATE)
    runner *= (1 + observed) / 2
    return pd.Series(runner, index=rows.index).groupby(rows.race_id, sort=False)


def _offset(rows, center):
    support = _coverage(rows).transform("mean")
    multiplier = BASE + SLOPE * (center - support.to_numpy(float))
    c.require(
        np.isfinite(multiplier).all()
        and (multiplier >= BASE - SLOPE - 1e-12).all()
        and (multiplier <= BASE + SLOPE + 1e-12).all(),
        "GOAL_REFERENCE_INVALID_MULTIPLIER",
    )
    return FIXED_OFFSET(rows) * multiplier / BASE


def _fit_with_offset(pool, bounds, config, contract, pins):
    stamp = bounds["anchor"]
    learn, _ = parent.train._split(pool, "flat", bounds, config, pool.race_date.max())
    center = float(_coverage(learn).mean().mean())
    with patch.object(
        flat.refinement, "_offset", side_effect=lambda rows: _offset(rows, center)
    ):
        fits, lineage = training._fit(
            pool, bounds, contract, config, date.fromisoformat(stamp), pins
        )
    return fits, center, lineage


def _pred(rows, surface, models, center=None):
    if center is None:
        return training._predict(rows, models, surface)
    with patch.object(
        flat.refinement, "_offset", side_effect=lambda card: _offset(card, center)
    ):
        return training._predict(rows, models, surface)


def _register(store, source, control, v4, pins):
    reg = c.seal(
        {
            "hypothesis": (
                "The JRDB KYI reference win prior is a stronger useful anchor when the "
                "declared field has little observed history on today's surface. The "
                "training-fold average of the prior remains 0.65 across fields."
            ),
            "arms": list(ARMS),
            "source": source["inputs_sha"],
            "v4_archive_witness_fields": int(v4.race_id.nunique()),
            "target_input_sources": "Same signed availability archive-full and repaired authentic mornings. No simulated availability input.",
            "rule": {
                "current_offset": BASE,
                "increment": SLOPE,
                "saturated_at_same_surface_starts": SATURATE,
                "structure": "mean of each runner's log-scaled same-surface experience times half-to-full verified past-clock coverage; field weight is 0.65 + 0.35*(training average coverage - current coverage); average is race weighted.",
                "fields": list(FORM_FIELDS),
            },
            "folds": control["training"]["folds"],
            "dirt_recipe": "Both existing LightGBM ordinal recipes and fixed 50/50 mix.",
            "turf_recipe": "Existing raw small-leaves foundation; separate best available v4 benchmark.",
            "cohort_eligibility": "No evaluation date is asserted unused. Authentic mornings are consistency checks.",
            "same_day_jra_odds": False,
            "pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    return reg


def _score(rows, v4=None):
    answer = {"vs_fixed": training.measure(rows, reference=ARMS[0], arms=ARMS)}
    if v4 is not None:
        matches = rows.merge(v4, on=KEYS, validate="one_to_one")
        expected, found = (
            rows.groupby("race_id").size(),
            matches.groupby("race_id").size(),
        )
        complete = found.index[found.eq(expected.reindex(found.index))]
        matched = flat._order(matches.loc[matches.race_id.isin(complete)])
        if not matched.empty:
            answer["vs_registered_v4"] = training.measure(
                matched, reference="v4", arms=ARMS
            )
    return answer


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            inputs.__file__,
            training.__file__,
            parent.train.__file__,
            flat.refinement.__file__,
        )
    }
    doc = flat.production._doc
    primary = doc(inputs.OUT / "inputs.json", "inputs_sha", pins)
    control = doc(inputs.OUT / "registration.json", "registration_sha", pins)
    c.require(
        primary["registration_sha"] == control["registration_sha"],
        "GOAL_REFERENCE_AVAILABILITY_SOURCE",
    )
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    teacher = flat.refinement.RELEASE / "form.parquet"
    source = doc(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, source["files"][teacher.name], pins)
    fixed = parent.earlier._models(pins)
    v4 = training._turf_v4_history(pins)
    rules = _register(store, primary, control, v4, pins)

    def registered(name):
        return flat._order(
            inputs._checked(inputs.OUT, name, primary["files"][name], pins)
        )

    main = registered("training_full.parquet")
    data = {
        f"{surface}_{view}": registered(f"{surface}_{view}.parquet")
        for surface in training.SURFACES
        for view in ("archive_full", "original_morning")
    }
    folds, archives = {}, {key: [] for key in data}
    for limits in (rules["folds"][-1], *rules["folds"][:-1]):
        stamp = limits["anchor"]
        print(
            stamp,
            "fitting JRDB reference-conditioned control and finish-margin",
            flush=True,
        )
        candidate, center, lineage = _fit_with_offset(
            main, limits, config, contract, pins
        )
        lineage["model_files"] = parent._weights_files(
            store,
            stamp,
            ARMS[1],
            {
                key: (
                    [model],
                    {
                        **spec,
                        "form_conditioned_reference": {
                            "center": center,
                            "slope": SLOPE,
                            "saturate": SATURATE,
                        },
                    },
                )
                for key, (model, spec) in candidate.items()
            },
        )
        lineage["fold_coverage_center"] = center
        predictions = {}
        for label, rows in data.items():
            surface = label.split("_", 1)[0]
            rows = training._rows_for_fold(rows, limits)
            if rows.empty:
                continue
            baseline = _pred(rows, surface, fixed[stamp])
            forecast = _pred(rows, surface, candidate, center)
            for frame in (baseline, forecast):
                pd.testing.assert_frame_equal(
                    frame[KEYS], rows[KEYS], check_dtype=False
                )
            if label.endswith("original_morning"):
                dirty = rows.assign(**parent.ODDS_PROBES)
                pd.testing.assert_frame_equal(
                    forecast, _pred(dirty, surface, candidate, center), check_exact=True
                )
                pd.testing.assert_frame_equal(
                    baseline, _pred(dirty, surface, fixed[stamp]), check_exact=True
                )
            table = rows[[*KEYS, *LABELS]].assign(
                **{
                    f"{name}_{head}": values[head].to_numpy()
                    for name, values in zip(ARMS, (baseline, forecast), strict=True)
                    for head in HEADS
                },
            )
            coverage = _coverage(rows).mean().to_numpy()
            multipliers = BASE + SLOPE * (center - coverage)
            predictions[label] = {
                "races": int(table.race_id.nunique()),
                "coefficient_percentiles": np.quantile(
                    multipliers, [0, 0.25, 0.5, 0.75, 1]
                ).tolist(),
            }
            archives[label].append(table)
        folds[stamp] = c.seal(
            {
                "registration_sha": rules["registration_sha"],
                "anchor": stamp,
                "dates": limits,
                "training": lineage,
                "cohorts": predictions,
            },
            "fold_sha",
        )
        store.write_json(f"folds/{stamp}/receipt.json", folds[stamp])
        print(
            stamp,
            "scored",
            {label: item["races"] for label, item in predictions.items()},
            flush=True,
        )

    forecasts, results = {}, {}
    for label, blocks in archives.items():
        full = flat._order(pd.concat(blocks, ignore_index=True))
        c.require(
            len(full) == len(data[label])
            and full.race_id.nunique() == primary["counts"][label]["races"]
            and not full.duplicated(KEYS).any(),
            "GOAL_REFERENCE_MATCHED_CENSUS",
        )
        path = store.write_parquet(f"{label}.parquet", full)
        forecasts[path.name] = c.file_sha(path)
        results[label] = _score(full, v4 if label == "turf_archive_full" else None)
        results[label]["by_fold"] = {
            limits["anchor"]: _score(part)
            for limits in rules["folds"]
            if not (part := training._rows_for_fold(full, limits)).empty
        }
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": rules["registration_sha"],
                "real_refits": 2 * len(folds),
                "folds": folds,
                "same_day_jra_odds_mutation_bitwise": True,
                "files": forecasts,
                "scores": results,
                "genuinely_unused_validation_days": [],
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
