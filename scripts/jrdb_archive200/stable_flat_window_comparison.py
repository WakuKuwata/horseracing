"""Compare frozen and rolling flat-race models with the clock inputs fixed."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_walkforward_retrain as flat

c = flat.c
PRIOR = flat.production.ROOT / "stable-flat-walkforward-retrain-20261203-v1"
ANNUAL = "annual_all"
SCHEDULES = {
    "frozen_all": [(flat.MIN_DAY, "2022-01-01", "2023-01-01", "2027-01-01")],
    "biennial_all": [
        (flat.MIN_DAY, "2022-01-01", "2023-01-01", "2025-01-01"),
        (flat.MIN_DAY, "2024-01-01", "2025-01-01", "2027-01-01"),
    ],
    **{name: list(flat._folds(*settings)) for name, settings in flat.SCHEDULES.items()},
    "semiannual_all": list(flat._folds(6, None)),
    "annual_recent2": list(flat._folds(12, 2)),
    "annual_recent1": list(flat._folds(12, 1)),
}


def _previous(numeric, categories, active, pins):
    plan = flat.production._doc(PRIOR / "registration.json", "registration_sha", pins)
    report = flat.production._doc(PRIOR / "report.json", "report_sha", pins)
    script = Path(flat.__file__).resolve()
    c.require(
        plan["registration_sha"] == report["registration_sha"]
        and report["control"] == active
        and report["same_day_jra_win_place_odds_probability_input"] is False
        and plan["feature_sets"]["clock"] == numeric
        and plan["categorical"] == categories
        and plan["profile"] == flat.refinement.PROFILES["deep"]
        and plan["input_files"][str(script)] == c.file_sha(script),
        "FLAT_WINDOW_PRIOR_REGISTRATION_MISMATCH",
    )
    pins[str(script)] = c.file_sha(script)
    known = {}
    for schedule, folds in plan["folds"].items():
        arm = f"{schedule}_clock"
        for bounds in folds:
            anchor = bounds[2]
            fit = report["results"][arm]["fits"][anchor]
            folder = PRIOR / "models" / arm / anchor
            model = flat._checked_file(folder / "model.txt", fit["model_sha"], pins)
            inputs = flat._checked_file(
                folder / "model-inputs.json", fit["model_inputs_sha"], pins
            )
            match = known.setdefault(tuple(bounds[:3]), (model, inputs, fit))
            c.require(
                match[2]["model_sha"] == fit["model_sha"]
                and match[2]["model_inputs_sha"] == fit["model_inputs_sha"],
                "FLAT_WINDOW_DUPLICATE_FIT_DIFFERS",
            )
    return known, report


def _replay(rows, morning, bounds, numeric, categorical, fit):
    train, calibration, test = flat._partition(rows, bounds)
    model, inputs, detail = fit
    booster = lgb.Booster(model_file=str(model), params={"num_threads": 1})
    spec = c.read(inputs)
    c.require(
        spec["numeric"] == numeric
        and spec["categorical"] == categorical
        and spec["temperatures"] == detail["temperatures"]
        and booster.feature_name() == numeric + categorical
        and booster.num_trees() == detail["tree_count"]
        and len(train) == detail["train_rows"]
        and len(calibration) == detail["calibration_rows"]
        and train.race_date.max() == detail["train_through"]
        and calibration.race_date.max() == detail["calibration_through"],
        "FLAT_WINDOW_REUSE_CONTRACT",
    )
    capture = morning.loc[
        morning.race_date.ge(bounds[2]) & morning.race_date.lt(bounds[3])
    ]
    saved = None
    if len(capture):
        saved = flat._predict(booster, capture, spec)
        mutated = capture.assign(
            win_odds=500.0,
            place_odds=44.0,
            odds10_win=1.01,
            place_low=1.02,
            place_high=3.00,
        )
        np.testing.assert_array_equal(
            saved[flat.HEADS], flat._predict(booster, mutated, spec)[flat.HEADS]
        )
    return (
        flat._predict(booster, test, spec),
        saved,
        {
            **detail,
            "test_rows": len(test),
            "reused_model": str(model),
        },
    )


def _cohorts(archive, morning):
    return {
        **{
            str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
            for year in flat.YEARS
        },
        "morning": morning,
    }


def _as_reference(reference, candidate):
    return {
        role: flat._join(frame.drop(columns=flat.HEADS), candidate[role], flat.HEADS)
        for role, frame in reference.items()
    }


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    active, frames = flat.production.load(pins)
    rows, saved, forms, archive, manifest, numeric, categories, limit = flat._inputs(
        pins
    )
    numeric = numeric + flat.CLOCK
    known, prior_report = _previous(numeric, categories, active, pins)
    registration = c.seal(
        {
            "control": active["model_version"],
            "input_files": pins,
            "folds": SCHEDULES,
            "feature_set": numeric,
            "categorical": categories,
            "same_day_jra_win_place_odds_probability_input": False,
            "calibration": "fixed one-year window immediately before model anchor, after tree fit",
            "archived_input_limit": limit,
            "saved_morning_reused_from_previous_v16_studies": True,
            "prior_report_sha": prior_report["report_sha"],
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, forms).T, strict=True))
    )
    morning, receipts = flat._clock_morning(saved, frames, forms, archive, manifest)
    panels = {side: _cohorts(*parts) for side, parts in frames.items()}
    candidates, results = {}, {}
    for name, folds in SCHEDULES.items():
        historical, saved_parts, details = [], [], {}
        for bounds in folds:
            fit_key = tuple(bounds[:3])
            reused = fit_key in known
            if reused:
                past, observed, report = _replay(
                    rows, morning, bounds, numeric, categories, known[fit_key]
                )
            else:
                folder = ArtifactStore(store.root / "models" / name / bounds[2])
                past, observed, report = flat._fit(
                    rows, morning, bounds, numeric, categories, folder
                )
                known[fit_key] = (
                    folder.root / "model.txt",
                    folder.root / "model-inputs.json",
                    report,
                )
            historical.append(past)
            if observed is not None:
                saved_parts.append(observed)
            details[bounds[2]] = report
            print(
                name,
                bounds[2],
                "replayed" if reused else "refit",
                report["train_rows"],
                flush=True,
            )
        past = pd.concat(historical, ignore_index=True)
        observed = pd.concat(saved_parts, ignore_index=True)
        artifacts = {}
        for role, frame in (("archive", past), ("morning", observed)):
            if f"{name}_clock" in prior_report["results"]:
                old = prior_report["results"][f"{name}_clock"]
                path = PRIOR / "predictions" / f"{name}_clock-{role}.parquet"
                flat._checked_file(path, old[f"{role}_prediction_sha"], {})
                pd.testing.assert_frame_equal(
                    frame, pd.read_parquet(path), check_dtype=False
                )
            artifacts[role] = c.file_sha(
                store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            )
        candidates[name] = _cohorts(past, observed)
        results[name] = {"folds": details, "prediction_sha": artifacts}

    for name, candidate in candidates.items():
        results[name]["vs_production"] = {
            side: flat._compare(ref, candidate) for side, ref in panels.items()
        }
        for anchor in ("frozen_all", ANNUAL):
            if name != anchor:
                results[name][f"vs_{anchor}"] = {
                    side: flat._compare(
                        _as_reference(ref, candidates[anchor]), candidate
                    )
                    for side, ref in panels.items()
                }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "control": active,
                "results": results,
                "saved_morning_formal_sed": receipts,
                "same_day_jra_win_place_odds_probability_input": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    with threadpool_limits(limits=1):
        print(run(parser.parse_args().output), flush=True)


if __name__ == "__main__":
    main()
