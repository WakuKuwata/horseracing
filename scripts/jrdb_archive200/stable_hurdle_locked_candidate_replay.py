"""Replay the fixed obstacle candidate on earlier races and the installed v7 graph."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_ten_rounds as experiment

c, base, training = experiment.c, experiment.base, experiment.training
deploy = experiment.baseline.deployed
KEYS, LABELS, HEADS = experiment.KEYS, experiment.LABELS, experiment.HEADS
CONTROL, BRANCH, CANDIDATE = experiment.CONTROL, "r05_1", "r05_1_half"
SETTINGS = {"weights": ["incomplete", -0.40]}
HISTORICAL = (2021, 2022)
OUT = experiment.OUT.with_name("stable-hurdle-locked-candidate-replay-20261203-v1")


def _locks(pins):
    read = experiment.baseline.risk.reference._read
    campaign = read(experiment.OUT / "report.json", "report_sha", pins)
    registration = read(experiment.OUT / "registration.json", "registration_sha", pins)
    fifth = campaign["rounds"][4]
    p = experiment.OUT / fifth["file"]
    c.require(c.file_sha(p) == fifth["sha256"], "OBSTACLE_LOCK_ROUND_BYTES")
    selected = read(p, "report_sha", pins)
    c.require(
        registration["registration_sha"]
        == campaign["registration_sha"]
        == selected["registration_sha"]
        and fifth["report_sha"] == selected["report_sha"]
        and selected["base"] == CONTROL
        and selected["round"] == 5
        and CANDIDATE in selected["proposed"]
        and CANDIDATE not in selected["qualified"]
        and registration["round_recipes"][4][1] == SETTINGS
        and registration["source_files"][str(Path(experiment.__file__).resolve())]
        == c.file_sha(experiment.__file__)
        and all(
            anchor[:4] not in set(map(str, HISTORICAL))
            for anchor in registration["refit_folds"]
        ),
        "OBSTACLE_LOCK_FROZEN_RECIPE",
    )
    previous = experiment.baseline.risk.reference._parquet(
        p.with_name("predictions.parquet"), selected["prediction_sha"], pins
    )
    for hashes in selected["fits"][BRANCH].values():
        for filename, digest in hashes.items():
            f = experiment.OUT / filename
            c.require(c.file_sha(f) == digest, "OBSTACLE_LOCK_PARENT_FIT_BYTES")
            pins[str(f)] = digest
    return registration, selected, previous


def _array(frame, name):
    return frame[[f"{name}_{h}" for h in HEADS]].to_numpy(float)


def _score(rows, candidate, control):
    layout = training.labels._fast_layout(rows)
    sizes = layout[0]
    delta = {}
    _, day = np.unique(
        rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]], return_inverse=True
    )
    for probs in (candidate, control):
        c.require(
            probs.shape == (len(rows), 3)
            and np.isfinite(probs).all()
            and (probs >= 0).all()
            and (probs <= 1).all()
            and (np.diff(probs, axis=1) >= -1e-12).all()
            and np.allclose(
                np.add.reduceat(probs, np.r_[0, sizes.cumsum()[:-1]], axis=0),
                [1, 2, 3],
                atol=1e-9,
                rtol=0,
            ),
            "OBSTACLE_LOCK_INVALID_PROBABILITIES",
        )
    first = training.evaluation._events(rows, candidate, layout)
    second = training.evaluation._events(rows, control, layout)
    for metric in training.METRICS:
        candidate_loss, weight = first[metric]
        baseline_loss, control_weight = second[metric]
        np.testing.assert_array_equal(weight, control_weight)
        difference = np.bincount(day, weights=candidate_loss - baseline_loss)
        delta[metric] = {
            "candidate": float(candidate_loss.sum() / weight.sum()),
            "reference": float(baseline_loss.sum() / weight.sum()),
            "delta": float(difference.sum() / weight.sum()),
            "paired_day95": training._resample(
                difference, np.bincount(day, weights=weight)
            ),
        }
    return {
        "races": len(sizes),
        "runners": len(rows),
        "days": len(np.unique(day)),
        "paid_place_runners": len(layout[4]),
        "metrics": delta,
        "all_three_improved": all(v["delta"] < 0 for v in delta.values()),
    }


def _older(archive, recipe, numeric, store):
    fits, parts = {}, []
    for year in HISTORICAL:
        for month in (1, 7):
            anchor = date(year, month, 1)
            stop = date(year, 7, 1) if month == 1 else date(year + 1, 1, 1)
            fold = experiment.window._fold(archive, anchor, None)
            c.require(
                fold["calibration_last"] <= (anchor - timedelta(days=8)).isoformat(),
                "OBSTACLE_LOCK_OLDER_TIME",
            )
            learned = archive.loc[
                archive.race_date.between(fold["fit_first"], fold["fit_last"])
            ]
            tune = archive.loc[
                archive.race_date.between(
                    fold["calibration_first"], fold["calibration_last"]
                )
            ]
            test = archive.loc[
                archive.race_date.ge(anchor.isoformat())
                & archive.race_date.lt(stop.isoformat())
            ]
            parent, parent_spec = training._model(learned, tune, recipe, numeric)
            branch, branch_spec = experiment._fit(
                learned, tune, numeric, recipe, anchor, SETTINGS
            )
            fits[str(anchor)] = {
                "fold": fold,
                CONTROL: experiment._persist_fit(
                    store, CONTROL, anchor, parent, parent_spec
                ),
                BRANCH: experiment._persist_fit(
                    store, BRANCH, anchor, branch, branch_spec
                ),
            }
            current = training._probabilities(parent, test, parent_spec)
            variant = training._probabilities(branch, test, branch_spec)
            parts.append(
                _pack(test, {CONTROL: current, CANDIDATE: (current + variant) / 2})
            )
            print(
                "Retrospective obstacle anchor",
                anchor,
                test.race_id.nunique(),
                flush=True,
            )
    forecasts = pd.concat(parts, ignore_index=True)
    cohorts = {str(y): forecasts.race_date.str[:4].eq(str(y)) for y in HISTORICAL}
    cohorts["pooled"] = forecasts.race_date.notna()
    result = {
        name: _score(part, _array(part, CANDIDATE), _array(part, CONTROL))
        for name, mask in cohorts.items()
        if len(part := forecasts.loc[mask])
    }
    return forecasts, result, fits


def _pack(rows, forecasts):
    return (
        rows[[*KEYS, *LABELS]]
        .reset_index(drop=True)
        .assign(
            **{
                f"{name}_{head}": values[:, j]
                for name, values in forecasts.items()
                for j, head in enumerate(HEADS)
            }
        )
    )


def _available_mornings(pins, verified):
    known = set(verified.race_id)
    inventory = {}
    for catalog in sorted(deploy.study.ref.ROOT.glob("2026*/manifest.json")):
        if not catalog.with_name("features.parquet").is_file():
            continue
        manifest = deploy.v6.v5.risk.study.adoption.publisher.rank._manifest(
            catalog, "jrdb-morning-dataset-v1"
        )
        pins[str(catalog)] = c.file_sha(catalog)
        path = catalog.with_name("features.parquet")
        ref = manifest["files"][path.name]
        expected = ref["sha256"] if isinstance(ref, dict) else ref
        c.require(c.file_sha(path) == expected, "OBSTACLE_LOCK_INVENTORY_SHA")
        pins[str(path)] = expected
        rows = pd.read_parquet(path, columns=["race_id", "track_code"])
        races = set(rows.loc[rows.track_code.eq(3), "race_id"])
        inventory[catalog.parent.name] = {
            "obstacle_races": len(races),
            "outside_previously_scored": sorted(races - known),
        }
    return inventory


def _morning(pins, previous, projections):
    read = experiment.baseline.risk.reference._read
    root = deploy.ROOT
    release_path = deploy.release_path(root)
    release = read(release_path, "release_sha", pins)
    active = read(
        deploy.serving.obstacle_collateral_activation_path(root), "active_sha", pins
    )
    c.require(
        active["release_sha"] == release["release_sha"], "OBSTACLE_LOCK_ACTIVE_RELEASE"
    )
    parent, loaded, coefficients = deploy.verify_release(root, release)
    saved_path = deploy.v1._manifest_file(
        release_path.parent, release, "morning-predictions.parquet"
    )
    pins[str(saved_path)] = c.file_sha(saved_path)
    installed = pd.read_parquet(saved_path)
    old = previous.loc[previous.cohort.eq("morning")]
    experiment.baseline._align(installed, old, [*KEYS, *LABELS])
    experiment.baseline._align(projections, old, [*KEYS, *LABELS])
    inventory = _available_mornings(pins, old)
    researcher = deploy.v6.v5.risk.study.adoption
    publisher = researcher.publisher
    data = read(deploy.study.ref.DATA / "manifest.json", "manifest_sha", pins)
    original = data["original_morning_manifest"]
    path = Path(original["path"])
    c.require(c.file_sha(path) == original["sha256"], "OBSTACLE_LOCK_ORIGINAL_MORNING")
    pins[str(path)] = original["sha256"]
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    raw = researcher._morning_raw(manifest, sorted(old.race_date.unique()))
    native_base = deploy.v2._base_prediction
    base_release = read(deploy.serving.obstacle_release_path(root), "release_sha", pins)
    parts, receipts = [], {}
    for stamp, group in old.groupby("race_date", sort=True):
        target_day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = publisher.morning.build_features(target_day, raw[stamp], cutoff)
        rows = (
            card.loc[card.track_code.eq(3) & card.entry_status.eq("started")]
            .sort_values(["race_date", "race_id", "horse_number"], kind="stable")
            .reset_index(drop=True)
        )
        experiment.baseline._align(rows, group)
        features, unmodified_v1, native_proof = native_base(
            root, base_release, rows, target_day, cutoff
        )
        args = root, parent, loaded, coefficients
        actual, proof = deploy._predict(*args, rows, target_day, cutoff)
        official = installed.loc[installed.race_date.eq(stamp)]
        expected = _array(official, "candidate")
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual, _array(group, "production_v7"))

        values = {"installed_v1": unmodified_v1, "installed_v7": actual}
        stages = {}
        for name in (CONTROL, CANDIDATE):
            frozen = _array(group, name)

            def fixed_reference(
                source_root, source_release, requested, selected_day, selected_cutoff
            ):
                c.require(
                    source_root == root
                    and source_release == base_release
                    and selected_day == target_day
                    and selected_cutoff == cutoff,
                    "OBSTACLE_LOCK_COUNTERFACTUAL_SCOPE",
                )
                experiment.baseline._align(rows, requested)
                return features.copy(), frozen.copy(), native_proof.copy()

            def record(number):
                def capture(prob, evidence):
                    stages[number] = (prob, evidence)

                return capture

            with patch.object(deploy.v2, "_base_prediction", fixed_reference):
                revised, evidence = deploy._predict(
                    *args,
                    rows,
                    target_day,
                    cutoff,
                    **{f"on_v{i}": record(i) for i in range(1, 7)},
                )
                modified_odds, _ = deploy._predict(
                    *args, rows.assign(**deploy.PRICE_MUTATION), target_day, cutoff
                )
            np.testing.assert_array_equal(revised, modified_odds)
            np.testing.assert_array_equal(stages[1][0], frozen)
            c.require(
                set(stages) == set(range(1, 7))
                and evidence["recent_formal_sed"] == proof["recent_formal_sed"],
                "OBSTACLE_LOCK_COUNTERFACTUAL_GRAPH",
            )
            values[f"{name}_v7"] = revised
            values[name] = frozen
        parts.append(_pack(group, values))
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": proof["recent_formal_sed"],
            "races": rows.race_id.nunique(),
        }
        print("Exact obstacle v7 graph", stamp, rows.race_id.nunique(), flush=True)
    tape = pd.concat(parts, ignore_index=True)
    comparisons = {
        f"{candidate}__vs__{reference}": _score(
            tape, _array(tape, candidate), _array(tape, reference)
        )
        for candidate, reference in (
            (CANDIDATE, CONTROL),
            (f"{CANDIDATE}_v7", f"{CONTROL}_v7"),
            (f"{CANDIDATE}_v7", "installed_v7"),
            (f"{CONTROL}_v7", "installed_v7"),
        )
    }
    return (
        tape,
        comparisons,
        inventory,
        receipts,
        {
            "base_release_sha": base_release["release_sha"],
            "active_v7_release_sha": release["release_sha"],
            "installed_forecast_bitwise": True,
        },
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (__file__, experiment.__file__, deploy.__file__)
    }
    original, selected, previous = _locks(pins)
    archive, morning, recipe, design, _, _, _, _ = experiment._source(pins)
    c.require(original["original_recipe"] == recipe, "OBSTACLE_LOCK_CONTROL_RECIPE")
    registration = c.seal(
        {
            "parent_round_sha": selected["report_sha"],
            "parent_registration_sha": original["registration_sha"],
            "reference": CONTROL,
            "candidate": CANDIDATE,
            "candidate_branch": BRANCH,
            "settings": SETTINGS,
            "weights_after_calibration": {CONTROL: 0.50, BRANCH: 0.50},
            "historical_years": HISTORICAL,
            "same_day_odds_in_features": False,
            "inputs": dict(pins),
            "evaluation_scope": "2021 and 2022 were absent from the fixed candidate selection. They were used in earlier obstacle studies. The saved mornings are reused.",
            "historical_correction_scope": "The installed v7 graph was fitted/selected later, and signed morning input receipts are unavailable in these years. Historical scores are foundation-only, using retrospective as-of reconstruction.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    tape, older, fits = _older(archive, recipe, design["fixed_features"], store)
    history = store.write_parquet("historical-predictions.parquet", tape)
    vectors, checks, inventory, receipts, verification = _morning(
        pins, previous, morning
    )
    morning_path = store.write_parquet("morning-v7-graph-predictions.parquet", vectors)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "historical_foundation": older,
                "fits": fits,
                "saved_morning_reused": True,
                "saved_morning_evidence_inventory": inventory,
                "saved_morning": checks,
                "morning_receipts": receipts,
                "serving_graph_verification": verification,
                "serving_activation": False,
                "same_day_odds_graph_mutation_invariant": True,
                "inputs": pins,
                "predictions": {p.name: c.file_sha(p) for p in (history, morning_path)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
