"""Recheck the locked turf transport layer on earlier, previously unscored years."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_transport_production_training as admitted

study, flat, train, c = admitted.study, admitted.flat, admitted.train, admitted.c
rival = study.warmup.rival
KEYS, HEADS = study.KEYS, study.HEADS
ANCHORS = tuple(date(year, month, 1) for year in (2019, 2020, 2021) for month in (1, 7))
Y0, Y1 = "2020", "2021"
STOP = "2022-01-01"
OUT = study.OUT.with_name("stable-turf-transport-locked-replay-20261203-v1")
NATIVE = study.OUT.with_name("stable-turf-transport-native-shadow-20261203-v1")
LABELS = ("win", "top2", "top3", "place", "place_training_eligible")


def _inputs(layer, pins):
    raw_rows, _, form, _, _, numeric, cats, _ = flat._inputs(pins)
    rows = raw_rows.loc[raw_rows.race_date.lt(STOP)].reset_index(drop=True)
    rows = rows.assign(
        **dict(
            zip(
                flat.CLOCK,
                flat._clock_history(rows, form.loc[form.race_date.lt(STOP)]).T,
                strict=True,
            )
        )
    )
    original = flat.production._doc(
        rival.OUT / "registration.json", "registration_sha", pins
    )
    raw_path = flat.refinement.RELEASE / "form.parquet"
    flat._checked_file(raw_path, original["source_files"][str(raw_path)], pins)
    raw = pd.read_parquet(
        raw_path,
        columns=list(dict.fromkeys([*KEYS, *rival.style.RAW])),
        filters=[("race_date", "<", STOP)],
    )
    rows = rival._project(rows, raw)
    card_cols = list(
        dict.fromkeys(
            [
                *KEYS,
                *LABELS,
                "field_size",
                "distance",
                "course_surface_count",
                *study.HYPOTHESES[layer["hypothesis"]],
            ]
        )
    )
    cards = pd.read_parquet(
        flat.SOURCE / "features.parquet",
        columns=card_cols,
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2019-01-01"),
            ("race_date", "<", STOP),
        ],
    )
    cards = flat._order(cards)
    c.require(
        cards["race_date"].str[:4].nunique() == 3 and not cards.duplicated(KEYS).any(),
        "TURF_LOCKED_COHORT_INPUTS",
    )
    admitted._layout(cards)
    return rows, cards, numeric + flat.CLOCK, cats


def _native_context(pins, candidate):
    report = flat.production._doc(NATIVE / "report.json", "report_sha", pins)
    active, controls = flat.production.load(pins)
    c.require(
        report["study_report_sha"] == candidate["model_report_sha"]
        and report["active_release_sha"] == active["release_sha"]
        and report["same_day_odds_mutation_replay"] is True,
        "TURF_LOCKED_NATIVE_CONTEXT_LINK",
    )
    for name, digest in report["prediction_sha"].items():
        flat._checked_file(NATIVE / name, digest, pins)
    archived, saved = controls["turf"]
    c.require(archived.race_date.min() >= STOP, "TURF_LOCKED_LIVE_VINTAGE_LIMIT")
    return {
        "role": "reused signed saved morning; native forecast with signed supplied JRDB history fields",
        "report_sha": report["report_sha"],
        "days": report["covered_days"],
        "native_required_extra_projections": report["supplied_signed_morning_features"],
        "results": report["results"]["turf"],
        "only_existing_saved_days": sorted(saved.race_date.unique()),
        "earliest_supported_v16_historical_prediction": str(archived.race_date.min()),
    }


def _morning_inventory(pins, used_days):
    manifests = {}
    for path in sorted(flat.production.ROOT.glob("20*/manifest.json")):
        raw = c.read(path)
        if raw.get("schema_version") != "jrdb-morning-dataset-v1":
            continue
        provenance = c.sealed(raw, "manifest_sha")
        pins[str(path)] = c.file_sha(path)
        manifests[path.parent.name] = sorted(provenance["days"])
    dates = {day for days in manifests.values() for day in days}
    c.require(dates == set(used_days), "TURF_LOCKED_MORNING_SOURCE_CHANGED")
    details = []
    path = c.ROOT / "artifacts/jrdb-feature-cycle179/forward-qualification"
    for receipt in sorted(path.glob("*/2026-11-15/*.json")):
        info = c.read(receipt)
        pins[str(receipt)] = c.file_sha(receipt)
        details.append({"file": str(receipt), "status": info["status"]})
    return {
        "full_bundle_manifests": manifests,
        "unused_saved_morning_days_found": [],
        "older_forward_qualification": details,
    }


def _parent_fits(store, rows, cards, numeric, cats, windows, schedule):
    pieces, proofs = [], {}
    inject = train.hurdle.baseline.deployed.PRICE_MUTATION
    for window in windows:
        anchor, stop = window["anchor"], window["next_anchor"]
        predicted, files = rival._fit(
            rows,
            rows.head(0),
            window,
            numeric,
            cats,
            admitted.original.STREAMS,
            schedule,
            store,
            {},
        )
        target = cards.race_date.ge(anchor) & cards.race_date.lt(stop)
        test = rows.loc[
            rows.track_code.eq(1) & rows.race_date.ge(anchor) & rows.race_date.lt(stop)
        ]
        points = []
        for branch in admitted.original.STREAMS:
            origin = {
                Path(name).name: flat._checked_file(store.root / name, sha, {})
                for name, sha in files[branch].items()
            }
            model = lgb.Booster(model_file=str(origin["model.txt"]))
            spec = c.read(origin["model-inputs.json"])
            perturbed = flat._predict(model, test.assign(**inject), spec)
            expected = flat._join(cards.loc[target, KEYS], predicted[branch][0], HEADS)[
                HEADS
            ].to_numpy(float)
            actual = flat._join(cards.loc[target, KEYS], perturbed, HEADS)[
                HEADS
            ].to_numpy(float)
            np.testing.assert_array_equal(expected, actual)
            points.append(expected)
        learned, calibrated = train._split(
            rows, "flat", window, schedule, rows.race_date.max()
        )
        proofs[anchor] = {
            "files": files,
            "trained_through": learned.race_date.max(),
            "calibrated_through": calibrated.race_date.max(),
            "training_races": int(learned.race_id.nunique()),
            "turf_test_races": int(cards.loc[target, "race_id"].nunique()),
        }
        pieces.append(admitted.original._compose(*points))
    probability = np.vstack(pieces)
    panel = flat.p.Panel(cards.assign(**dict(zip(HEADS, probability.T, strict=True))))
    pd.testing.assert_frame_equal(cards[KEYS], panel.rows[KEYS])
    return panel, proofs


def _replay(panel, layer, windows):
    baseline = panel.p
    updated = baseline.copy()
    proof = {}
    altered = panel.rows.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
    for window in windows:
        start = window["anchor"]
        if start < Y0:
            continue
        cut = (date.fromisoformat(start) - timedelta(days=study.LAG)).isoformat()
        is_train = panel.rows.race_date.le(cut).to_numpy()
        is_test = panel.rows.race_date.between(
            start, window["next_anchor"], inclusive="left"
        ).to_numpy()
        past = flat.p.Panel(panel.rows.loc[is_train])
        design = admitted._features(
            past.rows, admitted._layout(past.rows), past.p, layer
        )
        gradient, curvature = study._terms(past, past.p, design)
        weight = study._coefficients(gradient, curvature, layer["ridge"])
        fitted = {
            **layer,
            "weights": weight.tolist(),
            "trained_through": str(past.days[-1]),
        }
        test = panel.rows.loc[is_test]
        c.require(
            str(past.days[-1]) <= cut < str(test.race_date.min()),
            "TURF_LOCKED_TIME_LEAK",
        )
        replay = admitted._apply(test, baseline[is_test], [fitted])
        np.testing.assert_array_equal(
            replay, admitted._apply(altered.loc[is_test], baseline[is_test], [fitted])
        )
        updated[is_test] = replay
        proof[start] = {
            "weights": weight.tolist(),
            "fit_through": str(past.days[-1]),
            "train_races": int(len(past.days)),
            "test_races": int(test.race_id.nunique()),
            "l1_norm": float(np.abs(weight).sum()),
        }
    panel.check(updated)
    return updated, proof


def _result(panel, revised):
    out = {}
    for role, years in ((Y0, (Y0,)), (Y1, (Y1,)), ("combined", (Y0, Y1))):
        wanted = panel.rows.race_date.str[:4].isin(years).to_numpy()
        part = flat.p.Panel(panel.rows.loc[wanted])
        out[role] = flat.comparison._summary(
            {"role": study.reference._observe(part, revised[wanted], panel.p[wanted])},
            ("role",),
        )
    return out


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT.resolve())
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            rival.__file__,
            train.__file__,
            admitted.__file__,
            study.__file__,
        )
    }
    _, source, layers = admitted._proof(pins, admitted.policy())
    c.require(len(layers) == 1, "TURF_LOCKED_CANDIDATE_COUNT")
    candidate = layers[0][0]
    frozen = {
        k: v for k, v in candidate.items() if k not in {"weights", "trained_through"}
    }
    c.require(
        frozen["hypothesis"] == "course_and_distance"
        and frozen["feature_family"] == 1
        and frozen["ridge"] == 0.010
        and frozen["share"] == 1.0,
        "TURF_LOCKED_CANDIDATE_PARAMETERS",
    )
    schedule = train.policy()
    windows = [train.period(anchor, schedule) for anchor in ANCHORS]
    native = _native_context(pins, frozen)
    inventory = _morning_inventory(pins, native["days"])
    rows, cards, numeric, cats = _inputs(frozen, pins)
    registration = c.seal(
        {
            "sources": pins,
            "admitted_study_sha": source["report_sha"],
            "candidate": frozen,
            "anchor_rules": windows,
            "training_lag_days": study.LAG,
            "warmup_year": "2019",
            "evaluation_years": [Y0, Y1],
            "same_day_jra_odds_in_predictors": False,
            "selection_separation": "2020 and 2021 were outside the goal-study scoring and transport estimation table; their labels were in the older JRDB history eligible for the subsequently fitted 75/25 parent",
            "data_type": "JRDB archive replay using locked forward procedures; no original saved mornings in the early cohort",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    panel, parents = _parent_fits(store, rows, cards, numeric, cats, windows, schedule)
    revised, candidate_fits = _replay(panel, frozen, windows)
    score = _result(panel, revised)
    evaluated = panel.rows.race_date.ge(Y0).to_numpy()
    tape = store.write_parquet(
        "predictions.parquet",
        panel.rows.loc[evaluated, [*KEYS, *LABELS, *HEADS]].assign(
            **{
                f"candidate_{head}": revised[evaluated, i]
                for i, head in enumerate(HEADS)
            },
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "parent_fits": parents,
                "locked_candidate_fits": candidate_fits,
                "same_day_odds_mutation_invariant": True,
                "archive_vs_75_25": score,
                "reused_saved_morning_native": native,
                "morning_source_inventory": inventory,
                "predictions_sha": c.file_sha(tape),
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
