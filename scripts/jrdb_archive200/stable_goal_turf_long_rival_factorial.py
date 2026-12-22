"""Replay the locked long-history × category-PL turf factorial through v16."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_turf_long_graph_train as long
from . import stable_goal_turf_rival_graph_embedding as rival

c, flat, KEYS, HEADS, LABELS = (
    replay.c,
    replay.flat,
    replay.KEYS,
    replay.HEADS,
    replay.LABELS,
)
OUT = long.OUT.with_name("stable-goal-turf-long-rival-factorial-20261205-v1")
CURRENT, LONG, CATEGORY, BOTH = ARMS = (
    "adopted_v4",
    "long_v4",
    "adopted_v4_category",
    "long_v4_category",
)
WEIGHT = 0.25
PAIRS = (
    (CURRENT, LONG),
    (CURRENT, CATEGORY),
    (CURRENT, BOTH),
    (LONG, BOTH),
    (CATEGORY, BOTH),
)


def _forecast(rows, arm, stage=""):
    return rows[[f"{stage}{arm}_{head}" for head in HEADS]].to_numpy(float)


def _read(stage, pins):
    read, table = flat.production._doc, flat.production._table
    native = stage == "original_morning"
    name = "native-report.json" if native else "raw-report.json"
    long_report = read(long.OUT / name, "report_sha", pins)
    rival_report = read(
        rival.OUT / ("report.json" if native else name), "report_sha", pins
    )
    c.require(
        (
            long_report["same_day_win_place_odds_mutation_bitwise"]
            if native
            else long_report["same_day_jra_odds_mutation_bitwise"]
        )
        and rival_report["same_day_odds_mutation_bitwise"]
        and rival.model.BLEND == WEIGHT,
        "GOAL_TURF_FACTORIAL_FIXED_COMPONENT_SCOPE",
    )
    base_csv, extra_csv = (
        ("native-predictions.parquet", "native-predictions.parquet")
        if native
        else ("raw-predictions.parquet", "archived-predictions.parquet")
    )
    base = table(long.OUT / base_csv, long_report["files"][base_csv], pins)
    extra = table(
        rival.OUT / extra_csv,
        rival_report["native_predictions_sha" if native else "predictions_sha"],
        pins,
    )
    return base, extra, long_report["report_sha"], rival_report["report_sha"]


def _factorial(base, extra, stage, *, archived):
    labels = [*KEYS, *long.LABELS]
    pd.testing.assert_frame_equal(base[labels], extra[labels], check_dtype=False)
    control = _forecast(base, long.CURRENT, stage)
    old = _forecast(base, long.CANDIDATE, stage)
    original = _forecast(extra, "v4", "raw_" if stage == "raw_" else "")
    trained = _forecast(
        extra, "rival_and_categories", "raw_" if stage == "raw_" else ""
    )
    row_matches = np.max(np.abs(control - original), axis=1) <= 2e-12
    eligible = (
        pd.Series(row_matches)
        .groupby(base.race_id, sort=False)
        .transform("all")
        .to_numpy(dtype=bool)
    )
    c.require(archived or eligible.all(), "GOAL_TURF_FACTORIAL_SAVED_WITNESS")
    base = base.loc[eligible, labels].reset_index(drop=True)
    base = base.assign(finish_order=extra.loc[eligible, "finish_order"].to_numpy())
    control, old, original, trained = (
        array[eligible] for array in (control, old, original, trained)
    )
    # The existing archive publishes the 75/25 mixed branch. Algebra isolates
    # its 25% contribution exactly to machine precision without fitting a model.
    standalone = (trained - (1 - WEIGHT) * original) / WEIGHT
    version = (control, old, trained, (1 - WEIGHT) * old + WEIGHT * standalone)
    field = long.native.Field(
        base.assign(field_size=base.groupby("race_id").horse_id.transform("size")),
        control,
    )
    field.check(standalone)
    for arm, probabilities in zip(ARMS, version, strict=True):
        field.check(probabilities)
        base = base.assign(
            **{f"{arm}_{name}": probabilities[:, i] for i, name in enumerate(HEADS)}
        )
    return base


def _archive_score(rows):
    scoring = long.study.Scores(rows)
    events = {arm: scoring.events(_forecast(rows, arm)) for arm in ARMS}
    return {
        f"{candidate}_vs_{reference}": scoring.compare(
            events[reference],
            events[candidate],
            intervals=True,
        )
        for reference, candidate in PAIRS
    }


def _fixed_inputs(pins):
    read = flat.production._doc
    tape, graph, long_raw, rival_raw = _read("historic", pins)
    prior = read(long.OUT / "archived-witness-exact-fields.json", "report_sha", pins)
    archive = _factorial(tape, graph, "v4_", archived=True)
    c.require(
        archive.race_id.nunique() == prior["result"]["races"] == 4921
        and prior["raw_report_sha"] == long_raw,
        "GOAL_TURF_FACTORIAL_STRICT_CENSUS",
    )
    actual, complete, long_native, rival_native = _read("original_morning", pins)
    surface = complete.track_code.eq(1)
    turf = _factorial(
        actual, complete.loc[surface].reset_index(drop=True), "raw_", archived=False
    )
    dirt = complete.loc[~surface, [*KEYS, *LABELS]].reset_index(drop=True)
    dirt_public = _forecast(complete.loc[~surface], replay.replay.PUBLIC, "raw_")
    for arm in ARMS:
        dirt = dirt.assign(
            **{f"{arm}_{name}": dirt_public[:, i] for i, name in enumerate(HEADS)}
        )
    original = flat._order(
        pd.concat(
            (turf.assign(track_code=1), dirt.assign(track_code=2)), ignore_index=True
        )
    )
    c.require(
        turf.race_id.nunique() == 57
        and dirt.race_id.nunique() == 60
        and turf.race_date.nunique() == 6,
        "GOAL_TURF_FACTORIAL_ORIGINAL_FIELDS",
    )
    return (
        archive,
        original,
        actual,
        complete,
        {
            "archival_long": long_raw,
            "archival_category": rival_raw,
            "original_long": long_native,
            "original_category": rival_native,
        },
    )


def _compare_sealed(result, earlier_long, earlier_embedding):
    turf, dirt = (
        result.loc[result.track_code.eq(n)].reset_index(drop=True) for n in (1, 2)
    )
    proven = {
        CURRENT: (
            earlier_embedding.loc[earlier_embedding.track_code.eq(1)].reset_index(
                drop=True
            ),
            "v4",
        ),
        LONG: (earlier_long, long.CANDIDATE),
        CATEGORY: (
            earlier_embedding.loc[earlier_embedding.track_code.eq(1)].reset_index(
                drop=True
            ),
            "rival_and_categories",
        ),
    }
    maximum = {}
    for mode in ("raw_", "corrected_"):
        for arm, (tested, label) in proven.items():
            pd.testing.assert_frame_equal(turf[KEYS], tested[KEYS], check_dtype=False)
            actual, expected = (
                _forecast(turf, arm, mode),
                _forecast(tested, label, mode),
            )
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
            maximum[f"{mode}{arm}"] = float(np.max(np.abs(actual - expected)))
        baseline = _forecast(dirt, replay.replay.PUBLIC, mode)
        for arm in ARMS:
            np.testing.assert_array_equal(baseline, _forecast(dirt, arm, mode))
    return maximum


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            long.__file__,
            rival.__file__,
            replay.__file__,
            replay.replay.__file__,
        )
    }
    archive, original, old_morning, prior_morning, evidence = _fixed_inputs(pins)
    active, receipt = flat.production._active(pins)
    freeze = {
        "question": (
            "Do extension of the fixed v4 trunks to 2007 and one fixed 25% "
            "2016-trained category-conditioned PL contribution improve the same fields?"
        ),
        "arms": {
            CURRENT: "Existing training-adopted 2016-start v4",
            LONG: "Previously frozen 2007-start v4, same architecture",
            CATEGORY: "75% existing v4 + 25% frozen 2016-trained category-PL",
            BOTH: "75% previously frozen 2007-start v4 + 25% same 2016-trained category-PL",
        },
        "branch_probability_share": WEIGHT,
        "compare": PAIRS,
        "previous_use": "All these official cohorts were already studied. Fixed 25% inherited from the signed category research; no new model fit or native corrected results determine the options.",
        "archived_pairwise_eligible_fields": sorted(archive.race_id.unique()),
        "original_turf_eligible_fields": sorted(
            original.loc[original.track_code.eq(1), "race_id"].unique()
        ),
        "original_dirt_unchanged_companions": sorted(
            original.loc[original.track_code.eq(2), "race_id"].unique()
        ),
        "original_saved_day_list": sorted(original.race_date.unique()),
        "genuinely_unused_dates": [],
        "release_sha": active["release_sha"],
        "release_activation_receipt_sha": receipt["receipt_sha"],
        "same_day_jra_odds_in_probability_inputs": False,
        "research_reports": evidence,
        "fixed_sources": dict(pins),
        "training_fits": 0,
    }
    register = c.seal(freeze, "registration_sha")
    store.write_json("registration.json", register)
    predicted = {
        name: store.write_parquet(f"{name}.parquet", frame)
        for name, frame in (
            ("strict-archive-raw", archive),
            ("saved-raw-alternatives", original),
        )
    }
    archive_results = _archive_score(archive)
    raw = _archive_score(original.loc[original.track_code.eq(1)])
    native, report = replay.run(original, ARMS, (CURRENT, LONG, CATEGORY), pins)
    c.require(
        report["release_sha"] == register["release_sha"]
        and report["activation_receipt_sha"]
        == register["release_activation_receipt_sha"]
        and report["same_day_odds_mutation_bitwise"],
        "GOAL_TURF_FACTORIAL_NATIVE_SIGN",
    )
    established = _compare_sealed(native, old_morning, prior_morning)
    predicted["native-predictions"] = store.write_parquet(
        "native-predictions.parquet", native
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": register["registration_sha"],
                "strict_archive_scores": archive_results,
                "saved_raw_scores": raw,
                "published_graph_scores": report,
                "max_drift_from_three_signed_single_effect_witnesses": established,
                "dirt_forecasts_unchanged_bitwise": True,
                "same_day_jra_odds_mutation_bitwise": True,
                "genuinely_unused_dates": [],
                "decision": "research-only; no independent holdout for adoption, and no change to either private candidate commitment",
                "fit_count": 0,
                "production_changed": False,
                "files": {path.name: c.file_sha(path) for path in predicted.values()},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
