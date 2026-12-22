"""Preflight the signed July hurdle foundation on authentic JRDB morning inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_transfer as prior
from . import stable_production_training as canonical


c, src, study, deploy = prior.c, prior.src, prior.study, prior.deploy
gap = prior.replay
KEYS, HEADS, CONTROL = prior.KEYS, prior.HEADS, prior.CONTROL
ANCHOR = "2026-07-01"
OUT = study.OUT.with_name("stable-goal-hurdle-halfyear-native-20261205-v1")


def _pipeline(pins):
    path = canonical.OUTPUT / ANCHOR
    model_receipt = prior._read(path / "report.json", "report_sha", pins)
    registration = prior._read(path / "registration.json", "registration_sha", pins)
    historical = prior._read(study.OUT / "report-100.json", "report_sha", pins)
    family = model_receipt["models"]["obstacle"]
    files = family["files"]
    witness_files = historical["baseline_actual_refits"][ANCHOR]["files"]
    c.require(
        model_receipt["registration_sha"] == registration["registration_sha"]
        and registration["period"]["anchor"] == ANCHOR
        and not registration["same_day_jra_odds_in_predictors"]
        and registration["policy"]["history_from"]["obstacle"] == "2007-01-01"
        and family["trained_through"]
        < family["calibrated_from"]
        <= family["calibrated_through"]
        <= registration["period"]["results_through"]
        and files["obstacle/model.txt"]
        == witness_files[f"models/{CONTROL}/{ANCHOR}.txt"]
        and files["obstacle/model-inputs.json"]
        == witness_files[f"models/{CONTROL}/{ANCHOR}.json"],
        "HURDLE_HALFYEAR_NATIVE_TRAINING_BINDING",
    )
    estimator, spec = gap._fitted(path, files, pins)
    c.require(
        spec["numeric"] == registration["contracts"]["obstacle"]["numeric"]
        and spec["numeric"] == estimator.feature_name()
        and len(spec["numeric"]) == len(set(spec["numeric"]))
        and all(
            name not in [*KEYS, *prior.LABELS, "finish_order"]
            for name in spec["numeric"]
        ),
        "HURDLE_HALFYEAR_NATIVE_PREDICTOR_CONTRACT",
    )
    return (estimator, spec), model_receipt, registration


def _live(pins):
    root = deploy.ROOT
    release = prior._read(deploy.release_path(root), "release_sha", pins)
    pointer = prior._read(
        deploy.serving.obstacle_collateral_activation_path(root), "active_sha", pins
    )
    c.require(
        pointer["release_sha"] == release["release_sha"], "HURDLE_HALFYEAR_ACTIVE_V7"
    )
    parent, loaded, coefficients = deploy.verify_release(root, release)
    base = prior._read(deploy.serving.obstacle_release_path(root), "release_sha", pins)
    clock_path = deploy.serving.obstacle_clock_release_path(root)
    clock_release = prior._read(clock_path, "release_sha", pins)
    clock_model = gap.finalist.clock_release
    clock_file = prior.training._manifest_file(
        clock_path.parent, clock_release, "clock-history.parquet"
    )
    history = prior._table(clock_file, clock_release["files"][clock_file.name], pins)
    clock_model._verify_history(history, clock_release)
    return (root, parent, loaded, coefficients), base, history, release, pointer


def _known_history(card, day, cutoff, sources, archive_clock, receipt):
    history, refs = src.production_history(
        src.ROOT,
        day,
        cutoff,
        sources,
        archive_ready_at=datetime.fromisoformat(receipt["archive_ready_at"]),
    )
    members = src._recent_members(src.ROOT, day - timedelta(days=src.LAG_DAYS), cutoff)
    c.require(
        refs == [src.morning.reference(member) for member in members]
        and history.race_date.max() <= (day - timedelta(days=src.LAG_DAYS)).isoformat()
        and not history.duplicated(KEYS).any(),
        "HURDLE_HALFYEAR_NATIVE_FORMAL_RECEIPTS",
    )
    c.require(
        card.race_date.eq(day.isoformat()).all(), "HURDLE_HALFYEAR_NATIVE_CARD_DATE"
    )
    clock = gap.finalist.clock_release.clock
    added = []
    for member in members:
        official = src._history_frame(src.sed_history(member))
        finished = official.loc[
            official.track_code.eq(3) & official.result_status.eq("finished")
        ]
        added.extend(clock.decode_finishers(member, clock.keys(finished)))
    clocks = (
        pd.concat([archive_clock, clock.enrich(added)], ignore_index=True)
        if added
        else archive_clock
    )
    c.require(
        not clocks.duplicated([*KEYS[:3]]).any(),
        "HURDLE_HALFYEAR_NATIVE_CLOCK_DUPLICATE",
    )
    return history, clocks, refs


def _project(card, history, clocks):
    marks = card[[*KEYS, "idm", *gap.finalist.indices.KYI]]
    return gap._base_features(card, marks, history, clocks)


def _run_stages(args, card, day, cutoff):
    events = {}

    def record(i):
        def capture(values, proof):
            events[str(i)] = (values, proof)

        return capture

    corrected, proof = deploy._predict(
        *args, card, day, cutoff, **{f"on_v{i}": record(i) for i in range(1, 7)}
    )
    c.require(
        set(events) == set(map(str, range(1, 7))), "HURDLE_HALFYEAR_NATIVE_STAGE_SET"
    )
    events["7"] = corrected, proof
    return events


def _candidate_stages(
    args, base, card, day, cutoff, base_rows, probabilities, evidence
):
    def candidate(root, active, entries, selected, at):
        c.require(
            root == args[0] and active == base and selected == day and at == cutoff,
            "HURDLE_HALFYEAR_NATIVE_REPLAY_SCOPE",
        )
        study.prior.baseline._align(card, entries)
        return base_rows.copy(), probabilities.copy(), evidence.copy()

    with patch.object(deploy.v2, "_base_prediction", candidate):
        stages = _run_stages(args, card, day, cutoff)
    np.testing.assert_array_equal(stages["1"][0], probabilities)
    return stages


def _same_fallbacks(original, shadow):
    fallback = {}
    for stage in original:
        a, b = original[stage][1], shadow[stage][1]
        c.require(
            all(
                a.get(key) == b.get(key)
                for key in (
                    "fallback_races",
                    "parent_fallback_races",
                    "recent_formal_sed",
                    "previous_runs_sha",
                    "no_collateral_races",
                )
            ),
            "HURDLE_HALFYEAR_NATIVE_CHANGED_FALLBACK",
        )
        fallback[stage] = a.get("fallback_races", {})
    return fallback


def _test_scoped_fallback(
    args, base, card, day, cutoff, forecast, history, clocks, installed, proposed
):
    race = card.race_id.iloc[0]
    test_field = card.race_id.eq(race)
    test_input = card.assign(idm=card.idm.mask(test_field))
    base_rows, published, proof = deploy.v2._base_prediction(
        args[0],
        base,
        test_input,
        day,
        cutoff,
    )
    fresh = study._predict(
        forecast[0], _project(test_input, history, clocks), forecast[1]
    )
    current = _run_stages(args, test_input, day, cutoff)
    shadow = _candidate_stages(
        args, base, test_input, day, cutoff, base_rows, fresh, proof
    )
    fallback = _same_fallbacks(current, shadow)
    c.require(
        fallback["2"].get(race) == "OBSTACLE_IDM_UNAVAILABLE" and race in fallback["7"],
        "HURDLE_HALFYEAR_NATIVE_FALLBACK_NOT_EXERCISED",
    )
    np.testing.assert_array_equal(current["7"][0][test_field], published[test_field])
    np.testing.assert_array_equal(shadow["7"][0][test_field], fresh[test_field])
    np.testing.assert_array_equal(
        current["7"][0][~test_field], installed["7"][0][~test_field]
    )
    np.testing.assert_array_equal(
        shadow["7"][0][~test_field], proposed["7"][0][~test_field]
    )
    return {
        "injected_missing_KYI_IDM_race": race,
        "same_fallback_chain": fallback,
        "both_exact_to_own_foundation_on_affected_race": True,
        "other_race_unchanged_bitwise": True,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            prior,
            canonical,
            gap,
            study,
            deploy,
            src,
            gap.finalist,
            deploy.v2,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    _, rows, reference, origin, morning_ids, _, receipt, events = prior._load(pins)
    actual = rows.loc[rows.race_id.isin(morning_ids)].reset_index(drop=True)
    _, cards, original_receipts = prior._saved_input(actual, events, receipt, pins)
    model, training_receipt, training_registration = _pipeline(pins)
    args, base, archive_clock, release, pointer = _live(pins)
    plan = c.seal(
        {
            "hypothesis": "Promote the already training-approved July halfyear hurdle tree as the root of the unchanged installed v7 correction graph.",
            "training_report_sha": training_receipt["report_sha"],
            "training_registration_sha": training_registration["registration_sha"],
            "sealed_installed_v7": release["release_sha"],
            "sealed_installed_pointer": pointer["active_sha"],
            "signed_morning_races": sorted(morning_ids),
            "independent_final_race_ids": [],
            "mature_sources": original_receipts,
            "inputs": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    predictions, inputs, traces = [], [], {}
    scoped = None
    for stamp, (card, day, cutoff) in cards.items():
        field = actual.loc[actual.race_date.eq(stamp)].reset_index(drop=True)
        study.prior.baseline._align(field, card)
        base_rows, base_raw, proof = deploy.v2._base_prediction(
            args[0], base, card, day, cutoff
        )
        history, clock, refs = _known_history(
            card, day, cutoff, events, archive_clock, receipt
        )
        c.require(
            refs == proof["recent_formal_sed"],
            "HURDLE_HALFYEAR_NATIVE_GRAPH_SOURCE_DRIFT",
        )
        candidate_features = _project(card, history, clock)
        numeric = model[1]["numeric"]
        raw_candidate = study._predict(model[0], candidate_features, model[1])
        native = _run_stages(args, card, day, cutoff)
        alternative = _candidate_stages(
            args, base, card, day, cutoff, base_rows, raw_candidate, proof
        )
        changed = card.assign(**deploy.PRICE_MUTATION)
        repriced_inputs = _project(changed, history, clock)
        pd.testing.assert_frame_equal(
            candidate_features[numeric], repriced_inputs[numeric], check_exact=True
        )
        repriced_raw = study._predict(model[0], repriced_inputs, model[1])
        np.testing.assert_array_equal(raw_candidate, repriced_raw)
        repriced = _candidate_stages(
            args, base, changed, day, cutoff, base_rows, repriced_raw, proof
        )
        installed_repriced = _run_stages(args, changed, day, cutoff)
        for stage in native:
            np.testing.assert_array_equal(
                native[stage][0], installed_repriced[stage][0]
            )
            np.testing.assert_array_equal(alternative[stage][0], repriced[stage][0])
        np.testing.assert_array_equal(native["1"][0], base_raw)
        expected = origin.loc[origin.race_date.eq(stamp)].reset_index(drop=True)
        archive = reference.loc[
            reference.race_date.eq(stamp) & reference.race_id.isin(morning_ids)
        ]
        study.prior.baseline._align(field, archive)
        study.prior.baseline._align(field, expected)
        np.testing.assert_array_equal(
            base_raw, gap.old._array(expected, "installed_v1")
        )
        np.testing.assert_array_equal(
            native["7"][0], gap.old._array(expected, "installed_v7")
        )
        fallbacks = _same_fallbacks(native, alternative)
        metrics = {
            "direct_active_root": base_raw,
            "installed_v7": native["7"][0],
            "july_direct_root": raw_candidate,
            "july_exact_v7": alternative["7"][0],
            "old_signed_halfyear_raw": gap.old._array(archive, CONTROL),
            "old_same_graph_halfyear": gap.old._array(expected, "saved_adopted_v7"),
        }
        prior_rows = field
        feature_diff = gap._feature_diff(prior_rows, candidate_features, numeric)
        traces[stamp] = {
            "cutoff": cutoff.isoformat(),
            "races": field.race_id.nunique(),
            "runners": len(field),
            "authenticated_history": refs,
            "fallbacks": fallbacks,
            "differences_vs_previous_morning_input_cache": feature_diff,
            "raw_max_absolute_delta_to_previous_halfyear": float(
                np.max(np.abs(raw_candidate - metrics["old_signed_halfyear_raw"]))
            ),
            "corrected_max_absolute_delta_to_previous_halfyear": float(
                np.max(np.abs(alternative["7"][0] - metrics["old_same_graph_halfyear"]))
            ),
        }
        if scoped is None and field.race_id.nunique() > 1:
            scoped = _test_scoped_fallback(
                args,
                base,
                card,
                day,
                cutoff,
                model,
                history,
                clock,
                native,
                alternative,
            )
        predictions.append(study._frame(field, metrics))
        inputs.append(candidate_features[[*KEYS, *numeric]])
        print(
            stamp,
            traces[stamp]["races"],
            "authentic direct July forecasts",
            traces[stamp]["raw_max_absolute_delta_to_previous_halfyear"],
            flush=True,
        )
    c.require(scoped is not None, "HURDLE_HALFYEAR_NATIVE_SCOPE_NOT_EXERCISED")
    tape = pd.concat(predictions, ignore_index=True)
    inputs_path = store.write_parquet(
        "native-inputs.parquet", pd.concat(inputs, ignore_index=True)
    )
    p_path = store.write_parquet("native-predictions.parquet", tape)
    comparisons = {
        f"{a}__vs__{b}": study._score(
            tape, gap.old._array(tape, a), gap.old._array(tape, b)
        )
        for a, b in (
            ("july_direct_root", "direct_active_root"),
            ("july_exact_v7", "installed_v7"),
            ("july_direct_root", "old_signed_halfyear_raw"),
            ("july_exact_v7", "old_same_graph_halfyear"),
        )
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "candidate_model_files": training_receipt["models"]["obstacle"][
                    "files"
                ],
                "authentic_morning_races": tape.race_id.nunique(),
                "authentic_morning_runners": len(tape),
                "new_holdout_races": 0,
                "same_day_odds_mutation_all_stages_bitwise": True,
                "base_and_installed_v7_match_signed_originals_bitwise": True,
                "scoped_synthetic_fallback": scoped,
                "morning_evidence": traces,
                "comparisons": comparisons,
                "production_changed": False,
                "inputs": pins,
                "artifacts": {p.name: c.file_sha(p) for p in (inputs_path, p_path)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
