"""Diagnose the frozen body-load candidate on the original mornings under v7."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_body_load as body


c, native, study, prior = body.c, body.native, body.study, body.prior
KEYS, CONTROL, CANDIDATE = body.KEYS, body.CONTROL, body.CANDIDATE
OUT = body.OUT.with_name("stable-goal-hurdle-body-load-native-diagnostic-20261205-v2")


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (native, body, study, prior)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    gate = prior._read(body.OUT / "registration.json", "registration_sha", pins)
    frozen = prior._read(body.OUT / "report.json", "report_sha", pins)
    c.require(
        frozen["registration_sha"] == gate["registration_sha"]
        and gate["candidate"] == CANDIDATE
        and not frozen["native_gate_passed"]
        and frozen["saved_exact_v7"] is None,
        "HURDLE_BODY_NATIVE_DIAGNOSTIC_ORIGINAL_GATE",
    )
    for record in frozen["fit_files"][CANDIDATE].values():
        for name, expected in record["files"].items():
            path = body.OUT / name
            c.require(
                c.file_sha(path) == expected, "HURDLE_BODY_NATIVE_DIAGNOSTIC_MODEL_PIN"
            )
            pins[str(path)] = expected
    fits = frozen["fit_files"][CANDIDATE]["2026-07-01"]["files"]
    challenger, spec = native.gap._fitted(body.OUT, fits, pins)
    canonical, base_report, _ = native._pipeline(pins)
    c.require(
        spec["numeric"] == [*canonical[1]["numeric"], *body.FEATURES],
        "HURDLE_BODY_NATIVE_DIAGNOSTIC_FEATURE_SET",
    )
    _, rows, reference, origin, ids, _, receipt, all_form = prior._load(pins)
    observed = rows.loc[rows.race_id.isin(ids)].reset_index(drop=True)
    _, cards, _ = prior._saved_input(observed, all_form, receipt, pins)
    _, _, original_clocks, release, _ = native._live(pins)
    masses = prior._table(
        body.OUT / "history-masses.parquet", gate["files"]["history-masses"], pins
    )
    raw_tape = prior._table(
        body.OUT / "raw-predictions.parquet", frozen["raw_prediction_sha"], pins
    )
    observed_predictions = raw_tape.loc[raw_tape.race_id.isin(ids)]
    observed_baseline = reference.loc[reference.race_id.isin(ids)]
    study.prior.baseline._align(observed, observed_predictions)
    study.prior.baseline._align(observed, observed_baseline)
    registration = c.seal(
        {
            "role": "Post-gate diagnostics only on already reused saved mornings",
            "body_load_original_report_sha": frozen["report_sha"],
            "body_load_frozen_model_files": fits,
            "original_adoption_gate_passed": False,
            "canonical_training_sha": base_report["report_sha"],
            "installed_v7_sha": release["release_sha"],
            "genuine_saved_races": sorted(ids),
            "inputs": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    candidate, control, receipts = [], [], {}
    for stamp, (card, day, cutoff) in cards.items():
        known, clocks, formal = native._known_history(
            card, day, cutoff, all_form, original_clocks, receipt
        )
        root = native._project(card, known, clocks)
        history, measured = body._extend(masses, all_form, day, cutoff, root, receipt)
        c.require(formal == measured, "HURDLE_BODY_NATIVE_DIAGNOSTIC_HISTORY_PIN")
        expanded = body._project(root, history)
        a = study._predict(challenger, expanded, spec)
        b = study._predict(canonical[0], root, canonical[1])
        repriced = native._project(card.assign(**body.MUTATION), known, clocks)
        alternative = body._project(repriced, history)
        np.testing.assert_array_equal(a, study._predict(challenger, alternative, spec))
        np.testing.assert_array_equal(
            b, study._predict(canonical[0], repriced, canonical[1])
        )
        candidate.append(a)
        control.append(b)
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "authorized_formal_results": formal,
            "races": int(card.race_id.nunique()),
        }
    challenger_p, canonical_p = np.concatenate(candidate), np.concatenate(control)
    np.testing.assert_array_equal(
        challenger_p, prior.replay.old._array(observed_predictions, CANDIDATE)
    )
    np.testing.assert_array_equal(
        canonical_p, prior.replay.old._array(observed_baseline, CONTROL)
    )
    forecast, release_sha = prior._correct(
        {CONTROL: canonical_p, prior.CANDIDATE: challenger_p},
        observed,
        cards,
        origin,
        pins,
    )
    c.require(
        release_sha == release["release_sha"], "HURDLE_BODY_NATIVE_DIAGNOSTIC_V7_PIN"
    )
    corrected = {
        name.replace(prior.CANDIDATE, CANDIDATE): value
        for name, value in forecast.items()
    }
    tape = study._frame(
        observed, {CONTROL: canonical_p, CANDIDATE: challenger_p, **corrected}
    )
    path = store.write_parquet("six-native-predictions.parquet", tape)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "body_load_original_report_sha": frozen["report_sha"],
                "original_adoption_gate_passed": False,
                "genuine_reused_morning_races": int(tape.race_id.nunique()),
                "prospective_races": 0,
                "direct_signed_trees_match_raw_tapes_bitwise": True,
                "odds_and_current_body_measurement_mutation_bitwise": True,
                "installed_v7_reproduced_bitwise": True,
                "native_prediction_sha": c.file_sha(path),
                "authenticated_mornings": receipts,
                "candidate_vs_canonical_raw": study._score(
                    observed, challenger_p, canonical_p
                ),
                "candidate_vs_canonical_v7": study._score(
                    observed, corrected[f"{CANDIDATE}_v7"], corrected[f"{CONTROL}_v7"]
                ),
                "candidate_vs_published_v7": study._score(
                    observed, corrected[f"{CANDIDATE}_v7"], corrected["production_v7"]
                ),
                "adoption_or_public_config_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
