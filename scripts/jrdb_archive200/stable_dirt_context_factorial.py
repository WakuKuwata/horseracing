"""Compare dirt input vintages and the native v16 correction on matched saved fields."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_context_cycles as study
from . import stable_dirt_margin_shadow as shadow

c, flat, KEYS, HEADS = study.c, study.flat, study.KEYS, study.HEADS
publisher, serving = shadow.publisher, shadow.serving
OUT = study.OUT.with_name("stable-dirt-context-factorial-20261204-v1")
INPUTS = ("archive", "morning")
MODELS = ("adopted", "candidate")
METRICS = study.old.METRICS


def _read_scope(pins):
    read = flat.production._doc
    table = flat.production._table
    root = study.OUT
    report = read(root / "report.json", "report_sha", pins)
    registration = read(root / "registration.json", "registration_sha", pins)
    lock = read(root / "locked-chain.json", "lock_sha", pins)
    prepared = read(root / "inputs/report.json", "report_sha", pins)
    adopted_dir = shadow._bundle()
    adopted = read(adopted_dir / "report.json", "report_sha", pins)
    adopted_registration = read(
        adopted_dir / "registration.json", "registration_sha", pins
    )
    c.require(
        report["registration_sha"]
        == registration["registration_sha"]
        == lock["registration_sha"]
        and report["lock_sha"] == lock["lock_sha"]
        and registration["input_report_sha"] == prepared["report_sha"]
        and report["rounds_completed"] == len(lock["rounds"]) == 100
        and report["same_day_odds_mutation_bitwise"]
        and adopted["registration_sha"] == adopted_registration["registration_sha"]
        and adopted["status"] == "training_recipe_adopted"
        and adopted_registration["policy"] == shadow.adopted.policy(),
        "DIRT_FACTORIAL_RECIPE_BINDING",
    )
    for name, digest in adopted["files"].items():
        flat._checked_file(adopted_dir / name, digest, pins)
    cards = {
        source: table(
            root / f"inputs/{source}.parquet",
            prepared["races"][source]["sha256"],
            pins,
        )
        for source in INPUTS
    }
    target = flat._order(cards["morning"])
    expected_keys = target[KEYS]
    labels = [*KEYS, *flat.production.LABELS]
    vectors = {}
    for source in INPUTS:
        card = flat._order(
            cards[source].loc[cards[source].race_id.isin(target.race_id)]
        )
        pd.testing.assert_frame_equal(card[labels], target[labels], check_dtype=False)
        path = f"final/{source}.parquet"
        candidate = table(root / path, report["prediction_files"][path], pins)
        candidate = flat._order(candidate.loc[candidate.race_id.isin(target.race_id)])
        pd.testing.assert_frame_equal(candidate[KEYS], expected_keys, check_dtype=False)
        vectors[source] = {"adopted": card[KEYS + HEADS], "candidate": candidate}
        cards[source] = card
    c.require(target.race_id.nunique() == 60, "DIRT_FACTORIAL_MATCHED_FIELD_COUNT")
    return target, cards, vectors, report, adopted


def _actual_input(scratch, day, race_id, release, parent, cutoff):
    shadow.native.deployed._verify_proof(scratch, day, race_id, release, parent, cutoff)
    path = serving.forecast_path(scratch, day, race_id, model=release["model_version"])
    forecast = c.sealed(c.read(path), "forecast_sha")
    proof = c.sealed(
        c.read(path.parent / "inputs" / f"{forecast['input_sha']}.json"), "input_sha"
    )
    # Keep the correction-card sources fixed. Other proof fields can legitimately
    # depend on the substituted foundation probabilities.
    return {
        key: value
        for key, value in proof.items()
        if key in {"as_of", "release_sha", "morning", "target_market_prices_used"}
        or key.startswith(("previous_", "recent_", "history_"))
    }


def _replay(target, vectors, pins):
    manifest_path = flat.MORNING
    manifest = publisher.rank._manifest(manifest_path, "jrdb-morning-dataset-v1")
    pins[str(manifest_path)] = c.file_sha(manifest_path)
    days = sorted(target.race_date.unique())
    captured = shadow.native.replay._morning_raw(manifest, days)
    replay_root = shadow.native.OUT
    known = flat.production._doc(replay_root / "report.json", "report_sha", pins)
    witness = flat.production._table(
        replay_root / "v16.parquet", known["vector_sha"]["v16"], pins
    )
    companion = witness.loc[~witness.race_id.isin(target.race_id), KEYS]
    release, prior_activation = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        release["model_version"] == serving.TURF_CLOCK_PROFILE_MODEL
        and parent["release_sha"] == release["turf_connection_release_sha"],
        "DIRT_FACTORIAL_V16_GRAPH",
    )

    raw_predict = publisher._predict
    arms = {
        f"{source}_{model}": vectors[source][model]
        for source in INPUTS
        for model in MODELS
    }
    corrected = {label: [] for label in (*arms, "v16")}
    receipt_by_day = {}
    for stamp, field in target.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        day_inputs = captured[stamp]
        turf = companion.loc[companion.race_date.eq(stamp)]
        wanted = flat._order(pd.concat([field[KEYS], turf], ignore_index=True))
        arguments = (day_inputs, day, wanted, cutoff, now, release, parent)

        def predict(rows, spec, model, sizes):
            predicted = raw_predict(rows, spec, model, sizes)
            dirt = rows.track_code.eq(2).to_numpy(dtype=bool)
            pd.testing.assert_frame_equal(
                rows.loc[dirt, KEYS].reset_index(drop=True),
                field[KEYS].reset_index(drop=True),
                check_dtype=False,
            )
            predicted[dirt] = flat._join(rows.loc[dirt, KEYS], arms[arm], HEADS)[
                HEADS
            ].to_numpy(float)
            return predicted

        with TemporaryDirectory(prefix="dirt-context-factorial-") as temporary:
            scratch = Path(temporary).resolve()
            native, _ = shadow.native.replay._replay_day(
                "flat", scratch / "v16", *arguments
            )
            corrected["v16"].append(native)
            proof_reference = _actual_input(
                scratch / "v16", day, field.race_id.iloc[0], release, parent, cutoff
            )
            with patch.object(publisher, "_predict", side_effect=predict):
                for arm in arms:
                    native, _ = shadow.native.replay._replay_day(
                        "flat", scratch / arm, *arguments
                    )
                    proof = _actual_input(
                        scratch / arm,
                        day,
                        field.race_id.iloc[0],
                        release,
                        parent,
                        cutoff,
                    )
                    c.require(
                        proof == proof_reference,
                        "DIRT_FACTORIAL_CORRECTION_INPUT_DRIFT",
                    )
                    pd.testing.assert_frame_equal(
                        flat._join(turf, corrected["v16"][-1], HEADS),
                        flat._join(turf, native, HEADS),
                        check_exact=True,
                    )
                    corrected[arm].append(native)
                # The original-card candidate is the intended serving pathway.
                arm = "morning_candidate"
                changed, _ = shadow.native.replay._replay_day(
                    "flat", scratch / "mutated", *arguments, mutate=True
                )
                pd.testing.assert_frame_equal(
                    corrected[arm][-1], changed, check_exact=True
                )
        receipt_by_day[stamp] = proof_reference
        print(stamp, field.race_id.nunique(), "matched native replays", flush=True)
    return (
        {
            arm: flat._order(pd.concat(frames, ignore_index=True))
            for arm, frames in corrected.items()
        },
        receipt_by_day,
        release,
        prior_activation["receipt_sha"],
    )


def _scores(cohort, probability):
    values, units = cohort.measure(probability)
    return values.sum(axis=0) / units.sum(axis=0)


def _readout(cohort, baseline, candidate):
    base, units = cohort.measure(baseline)
    improved, current_units = cohort.measure(candidate)
    np.testing.assert_array_equal(units, current_units)
    days, codes = np.unique(cohort.days, return_inverse=True)
    draws = np.random.default_rng(20261204).integers(len(days), size=(6000, len(days)))
    mean = (improved - base).sum(axis=0) / units.sum(axis=0)

    def by_day(data):
        return np.column_stack(
            [np.bincount(codes, weights=column) for column in data.T]
        )

    sample = by_day(improved - base)[draws].sum(axis=1) / by_day(units)[draws].sum(
        axis=1
    )
    intervals = np.quantile(sample, (0.025, 0.975), axis=0).T
    return {
        "baseline": dict(zip(METRICS, _scores(cohort, baseline), strict=True)),
        "candidate": dict(zip(METRICS, _scores(cohort, candidate), strict=True)),
        "delta": dict(zip(METRICS, mean.tolist(), strict=True)),
        "paired_day95": dict(zip(METRICS, intervals.tolist(), strict=True)),
    }


def _drift(cards):
    archive, morning = cards["archive"], cards["morning"]
    changes = {}
    shared = (
        "previous_finish_order",
        "previous_days_ago",
        "form_first3f_frac_mean3",
        "form_last3f_frac_mean3",
        "cyb_finish_index",
        *study.FEATURES,
    )
    for key in shared:
        one, two = (
            pd.to_numeric(frame[key]).to_numpy(float, na_value=np.nan)
            for frame in (archive, morning)
        )
        available = np.isfinite(one) & np.isfinite(two)
        changes[key] = {
            "archive_nonmissing": int(np.isfinite(one).sum()),
            "morning_nonmissing": int(np.isfinite(two).sum()),
            "jointly_available_values_changed": int(
                (available & ~np.isclose(one, two, rtol=0, atol=1e-10)).sum()
            ),
        }
    return changes


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(module)
        for module in (
            __file__,
            study.__file__,
            shadow.__file__,
            shadow.native.replay.__file__,
            publisher.__file__,
            serving.__file__,
        )
    }
    target, cards, vectors, experiment, accepted = _read_scope(pins)
    native, receipts, release, receipt_sha = _replay(target, vectors, pins)
    c.require(
        all(c.file_sha(path) == digest for path, digest in pins.items()),
        "DIRT_FACTORIAL_SOURCES_CHANGED_DURING_REPLAY",
    )
    cohort = study.old.Cohort(target)
    all_probabilities = {}
    for source in INPUTS:
        for model in MODELS:
            arm = f"{source}_{model}"
            all_probabilities[f"{arm}_raw"] = vectors[source][model][HEADS].to_numpy(
                float
            )
            all_probabilities[f"{arm}_corrected"] = flat._join(
                target[KEYS], native[arm], HEADS
            )[HEADS].to_numpy(float)
    all_probabilities["v16"] = flat._join(target[KEYS], native["v16"], HEADS)[
        HEADS
    ].to_numpy(float)
    data = target[KEYS].assign(
        **{
            f"{arm}_{head}": values[:, index]
            for arm, values in all_probabilities.items()
            for index, head in enumerate(HEADS)
        }
    )
    for values in all_probabilities.values():
        flat.p.Panel.check(cohort, values)
    tape = store.write_parquet("matched-predictions.parquet", data)
    pairs = {
        f"{source}_{mode}": _readout(
            cohort,
            all_probabilities[f"{source}_adopted_{mode}"],
            all_probabilities[f"{source}_candidate_{mode}"],
        )
        for source in INPUTS
        for mode in ("raw", "corrected")
    }
    contrasts = {
        "correction_effect_on_candidate_lift": {
            source: {
                metric: pairs[f"{source}_corrected"]["delta"][metric]
                - pairs[f"{source}_raw"]["delta"][metric]
                for metric in METRICS
            }
            for source in INPUTS
        },
        "original_input_effect_on_candidate_lift": {
            mode: {
                metric: pairs[f"morning_{mode}"]["delta"][metric]
                - pairs[f"archive_{mode}"]["delta"][metric]
                for metric in METRICS
            }
            for mode in ("raw", "corrected")
        },
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "race_count": len(cohort.sizes),
                "runner_count": len(target),
                "dates": sorted(receipts),
                "artifact": tape.name,
                "artifact_sha": c.file_sha(tape),
                "input_files": pins,
                "candidate_report_sha": experiment["report_sha"],
                "adopted_training_report_sha": accepted["report_sha"],
                "v16_release": release,
                "v16_existing_activation_receipt_sha": receipt_sha,
                "bound_correction_inputs": receipts,
                "matched_feature_drift": _drift(cards),
                "same_day_jra_odds_mutation_original_candidate_bitwise": True,
                "original_turf_companions_unchanged_bitwise": True,
                "candidate_vs_adopted": pairs,
                "paired_factor_contrasts": contrasts,
                "corrected_vs_native_v16": {
                    arm: _readout(cohort, all_probabilities["v16"], values)
                    for arm, values in all_probabilities.items()
                    if arm.endswith("_corrected")
                },
                "scope": "Retrospective paired diagnostic on reused saved morning dates. Both archived and original feature/probability tapes are held fixed, and the v16 correction consumes the same verified original card/history for all arms. This is not a reconstructed archive-day correction graph or adoption evaluation.",
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
