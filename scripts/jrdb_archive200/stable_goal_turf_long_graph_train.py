"""Refit the actual v4 trunk on 2007+ and compare it through held-fixed layers."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_graph_inputs as projection
from . import stable_history_recovery_replay as recovery
from . import stable_turf_v4_history_repair_diagnostics as baseline

c, flat, v4 = projection.c, projection.flat, projection.v4
v3, v2, study, native = v4.v3, v4.v3.original, v4.study, v4.native
KEYS, HEADS, LABELS = projection.KEYS, projection.HEADS, projection.LABELS
OUT, ARMS = projection.OUT, projection.ARMS
CURRENT, CANDIDATE = ARMS
PUBLIC, ANCHOR = "v16", "2026-07-01"
PRICE_MUTATION = v4.train.hurdle.baseline.deployed.PRICE_MUTATION


def _graph(rows, models, transport, shifts):
    members = [
        flat._predict(*_with_rows(models[name], rows))[HEADS].to_numpy(float)
        for name in v2.STREAMS
    ]
    trunk = v2._compose(*members)
    weighted = v3._apply(rows, trunk, transport)
    final = v4._apply(rows, weighted, shifts)
    native.Field(rows, final).check(final)
    return {"v2": trunk, "v3": weighted, "v4": final}


def _with_rows(artifact, rows):
    model, inputs = artifact
    return model, rows, inputs


def _current(vintage, anchor, source_files):
    result = {}
    for stream in v2.STREAMS:
        record = vintage[stream][anchor]
        for path in record.values():
            flat._checked_file(Path(path), source_files[path], {})
        weights = lgb.Booster(model_file=record["model.txt"])
        spec = c.read(record["model-inputs.json"])
        result[stream] = (weights, spec)
    return result


def _report(rows, name, *, raw=False):
    judge = study.Scores(rows)
    events = {
        arm: judge.events(
            rows[[f"{name}_{arm}_{head}" for head in HEADS]].to_numpy(float)
        )
        for arm in (ARMS if raw else (*ARMS, PUBLIC))
    }
    output = {
        "long_vs_registered": judge.compare(
            events[CURRENT], events[CANDIDATE], intervals=True
        )
    }
    if not raw:
        for source in ARMS:
            output[f"{source}_vs_public"] = judge.compare(
                events[PUBLIC], events[source], intervals=True
            )
    return output


def _row_records(target, predictions):
    data = target[[*KEYS, *LABELS]].copy()
    for arm, forecasts in predictions.items():
        for stage, p in forecasts.items():
            data = data.assign(
                **{f"{stage}_{arm}_{head}": p[:, i] for i, head in enumerate(HEADS)}
            )
    return data


@threadpool_limits.wrap(limits=1)
def train(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, projection.__file__, v4.train.__file__)
    }
    plan = read(store.root / "registration.json", "registration_sha", pins)
    inputs = read(store.root / "inputs.json", "input_sha", pins)
    c.require(
        inputs["registration_sha"] == plan["registration_sha"]
        and inputs["full_rival_feature_parity"]["matched_bitwise"]
        and plan["comparison"] == list(ARMS),
        "V4_LONG_GRAPH_FROZEN_INPUT",
    )
    coefficients = c.read(
        flat._checked_file(
            store.root / "registered-vintages.json",
            inputs["files"]["registered-vintages.json"],
            pins,
        )
    )
    training, archived = [
        flat.production._table(store.root / path, inputs["files"][path], pins)
        for path in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    ]
    v4_report = read(study.OUT / "report.json", "report_sha", pins)
    v4_names = {f"candidate_{name}": f"registered_v4_witness_{name}" for name in HEADS}
    v4_path = flat._checked_file(
        study.OUT / "frozen-candidate.parquet", v4_report["forecast_sha"], pins
    )
    v4_reference = pd.read_parquet(v4_path, columns=[*KEYS, *v4_names]).rename(
        columns=v4_names
    )
    c.require(
        len(training) == inputs["training_rows"]
        and archived.race_id.nunique() == inputs["archive_races"],
        "V4_LONG_GRAPH_FROZEN_CENSUS",
    )
    registration = c.seal(
        {
            "plan_sha": plan["registration_sha"],
            "input_sha": inputs["input_sha"],
            "architecture": plan["architecture"],
            "folds": plan["folds"],
            "files": dict(pins),
            "scope": "Change v2 fitting horizon only, hold actual v3/v4 graph layer weights at their corresponding vintage.",
        },
        "registration_sha",
    )
    store.write_json("fit-registration.json", registration)
    schedule = v4.train.policy()
    pair = {
        **schedule,
        "history_from": {
            **schedule["history_from"],
            "flat": plan["candidate_training_start"],
        },
    }
    current_pool = flat._order(
        training.loc[training.race_date.ge(plan["control_training_start"])]
    )
    horizon = training.race_date.max()
    outcomes, reports = [], {}
    bounds = plan["folds"]
    for rules in (bounds[-1], *bounds[:-1]):
        stamp = rules["anchor"]
        learn, tune = v4.train._split(training, "flat", rules, pair, horizon)
        date_ = date.fromisoformat(stamp)
        current = _current(coefficients["models"], stamp, plan["fixed_source_files"])
        fit, files = {}, {}
        if stamp == ANCHOR:
            checked = {}
            restored_learn, restored_tune = v4.train._split(
                current_pool, "flat", rules, schedule, horizon
            )
            pd.testing.assert_frame_equal(
                tune[KEYS].reset_index(drop=True),
                restored_tune[KEYS].reset_index(drop=True),
            )
            for stream in v2.STREAMS:
                model, spec = v4.train._fit_flat(
                    restored_learn, restored_tune, plan["architecture"][stream], date_
                )
                ref, known = current[stream]
                checked[stream] = {
                    "model_identical": model.model_to_string() == ref.model_to_string(),
                    "same_categories": spec["cat_maps"] == known["cat_maps"],
                    "temperature_max_absolute_difference": float(
                        np.max(
                            np.abs(
                                np.asarray(spec["temperatures"])
                                - np.asarray(known["temperatures"])
                            )
                        )
                    ),
                }
            store.write_json(
                "control-parity.json",
                c.seal(
                    {
                        "registration_sha": registration["registration_sha"],
                        "anchor": stamp,
                        "train_rows": len(restored_learn),
                        "calibration_rows": len(restored_tune),
                        "model_checks": checked,
                    },
                    "parity_sha",
                ),
            )
            c.require(
                all(
                    x["model_identical"]
                    and x["same_categories"]
                    and x["temperature_max_absolute_difference"] <= 1e-12
                    for x in checked.values()
                ),
                "V4_LONG_GRAPH_REGENERATED_CONTROL",
            )
        for stream in v2.STREAMS:
            model, spec = v4.train._fit_flat(
                learn, tune, plan["architecture"][stream], date_
            )
            series = f"fits/{stamp}/{stream}"
            weights = store.write_bytes(
                f"{series}/model.txt", model.model_to_string().encode()
            )
            settings = store.write_json(f"{series}/model-inputs.json", spec)
            files[stream] = {
                f.name: {
                    "path": str(f.relative_to(store.root)),
                    "sha256": c.file_sha(f),
                }
                for f in (weights, settings)
            }
            c.require(
                spec["numeric"] == plan["architecture"][stream]["numeric"],
                "V4_LONG_GRAPH_CANDIDATE_MODEL_SCHEMA",
            )
            fit[stream] = lgb.Booster(model_file=str(weights)), spec
        target = archived.loc[
            archived.race_date.ge(stamp) & archived.race_date.lt(rules["next_anchor"])
        ].reset_index(drop=True)
        third, fourth = coefficients["v3"][stamp], coefficients["v4"][stamp]
        products = {
            arm: _graph(target, trees, third, fourth)
            for arm, trees in zip(ARMS, (current, fit), strict=True)
        }
        attempts = {
            arm: _graph(target.assign(**PRICE_MUTATION), trees, third, fourth)
            for arm, trees in zip(ARMS, (current, fit), strict=True)
        }
        for arm in ARMS:
            for phase in products[arm]:
                np.testing.assert_array_equal(
                    products[arm][phase], attempts[arm][phase]
                )
        outcomes.append(_row_records(target, products))
        reports[stamp] = c.seal(
            {
                "fit_registration": registration["registration_sha"],
                "source_window": rules,
                "training_races": int(learn.race_id.nunique()),
                "training_rows": len(learn),
                "training_first": learn.race_date.min(),
                "training_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "test_races": int(target.race_id.nunique()),
                "files": files,
            },
            "fold_sha",
        )
        store.write_json(f"folds/{stamp}/receipt.json", reports[stamp])
        print(
            stamp,
            len(learn),
            target.race_id.nunique(),
            "two actual v2 component fits",
            flush=True,
        )
    combined = flat._order(pd.concat(outcomes, ignore_index=True))
    pd.testing.assert_frame_equal(combined[KEYS], archived[KEYS], check_dtype=False)
    joined = flat._join(combined, v4_reference, v4_names.values())
    witness_score = study.Scores(joined)
    expected = witness_score.events(joined[list(v4_names.values())].to_numpy(float))
    actual = witness_score.events(
        joined[[f"v4_{CURRENT}_{h}" for h in HEADS]].to_numpy(float)
    )
    v4_lineage = witness_score.compare(expected, actual, intervals=True)
    saved = store.write_parquet("raw-predictions.parquet", joined)
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_actual_fits": 2 * len(bounds),
                "control_parity_actual_fits": 2,
                "archived_reused_races": int(joined.race_id.nunique()),
                "actual_same_input_studies": {
                    name: _report(joined, name, raw=True) for name in ("v2", "v3", "v4")
                },
                "rebuilt_archive_control_vs_original_archival_witness": v4_lineage,
                "folio": {
                    stamp: report["fold_sha"] for stamp, report in reports.items()
                },
                "same_day_jra_odds_mutation_bitwise": True,
                "previously_unused_test_dates": [],
                "files": {saved.name: c.file_sha(saved)},
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


def _case(store, pins):
    read = flat.production._doc
    plan = read(store.root / "registration.json", "registration_sha", pins)
    source = read(store.root / "inputs.json", "input_sha", pins)
    fit = read(store.root / "fit-registration.json", "registration_sha", pins)
    evidence = read(store.root / "raw-report.json", "report_sha", pins)
    fold = read(store.root / f"folds/{ANCHOR}/receipt.json", "fold_sha", pins)
    c.require(
        evidence["registration_sha"]
        == fit["registration_sha"]
        == fold["fit_registration"]
        and fit["plan_sha"] == plan["registration_sha"] == source["registration_sha"]
        and evidence["folio"][ANCHOR] == fold["fold_sha"]
        and evidence["same_day_jra_odds_mutation_bitwise"],
        "V4_LONG_GRAPH_NATIVE_CANDIDATE",
    )
    coefficients = c.read(
        flat._checked_file(
            store.root / "registered-vintages.json",
            source["files"]["registered-vintages.json"],
            pins,
        )
    )
    result = {}
    for stream, files in fold["files"].items():
        artifact = {
            name: flat._checked_file(store.root / meta["path"], meta["sha256"], pins)
            for name, meta in files.items()
        }
        result[stream] = (
            lgb.Booster(model_file=str(artifact["model.txt"])),
            c.read(artifact["model-inputs.json"]),
        )
    return (
        evidence,
        coefficients,
        _current(coefficients["models"], ANCHOR, plan["fixed_source_files"]),
        result,
    )


@threadpool_limits.wrap(limits=1)
def replay(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, native.__file__, baseline.__file__)
    }
    evidence, coefficients, incumbent, candidate = _case(store, pins)
    third, fourth = coefficients["v3"][ANCHOR], coefficients["v4"][ANCHOR]
    witness = read(baseline.OUT / "report.json", "report_sha", pins)
    saved = flat.production._table(
        baseline.OUT / "matched-runners.parquet",
        witness["files"]["matched-runners.parquet"],
        pins,
    )
    history = read(recovery.OUT / "report.json", "report_sha", pins)
    raw_public_ref = flat.production._table(
        recovery.OUT / "recovered-base.parquet",
        history["files"]["recovered-base.parquet"],
        pins,
    )
    release, companions = flat.production.load(pins)
    c.require(
        history["active_graph"] == release["release_sha"], "V4_LONG_GRAPH_NATIVE_PUBLIC"
    )
    v4_report = read(study.OUT / "report.json", "report_sha", pins)
    original = flat.production._table(
        study.OUT / "frozen-candidate.parquet",
        v4_report["forecast_sha"],
        pins,
    )
    target = flat._join(saved[KEYS], original, LABELS)
    dates = sorted(target.race_date.unique())
    c.require(
        target.race_id.nunique() == 57 and len(dates) == 6,
        "V4_LONG_GRAPH_NATIVE_CENSUS",
    )
    source = baseline.history.Archive(pins)
    register = c.seal(
        {
            "raw_fit_sha": evidence["report_sha"],
            "archive": history["report_sha"],
            "witness": witness["report_sha"],
            "source_files": dict(pins),
            "only_v2_lookback_window_changes": True,
            "authentic_reused_days": dates,
            "app_changes": False,
        },
        "registration_sha",
    )
    store.write_json("native-registration.json", register)

    records, references = [], {}
    now = datetime.now(UTC)
    for stamp, rows in target.groupby("race_date", sort=True):
        rows = rows.reset_index(drop=True)
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(source.morning["days"][stamp]["cutoff"])
        current_card, form, role = source.project(day, rows[KEYS])
        c.require(role == "saved_morning_original", "V4_LONG_GRAPH_NATIVE_EDITION")
        sizes = flat.refinement.odds.sizes_from_ids(current_card.race_id.to_numpy())
        card = flat._order(native._projection(current_card, sizes, form, day))
        pd.testing.assert_frame_equal(card[KEYS], rows[KEYS], check_dtype=False)
        fixed = _graph(card, incumbent, third, fourth)["v4"]
        extended = _graph(card, candidate, third, fourth)["v4"]
        for model, raw in ((incumbent, fixed), (candidate, extended)):
            np.testing.assert_array_equal(
                raw, _graph(card.assign(**PRICE_MUTATION), model, third, fourth)["v4"]
            )
        names = [
            f"repaired_{stage}_{model}_{head}"
            for stage, model in (("raw", "v4"), ("corrected", "v4"), ("public", "v16"))
            for head in HEADS
        ]
        expected = flat._join(rows[KEYS], saved, names)
        np.testing.assert_allclose(
            fixed, expected[[f"repaired_raw_v4_{h}" for h in HEADS]], rtol=0, atol=2e-12
        )
        raw = rows[KEYS].assign(
            track_code=1,
            **{
                **dict(zip(HEADS, fixed.T, strict=True)),
                **{
                    f"candidate_{name}": extended[:, index]
                    for index, name in enumerate(HEADS)
                },
            },
        )
        dirt = companions["dirt"][1]
        wanted = pd.concat(
            (raw, dirt.loc[dirt.race_date.eq(stamp), KEYS].assign(track_code=2)),
            ignore_index=True,
        )

        def estimate(all_rows, history_rows, fields, publish_day, _unused):
            rebuilt = flat._order(
                native._projection(all_rows, fields, history_rows, publish_day)
            )
            base = _graph(rebuilt, incumbent, third, fourth)["v4"]
            alternative = _graph(rebuilt, candidate, third, fourth)["v4"]
            return rebuilt[KEYS], base, alternative

        with patch.object(native, "_estimate", side_effect=estimate):
            revised, refs = native._run_day(
                day,
                cutoff,
                now,
                source.saved[stamp],
                wanted,
                {"release": release, "layers": []},
                rehearsal=True,
            )
        c.require(
            refs == source.traces[f"{day}/live_history"],
            "V4_LONG_GRAPH_NATIVE_RECEIPT_DRIFT",
        )
        corrected_fields = [
            f"{arm}_{head}" for arm in ("v3", "campaign", "v16") for head in HEADS
        ]
        result = flat._join(rows[KEYS], revised, corrected_fields)
        np.testing.assert_allclose(
            result[[f"v3_{h}" for h in HEADS]],
            expected[[f"repaired_corrected_v4_{h}" for h in HEADS]],
            atol=2e-12,
            rtol=0,
        )
        np.testing.assert_array_equal(
            result[[f"v16_{h}" for h in HEADS]],
            expected[[f"repaired_public_v16_{h}" for h in HEADS]],
        )
        public = flat._join(rows[KEYS], raw_public_ref, HEADS)
        tape = rows.assign(
            **{
                **{f"raw_{CURRENT}_{h}": fixed[:, i] for i, h in enumerate(HEADS)},
                **{f"raw_{CANDIDATE}_{h}": extended[:, i] for i, h in enumerate(HEADS)},
                **{f"raw_{PUBLIC}_{h}": public[h] for h in HEADS},
                **{f"corrected_{CURRENT}_{h}": result[f"v3_{h}"] for h in HEADS},
                **{
                    f"corrected_{CANDIDATE}_{h}": result[f"campaign_{h}"] for h in HEADS
                },
                **{f"corrected_{PUBLIC}_{h}": result[f"v16_{h}"] for h in HEADS},
            }
        )
        records.append(tape)
        references[stamp] = refs
        print(
            stamp, tape.race_id.nunique(), "eligible exact saved v4 fields", flush=True
        )
    compared = flat._order(pd.concat(records, ignore_index=True))
    tape = store.write_parquet("native-predictions.parquet", compared)
    return store.write_json(
        "native-report.json",
        c.seal(
            {
                "registration_sha": register["registration_sha"],
                "raw": _report(compared, "raw"),
                "corrected": _report(compared, "corrected"),
                "reused_saved_races": int(compared.race_id.nunique()),
                "new_final_evaluation_dates": [],
                "source_history": references,
                "same_day_win_place_odds_mutation_bitwise": True,
                "signed_v4_before_and_after_parity": True,
                "public_v16_witness_bitwise": True,
                "dirt_forecasts_bitwise_preserved": True,
                "files": {tape.name: c.file_sha(tape)},
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print((train if args.mode == "train" else replay)(args.output), flush=True)
