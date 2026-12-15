"""Replay every saved native fit and compare only with frozen legacy-own outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.metrics import evaluate_predictions
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import evaluate as evaluate_module
from horseracing_training.source_exclusive180 import runner
from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
    require,
)

from .export import file_sha, safe_progress


def replay(reg, frame):
    root = Path(reg["artifact_root"])
    predictions, audits = {}, []
    eligible = runner._eligible(frame)
    for job in reg["jobs"]:
        key = runner.job_id(job)
        done = runner.read(root / "completed" / (key + ".json"))
        require(
            done["receipt_sha"]
            == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"})
            and done["status"] == "COMPLETED"
            and done["job"] == job
            and done["registration_sha"] == reg["registration_sha"],
            "QUALITY_COMPLETED_RECEIPT_INVALID",
        )
        prefix = Path(done["output"])
        require(
            not prefix.is_absolute()
            and len(prefix.parts) == 3
            and prefix.parts[0] == "attempts"
            and prefix.parts[1].isdigit()
            and prefix.parts[2] == "fit",
            "QUALITY_OUTPUT_PATH_INVALID",
        )
        require(
            set(done["files"]) == {str(prefix / name) for name in runner.FIT_FILES},
            "QUALITY_FIT_FILE_SET_INVALID",
        )
        for name, expected in done["files"].items():
            require(file_sha(root / name) == expected, "QUALITY_FIT_BYTES_CHANGED")
        path = root / prefix
        manifest = runner.read(path / "manifest.json")
        require(
            manifest["manifest_sha"]
            == identity_sha({k: v for k, v in manifest.items() if k != "manifest_sha"})
            and manifest["job"] == job
            and manifest["source_contract_sha"] == CONTRACT_SHA
            and manifest["registration_sha"] == reg["registration_sha"]
            and manifest["legacy_mapping_dependency"] is False
            and manifest["smoke"] is False,
            "QUALITY_NATIVE_MANIFEST_INVALID",
        )
        numeric, categorical = runner.features_for(job["head"])
        require(
            manifest["numeric"] == numeric
            and manifest["categorical"] == categorical
            and manifest["training_cutoff"] == f"{job['year'] - 1}-12-31"
            and manifest["params"] == {**runner.FIXED_PARAMS, "seed": job["seed"]}
            and manifest["rounds"] == 300
            and manifest["runtime"] == reg["runtime"],
            "QUALITY_FIT_DESIGN_CHANGED",
        )
        target = eligible.loc[
            pd.to_datetime(eligible.race_date).dt.year.eq(job["year"])
        ].reset_index(drop=True)
        saved = pd.read_parquet(path / "predictions.parquet")
        keys = [
            "race_id",
            "horse_id",
            "horse_number",
            "race_date",
            "won",
            "finish_order",
            "result_status",
            "odds",
            "field_size",
        ]
        require(
            saved[keys].reset_index(drop=True).equals(target[keys]),
            "QUALITY_TARGET_FIELDS_CHANGED",
        )
        native = lgb.Booster(model_file=str(path / "model.txt"))
        require(
            native.feature_name() == numeric + categorical
            and native.current_iteration() == manifest["actual_iterations"],
            "QUALITY_NATIVE_PROFILE_CHANGED",
        )
        got = native.predict(design_matrix(target, manifest), num_threads=1)
        difference = float(np.max(np.abs(got - saved.p_raw.to_numpy(float))))
        require(
            np.isfinite(got).all()
            and ((got >= 0) & (got <= 1)).all()
            and difference <= 1e-12,
            "QUALITY_NATIVE_REPLAY_FAILED",
        )
        group = (job["year"], job["head"])
        predictions.setdefault(group, []).append(saved)
        audits.append(
            {
                "job": job,
                "receipt_sha": done["receipt_sha"],
                "rows": len(saved),
                "native_max_abs_diff": difference,
            }
        )
    result = {}
    for group, members in predictions.items():
        expected = 15 if group[0] == 2026 and group[1].startswith("win") else 3
        require(len(members) == expected, "QUALITY_SEED_POPULATION_DIFFERS")
        combined = members[0].drop(columns=["seed"]).copy()
        combined["p_raw"] = np.mean(
            [part.p_raw.to_numpy(float) for part in members], axis=0
        )
        result[group] = combined
    return result, audits


def evaluate(registration, out):
    reg = runner.validate_registration(registration)
    root = Path(reg["artifact_root"])
    require(
        runner.read(root / "complete.json")["registration_sha"]
        == reg["registration_sha"],
        "TRAINING_NOT_COMPLETE",
    )
    output = ArtifactStore(Path(out).absolute())
    frame = pd.read_parquet(reg["rows_path"])
    candidates, audit = replay(reg, frame)
    safe_progress("ALL_NATIVE_FITS_REPLAYED", fits=len(audit))
    refs = reg["evaluation_references"]
    for value in refs.values():
        require(
            value["generation_input"] is False
            and file_sha(value["path"]) == value["file_sha"],
            "LEGACY_OWN_REFERENCE_CHANGED",
        )
    # All legacy values below stay on the evaluation side of the data boundary.
    old_inputs = pd.read_parquet(refs["v5_own_inputs"]["path"])
    old_predictions = pd.read_parquet(refs["v5_own_predictions"]["path"])
    labels = [
        "race_id",
        "horse_id",
        "horse_number",
        "won",
        "odds",
        "field_size",
        "race_ok",
        "result_status",
        "finish_order",
    ]
    control = old_predictions.merge(
        old_inputs[labels],
        on=["race_id", "horse_id"],
        how="left",
        validate="one_to_one",
    )
    old_heads = pd.read_parquet(refs["independent_heads_own_predictions"]["path"])
    old_heads = old_heads.rename(columns={"n": "field_size"})
    reports, states = {}, {}
    for head in runner.HEADS:
        comparisons = {}
        for year in range(2019, 2027):
            candidate = candidates[(year, head)]
            if head.startswith("win"):
                reference = control.loc[
                    pd.to_datetime(control.race_date).dt.year.eq(year)
                ].copy()
                report = evaluate_module.compare_saved(candidate, reference)
            else:
                reference = old_heads.loc[
                    pd.to_datetime(old_heads.race_date).dt.year.eq(year)
                ].copy()
                reference["p_raw"] = reference["candidate_" + head]
                through = evaluate_module.BINARY_HEAD_GATE["evaluation_through"]
                candidate = candidate.loc[
                    pd.to_datetime(candidate.race_date).le(through)
                ].copy()
                reference = reference.loc[
                    pd.to_datetime(reference.race_date).le(through)
                ].copy()
                report = evaluate_module.compare_binary_saved(
                    candidate, reference, head=head
                )
            comparisons[str(year)] = report
            output.write_parquet(f"predictions/{head}/{year}.parquet", candidate)
        reports[head] = comparisons
        states[head] = comparisons["2026"]["status"]
    increment = evaluate_module.compare_saved(
        candidates[(2026, "win100")], candidates[(2026, "win77")]
    )
    report = {
        "status": "PASS"
        if any(states[h] == "PASS" for h in ("win77", "win100"))
        else "FAIL",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "registration_sha": reg["registration_sha"],
        "heads": states,
        "comparisons": reports,
        "pure100_vs_pure77": increment,
        "fit_audit": audit,
        "fits": len(audit),
        "new_fits": 0,
        "historical_point_in_time_proven": False,
        "prospective_roi_proven": False,
        "statistical_superiority_claimed": False,
        "reference_reinferred_on_native_input": False,
        "source_hash": file_sha(__file__),
        "current_metrics": {
            head: evaluate_predictions(candidates[(2026, head)])
            for head in ("win77", "win100")
        },
    }
    output.write_json("report.json", report)
    safe_progress("QUALITY_COMPLETE", status=report["status"], heads=states)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.registration, args.out)


if __name__ == "__main__":
    main()
