"""Freeze the unchanged V84 frames and prove calendar-quarter routing and Q1 reuse."""
# ruff: noqa: E402 -- materials constrains native threads before numerical imports.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("quarterly_refresh_prepare_materials", HERE / "materials.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
import numpy as np
import pandas as pd

ROOT, V, OUT, QA, PLAN = M.ROOT, M.V, M.OUT, M.QA, M.PLAN
KEYS, YEARS, SEEDS, COHORTS, CONFIG = M.KEYS, M.YEARS, M.SEEDS, M.COHORTS, M.CONFIG
sha, read, write, verify_mapping = M.sha, M.read, M.write, M.verify_mapping
assert_original_unchanged = M.assert_original_unchanged
ANNUAL_ROLE = "annual_reuse"
MAIN_ROLE = "quarterly_expanding"
REPLAY_ROLE = "frozen_july_diagnostic"
ROUTE_COLUMNS = KEYS + ["race_date", "year", "model_cutoff", "reuse_annual", "schedule_role"]


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def _mapping_paths(values, base=None):
    return [Path(ROOT if base is None else base) / name for name in values]


def parent_evidence():
    """Validate every original V completion/protocol/input/frozen-output binding."""
    complete, protocol = read(V / "completion-validation.json"), read(V / "protocol.json")
    if (complete["status"] != "PASS" or complete["independent_preflight"] != "PASS"
            or complete["independent_full"] != "PASS" or complete["saved_body_selfcheck"] != "PASS"
            or complete["protocol_sha256"] != sha(V / "protocol.json")
            or complete["can_adopt"] or complete["eligible_for_verdict"]
            or complete["saved_control_bodies"] != 48):
        raise ValueError("Original V84 complete/independent provenance differs")
    if read(V / "protocol-sha256.json")["sha256"] != sha(V / "protocol.json"):
        raise ValueError("Original V84 protocol sidecar differs")
    bindings = protocol["input_and_source_sha256"]
    outputs = read(V / "completion-output-sha256.json")
    frozen = read(V / "frozen-source-sha256.json")
    summary = read(V / "input-summary.json")
    if summary["status"] != "PASS" or summary["observations"] != 747430:
        raise ValueError("Original V observation pool differs")
    prepared = summary["prepared_sha256"]
    for values, base in ((bindings, ROOT), (outputs, ROOT), (frozen, V), (prepared, V)):
        verify_mapping(values, base)
    for cohort, (_, rows, races) in COHORTS.items():
        if (summary["cohorts"][cohort]["rows"], summary["cohorts"][cohort]["races"]) != (rows, races):
            raise ValueError("Original V cohort receipt differs")
    paths = [V / name for name in ("completion-validation.json", "protocol.json", "protocol-sha256.json",
        "completion-output-sha256.json", "frozen-source-sha256.json", "input-summary.json")]
    return sorted(set(paths + _mapping_paths(bindings) + _mapping_paths(outputs)
                      + _mapping_paths(frozen, V) + _mapping_paths(prepared, V)))


def source_paths():
    helper = ROOT / "scripts/roi_explore/first3f_scarcity_recheck_20261103/dependencies.py"
    dependency = M.module("quarterly_refresh_dependency_closure", helper)
    modules = {"materials": HERE / "materials.py", "prepare": Path(__file__),
        "models143": Path(M.models143.__file__), "models142": Path(M.base.__file__),
        "legacy": Path(M.base.legacy.__file__)}
    paths = [Path(__file__), HERE / "materials.py",
        ROOT / "scripts/tests/test_quarterly_refresh_materials_20261106.py",
        ROOT / "scripts/tests/test_quarterly_refresh_prepare_20261106.py",
        PLAN, helper, ROOT / "scripts/roi_explore/track_variant_20261104/run.py"]
    return sorted(set(paths + dependency.local_closure(modules)))


def old_control_dirs(year, seed):
    return {"control": ROOT / "artifacts/143-existing-feature-roi/weighted_models" / f"seed_{seed:02}" / f"year_{year}" / "weighted_baseline",
            "static": ROOT / "artifacts/speed-state-20261104/fits" / f"year_{year}" / "static" / f"seed_{seed:02}"}


def input_paths():
    paths = parent_evidence() + [M.WEIGHTS]
    for year in YEARS:
        for seed in SEEDS:
            for folder in [M.annual_member_dir(year, seed), *old_control_dirs(year, seed).values()]:
                paths.extend(folder / name for name in ("model.txt", "receipt.json", "feature_spec.json", "predictions.parquet"))
    return sorted(set(paths))


def frame_summary(frame):
    values = M.dates(frame)
    return {"rows": len(frame), "races": int(frame.race_id.nunique()), "days": int(values.nunique()),
        "min_date": None if frame.empty else values.min().date().isoformat(),
        "max_date": None if frame.empty else values.max().date().isoformat(), "key_sha256": M.key_sha(frame)}


def routing_long(frame):
    target = frame.loc[frame.year.isin(YEARS)].reset_index(drop=True)
    result = target[KEYS + ["race_date", "year"]].copy()
    result["model_cutoff"] = result.race_date.map(M.quarter_start)
    result["reuse_annual"] = result.model_cutoff.isin(M.ANNUAL_CUTOFFS)
    for cutoff in result.model_cutoff.unique():
        M.validate_cutoff(cutoff)
    result["schedule_role"] = np.where(result.reuse_annual, ANNUAL_ROLE, MAIN_ROLE)
    return result[ROUTE_COLUMNS]


def routing_replay(frame):
    result = frame[KEYS + ["race_date", "year"]].copy()
    if not M.dates(frame).ge(pd.Timestamp(M.REPLAY_CUTOFF)).all():
        raise ValueError("Replay target predates frozen July cutoff")
    result["model_cutoff"], result["reuse_annual"], result["schedule_role"] = M.REPLAY_CUTOFF, False, REPLAY_ROLE
    return result[ROUTE_COLUMNS]


def validate_replay(frame):
    """Validate frozen replay whole fields using official payout winner labels."""
    payout = frame.payout_yen.to_numpy(float)
    if (not np.isfinite(payout).all() or np.any(payout < 0)
            or not frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all()):
        raise ValueError("Official replay payout and winner teacher disagree")
    # The saved replay won column is a placeholder and remains byte unchanged.
    # A temporary validation view uses the already saved official y_win teacher.
    checked = frame.copy()
    checked["won"] = frame.y_win
    M.base.validate_races(checked)


def cutoff_schedule(frame, replays):
    result = {}
    for cutoff in M.ANNUAL_CUTOFFS + M.CUTOFFS:
        train = M.train_slice(frame, cutoff)
        M.base.validate_races(train)
        role = ANNUAL_ROLE if cutoff in M.ANNUAL_CUTOFFS else MAIN_ROLE
        if cutoff == M.REPLAY_CUTOFF:
            role = REPLAY_ROLE
            target = pd.concat(list(replays.values()), ignore_index=True)
        else:
            target = M.quarter_slice(frame, cutoff)
        if target.empty:
            raise ValueError(f"Registered cutoff has no target: {cutoff}")
        result[cutoff] = {"cutoff": cutoff, "next_quarter": M.next_quarter(cutoff), "schedule_role": role,
            "reuse_annual": role == ANNUAL_ROLE, "train": frame_summary(train), "target": frame_summary(target),
            "train_rule": "race_date<cutoff", "target_rule": "frozen July replay" if role == REPLAY_ROLE else "cutoff<=race_date<next_quarter"}
        if role == REPLAY_ROLE:
            result[cutoff]["target_cohorts"] = {key: frame_summary(value) for key, value in replays.items()}
    return {"version": 1, "cutoffs": result, "main_cutoffs": list(M.MAIN_CUTOFFS),
            "replay_cutoff": M.REPLAY_CUTOFF, "annual_cutoffs": list(M.ANNUAL_CUTOFFS),
            "main_new_fits": 66, "replay_new_fits": 3, "october2026_update_verified": False}


def _matrix_sha(frame, maps):
    matrix = M.models143.design_matrix(frame, maps, M.NUM)
    return hashlib.sha256(memoryview(np.ascontiguousarray(matrix))).hexdigest()


def _verify_receipt(folder):
    receipt = read(folder / "receipt.json")
    verify_mapping(receipt["hashes"], folder)
    return receipt


def annual_reuse_proof(frame, oof):
    """Prove Jan date/year set/order/maps/x/weights identity to saved V annual fits."""
    years, controls, matched = {}, {}, {}
    for year in YEARS:
        cutoff = f"{year}-01-01"
        train = M.train_slice(frame, cutoff)
        old_train = frame.loc[frame.year.lt(year)].reset_index(drop=True)
        assert_original_unchanged(old_train, train)
        M.base.validate_races(train)
        maps, old_maps = M.base.category_maps(train), M.base.category_maps(old_train)
        weights, info = M.select_weights(train, oof)
        old_weights, old_info = M.models143.training_weights(old_train, oof)
        if maps != old_maps or weights.tobytes() != old_weights.tobytes() or info != old_info:
            raise ValueError("January maps/weight vector differs from original annual recipe")
        xsha, old_xsha = _matrix_sha(train, maps), _matrix_sha(old_train, old_maps)
        if xsha != old_xsha:
            raise ValueError("January float32 design matrix bytes differ")
        members = {}
        for seed in SEEDS:
            folder = M.annual_member_dir(year, seed)
            receipt = _verify_receipt(folder)
            spec = read(folder / "feature_spec.json")
            params = dict(M.base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")
            if (receipt["year"] != year or receipt["seed"] != seed or receipt["rounds"] != 300
                    or receipt["train_rows"] != len(train) or receipt["training_cutoff"] != str(train.race_date.max())
                    or receipt["train_key_sha256"] != M.key_sha(train) or receipt["weight_info"] != info
                    or spec["features"] != M.NUM or spec["cats"] != M.CAT or spec["feature_order"] != M.FEATURES
                    or spec["cat_maps"] != maps or spec["params"] != params
                    or spec["weight_vector_sha256"] != info["vector_sha256"]):
                raise ValueError("Saved original V annual member differs from January proof")
            matched[str((folder / "receipt.json").relative_to(ROOT))] = sha(folder / "receipt.json")
            members[str(seed)] = {"source_dir": str(folder.relative_to(ROOT)),
                "sha256": {name: sha(folder / name) for name in ("receipt.json", "model.txt", "feature_spec.json", "predictions.parquet")},
                "params": params, "rounds": 300}
            for arm, old_folder in old_control_dirs(year, seed).items():
                _verify_receipt(old_folder)
                controls[str((old_folder / "receipt.json").relative_to(ROOT))] = sha(old_folder / "receipt.json")
                if arm == "control":
                    matched[str((old_folder / "receipt.json").relative_to(ROOT))] = sha(old_folder / "receipt.json")
        years[str(year)] = {"cutoff": cutoff, "train": frame_summary(train), "same_date_and_year_filter_rows_order_bits": True,
            "whole_fields_validated": True, "maps": maps, "maps_sha256": hashlib.sha256(M.canonical(maps).encode()).hexdigest(),
            "float32_design_sha256": xsha, "original_float32_design_sha256": old_xsha,
            "weight_info": info, "weight_vector_byte_equal": True,
            "fixed_oof_teacher": "year-1 for registered2019..2025; unavailable rows neutral1",
            "members": members}
    if len(controls) != 48 or len(matched) != 48:
        raise ValueError("Expected48 historical control/static and48 matched annual77/V receipts")
    return {"status": "PASS", "years": years, "old48_control_receipt_sha256": controls,
        "old48_control_receipts_scope": "historical77 plus uncorrected static84; parent provenance only",
        "matched_annual_receipt_sha256": matched,
        "matched_annual_receipts_scope": "comparison baseline77 and corrected V84, each8years times3seeds",
        "reused_V_annual_bodies": 24, "q1_new_fits": 0, "parent_completion_sha256": sha(V / "completion-validation.json")}


def prepare(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    paths = sorted(set(source_paths() + input_paths()))
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings,
        "prepare_invocations": 1, "source_freeze_before_numeric_reads": True})
    frozen = out / "prepare-source"
    frozen.mkdir()
    frozen_bindings = {}
    for path in source_paths():
        target = frozen / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, target.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        frozen_bindings[str(target.relative_to(out))] = sha(target)
    write(out / "prepare-source-sha256.json", frozen_bindings)
    cohorts, frames = {}, {}
    for cohort, (name, rows, races) in COHORTS.items():
        with (V / name).open("rb") as source, (out / name).open("xb") as destination:
            shutil.copyfileobj(source, destination)
        if sha(V / name) != sha(out / name):
            raise ValueError("Original parquet copy bytes changed")
        original, saved = pd.read_parquet(V / name), pd.read_parquet(out / name)
        assert_original_unchanged(original, saved)
        if len(saved) != rows or saved.race_id.nunique() != races:
            raise ValueError("Original cohort population changed")
        if cohort == "long":
            M.base.validate_races(saved)
        else:
            validate_replay(saved)
        if not M.dates(saved).dt.year.eq(saved.year).all():
            raise ValueError("Original calendar date/year mismatch")
        cohorts[cohort] = {**frame_summary(saved), "old_all_columns_float_bits_dtypes_unchanged": True,
            "parquet_byte_equal": True, "sha256": sha(out / name), "columns": list(saved.columns)}
        frames[cohort] = saved
    frame = frames["long"]
    target = frame.loc[frame.year.isin(YEARS)].reset_index(drop=True)
    evaluation = frame_summary(target)
    if (evaluation["rows"], evaluation["races"], evaluation["days"]) != (343883, 24855, 807):
        raise ValueError("Fixed long evaluation population changed")
    if (cohorts["long"]["min_date"], cohorts["long"]["max_date"]) != ("2007-01-06", "2026-06-21"):
        raise ValueError("Actual original training date range changed")
    schedule = cutoff_schedule(frame, {key: frames[key] for key in ("judged389", "nearpost21")})
    write(out / "cutoff-schedule.json", schedule)
    routes = {"model-routing-long.parquet": routing_long(frame),
        **{f"model-routing-{key}.parquet": routing_replay(frames[key]) for key in ("judged389", "nearpost21")}}
    for name, route in routes.items():
        save(out / name, route)
        assert_original_unchanged(route, pd.read_parquet(out / name))
    proof = annual_reuse_proof(frame, pd.read_parquet(M.WEIGHTS))
    write(out / "annual-reuse-proof.json", proof)
    verify_mapping(bindings)
    verify_mapping(frozen_bindings, out)
    outputs = {str(path.relative_to(out)): sha(path) for path in sorted(out.rglob("*")) if path.is_file()}
    summary = {"status": "PASS", "config": CONFIG, "observations": 747430, "cohorts": cohorts,
        "evaluation": evaluation, "prepare_invocations": 1, "parent_provenance_verified": True,
        "source_and_inputs_unchanged_after": True, "new_feature_columns": 0, "new_fits": 0,
        "historical77_static84_receipt_count": len(proof["old48_control_receipt_sha256"]),
        "matched_annual77_V84_receipt_count": len(proof["matched_annual_receipt_sha256"]),
        "schedule_sha256": sha(out / "cutoff-schedule.json"),
        "routing_sha256": {name: sha(out / name) for name in routes},
        "annual_reuse_proof_sha256": sha(out / "annual-reuse-proof.json"),
        "prepared_sha256": {name: sha(out / name) for name, _, _ in COHORTS.values()},
        "elapsed_seconds": time.monotonic() - started}
    write(out / "input-summary.json", summary)
    outputs["input-summary.json"] = sha(out / "input-summary.json")
    write(out / "prepare-receipt.json", {"status": "PASS", "prepare_invocations": 1, "new_fits": 0,
        "hashes": outputs, "graph_sha256": summary["routing_sha256"], "source_and_inputs_unchanged_after": True})
    outputs["prepare-receipt.json"] = sha(out / "prepare-receipt.json")
    write(out / "prepare-output-sha256.json", outputs)
    print(M.canonical({"status": "PASS", "evaluation": evaluation, "elapsed_seconds": time.monotonic() - started}), flush=True)


run = prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
