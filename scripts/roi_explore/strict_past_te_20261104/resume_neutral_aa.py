"""Finish saved neutral900 AA after its frozen-object QA error; no fitting."""

# ruff: noqa: E402 -- run establishes single-thread numerical runtime.
from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("strict_te_aa_recovery", HERE / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
import numpy as np


def resume(out=R.OUT):
    out = Path(out).resolve()
    R.runtime()
    R.B.verify_old(2026, 42)
    archive = out / "preflight-attempt01"
    manifest = R.read(archive / "manifest.json")
    for name, digest in manifest.items():
        if R.sha(archive / name) != digest:
            raise ValueError("Failed preflight evidence changed")
    old_source = (archive / "source/run.py").read_text()
    expected_source = (
        old_source.replace("from copy import copy", "from dataclasses import replace")
        .replace(
            "    memory = copy(loaded)\n    memory.booster = base.win_model_.booster_",
            "    memory = replace(loaded, booster=base.win_model_.booster_)",
        )
        .replace(
            "    loaded.calibrator = base.calibrator_",
            "    loaded = replace(loaded, calibrator=base.calibrator_)",
        )
    )
    if expected_source != (HERE / "run.py").read_text():
        raise ValueError(
            "Preflight core changed beyond the approved frozen-object replacements"
        )
    failure = R.read(archive / "failure.json")
    if (
        failure["actual_small_booster_fits"] != 2
        or failure["actual_real_neutral_booster_fits"] != 1
        or failure["main_candidate_booster_fits"] != 0
        or not failure["neutral_900_model_byte_equal"]
    ):
        raise ValueError("Original preflight fit accounting differs")
    body = archive / "neutral-aa/outer"
    reference = R.B.fit_folder(2026, 42) / "outer"
    if R.sha(body / "model.txt") != R.sha(reference / "model.txt"):
        raise ValueError("Retained900 native body differs from original control")
    retained = R.S.load_saved(body)
    control = R.B.S.load_saved(reference)
    if (
        retained.metadata["actual_rounds"] != 900
        or retained.metadata["identity"]["seed"] != 42
        or retained.metadata["identity"]["year"] != 2026
        or retained.metadata["identity"]["te_policy"] != "neutral"
    ):
        raise ValueError("Retained neutral900 identity differs")
    for key in [
        "params",
        "feature_cols",
        "categorical_cols",
        "objective",
        "postprocess",
        "weight_mask",
        "te_smoothing",
        "target_encode_cols",
        "n_train_rows",
        "n_model_rows",
        "model_fit_through",
        "train_through",
    ]:
        if R.S.clean(retained.metadata["fit_info"][key]) != R.S.clean(
            control.metadata["fit_info"][key]
        ):
            raise ValueError(f"Retained fit recipe differs: {key}")
    if retained.categorical_vocab != control.categorical_vocab or set(
        retained.encoders
    ) != set(control.encoders):
        raise ValueError("Retained categorical/encoder scope differs")
    for col in retained.encoders:
        if R.encoder_identity(retained.encoders[col]) != R.encoder_identity(
            control.encoders[col]
        ):
            raise ValueError("Retained final TE encoder changed")
    loaded = replace(retained, calibrator=control.calibrator)
    # Compare two independently loaded identical native bodies; no original in-memory state remains.
    base = SimpleNamespace(
        win_model_=SimpleNamespace(booster_=control.booster),
        calibrator_=control.calibrator,
    )
    inputs = R.B.common.load_frozen_inputs()
    template = R.pd.read_parquet(
        R.B.fit_folder(2026, 42) / "predictions-natural.parquet"
    )
    predictions, checks = R.predict_all(base, loaded, inputs.matrix, template)
    np.testing.assert_array_equal(
        predictions["full"][R.B.PROBABILITY_COLUMNS], template[R.B.PROBABILITY_COLUMNS]
    )
    old_pre = R.pd.read_parquet(R.B.member_path(2026, 42))
    np.testing.assert_array_equal(
        predictions["preweight"][R.B.PROBABILITY_COLUMNS],
        old_pre[R.B.PROBABILITY_COLUMNS],
    )
    destination = out / "neutral-aa-resume"
    destination.mkdir(exist_ok=False)
    for regime, data in predictions.items():
        path = destination / f"predictions-{regime}.parquet"
        R.write_parquet(path, data)
        R.pd.testing.assert_frame_equal(data, R.pd.read_parquet(path), check_exact=True)
    R.write(destination / "roundtrip.json", checks)
    evidence = R.evidence()
    evidence["source_sha256"][str(Path(__file__).resolve().relative_to(R.ROOT))] = (
        R.sha(Path(__file__).resolve())
    )
    evidence["source_sha256"][str((archive / "source/run.py").relative_to(R.ROOT))] = (
        R.sha(archive / "source/run.py")
    )
    evidence["input_sha256"].update(
        {
            str((archive / name).relative_to(R.ROOT)): digest
            for name, digest in manifest.items()
        }
    )
    report = {
        "status": "PASS",
        "new_booster_fits": 1,
        "isotonic_fits": 0,
        "additional_booster_fits_by_resume": 0,
        "neutral_training_attempt": "preflight-attempt01",
        "native_model_byte_equal": True,
        "final_encoders_exact": True,
        "all_outer_regime_five_columns_bit_equal": True,
        "validation": "saved neutral body versus independently reloaded old control, raw margins and5columns",
        "original_in_memory_state_available": False,
        "limited_source_fix_exact": True,
        "roundtrip": checks,
        "training_source_sha256": R.sha(archive / "source/run.py"),
        "validation_source_sha256": R.sha(HERE / "run.py"),
        "retained_body_sha256": R.sha(body / "model.txt"),
        "artifacts_sha256": {
            str(p.relative_to(R.ROOT)): R.sha(p)
            for p in destination.rglob("*")
            if p.is_file()
        },
        **evidence,
    }
    R.write(out / "neutral-aa-report.json", report)
    print("Saved neutral900 AA resumed PASS; additional fits0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=R.OUT)
    resume(parser.parse_args().out)
