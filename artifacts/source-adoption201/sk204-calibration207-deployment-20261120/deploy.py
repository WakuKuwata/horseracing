"""Replay the approved forecast calibration and install it using the 204 cutover."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import stage  # noqa: E402

ROOT, CONFIG, SETTINGS = stage.ROOT, stage.CONFIG, stage.SETTINGS
sys.path.insert(0, str(ROOT))
EXPERIMENT = ROOT / "artifacts/sk-10am-finish-oof207"
MODULES = {
    "horseracing_eval.jrdb_production204": "eval/src/horseracing_eval/jrdb_production204.py",
    "horseracing_training.source_exclusive180.production": (
        "training/src/horseracing_training/source_exclusive180/production.py"
    ),
}


def overlay():
    stage.STAGE = OUT / "staging"
    stage.MODULES = MODULES
    stage.PATHS = set(MODULES.values())
    stage.install_overlay()


def prepare():
    overlay()
    from horseracing_eval import jrdb_production204 as R
    from scripts.jrdb_morning184 import common as C

    settings, activation, _ = C.load_settings(SETTINGS)
    assert R.CALIBRATION_KEY not in activation
    release, _ = R.validate_promotion(activation)
    files = {ROOT / name: stage.planned_path(ROOT / name) for name in stage.PATHS}
    for path in (*files, CONFIG, SETTINGS):
        backup = OUT / "before" / (path.name if path in (CONFIG, SETTINGS) else path.relative_to(ROOT))
        assert C.file_sha(path) == C.file_sha(backup)

    report = EXPERIMENT / "report.json"
    activation[R.CALIBRATION_KEY] = {
        "method": R.CALIBRATION_METHOD,
        "exponent": R.CALIBRATION_EXPONENT,
        "experiment_report": {"path": str(report), "file_sha": C.file_sha(report)},
    }
    R._validate_calibration(activation, release)
    for path, staged in files.items():
        activation["code_hashes"][str(path)] = C.file_sha(staged)
        if str(path) in settings["code_hashes"]:
            settings["code_hashes"][str(path)] = C.file_sha(staged)
    settings["inference_code_hashes"] = activation["code_hashes"].copy()
    files[CONFIG] = C.write(OUT / "activation.json", C.seal(activation, "activation_sha"), immutable=True)
    files[SETTINGS] = C.write(OUT / "automation-settings.json", C.seal(settings, "settings_sha"), immutable=True)
    plan = C.seal(
        {
            "status": "STAGED_SK204_CALIBRATION",
            "effective_from": R.EFFECTIVE_FROM.isoformat(),
            "files": {
                str(path): {"before_sha": C.file_sha(path), "staged_path": str(staged), "after_sha": C.file_sha(staged)}
                for path, staged in files.items()
            },
        },
        "plan_sha",
    )
    print(C.write(OUT / "deployment-plan.json", plan, immutable=True))


def replay():
    overlay()
    import numpy as np
    import pandas as pd
    from horseracing_eval import jrdb_production204 as R, source_exclusive180 as native
    from horseracing_training.source_exclusive180 import production as P
    from scripts.jrdb_morning184 import common as C, scheduler
    from scripts.jrdb_production204.model import predict

    read, file_sha = C.read, C.file_sha
    with (
        patch.object(C, "read", lambda p: read(OUT / "activation.json" if Path(p) == CONFIG else p)),
        patch.object(C, "file_sha", lambda p: file_sha(stage.planned_path(p))),
    ):
        settings, activation, policy = C.load_settings(OUT / "automation-settings.json")
        dry = scheduler.tick(OUT / "automation-settings.json")
    assert dry["next_meeting"] == R.EFFECTIVE_FROM.isoformat() and dry["prediction_offsets_minutes"] == [90, 15, 5]
    assert dry["requests_sent_by_tick"] == 0
    native.validate_activation(
        activation, policy=policy, quality=C.read(activation["quality_path"]),
        quality_file_sha=activation["quality_file_sha"], day=R.EFFECTIVE_FROM,
    )
    with patch.object(P, "file_sha", lambda p: file_sha(stage.planned_path(p))):
        model = P.load_native_production(
            activation["registration_path"], expected_registration_file_sha=activation["registration_file_sha"],
            quality_path=activation["quality_path"], expected_quality_file_sha=activation["quality_file_sha"],
            activation=activation, expected_activation_sha=native.digest(activation),
        )
    assert len(model.heads[R.HEAD]) == len(model.heads["winSK"]) == len(model.heads["win112"]) == 15
    assert len(model.heads[R.MARKET_HEAD]) == 3
    report = R.read_ref(activation[R.CALIBRATION_KEY]["experiment_report"])
    paired_ref = report["prediction"]
    assert C.file_sha(paired_ref["path"]) == paired_ref["sha256"]
    paired = pd.read_parquet(paired_ref["path"])
    calibrated = []
    for _, race in paired.groupby("race_id", sort=False):
        before = race.current.to_list()
        after, applied = R.calibrate_win(before, R.CALIBRATION_EXPONENT)
        assert applied and abs(sum(before) - sum(after)) <= 1e-12
        assert np.argmax(before) == np.argmax(after)
        calibrated.extend(after)
    assert paired.race_id.nunique() == 6249
    difference = float(np.max(np.abs(np.asarray(calibrated) - paired.calibration_only.to_numpy())))
    exact_delta_bound = abs(R.CALIBRATION_EXPONENT - report["calibration"]["exponent"])
    assert difference < exact_delta_bound

    _, reg = R.validate_promotion(activation)
    ref = reg["data"]["evaluation"]
    assert C.file_sha(ref["path"]) == ref["sha256"]
    rows = pd.read_parquet(ref["path"])
    rows = rows.loc[rows.year.eq(2026)].reset_index(drop=True)
    target = paired.loc[pd.to_datetime(paired.race_date).dt.year.eq(2026)].reset_index(drop=True)
    assert rows[P.KEYS + ["odds"]].equals(target[P.KEYS + ["odds"]])
    lead = (rows.post_hhmm // 100 - 10) * 60 + rows.post_hhmm % 100
    parent = predict(model.heads[R.HEAD], model.heads[R.MARKET_HEAD], rows.assign(lead_minutes=lead))
    raw = (1.0 - R.CONDITIONAL_WEIGHT) * P._mean(model.heads["win112"], rows) + R.CONDITIONAL_WEIGHT * parent
    native_difference = float(np.max(np.abs(raw - target.current.to_numpy())))
    assert native_difference <= 1e-12
    proof = {
        "status": "REPLAY_PASS",
        "calibration_exponent": R.CALIBRATION_EXPONENT,
        "races": paired.race_id.nunique(),
        "rows": len(paired),
        "max_saved_calibration_difference_due_to_rounding": difference,
        "native_unadjusted_races": rows.race_id.nunique(),
        "max_native_unadjusted_difference": native_difference,
        "race_mass_preserved": True,
        "top_rank_unchanged": True,
        "prediction_offsets_minutes": settings["prediction_offsets_minutes"],
        "next_meeting": dry["next_meeting"],
    }
    print(C.write(OUT / "replay.json", C.seal(proof, "replay_sha"), immutable=True))


def tests(group):
    overlay()
    import pytest

    suites = {
        "training": [
            str(OUT / "test_calibration.py"),
            str(OUT.parent / "early-sk-market204-deployment-20261120/test_market_selection.py"),
            "training/tests/unit/test_source_exclusive180_production.py",
            "training/tests/unit/test_jrdb_production191_inference.py",
        ],
        "api": ["api/tests/unit/test_source_exclusive180.py"],
        "scripts": [
            "scripts/tests/test_jrdb_morning184_scheduler.py",
            "scripts/tests/test_source_exclusive180_service.py",
        ],
    }
    raise SystemExit(pytest.main(["-q", *suites[group]]))


def deploy(pids, total_tests):
    overlay()
    import install
    from horseracing_eval import jrdb_production204 as R
    from scripts.jrdb_morning184 import common as C

    proof = C.sealed(C.read(OUT / "replay.json"), "replay_sha")
    activation = C.sealed(C.read(OUT / "activation.json"), "activation_sha")
    evidence = C.seal(
        {
            "status": "PASS",
            "plan_file_sha": C.file_sha(OUT / "deployment-plan.json"),
            "promotion_file_sha": activation["jrdb_sk_adoption"]["promotion_file_sha"],
            "replay_sha": proof["replay_sha"],
            "python_tests_passed": total_tests,
        },
        "evidence_sha",
    )
    C.write(OUT / "preinstall-evidence.json", evidence, immutable=True)
    for pid, component in zip(pids, ("api", "ops-api", "worker"), strict=True):
        assert install.services.process_record(pid)["component"] == component
    install.RELEASE, install.BEFORE = OUT, OUT / "before"
    result = install.install(pids)
    settings, active, _ = C.load_settings(SETTINGS)
    latest = C.sealed(C.read(Path(settings["artifact_root"]) / "latest.json"), "status_sha")
    assert active == activation and R.active_calibration(active, R.EFFECTIVE_FROM) is not None
    assert latest["prediction_offsets_minutes"] == [90, 15, 5] and latest["next_meeting"] == R.EFFECTIVE_FROM.isoformat()
    assert latest["status"] == "WAITING_NEXT_MEETING"
    result.update(
        status="ACTIVE_SK204_CALIBRATION",
        model_version=R.MODEL_VERSION,
        calibration_exponent=R.CALIBRATION_EXPONENT,
        calibration_policy_sha=R.digest(active[R.CALIBRATION_KEY]),
        minimum_seconds_to_post_exclusive=R.THRESHOLD_SECONDS,
        near_model_version="mev-ens15-native201-sk-v1",
        near_conditional_weight=0.5,
        next_meeting=latest["next_meeting"],
        prediction_offsets_minutes=latest["prediction_offsets_minutes"],
        historical_replay_file_sha=C.file_sha(OUT / "replay.json"),
        python_tests_passed=total_tests,
    )
    print(C.write(OUT / "calibration-deployment-result.json", C.seal(result, "receipt_sha"), immutable=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare", "replay", "deploy", "training", "api", "scripts"))
    cli.add_argument("numbers", type=int, nargs="*")
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "replay":
        replay()
    elif args.action == "deploy":
        deploy(args.numbers[:3], args.numbers[3])
    else:
        tests(args.action)
