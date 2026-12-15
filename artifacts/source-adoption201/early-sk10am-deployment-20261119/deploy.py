"""Stage, verify, and activate the early 10:00-trained S+K conditional head."""

import argparse
import datetime as dt
from pathlib import Path
import sys
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import stage  # noqa: E402

ROOT, CONFIG, SETTINGS = stage.ROOT, stage.CONFIG, stage.SETTINGS
sys.path.insert(0, str(ROOT))
EXPERIMENT = ROOT / "artifacts/sk-10am-retrain203"
MODULES = {
    "horseracing_training.source_exclusive180.production": "training/src/horseracing_training/source_exclusive180/production.py",
    "horseracing_eval.source_exclusive180": "eval/src/horseracing_eval/source_exclusive180.py",
    "scripts.source_exclusive180.service": "scripts/source_exclusive180/service.py",
    "scripts.jrdb_morning184.scheduler": "scripts/jrdb_morning184/scheduler.py",
    "horseracing_api.source_exclusive180": "api/src/horseracing_api/source_exclusive180.py",
    "horseracing_ops.source_exclusive180": "ops/src/horseracing_ops/source_exclusive180.py",
}
FRONT = {"front/src/lib/sourceExclusive.ts", "front/src/components/ExpectedReturnNote.tsx"}
NEW = {
    "eval/src/horseracing_eval/jrdb_production203.py",
    "scripts/jrdb_production203/model.py",
}
GROUPS = {
    "training": [
        str(OUT / "test_early_selection.py"),
        str(OUT.parent / "test_inference.py"),
        str(OUT.parent / "time-blend-648-20261119/test_policy.py"),
        "training/tests/unit/test_source_exclusive180_production.py",
        "training/tests/unit/test_jrdb_production191_inference.py",
    ],
    "scripts": [
        f"scripts/tests/test_{name}.py" for name in (
            "source_exclusive180_service",
            "source_exclusive180_official",
            "jrdb_morning184_scheduler",
            "jrdb_morning184_common",
            "jrdb_morning184_pipeline",
            "jrdb_clr_shadow199_integration",
            "jrdb_clr_shadow199_capture",
            "jrdb_clr_shadow199_sk201",
            "jrdb_clr_shadow199_score",
        )
    ],
    "api": ["api/tests/unit/test_source_exclusive180.py"],
    "ops": ["ops/tests/unit/test_source_exclusive180.py"],
}


def overlay():
    stage.STAGE = OUT / "staging"
    stage.MODULES = MODULES
    stage.PATHS = set(MODULES.values()) | FRONT
    stage.install_overlay()


def prepare():
    overlay()
    from horseracing_eval import jrdb_production203 as R
    from scripts.jrdb_morning184 import common as C

    settings, activation, _ = C.load_settings(SETTINGS)
    assert "jrdb_sk10am_adoption" not in activation and settings["prediction_offsets_minutes"] == [90, 15, 5]
    files = {ROOT / name: stage.planned_path(ROOT / name) for name in stage.PATHS}
    for path in (*files, CONFIG, SETTINGS):
        backup = OUT / "before" / (path.name if path in (CONFIG, SETTINGS) else path.relative_to(ROOT))
        assert C.file_sha(path) == C.file_sha(backup)

    def ref(path):
        return {"path": str(path), "file_sha": C.file_sha(path)}

    models = []
    for seed in range(1, 16):
        fit = EXPERIMENT / "fits" / f"seed-{seed:02d}"
        completion = ref(fit / "result.json")
        source = C.read(completion["path"])
        assert source["prediction_sha"] == C.file_sha(fit / "prediction.parquet")
        models.append({"seed": seed, "model": ref(fit / "model.txt"), "completion": completion})
    release = C.seal(
        {
            "schema_version": "jrdb-sk10am-promotion203-v1",
            "user_authorization": R.AUTHORIZATION,
            "head": R.HEAD,
            "model_version": R.MODEL_VERSION,
            "source_contract_sha": R.CONTRACT_SHA,
            "source_contract_version": R.VERSION,
            "effective_from": R.EFFECTIVE_FROM.isoformat(),
            "effective_through": R.EFFECTIVE_THROUGH.isoformat(),
            "old_sk_adoption": activation["jrdb_sk_adoption"],
            "parent112_adoption": activation["jrdb112_adoption"],
            "dynamics": False,
            "prospective_improvement_proven": False,
            "experiment_registration": ref(EXPERIMENT / "registration.json"),
            "experiment_report": ref(EXPERIMENT / "report.json"),
            "models": models,
        },
        "promotion_sha",
    )
    path = C.write(OUT / "promotion.json", release, immutable=True)
    activation["jrdb_sk10am_adoption"] = {"promotion_path": str(path), "promotion_file_sha": C.file_sha(path)}
    for doc in (activation, settings):
        for path, staged in files.items():
            if str(path) in doc["code_hashes"]:
                doc["code_hashes"][str(path)] = C.file_sha(staged)
    for name in NEW:
        activation["code_hashes"][str(ROOT / name)] = C.file_sha(ROOT / name)
    settings["inference_code_hashes"] = activation["code_hashes"].copy()
    files[CONFIG] = C.write(OUT / "activation.json", C.seal(activation, "activation_sha"), immutable=True)
    files[SETTINGS] = C.write(OUT / "automation-settings.json", C.seal(settings, "settings_sha"), immutable=True)
    plan = C.seal(
        {
            "status": "STAGED_EARLY_SK10AM",
            "effective_from": R.EFFECTIVE_FROM.isoformat(),
            "files": {
                str(path): {"before_sha": C.file_sha(path), "staged_path": str(staged), "after_sha": C.file_sha(staged)}
                for path, staged in files.items()
            },
        },
        "plan_sha",
    )
    print(C.write(OUT / "deployment-plan.json", plan, immutable=True))


def try_replay():
    overlay()
    import numpy as np
    import pandas as pd
    from horseracing_eval import jrdb_production203 as R, source_exclusive180 as native
    from horseracing_training.source_exclusive180 import production as P
    from scripts.jrdb_morning184 import common as C, scheduler
    from scripts.jrdb_production203.model import mean_prediction as mean203

    read, file_sha = C.read, C.file_sha
    with (
        patch.object(C, "read", lambda p: read(OUT / "activation.json" if Path(p) == CONFIG else p)),
        patch.object(C, "file_sha", lambda p: file_sha(stage.planned_path(p))),
    ):
        settings, activation, policy = C.load_settings(OUT / "automation-settings.json")
        dry = scheduler.tick(OUT / "automation-settings.json")
    assert dry["next_meeting"] == R.EFFECTIVE_FROM.isoformat() and dry["prediction_offsets_minutes"] == [90, 15, 5]
    assert dry["requests_sent_by_tick"] == 0
    quality = C.read(activation["quality_path"])
    native.validate_activation(
        activation, policy=policy, quality=quality, quality_file_sha=activation["quality_file_sha"],
        day=R.EFFECTIVE_FROM,
    )
    release = R.validate_adoption(activation, day=R.EFFECTIVE_FROM)
    assert release is not None and R.validate_adoption(activation, day=dt.date(2026, 11, 20)) is None
    with patch.object(P, "file_sha", lambda p: file_sha(stage.planned_path(p))):
        model = P.load_native_production(
            activation["registration_path"], expected_registration_file_sha=activation["registration_file_sha"],
            quality_path=activation["quality_path"], expected_quality_file_sha=activation["quality_file_sha"],
            activation=activation, expected_activation_sha=native.digest(activation),
        )
    assert len(model.heads["winSK10"]) == len(model.heads["winSK"]) == len(model.heads["win112"]) == 15
    assert C.file_sha(EXPERIMENT / "priced-cohort.parquet") == C.read(EXPERIMENT / "registration.json")["cohort_file_sha"]
    rows = pd.read_parquet(EXPERIMENT / "priced-cohort.parquet")
    rows = rows.loc[rows.year.eq(2026)].reset_index(drop=True)
    report = C.read(EXPERIMENT / "report.json")
    predicted = report["prediction_files"]["refit"]
    assert C.file_sha(predicted["path"]) == predicted["sha256"]
    expected = pd.read_parquet(predicted["path"])
    expected = expected.loc[pd.to_datetime(expected.race_date).dt.year.eq(2026)].reset_index(drop=True)
    assert rows[P.KEYS + ["odds"]].equals(expected[P.KEYS + ["odds"]])
    actual = 0.352 * P._mean(model.heads["win112"], rows) + 0.648 * mean203(model.heads["winSK10"], rows)
    maximum = float(np.max(np.abs(actual - expected.p_raw.to_numpy())))
    assert maximum <= 1e-12
    now = dt.datetime(2026, 11, 21, 1, tzinfo=dt.UTC)
    rid = rows.iloc[0].race_id
    check = {
        "race_date": R.EFFECTIVE_FROM.isoformat(), "race_id": rid, "computed_at": now.isoformat(),
        "projection_audit": {"post_times": {rid: (now + dt.timedelta(seconds=3601)).isoformat()}},
        "prediction_audit": {
            "head": R.HEAD, "model_shas": model.binding["model_shas"],
            "sk_blend": {"weights": {"win112": 0.352, "winSK": 0.648},
                         "conditional_heads_by_race": {rid: R.HEAD}, "computed_at": now.isoformat()},
        },
    }
    R.validate_receipt(check, activation)
    check["projection_audit"]["post_times"][rid] = (now + dt.timedelta(seconds=3600)).isoformat()
    try:
        R.validate_receipt(check, activation)
    except native.SourceNotReady as error:
        assert str(error) == "SOURCE_SK10AM_RECEIPT_NOT_QUALIFIED"
    else:
        raise AssertionError("203 accepted at exactly 60 minutes")
    proof = {
        "status": "REPLAY_PASS", "rows": len(rows), "races": rows.race_id.nunique(),
        "max_abs_probability_difference": maximum, "old_seeds": len(model.heads["winSK"]),
        "early_seeds": len(model.heads[R.HEAD]), "at_60_rejected": True,
    }
    print(C.write(OUT / "replay.json", C.seal(proof, "replay_sha"), immutable=True))


def tests(group):
    import pytest

    overlay()
    raise SystemExit(pytest.main(["-q", *GROUPS[group]]))


def deploy(pids, total_tests):
    overlay()
    import install
    from horseracing_eval import jrdb_production203 as R
    from scripts.jrdb_morning184 import common as C

    replay = C.sealed(C.read(OUT / "replay.json"), "replay_sha")
    activation = C.sealed(C.read(OUT / "activation.json"), "activation_sha")
    evidence = C.seal(
        {
            "status": "PASS",
            "plan_file_sha": C.file_sha(OUT / "deployment-plan.json"),
            "promotion_file_sha": activation["jrdb_sk_adoption"]["promotion_file_sha"],
            "sk10_promotion_file_sha": activation["jrdb_sk10am_adoption"]["promotion_file_sha"],
            "replay_sha": replay["replay_sha"], "python_tests_passed": total_tests,
        },
        "evidence_sha",
    )
    C.write(OUT / "preinstall-evidence.json", evidence, immutable=True)
    for pid, component in zip(pids, ("api", "ops-api", "worker"), strict=True):
        assert install.services.process_record(pid)["component"] == component
    install.RELEASE, install.BEFORE = OUT, OUT / "before"
    result = install.install(pids)
    settings, activation, _ = C.load_settings(SETTINGS)
    latest = C.sealed(C.read(Path(settings["artifact_root"]) / "latest.json"), "status_sha")
    assert R.validate_adoption(activation, day=R.EFFECTIVE_FROM) is not None
    assert latest["prediction_offsets_minutes"] == [90, 15, 5] and latest["next_meeting"] == R.EFFECTIVE_FROM.isoformat()
    assert latest["status"] == "WAITING_NEXT_MEETING"
    result.update(
        status="ACTIVE_EARLY_SK10AM",
        model_version=R.MODEL_VERSION,
        early_model_version=R.MODEL_VERSION,
        early_conditional_weight=R.CONDITIONAL_WEIGHT,
        minimum_seconds_to_post_exclusive=R.MIN_SECONDS_TO_POST,
        near_model_version="mev-ens15-native201-sk-v1",
        near_conditional_weight=0.5,
        prediction_offsets_minutes=settings["prediction_offsets_minutes"],
        next_meeting=latest["next_meeting"],
        dynamics=False,
    )
    print(C.write(OUT / "early-sk10am-deployment-result.json", C.seal(result, "receipt_sha"), immutable=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare", "replay", "deploy", *GROUPS))
    cli.add_argument("numbers", type=int, nargs="*")
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "replay":
        try_replay()
    elif args.action in GROUPS:
        tests(args.action)
    else:
        deploy(args.numbers[:3], args.numbers[3])
