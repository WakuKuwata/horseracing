"""Stage and install the approved annual SK204 winner using the existing cutover."""
import argparse
import datetime as dt
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import stage

ROOT, CONFIG, SETTINGS = stage.ROOT, stage.CONFIG, stage.SETTINGS
sys.path.insert(0, str(ROOT))
stage.STAGE = OUT / "staging"
stage.MODULES = {
    "horseracing_eval.jrdb_production204": "eval/src/horseracing_eval/jrdb_production204.py",
    "horseracing_training.source_exclusive180.production": "training/src/horseracing_training/source_exclusive180/production.py",
    "scripts.jrdb_production204.model": "scripts/jrdb_production204/model.py",
    "scripts.jrdb_market_floor_forward": "scripts/jrdb_market_floor_forward.py",
    "scripts.jrdb_annual15_forward": "scripts/jrdb_annual15_forward.py",
}
stage.PATHS = set(stage.MODULES.values())
DAY = dt.date(2026, 11, 28)
HISTORY = ROOT / "artifacts/sk-10am-annual15-production-20261125/prepared-history-20261123/ready.json"


def prepare():
    from horseracing_eval import jrdb_production204 as R
    from scripts import jrdb_annual15_forward as annual, jrdb_market_floor_forward as floor
    from scripts.jrdb_morning184 import common as C

    settings, activation, policy = C.load_settings(SETTINGS)
    assert DAY.isoformat() in policy["capture_only_dates"]
    assert settings["prediction_offsets_minutes"] == [90, 15, 5]
    assert R.ANNUAL_KEY not in activation
    ingress = {path: C.file_sha(path) for path in (CONFIG, SETTINGS)}
    out_dir = OUT / "before"
    for path in ingress:
        backup = out_dir / path.name
        if not backup.exists():
            shutil.copy2(path, backup)
        assert C.file_sha(backup) == ingress[path]
    files = {ROOT / name: stage.planned_path(ROOT / name) for name in stage.PATHS}
    for path, staged in files.items():
        assert C.file_sha(path) == C.file_sha(out_dir / path.relative_to(ROOT))
        for doc in (activation, settings):
            if str(path) in doc["code_hashes"]:
                doc["code_hashes"][str(path)] = C.file_sha(staged)
    settings["inference_code_hashes"] = activation["code_hashes"].copy()

    def ref(path):
        return {"path": str(path), "file_sha": C.file_sha(path)}

    def convert(item):
        return {"path": item["path"], "file_sha": item["sha256"]}

    study = annual.RESEARCH / "report.json"
    report = C.read(study)
    promotion = C.seal({
        "schema_version": "jrdb-sk204-annual-winner-v1",
        "user_authorization": R.ANNUAL_AUTHORIZATION,
        "source_contract_sha": R.CONTRACT_SHA,
        "effective_from": DAY.isoformat(),
        "effective_through": R.EFFECTIVE_THROUGH.isoformat(),
        "incumbent": activation[R.ADOPTION_KEY],
        "calibration": activation[R.CALIBRATION_KEY],
        "experiment_report": ref(study),
        "models": [{"seed": seed, "model": convert(model), "completion": convert(completion)}
                   for seed, (model, completion) in enumerate(zip(report["models"], report["fit_receipts"], strict=True), 1)],
    }, "promotion_sha")
    destination = C.write(OUT / "promotion.json", promotion, immutable=True)
    activation[R.ANNUAL_KEY] = {"promotion_path": str(destination), "promotion_file_sha": C.file_sha(destination)}
    R.validate_annual_winner(activation)

    if HISTORY.is_file():
        prepared = C.read(HISTORY)
        prepared = C.sealed(prepared, "report_sha")
        assert prepared["base_history_manifest_file_sha"] == activation["history_manifest_file_sha"]
        assert prepared["base_history_raw_rows_sha"] == activation["history_raw_rows_sha"]
        assert prepared["changes"]["history_watermark"]["through"] == "2026-11-23"
        assert set(prepared["changes"]) == {
            "history_manifest_path", "history_manifest_file_sha", "history_raw_path", "history_raw_file_sha",
            "history_raw_rows_sha", "history_watermark", "history_fast_seal_path", "history_fast_seal_file_sha",
        }
        activation.update(prepared["changes"])
    assert activation["history_watermark"]["through"] >= "2026-11-23"

    files[CONFIG] = C.write(OUT / "activation.json", C.seal(activation, "activation_sha"), immutable=True)
    files[SETTINGS] = C.write(OUT / "automation-settings.json", C.seal(settings, "settings_sha"), immutable=True)

    old_floor = C.read(floor.REG)
    C.write(floor.ANNUAL_AMENDMENT, C.seal({
        "kind": "KEEP_ORIGINAL_WINNER_CONTROL_AFTER_ANNUAL_ADOPTION",
        "registration": floor.ref(floor.REG),
        "implementation": {"path": str(ROOT / stage.MODULES[floor.__name__]),
                           "sha256": C.file_sha(stage.planned_path(ROOT / stage.MODULES[floor.__name__]))},
        "scoring_sources": [floor.ref(Path(item["path"])) for item in old_floor["scoring_sources"]],
    }, "amendment_sha"), immutable=True)
    C.write(annual.PRODUCTION_AMENDMENT, C.seal({
        "kind": "VERIFY_COMMITTED_ANNUAL_WINNER_AFTER_ADOPTION",
        "registration": floor.ref(annual.REG),
        "implementation": {"path": str(ROOT / stage.MODULES[annual.__name__]),
                           "sha256": C.file_sha(stage.planned_path(ROOT / stage.MODULES[annual.__name__]))},
    }, "amendment_sha"), immutable=True)
    assert all(C.file_sha(path) == sha for path, sha in ingress.items())
    plan = {
        "status": "STAGED_ANNUAL_SK204_WINNER",
        "effective_from": DAY.isoformat(),
        "files": {
            str(path): {"before_sha": C.file_sha(path), "after_sha": C.file_sha(staged), "staged_path": str(staged)}
            for path, staged in files.items()
        },
    }
    print(C.write(OUT / "deployment-plan.json", C.seal(plan, "plan_sha"), immutable=True))


def inspect_staged():
    from horseracing_eval import jrdb_production204 as R, source_exclusive180 as X
    from scripts import jrdb_annual15_forward as annual, jrdb_market_floor_forward as floor
    from scripts.jrdb_clr_shadow199 import score
    from scripts.jrdb_morning184 import common as C

    activation = C.sealed(C.read(OUT / "activation.json"), "activation_sha")
    read, sha = C.read, C.file_sha
    with (
        patch.object(C, "read", lambda path: read(OUT / "activation.json" if Path(path) == CONFIG else path)),
        patch.object(C, "file_sha", lambda path: sha(stage.planned_path(path))),
        patch.object(score, "sha", lambda path: sha(stage.planned_path(path))),
    ):
        settings, _, policy = C.load_settings(OUT / "automation-settings.json")
        annual.registration()
        floor.registration()
    X.validate_activation(activation, policy=policy, quality=C.read(activation["quality_path"]),
                          quality_file_sha=activation["quality_file_sha"], day=DAY)
    rollback = C.seal({k: v for k, v in activation.items() if k != R.ANNUAL_KEY}, "activation_sha")
    X.validate_activation(rollback, policy=policy, quality=C.read(rollback["quality_path"]),
                          quality_file_sha=rollback["quality_file_sha"], day=DAY)
    assert not R.annual_winner_applies(rollback, DAY)
    C.write(OUT / "rollback-preview.json", rollback, immutable=True)
    assert R.annual_winner_applies(activation, DAY)
    assert not R.annual_winner_applies(activation, dt.date(2026, 11, 23))
    assert R.THRESHOLD_SECONDS == 3600 and settings["prediction_offsets_minutes"] == [90, 15, 5]
    return activation, policy


def deploy(pids, tests):
    import install
    from horseracing_eval import jrdb_production204 as R
    from scripts import jrdb_annual15_forward as annual, jrdb_market_floor_forward as floor
    from scripts.jrdb_morning184 import common as C

    full_replay = OUT / "official-replay.json"
    preinstall_replay = full_replay if full_replay.is_file() else OUT / "official-replay-smoke.json"
    proof = C.sealed(C.read(preinstall_replay), "replay_sha")
    candidate = C.sealed(C.read(OUT / "activation.json"), "activation_sha")
    assert proof["status"] == "PASS" and proof["effective_activation_sha"] == candidate["activation_sha"]
    assert all(proof["replayed_races_by_offset"][str(n)] > 0 for n in (90, 15, 5)) and tests > 0
    install.RELEASE, install.BEFORE = OUT, OUT / "before"
    for pid, component in zip(pids, ("api", "ops-api", "worker"), strict=True):
        assert install.services.process_record(pid)["component"] == component
    C.write(OUT / "preinstall-evidence.json", C.seal({
        "status": "PASS",
        "plan_file_sha": C.file_sha(OUT / "deployment-plan.json"),
        "promotion_file_sha": candidate["jrdb_sk_adoption"]["promotion_file_sha"],
        "annual_winner_promotion": candidate[R.ANNUAL_KEY],
        "replay_sha": proof["replay_sha"],
        "python_tests_passed": tests,
    }, "evidence_sha"), immutable=True)
    with (install.io.lock(CONFIG.with_name(CONFIG.name + ".morning180.lock"))):
        before = (OUT / "before" / CONFIG.name).read_bytes()
        assert CONFIG.read_bytes() == before
        archive = ROOT / "artifacts/source-exclusive180/deployment/config-archive"
        from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
        ArtifactStore(archive).write_bytes(C.file_sha(CONFIG) + ".json", before)
    result = install.install(pids)
    settings, active, _ = C.load_settings(SETTINGS)
    assert active == candidate
    assert R.annual_winner_applies(active, DAY)
    assert len(R.validate_annual_winner(active)[0]["models"]) == 15
    annual.registration()
    floor.registration()
    latest = C.sealed(C.read(Path(settings["artifact_root"]) / "latest.json"), "status_sha")
    assert latest["next_meeting"] == DAY.isoformat() and latest["prediction_offsets_minutes"] == [90, 15, 5]
    result.update(status="ACTIVE_ANNUAL_SK204_WINNER", effective_from=DAY.isoformat(),
                  annual_winner_promotion=active[R.ANNUAL_KEY], next_meeting=latest["next_meeting"],
                  official_replay_sha=proof["replay_sha"], python_tests_passed=tests,
                  training_through="2025-12-28", threshold_seconds_exclusive=R.THRESHOLD_SECONDS)
    print(C.write(OUT / "activation-result.json", C.seal(result, "receipt_sha"), immutable=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "replay", "replay-smoke", "test", "deploy"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    stage.install_overlay()
    if args.action == "prepare":
        prepare()
    elif args.action in ("replay", "replay-smoke"):
        from official_replay import replay
        replay(smoke=args.action == "replay-smoke")
    elif args.action == "test":
        import pytest
        raise SystemExit(pytest.main(["-q", *args.args]))
    else:
        deploy([int(pid) for pid in args.args[:3]], int(args.args[3]))
