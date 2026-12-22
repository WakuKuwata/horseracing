import json

from horseracing_training.jrdb_feature_cycle179.cli import main


def test_help_has_all_contract_commands_without_creating_artifacts(tmp_path, capsys):
    try:
        main(["--help"], owner_root=tmp_path)
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    for name in [
        "inventory",
        "capture",
        "decode",
        "export",
        "prepare",
        "register",
        "run",
        "score",
        "verify",
        "freeze-morning",
        "shadow-watch",
        "settle",
        "handoff",
    ]:
        assert name in output
    assert not (tmp_path / "artifacts").exists()


def test_inventory_and_capture_dry_run_have_no_external_side_effects(tmp_path, capsys):
    root = tmp_path / "artifacts"
    files = tmp_path / "raw"
    files.mkdir()
    out = root / "inventory.json"
    assert (
        main(
            [
                "inventory",
                "--artifact-root",
                str(root),
                "--files-root",
                str(files),
                "--out",
                str(out),
            ],
            owner_root=tmp_path,
        )
        == 0
    )
    result = json.loads(out.read_text())
    assert result["files"] == 0 and result["catalog_items"] > 154
    assert (
        main(
            [
                "capture",
                "--artifact-root",
                str(root),
                "--kinds",
                "CHA",
                "--from",
                "2026-11-08",
                "--to",
                "2026-11-08",
                "--dry-run",
            ],
            owner_root=tmp_path,
        )
        == 0
    )
    assert '"requests_sent": 0' in capsys.readouterr().out
    assert not (root / "blobs").exists()


def test_failure_is_redacted_and_no_unregistered_fit(tmp_path, capsys):
    root = tmp_path / "artifacts"
    assert (
        main(
            [
                "run",
                "--artifact-root",
                str(root),
                "--registration",
                str(root / "missing"),
                "--stage",
                "confirm",
            ],
            owner_root=tmp_path,
        )
        == 2
    )
    output = capsys.readouterr().out
    assert '"status": "REFUSED"' in output
    assert "Traceback" not in output


def test_data_not_ready_stops_without_fitting_and_preserves_input_permissions(tmp_path, capsys):
    root = tmp_path / "artifacts"
    source = tmp_path / "source"
    source.mkdir(mode=0o755)
    dataset = source / "dataset.json"
    definition = source / "definition.json"
    dataset.write_text('{"status":"DATA_NOT_READY"}')
    definition.write_text("{}")
    assert (
        main(
            [
                "register",
                "--artifact-root",
                str(root),
                "--dataset",
                str(dataset),
                "--definition",
                str(definition),
            ],
            owner_root=tmp_path,
        )
        == 1
    )
    assert '"reason": "DATASET_NOT_READY"' in capsys.readouterr().out
    assert source.stat().st_mode & 0o777 == 0o755
    assert not (root / "batches").exists()


def test_database_failure_does_not_print_connection_string(tmp_path, monkeypatch, capsys):
    from sqlalchemy.exc import OperationalError

    from horseracing_training.jrdb_feature_cycle179 import cli

    def unavailable(_):
        raise OperationalError("postgresql://private-user:private-secret@private-host/db", {}, None)

    monkeypatch.setattr(cli, "_engine", unavailable)
    assert (
        main(
            [
                "export",
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--database-url-env",
                "RESEARCH_SOURCE",
            ],
            owner_root=tmp_path,
        )
        == 2
    )
    output = capsys.readouterr()
    assert "private-" not in output.out + output.err
    assert "Traceback" not in output.out + output.err


def test_dry_run_without_report_creates_no_artifact_directory(tmp_path, capsys):
    root = tmp_path / "untouched"
    assert (
        main(
            ["capture", "--artifact-root", str(root), "--kinds", "CYB", "--dry-run"],
            owner_root=tmp_path,
        )
        == 0
    )
    assert not root.exists()
    assert json.loads(capsys.readouterr().out)["requests_sent"] == 0


def test_score_incomplete_jobs_returns_partial_without_sealing_final_report(
    tmp_path, monkeypatch, capsys
):
    import pandas as pd

    from horseracing_training.jrdb_feature_cycle179 import cli

    root = tmp_path / "artifacts"
    reg = {"batch_id": "synthetic", "years": [2019], "ready_groups": ["E1"]}
    monkeypatch.setattr(
        cli, "_registered_data", lambda *_: (reg, {}, pd.DataFrame(), pd.DataFrame())
    )
    assert (
        main(
            [
                "score",
                "--registration",
                str(root / "synthetic.json"),
                "--stage",
                "screen",
                "--artifact-root",
                str(root),
            ],
            owner_root=tmp_path,
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "INCOMPLETE_FITS" and result["missing_jobs"]
    assert not (root / "batches/synthetic/reports/screen.json").exists()


def test_stage_report_is_bound_to_the_append_only_audit(tmp_path):
    import pytest

    from horseracing_training.jrdb_feature_cycle179 import cli
    from horseracing_training.jrdb_feature_cycle179.records import ContractError, identity_sha
    from horseracing_training.jrdb_feature_cycle179.registration import ExperimentLedger
    from horseracing_training.jrdb_feature_cycle179.runner import select_screen
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    store = ArtifactStore(tmp_path)
    reg = {"batch_id": "synthetic"}
    report = {
        "stage": "screen",
        "status": "COMPLETE",
        "comparisons": {},
        "selection": select_screen({}),
    }
    store.write_json("batches/synthetic/reports/screen.json", report)
    with pytest.raises(ContractError, match="STAGE_REPORT_CHANGED"):
        cli._load_stage_report(store, reg, "screen")
    ledger = ExperimentLedger(store, "batches/synthetic")
    ledger.append("REGISTERED", "FROZEN")
    ledger.append("RUNNING", "screen")
    ledger.append("SCREEN_STOP", "SCREEN_SCORED", {"report_sha": identity_sha(report)})
    assert cli._load_stage_report(store, reg, "screen") == report
    changed = {**report, "comparisons": {"E1": {"delta_nll": -999}}}
    store.path("batches/synthetic/reports/screen.json").write_text(json.dumps(changed))
    with pytest.raises(ContractError, match="STAGE_REPORT_CHANGED"):
        cli._load_stage_report(store, reg, "screen")


def test_freeze_command_output_wrapper_is_a_valid_shadow_input(tmp_path, monkeypatch):
    import datetime as dt

    import pandas as pd

    from horseracing_training.jrdb_feature_cycle179 import cli
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")
    base = pd.DataFrame(
        [
            {
                "race_id": "202605050101",
                "horse_id": "2020000001",
                "horse_number": 1,
                "race_date": "2026-11-14",
            }
        ]
    )
    store.write_parquet("base.parquet", base)
    store.write_parquet(
        "obs.parquet", pd.DataFrame(columns=["race_id", "horse_id", "horse_number", "kind"])
    )
    store.write_parquet(
        "kyi.parquet",
        pd.DataFrame(columns=["race_id", "horse_id", "horse_number", "member_sha256"]),
    )
    store.write_json(
        "observations.json", {"observations_path": "obs.parquet", "kyi_path": "kyi.parquet"}
    )
    monkeypatch.setattr(
        cli,
        "_load_candidate",
        lambda _: {
            "groups": ["E1"],
            "morning_base_rows": str(store.path("base.parquet")),
            "observations_path": str(store.path("observations.json")),
        },
    )
    monkeypatch.setattr(cli, "_validate_candidate_code", lambda *_: None)
    out = store.path("freeze.json")
    assert (
        main(
            [
                "freeze-morning",
                "--artifact-root",
                str(store.root),
                "--candidate",
                str(store.path("synthetic.json")),
                "--date",
                "2026-11-14",
                "--out",
                str(out),
            ],
            owner_root=tmp_path,
            clock=lambda: dt.datetime(2026, 11, 13, 23, 59, tzinfo=dt.UTC),
        )
        == 0
    )
    frozen = cli._load_freeze_reference(store, out)
    assert frozen.eligible and len(frozen.frame) == 1
    assert frozen.audit["status"] == "NO_OBSERVATION"
    assert "odds" not in frozen.frame
