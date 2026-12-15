"""182 runner checks use fake boosters / children: zero actual model fits."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.jrdb_feature_probe182 import runner as R


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def bind(value, key):
    value = {k: v for k, v in value.items() if k != key}
    return {**value, key: R.identity_sha(value)}


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SAFE_ARTIFACT_ROOT", tmp_path)
    rows = []
    for year, count in ((2013, 5), (2014, 25001), (2021, 10), (2022, 2)):
        for i in range(count):
            for number in (1, 2):
                rows.append(
                    {
                        "race_id": f"{year}{i:08d}",
                        "horse_id": f"2020{i * 2 + number:06d}",
                        "horse_number": number,
                        "race_date": dt.date(year, 1, 7),
                        "won": int(number == 1),
                        "finish_order": number,
                        "result_status": "finished",
                        "odds": 3.0,
                        "field_size": 2,
                        "race_ok": True,
                        "complete_results": True,
                        "sex": "train-known" if year < 2021 else "unseen-target",
                        "e_p": 0.3,
                        "e_t": 0.4,
                        "e_tcat": "known" if year < 2021 else "unknown",
                    }
                )
    frame = pd.DataFrame(rows)
    columns = {c: 0.3 for c in R.BASELINE_NUM + R.T_NUM if c not in frame}
    columns.update(
        {
            c: frame.race_date.map(
                lambda day: "known" if day.year < 2021 else "unknown"
            )
            for c in R.BASELINE_CAT + R.T_CAT
            if c not in frame
        }
    )
    frame = pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
    path = tmp_path / "rows.parquet"
    frame.to_parquet(path, index=False)
    value = {
        "source_contract_version": R.VERSION,
        "source_contract_sha": R.CONTRACT_SHA,
        "runtime": R.runtime(),
        "params": R.FIXED_PARAMS,
        "rounds": 300,
        "limits": R.LIMITS,
        "stages": R.STAGES,
        "dataset": {
            "C112": {
                "path": str(path),
                "file_sha": R.file_sha(path),
                "numeric": list(R.T_NUM),
                "categorical": list(R.T_CAT),
            },
        },
        "code_hashes": {str(Path(R.__file__).resolve()): R.file_sha(R.__file__)},
        "artifact_root": str(tmp_path / "training"),
    }
    reg = bind(value, "registration_sha")
    file = write(tmp_path / "registration.json", reg)
    return file, reg, frame


@pytest.fixture
def fake_native(monkeypatch):
    calls = []

    class Dataset:
        def __init__(self, matrix, **kwargs):
            self.matrix, self.kwargs = matrix, kwargs

    class Booster:
        def __init__(self, *, features=None, model_str=None, model_file=None):
            self.names = features or json.loads(
                model_str or Path(model_file).read_text()
            )

        def feature_name(self):
            return self.names

        def current_iteration(self):
            return 300

        def model_to_string(self):
            return json.dumps(self.names)

        def predict(self, matrix, **kwargs):
            return matrix[:, 0].astype(float) / 10

    def train(params, dataset, *, num_boost_round):
        calls.append((params, dataset, num_boost_round))
        return Booster(features=dataset.kwargs["feature_name"])

    monkeypatch.setattr(R.lgb, "Dataset", Dataset)
    monkeypatch.setattr(R.lgb, "Booster", Booster)
    monkeypatch.setattr(R.lgb, "train", train)
    return calls


def test_registration_rejects_changed_source_data_params_and_budget(registered):
    path, reg, _frame = registered
    assert R.validate_registration(path) == reg
    for key, value in (
        ("rounds", 301),
        ("limits", {**R.LIMITS, "max_workers": True}),
        ("params", {**R.FIXED_PARAMS, "num_threads": 2}),
    ):
        write(path, bind({**reg, key: value}, "registration_sha"))
        with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
            R.validate_registration(path)
    write(path, reg)
    data = Path(reg["dataset"]["C112"]["path"])
    data.write_bytes(data.read_bytes() + b"changed")
    with pytest.raises(R.ProbeRefused, match="DATASET_CHANGED"):
        R.validate_registration(path)


def test_fixed_single_arm_jobs_and_exact_112_schema(registered):
    _path, reg, _frame = registered
    historical, final = R.stage_jobs(reg, "historical"), R.stage_jobs(reg, "final")
    assert len(historical) == 21 and len(final) == 15
    assert {j["arm"] for j in historical + final} == {"C112"}
    assert {j["year"] for j in historical} == set(range(2019, 2026))
    assert {j["year"] for j in final} == {2026}
    _data, numeric, categorical = R.input_schema(reg, "C112")
    assert len(numeric + categorical) == 112
    assert numeric == list(R.BASELINE_NUM) + list(R.T_NUM)
    assert categorical == list(R.BASELINE_CAT) + list(R.T_CAT)
    assert len(R.BASELINE_NUM + R.BASELINE_CAT) == 100
    assert len(R.T_NUM) == 4 and len(R.T_CAT) == 8
    with pytest.raises(TypeError):
        R.stage_jobs(reg, "final", "selection.json")
    for job in historical + final:
        R.validate_job(job)


@pytest.mark.parametrize(
    "change",
    [
        {"arm": "T"},
        {"year": 2018},
        {"year": True},
        {"seed": True},
        {"year": 2025, "seed": 4},
        {"year": 2026, "seed": 16},
        {"extra": 1},
    ],
)
def test_invalid_jobs_are_refused(change):
    with pytest.raises(R.ProbeRefused, match="JOB_NOT_REGISTERED"):
        R.validate_job({"arm": "C112", "year": 2021, "seed": 1, **change})


def test_annual_cutoff_preserves_full_historical_training_and_raw_dates(registered):
    _path, reg, _frame = registered
    train, target, _n, _c, first = R.fit_inputs(
        reg, {"arm": "C112", "year": 2021, "seed": 1}
    )
    assert len(train) == 50012 and first == 2007
    assert pd.to_datetime(train.race_date).min().year == 2013
    assert pd.to_datetime(train.race_date).max().year < 2021
    assert set(pd.to_datetime(target.race_date).dt.year) == {2021}
    assert isinstance(target.race_date.iloc[0], dt.date)


@pytest.mark.parametrize("arm", R.ARMS)
def test_fake_fit_has_train_only_categories_native_replay_and_fixed_parameters(
    registered, fake_native, arm
):
    _path, reg, _frame = registered
    job = {"arm": arm, "year": 2021, "seed": 1}
    output = Path(reg["artifact_root"]) / "attempts/000001/fit"
    manifest = R.fit_one(reg, job, output)
    assert len(fake_native) == 1
    params, dataset, rounds = fake_native[0]
    assert params == {**R.FIXED_PARAMS, "seed": 1} and rounds == 300
    assert len(dataset.kwargs["label"]) == 50012
    assert "unseen-target" not in manifest["cat_maps"]["sex"]
    assert not {"won", "finish_order", "jockey_id", "trainer_id"} & set(
        manifest["features"]
    )
    assert manifest["production_activation_allowed"] is False
    assert manifest["training_cutoff"] == "2020-12-31"
    assert manifest["native_roundtrip_max_abs_diff"] == 0
    assert manifest["train_from"] == "2007-01-01"
    R._verify_fit(reg, job, output, replay=True)
    assert len(fake_native) == 1
    store = R.ArtifactStore(reg["artifact_root"])
    R.write_sealed(
        store,
        "attempts/000001/start.json",
        {
            "status": "STARTED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "stage": "historical",
        },
        "start_sha",
    )
    R.write_sealed(
        store,
        "attempts/000001/result.json",
        {
            "status": "FIT_COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "manifest_sha": manifest["manifest_sha"],
            "peak_rss_bytes": 1000000,
        },
        "result_sha",
    )
    R.write_sealed(
        store,
        "attempts/000001/end.json",
        {
            "status": "COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "start_file_sha": R.file_sha(output.parent / "start.json"),
            "elapsed_seconds": 1.0,
            "peak_rss_bytes": 1000000,
        },
        "end_sha",
    )
    done = bind(
        {
            "status": "COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "output": "attempts/000001/fit",
            "files": {
                str((output / name).relative_to(store.root)): R.file_sha(output / name)
                for name in R.FIT_FILES
            },
            "start_file_sha": R.file_sha(output.parent / "start.json"),
            "end_file_sha": R.file_sha(output.parent / "end.json"),
            "worker_result_file_sha": R.file_sha(output.parent / "result.json"),
        },
        "receipt_sha",
    )
    store.write_json(f"completed/{R.job_id(job)}.json", done)
    assert R.completed_job(reg, job, replay=True) == done
    assert R.budget(store, reg)["actual_starts"] == 1
    assert len(fake_native) == 1
    (output / "model.txt").write_text("changed")
    with pytest.raises(R.ProbeRefused, match="CACHED_FIT_BYTES_CHANGED"):
        R._verify_fit(reg, job, output, replay=True)
    with pytest.raises(R.ProbeRefused, match="COMPLETED_JOB_BYTES_CHANGED"):
        R.completed_job(reg, job, replay=True)


def test_final_requires_completed_historical_before_any_child(registered, monkeypatch):
    path, _reg, _ = registered
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda *a, **k: pytest.fail("child started")
    )
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_NOT_COMPLETE"):
        R.run_stage(path, "final")


def test_final_requires_all_historical_receipts_even_with_sealed_report(
    registered,
    monkeypatch,
):
    path, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    R.write_sealed(
        store,
        "stages/historical.json",
        {
            "status": "STAGE_COMPLETE",
            "stage": "historical",
            "registration_sha": reg["registration_sha"],
            "jobs": 21,
            "receipts": ["fabricated"] * 21,
        },
        "stage_sha",
    )
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda *a, **k: pytest.fail("child started")
    )
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_NOT_COMPLETE"):
        R.run_stage(path, "final")


def test_unallocated_child_refused_without_fit(registered, monkeypatch):
    path, _reg, _ = registered
    monkeypatch.setattr(R, "fit_one", lambda *a, **k: pytest.fail("fit invoked"))
    with pytest.raises((OSError, ValueError)):
        R.execute_attempt(path, "attempts/000001")


def test_launch_failure_is_charged_once_and_never_retried_or_logged_raw(
    registered, monkeypatch, capsys
):
    path, reg, _ = registered
    called = []

    def fail(*args, **kwargs):
        called.append(args)
        raise ValueError("PRIVATE_MEMBER_TOKEN_123")

    monkeypatch.setattr(R.subprocess, "Popen", fail)
    assert R.main(["run", "--registration", str(path), "--stage", "historical"]) == 2
    store = R.ArtifactStore(reg["artifact_root"])
    ledger = R.budget(store, reg)
    assert ledger["actual_starts"] == 1 and ledger["charged_starts"] == 7
    assert ledger["failed_starts"] == 1 and ledger["charged_worker_seconds"] >= 120
    assert R.main(["run", "--registration", str(path), "--stage", "historical"]) == 2
    assert len(called) == 1
    assert "PRIVATE_MEMBER" not in capsys.readouterr().out
    assert all(
        "PRIVATE_MEMBER" not in p.read_text() for p in store.root.rglob("*.json")
    )


@pytest.mark.parametrize("boundary", ["time", "rss"])
def test_supervisor_kills_only_its_child_on_registered_limits(
    registered, monkeypatch, boundary
):
    path, reg, _ = registered
    child = SimpleNamespace(pid=999999, returncode=None, killed=False)

    def kill():
        child.killed, child.returncode = True, -9

    child.kill = kill
    child.poll = lambda: child.returncode
    child.wait = lambda **kwargs: child.returncode
    monkeypatch.setattr(R.subprocess, "Popen", lambda *a, **k: child)
    if boundary == "time":
        moments = iter([0, 601, 601])
        monkeypatch.setattr(R.time, "monotonic", lambda: next(moments))
    else:
        monkeypatch.setattr(R.time, "monotonic", lambda: 0)
        monkeypatch.setattr(
            R.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(
                returncode=0,
                stdout=str(R.LIMITS["max_rss_bytes"] // 1024 + 1),
            ),
        )
    reason = "FIT_TIMEOUT" if boundary == "time" else "FIT_RSS_EXCEEDED"
    with pytest.raises(R.ProbeRefused, match=reason):
        R._launch(path, reg, "historical", {"arm": "C112", "year": 2021, "seed": 1})
    assert child.killed
    store = R.ArtifactStore(reg["artifact_root"])
    assert R.budget(store, reg)["failed_starts"] == 1
    assert not list(store.path("completed").glob("**/*.json"))


def test_accounting_refuses_an_unfinished_or_modified_attempt(registered):
    _path, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    prefix = "attempts/000001"
    job = {"arm": "C112", "year": 2021, "seed": 1}
    R.write_sealed(
        store,
        prefix + "/start.json",
        {
            "status": "STARTED",
            "registration_sha": reg["registration_sha"],
            "job": job,
        },
        "start_sha",
    )
    with pytest.raises(R.ProbeRefused, match="UNACCOUNTED_PREVIOUS_ATTEMPT"):
        R.budget(store, reg)
    R.write_sealed(
        store,
        prefix + "/end.json",
        {
            "status": "FAILED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "elapsed_seconds": 30,
            "start_file_sha": R.file_sha(store.path(prefix + "/start.json")),
        },
        "end_sha",
    )
    assert R.budget(store, reg)["charged_worker_seconds"] == 150
    body = R.read(store.path(prefix + "/end.json"))
    body["elapsed_seconds"] = 0
    write(store.path(prefix + "/end.json"), body)
    with pytest.raises(R.ProbeRefused, match="LEDGER_RECORD_CHANGED"):
        R.budget(store, reg)


def test_registration_refuses_reordered_missing_or_extra_t_columns(registered):
    path, reg, _ = registered
    original = reg["dataset"]["C112"]
    for changed in (
        {**original, "numeric": list(reversed(original["numeric"]))},
        {**original, "categorical": original["categorical"][:-1]},
        {**original, "numeric": original["numeric"] + ["won"]},
    ):
        candidate = {**reg, "dataset": {"C112": changed}}
        write(path, bind(candidate, "registration_sha"))
        with pytest.raises(R.ProbeRefused, match="EXTRA_FEATURE_SCHEMA_INVALID"):
            R.validate_registration(path)
    write(path, bind({**reg, "dataset": {"T": original}}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="DATASET_ARMS_INVALID"):
        R.validate_registration(path)


def test_final_dependency_requires_exact_21_ordered_receipts(registered, monkeypatch):
    _path, reg, _ = registered
    jobs = R.stage_jobs(reg, "historical")
    receipts = [R.identity_sha(job) for job in jobs]
    store = R.ArtifactStore(reg["artifact_root"])
    report = {
        "status": "STAGE_COMPLETE",
        "stage": "historical",
        "registration_sha": reg["registration_sha"],
        "jobs": len(jobs),
        "receipts": receipts,
    }
    R.write_sealed(store, "stages/historical.json", report, "stage_sha")
    seen = []

    def completed(_reg, job, *, replay):
        assert not replay
        seen.append(job)
        return {"receipt_sha": R.identity_sha(job)}

    monkeypatch.setattr(R, "completed_job", completed)
    R._stage_dependency(reg, "final")
    assert seen == jobs
    write(
        store.path("stages/historical.json"),
        bind({**report, "receipts": receipts[::-1]}, "stage_sha"),
    )
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_RECEIPTS_CHANGED"):
        R._stage_dependency(reg, "final")


@pytest.mark.parametrize("kind", ["starts", "seconds"])
def test_global_budget_is_checked_before_subprocess_launch(
    registered, monkeypatch, kind
):
    path, reg, _ = registered
    ledger = {
        "failed_starts": 0,
        "charged_starts": 6,
        "actual_starts": 0,
        "charged_worker_seconds": 120,
    }
    if kind == "starts":
        ledger["charged_starts"] = R.LIMITS["max_starts"]
    else:
        ledger["charged_worker_seconds"] = (
            R.LIMITS["worker_seconds"] - R.LIMITS["max_fit_seconds"] + 1
        )
    monkeypatch.setattr(R, "budget", lambda *args: ledger)
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda *a, **k: pytest.fail("child started")
    )
    reason = "START_BUDGET_EXHAUSTED" if kind == "starts" else "TIME_BUDGET_EXHAUSTED"
    with pytest.raises(R.ProbeRefused, match=reason):
        R._launch(path, reg, "historical", {"arm": "C112", "year": 2019, "seed": 1})
    assert not list(Path(reg["artifact_root"]).glob("attempts/*/start.json"))


def test_cli_rejects_selection_before_any_work(registered, monkeypatch):
    path, _reg, _ = registered
    monkeypatch.setattr(R, "run_stage", lambda *a: pytest.fail("stage invoked"))
    with pytest.raises(SystemExit) as exit_info:
        R.main(
            [
                "run",
                "--registration",
                str(path),
                "--stage",
                "final",
                "--selection",
                "selection.json",
            ]
        )
    assert exit_info.value.code == 2
