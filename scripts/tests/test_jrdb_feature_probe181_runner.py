"""181 runner checks use fake boosters / children: zero actual model fits."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.jrdb_feature_probe181 import runner as R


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
    monkeypatch.setattr(R, "BASELINE_NUM", ("odds", "field_size"))
    monkeypatch.setattr(R, "BASELINE_CAT", ("sex",))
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
    frame["race_date"] = pd.to_datetime(frame.race_date)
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
            "P": {
                "path": str(path),
                "file_sha": R.file_sha(path),
                "numeric": ["e_p"],
                "categorical": [],
            },
            "T": {
                "path": str(path),
                "file_sha": R.file_sha(path),
                "numeric": ["e_t"],
                "categorical": ["e_tcat"],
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
    data = Path(reg["dataset"]["P"]["path"])
    data.write_bytes(data.read_bytes() + b"changed")
    with pytest.raises(R.ProbeRefused, match="DATASET_CHANGED"):
        R.validate_registration(path)


def test_fixed_jobs_and_null_selection_produce_no_confirmation_fit(
    registered, tmp_path
):
    _path, reg, _frame = registered
    jobs = R.stage_jobs(reg, "screen")
    assert len(jobs) == 27 and {j["arm"] for j in jobs} == set(R.ARMS)
    for arm in (*R.ARMS, None):
        selected = bind(
            {"registration_sha": reg["registration_sha"], "selected_arm": arm},
            "selection_sha",
        )
        path = write(tmp_path / "selection.json", selected)
        confirm, final = (
            R.stage_jobs(reg, "confirm", path),
            R.stage_jobs(reg, "final", path),
        )
        assert len(confirm) == (6 if arm else 0)
        assert len(final) == (15 if arm else 0)
        assert {j["arm"] for j in confirm + final} <= {arm}
    write(
        path,
        bind({"registration_sha": "changed", "selected_arm": "P"}, "selection_sha"),
    )
    with pytest.raises(R.ProbeRefused, match="SELECTION_CHANGED"):
        R.stage_jobs(reg, "final", path)


def test_annual_cutoff_and_recent_window_are_separate(registered):
    _path, reg, _frame = registered
    all_train, all_target, *_ = R.fit_inputs(reg, {"arm": "P", "year": 2021, "seed": 1})
    recent, target, _n, _c, first = R.fit_inputs(
        reg, {"arm": "PR", "year": 2021, "seed": 1}
    )
    assert len(all_train) == 50012 and len(recent) == 50002
    assert first == 2014 and pd.to_datetime(recent.race_date).min().year == 2014
    assert pd.to_datetime(all_train.race_date).max().year < 2021
    pd.testing.assert_frame_equal(target, all_target)
    assert set(pd.to_datetime(target.race_date).dt.year) == {2021}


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
    assert len(dataset.kwargs["label"]) == (50002 if arm == "PR" else 50012)
    assert "unseen-target" not in manifest["cat_maps"]["sex"]
    assert not {"won", "finish_order", "jockey_id", "trainer_id"} & set(
        manifest["features"]
    )
    assert manifest["production_activation_allowed"] is False
    assert manifest["training_cutoff"] == "2020-12-31"
    assert manifest["native_roundtrip_max_abs_diff"] == 0
    assert manifest["train_from"] == ("2014-01-01" if arm == "PR" else "2007-01-01")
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
            "stage": "screen",
            "selection_path": None,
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


def test_confirmation_requires_completed_screen_before_any_child(
    registered, tmp_path, monkeypatch
):
    path, reg, _ = registered
    chosen = write(
        tmp_path / "selected.json",
        bind(
            {
                "registration_sha": reg["registration_sha"],
                "selected_arm": "P",
            },
            "selection_sha",
        ),
    )
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda *a, **k: pytest.fail("child started")
    )
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_NOT_COMPLETE"):
        R.run_stage(path, "confirm", chosen)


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
    assert R.main(["run", "--registration", str(path), "--stage", "screen"]) == 2
    store = R.ArtifactStore(reg["artifact_root"])
    ledger = R.budget(store, reg)
    assert ledger["actual_starts"] == 1 and ledger["charged_starts"] == 7
    assert ledger["failed_starts"] == 1 and ledger["charged_worker_seconds"] >= 120
    assert R.main(["run", "--registration", str(path), "--stage", "screen"]) == 2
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
        R._launch(path, reg, "screen", {"arm": "P", "year": 2021, "seed": 1}, None)
    assert child.killed
    store = R.ArtifactStore(reg["artifact_root"])
    assert R.budget(store, reg)["failed_starts"] == 1
    assert not list(store.path("completed").glob("**/*.json"))


def test_accounting_refuses_an_unfinished_or_modified_attempt(registered):
    _path, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    prefix = "attempts/000001"
    job = {"arm": "P", "year": 2021, "seed": 1}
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
