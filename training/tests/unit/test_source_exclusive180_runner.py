"""Independent fit/cache/label checks; temporary data, no DB/HTTP, one native smoke."""

from __future__ import annotations

import copy
import json
from collections import Counter

import httpx
import numpy as np
import pandas as pd
import psycopg
import pytest

from horseracing_training.source_exclusive180 import runner as R
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

REAL_TRAIN, REAL_BOOSTER, REAL_DATASET = R.lgb.train, R.lgb.Booster, R.lgb.Dataset


@pytest.fixture(autouse=True)
def no_external_io_or_unregistered_fit(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("DB/HTTP or an unregistered extra fit is prohibited")

    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "request", forbidden)
    monkeypatch.setattr(R.lgb, "train", forbidden)


def frame(train_races=80, target_races=2):
    count = (train_races + target_races) * 4
    random = np.random.default_rng(180)
    numeric, categorical = R.features_for("win100")
    values = {name: random.normal(size=count) for name in numeric}
    values.update({name: ["native-known"] * count for name in categorical})
    result = pd.DataFrame(values)
    result["race_id"] = [
        f"{year}0501{race:04d}"
        for year, races in ((2025, train_races), (2026, target_races))
        for race in range(races)
        for _ in range(4)
    ]
    result["horse_id"] = [str(2020000000 + n) for n in range(count)]
    result["horse_number"] = np.tile(np.arange(1, 5), count // 4)
    result["race_date"] = [
        pd.Timestamp(year, 1, 1) + pd.Timedelta(days=race // 8)
        for year, races in ((2025, train_races), (2026, target_races))
        for race in range(races)
        for _ in range(4)
    ]
    result["year"] = pd.to_datetime(result.race_date).dt.year
    result["field_size"], result["race_ok"], result["complete_results"] = 4, True, True
    result["odds"] = random.uniform(2, 15, count)
    result["result_status"] = "finished"
    ranks = np.concatenate([random.permutation(np.arange(1, 5)) for _ in range(count // 4)])
    result["finish_order"], result["won"] = ranks, (ranks == 1).astype(int)
    result.loc[result.year.eq(2026), "sex"] = "native-unseen-in-target"
    return result


def identity():
    return {
        "registration_sha": "a" * 64,
        "source_contract_sha": CONTRACT_SHA,
        "source_contract_version": VERSION,
        "rows_file_sha": "b" * 64,
        "legacy_mapping_dependency": False,
        "params": R.FIXED_PARAMS,
        "rounds": 300,
    }


class Dataset:
    def __init__(self, values, **kwargs):
        self.values, self.label, self.names = values, kwargs["label"], kwargs["feature_name"]


class Booster:
    def __init__(self, model_str=None, *, names=None):
        self.names = json.loads(model_str)["names"] if model_str else names

    def predict(self, values, *, num_threads):
        assert num_threads == 1
        return np.full(len(values), 0.25)

    def model_to_string(self):
        return json.dumps({"names": self.names})

    def current_iteration(self):
        return 300

    def num_feature(self):
        return len(self.names)

    def feature_name(self):
        return self.names


@pytest.fixture
def fake_native(monkeypatch):
    calls = []

    def train(params, dataset, *, num_boost_round):
        assert num_boost_round == 300
        assert params == {**R.FIXED_PARAMS, "seed": params["seed"]}
        calls.append((copy.deepcopy(params), dataset))
        return Booster(names=dataset.names)

    monkeypatch.setattr(R.lgb, "Dataset", Dataset)
    monkeypatch.setattr(R.lgb, "Booster", Booster)
    monkeypatch.setattr(R.lgb, "train", train)
    return calls


def fit(rows, output, head="win77"):
    return R.fit_one(
        rows,
        job={"year": 2026, "head": head, "seed": 1},
        identity=identity(),
        output=output,
        smoke=True,
    )


def test_exact_registered_jobs_and_seed_populations():
    jobs = R.jobs()
    assert len(jobs) == len({R.job_id(job) for job in jobs}) == 120
    assert Counter(j["year"] for j in jobs) == {2026: 36, **{y: 12 for y in range(2019, 2026)}}
    assert {j["seed"] for j in jobs if j["year"] == 2026 and j["head"] == "win100"} == set(
        range(1, 16)
    )
    assert all(j["seed"] <= 3 for j in jobs if j["head"] in {"top2", "top3"})
    assert R.features_for("win77") == R.features_for("top2") == R.features_for("top3")
    assert sum(map(len, R.features_for("win77"))) == 77
    assert sum(map(len, R.features_for("win100"))) == 100


@pytest.mark.parametrize("head", R.HEADS)
def test_past_only_labels_and_native_vocabulary(tmp_path, fake_native, head):
    rows = frame()
    fit(rows, tmp_path / head, head)
    _, dataset = fake_native[0]
    train = R._eligible(rows).loc[lambda f: pd.to_datetime(f.race_date).dt.year.lt(2026)]
    expected = (
        train.won if head.startswith("win") else train.finish_order.le(2 if head == "top2" else 3)
    )
    np.testing.assert_array_equal(dataset.label, expected.to_numpy(float))
    assert len(dataset.label) == 320
    manifest = R.read(tmp_path / head / "manifest.json")
    assert "native-unseen-in-target" not in manifest["cat_maps"]["sex"]
    assert manifest["training_cutoff"] == "2025-12-31"
    assert manifest["source_contract_sha"] == CONTRACT_SHA
    assert manifest["legacy_mapping_dependency"] is False
    assert not {"won", "finish_order", "jockey_id", "trainer_id"} & set(manifest["features"])
    spec = R.read(tmp_path / head / "feature_spec.json")
    assert spec["head"] == head and spec["features"] == manifest["features"]


@pytest.mark.parametrize(
    "column,value", [("race_ok", False), ("field_size", 99), ("complete_results", False)]
)
def test_invalid_horse_never_leaves_a_partial_race(column, value):
    rows = frame()
    rid = rows.race_id.iloc[0]
    rows.loc[0, column] = value
    result = R._eligible(rows)
    assert rid not in set(result.race_id)
    assert result.groupby("race_id").size().eq(4).all()


@pytest.mark.parametrize(
    "case", ["missing_finish", "zero_finish", "fractional_finish", "contradictory_winner"]
)
def test_unknown_or_inconsistent_finish_not_used_as_negative_head_label(case):
    rows = frame()
    rid = rows.race_id.iloc[0]
    if case == "missing_finish":
        rows.loc[0, "finish_order"] = np.nan
    elif case == "zero_finish":
        rows.loc[0, "finish_order"] = 0
    elif case == "fractional_finish":
        rows["finish_order"] = rows.finish_order.astype(float)
        rows.loc[0, "finish_order"] = 2.5
    else:
        rows.loc[rows.race_id.eq(rid), "won"] = np.roll(rows.loc[rows.race_id.eq(rid), "won"], 1)
    try:
        result = R._eligible(rows)
    except ValueError:
        return
    assert rid not in set(result.race_id)


def test_cache_reuse_performs_no_second_fit(tmp_path, fake_native):
    rows = frame()
    assert fit(rows, tmp_path / "fit")["reused"] is False
    assert fit(rows, tmp_path / "fit")["reused"] is True
    assert len(fake_native) == 1


@pytest.mark.parametrize(
    "mutation", ["head", "year", "seed", "features", "cat_maps", "params", "runtime", "rounds"]
)
def test_cached_manifest_metadata_mutation_refused(tmp_path, fake_native, mutation):
    rows, output = frame(), tmp_path / "fit"
    fit(rows, output)
    path = output / "manifest.json"
    body = R.read(path)
    if mutation == "cat_maps":
        body["cat_maps"]["sex"] = {"native-known": 99}
    elif mutation == "features":
        body["features"] = list(reversed(body["features"]))
    elif mutation == "params":
        body["params"]["learning_rate"] = 0.9
    elif mutation == "runtime":
        body["runtime"]["python"] = "0.0.0"
    else:
        body[mutation] = {"head": "top3", "year": 2025, "seed": 2, "rounds": 299}[mutation]
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError):
        fit(rows, output)
    assert len(fake_native) == 1


def test_cached_model_bytes_are_bound(tmp_path, fake_native):
    rows, output = frame(), tmp_path / "fit"
    fit(rows, output)
    (output / "model.txt").write_text("changed model")
    with pytest.raises(ValueError):
        fit(rows, output)
    assert len(fake_native) == 1


def test_feature_spec_required_for_completed_cache(tmp_path, fake_native):
    rows, output = frame(), tmp_path / "fit"
    fit(rows, output, "top2")
    (output / "feature_spec.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        fit(rows, output, "top2")
    assert len(fake_native) == 1


@pytest.mark.parametrize(
    "job",
    [
        {"year": 2027, "head": "win77", "seed": 1},
        {"year": 2026, "head": "unknown", "seed": 1},
        {"year": 2026, "head": "top2", "seed": 4},
        {"year": 2025, "head": "win100", "seed": 4},
    ],
)
def test_unregistered_job_refused_before_native_fit(tmp_path, fake_native, job):
    with pytest.raises(ValueError, match="FIT_NOT_REGISTERED"):
        R.fit_one(frame(), job=job, identity=identity(), output=tmp_path / "fit", smoke=True)
    assert fake_native == []


def test_one_native_300_round_smoke_and_saved_parity(tmp_path, monkeypatch):
    calls = []

    def one_fit(*args, **kwargs):
        assert not calls, "independent review allows only one actual synthetic fit"
        calls.append(True)
        return REAL_TRAIN(*args, **kwargs)

    monkeypatch.setattr(R.lgb, "train", one_fit)
    monkeypatch.setattr(R.lgb, "Dataset", REAL_DATASET)
    monkeypatch.setattr(R.lgb, "Booster", REAL_BOOSTER)
    rows, output = frame(train_races=2000), tmp_path / "native-smoke"
    assert fit(rows, output)["reused"] is False
    manifest = R.read(output / "manifest.json")
    assert manifest["rounds"] == manifest["actual_iterations"] == 300
    assert manifest["params"] == {**R.FIXED_PARAMS, "seed": 1}
    assert manifest["native_roundtrip_max_abs_diff"] <= 1e-12
    assert fit(rows, output)["reused"] is True
    assert len(calls) == 1


def registration(tmp_path):
    from horseracing_training.source_exclusive180.evaluate import GATE

    data = tmp_path / "rows.parquet"
    frame().to_parquet(data, index=False)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps(
            {
                "status": "DATA_READY",
                "source_contract_sha": CONTRACT_SHA,
                "identity_bytes_verified": True,
                "legacy_mapping_reads": 0,
                "rows_file_sha": R.file_sha(data),
            }
        )
    )
    source = tmp_path / "registered-source.py"
    source.write_text("# synthetic registered source\n")
    body = {
        "source_contract_sha": CONTRACT_SHA,
        "source_contract_version": VERSION,
        "runtime": R.runtime(),
        "jobs": R.jobs(),
        "rows_path": str(data),
        "rows_file_sha": R.file_sha(data),
        "dataset_manifest_path": str(dataset),
        "dataset_manifest_sha": R.file_sha(dataset),
        "code_hashes": {str(source): R.file_sha(source)},
        "params": R.FIXED_PARAMS,
        "rounds": 300,
        "train_from": "2007-01-01",
        "evaluation_through": "2026-11-08",
        "quality_gate": GATE,
        "feature_schema": {
            head: dict(zip(("numeric", "categorical"), R.features_for(head), strict=True))
            for head in R.HEADS
        },
        "artifact_root": str(tmp_path / "fits"),
        "limits": {
            "max_workers": 2,
            "max_starts": 144,
            "worker_seconds": 42600,
            "max_fit_seconds": 600,
            "max_rss_bytes": 16 * 1024**3,
            "smoke_reserved_starts": 6,
            "smoke_reserved_seconds": 120,
        },
    }
    path = tmp_path / "registration.json"
    save_registration(path, body)
    return path, body


def save_registration(path, body):
    body["registration_sha"] = R.identity_sha(
        {k: v for k, v in body.items() if k != "registration_sha"}
    )
    path.write_text(json.dumps(body))


def test_registration_binds_rows_code_and_dataset_proof(tmp_path):
    path, body = registration(tmp_path)
    assert R.validate_registration(path) == body
    source = next(iter(body["code_hashes"]))
    from pathlib import Path

    Path(source).write_text("changed")
    with pytest.raises(ValueError, match="TRAINING_SOURCE_CHANGED"):
        R.validate_registration(path)


@pytest.mark.parametrize(
    "item", ["rows", "dataset", "identity", "legacy", "limits", "params", "gate"]
)
def test_resigned_registration_cannot_waive_source_or_budget_contract(tmp_path, item):
    from pathlib import Path

    path, body = registration(tmp_path)
    if item == "rows":
        Path(body["rows_path"]).write_bytes(b"changed rows")
    elif item in {"dataset", "identity", "legacy"}:
        p = Path(body["dataset_manifest_path"])
        value = R.read(p)
        if item == "dataset":
            value["status"] = "INSUFFICIENT"
        elif item == "identity":
            value["identity_bytes_verified"] = False
        else:
            value["legacy_mapping_reads"] = 1
        p.write_text(json.dumps(value))
        body["dataset_manifest_sha"] = R.file_sha(p)
    elif item == "limits":
        body["limits"]["max_workers"] = 3
    elif item == "params":
        body["params"] = {**R.FIXED_PARAMS, "num_threads": 2}
    else:
        body["quality_gate"] = {**body["quality_gate"], "confidence": 0.5}
    save_registration(path, body)
    with pytest.raises(ValueError):
        R.validate_registration(path)


def budget_context(tmp_path, monkeypatch):
    from pathlib import Path

    path, body = registration(tmp_path)
    monkeypatch.setattr(R, "validate_registration", lambda _: body)
    root = Path(body["artifact_root"])
    root.mkdir()
    return path, body, root


def write_start(root, body, *, job=None, elapsed=None):
    directory = root / "attempts/000001"
    directory.mkdir(parents=True)
    (directory / "start.json").write_text(
        json.dumps(
            {
                "job": job or body["jobs"][0],
                "pid": 777777,
                "registration_sha": body["registration_sha"],
                "started_at": "2026-11-16T00:00:00+00:00",
            }
        )
    )
    if elapsed is not None:
        (directory / "end.json").write_text(
            json.dumps({"status": "COMPLETED", "elapsed_seconds": elapsed})
        )


def test_dead_unaccounted_attempt_cannot_start_another_fit(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)
    write_start(root, body)

    def dead(*_):
        raise ProcessLookupError

    monkeypatch.setattr(R.os, "kill", dead)
    with pytest.raises(ValueError, match="UNACCOUNTED_PREVIOUS_ATTEMPT"):
        R.execute_job(path, 1)
    assert len(list((root / "attempts").glob("*/start.json"))) == 1


def test_same_active_job_cannot_fit_twice(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)
    write_start(root, body)
    monkeypatch.setattr(R.os, "kill", lambda *_: None)
    with pytest.raises(ValueError, match="ACTIVE|RUNNING|DUPLICATE"):
        R.execute_job(path, 0)
    assert len(list((root / "attempts").glob("*/start.json"))) == 1


def test_budget_reserves_whole_maximum_fit_before_launch(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)
    write_start(root, body, elapsed=42100)
    with pytest.raises(ValueError, match="TRAINING_TIME_BUDGET_EXHAUSTED"):
        R.execute_job(path, 1)
    assert len(list((root / "attempts").glob("*/start.json"))) == 1


def test_completed_job_cannot_skip_all_artifact_validation(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)
    file = root / "completed" / (R.job_id(body["jobs"][0]) + ".json")
    file.parent.mkdir(parents=True)
    file.write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "job": body["jobs"][0],
                "registration_sha": body["registration_sha"],
                "output": "attempts/000001/fit",
                "files": {},
            }
        )
    )
    with pytest.raises((ValueError, KeyError)):
        R.execute_job(path, 0)


def test_failed_worker_stops_queued_fits_and_never_marks_complete(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)
    calls = []

    class Process:
        pid = 777777

        def kill(self):
            pass

        def poll(self):
            return 9

        def wait(self, **kwargs):
            return 9

    def launch(command, **kwargs):
        calls.append(command)
        assert command[1:3] == ["-m", "horseracing_training.source_exclusive180.runner"]
        return Process()

    monkeypatch.setattr(R.subprocess, "Popen", launch)
    from types import SimpleNamespace

    monkeypatch.setattr(
        R.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="1024\n")
    )
    with pytest.raises(ValueError, match="TRAINING_JOB_FAILED"):
        R.run(path)
    assert 1 <= len(calls) <= 2
    assert not (root / "complete.json").exists()


def completed_receipt(root, body):
    output = "attempts/000001/fit"
    directory = root / output
    directory.mkdir(parents=True)
    for name in R.FIT_FILES:
        (directory / name).write_text("synthetic cached artifact: " + name)
    done = {
        "status": "COMPLETED",
        "job": body["jobs"][0],
        "registration_sha": body["registration_sha"],
        "output": output,
        "files": {
            str((directory / name).relative_to(root)): R.file_sha(directory / name)
            for name in R.FIT_FILES
        },
    }
    done["receipt_sha"] = R.identity_sha(done)
    path = root / "completed" / (R.job_id(body["jobs"][0]) + ".json")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(done))
    return path, done


def test_completed_registered_job_reuses_bound_files_without_refit(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)
    _, done = completed_receipt(root, body)
    assert R.execute_job(path, 0) == done
    assert not list((root / "attempts").glob("*/start.json"))


@pytest.mark.parametrize(
    "change", ["empty_files", "escape", "job", "registration", "status", "bytes"]
)
def test_completed_cache_cannot_relabel_or_escape_artifact_set(tmp_path, monkeypatch, change):
    path, body, root = budget_context(tmp_path, monkeypatch)
    saved, done = completed_receipt(root, body)
    if change == "empty_files":
        done["files"] = {}
    elif change == "escape":
        done["output"] = "../outside/fit"
    elif change == "job":
        done["job"] = body["jobs"][1]
    elif change == "registration":
        done["registration_sha"] = "f" * 64
    elif change == "status":
        done["status"] = "FAILED"
    else:
        (root / next(iter(done["files"]))).write_text("changed")
    done["receipt_sha"] = R.identity_sha({k: v for k, v in done.items() if k != "receipt_sha"})
    saved.write_text(json.dumps(done))
    with pytest.raises(ValueError):
        R.execute_job(path, 0)


def test_second_controller_is_refused_before_subprocess(tmp_path, monkeypatch):
    path, body, root = budget_context(tmp_path, monkeypatch)

    def forbidden(*a, **k):
        pytest.fail("second controller launched a subprocess")

    monkeypatch.setattr(R.subprocess, "Popen", forbidden)
    with (root / "controller.lock").open("a") as lock:
        R.fcntl.flock(lock.fileno(), R.fcntl.LOCK_EX | R.fcntl.LOCK_NB)
        try:
            with pytest.raises(ValueError, match="TRAINING_CONTROLLER_ALREADY_ACTIVE"):
                R.run(path)
        finally:
            R.fcntl.flock(lock.fileno(), R.fcntl.LOCK_UN)


def test_joint_rss_limit_kills_worker_and_stops_queue(tmp_path, monkeypatch):
    from types import SimpleNamespace

    path, body, root = budget_context(tmp_path, monkeypatch)
    calls, killed = [], []

    class Process:
        pid = 777777

        def kill(self):
            killed.append(True)

        def wait(self, **kwargs):
            return 0

    def launch(*a, **k):
        calls.append(True)
        return Process()

    monkeypatch.setattr(R.subprocess, "Popen", launch)
    monkeypatch.setattr(
        R.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=str(17 * 1024**2))
    )
    with pytest.raises(ValueError, match="TRAINING_JOB_INTERRUPTED"):
        R.run(path)
    assert killed and 1 <= len(calls) <= 2
    assert not (root / "complete.json").exists()
