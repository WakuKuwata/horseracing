"""188 runner checks use fake boosters / children: zero actual model fits."""

import copy
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.jrdb_feature_probe188 import evaluate as E
from scripts.jrdb_feature_probe188 import runner as R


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
    columns = {c: 0.3 for c in R.BASELINE_NUM + R.P_NUM + R.V_NUM + R.C_NUM if c not in frame}
    columns.update(
        {
            c: frame.race_date.map(lambda day: "known" if day.year < 2021 else "unknown")
            for c in R.BASELINE_CAT
            if c not in frame
        }
    )
    frame = pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
    path = tmp_path / "rows.parquet"
    frame.to_parquet(path, index=False)
    value = {
        "experiment_contract_version": "jrdb-feature-probe188-v1",
        "evaluation_gate": E.GATE,
        "blend_definitions": E.BLENDS,
        "control_definition": E.CONTROL_DEFINITION,
        "smoke_reserved_starts": R.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": R.SMOKE_RESERVED_SECONDS,
        "source_contract_version": R.VERSION,
        "source_contract_sha": R.CONTRACT_SHA,
        "runtime": R.runtime(),
        "params": R.FIXED_PARAMS,
        "rounds": 300,
        "limits": R.LIMITS,
        "stages": R.STAGES,
        "weight_definition": R.WEIGHT_DEFINITION,
        "recipes": R.RECIPES,
        "dataset": {
            arm: {
                "path": str(path),
                "file_sha": R.file_sha(path),
                "numeric": R.RECIPES[arm]["numeric"],
                "categorical": R.RECIPES[arm]["categorical"],
            }
            for arm in R.ARMS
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
            self.names = features or json.loads(model_str or Path(model_file).read_text())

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


def selection(reg, *, arm="V142"):
    root = Path(reg["artifact_root"])
    report = bind(
        {
            "registration_sha": reg["registration_sha"],
            "stage": "screen",
            "arms": {
                a: {
                    "by_year": {
                        str(y): {
                            "delta_nll": -0.002 if a == arm else 0,
                            "raw_quality_pass": True,
                            "sufficient_population": True,
                        }
                        for y in (2021, 2022, 2023)
                    },
                    "pooled": {
                        "delta_nll": -0.002 if a == arm else 0,
                        "raw_quality_pass": True,
                        "sufficient_population": True,
                    },
                }
                for a in R.ARMS
            },
        },
        "report_sha",
    )
    report_path = write(root / "evaluation/screen/report.json", report)
    return write(
        root / "selection.json",
        bind(
            {
                "status": "SELECTED",
                "selected_arm": arm,
                "registration_sha": reg["registration_sha"],
                "screen_report_file_sha": R.file_sha(report_path),
                "screen_report_sha": report["report_sha"],
            },
            "selection_sha",
        ),
    )


def test_registered_common_data_and_six_recipe_schemas(registered):
    path, reg, _ = registered
    assert R.validate_registration(path) == reg
    assert len(R.stage_jobs(reg, "screen")) == 54
    sizes = {
        "V142": 142,
        "C144": 144,
        "VC158": 158,
        "PL31": 128,
        "PM2K": 128,
        "L250": 128,
        "M31": 112,
        "MF1": 112,
    }
    for arm in R.ARMS:
        _data, numeric, categorical = R.input_schema(reg, arm)
        assert len(numeric + categorical) == sizes[arm]
        assert numeric == list(R.BASELINE_NUM) + R.RECIPES[arm]["numeric"]
        assert categorical == list(R.BASELINE_CAT) + R.RECIPES[arm]["categorical"]
        assert len(R.stage_jobs(reg, "confirm", [arm])) == 6
        assert len(R.stage_jobs(reg, "final", [arm])) == 15
    assert len(R.BASELINE_NUM + R.BASELINE_CAT) == 112
    assert len(R.P_NUM) == 16 and len(R.V_NUM) == 14 and len(R.C_NUM) == 16
    with pytest.raises(R.ProbeRefused, match="SELECTED_ARM_REQUIRED"):
        R.stage_jobs(reg, "final")
    with pytest.raises(R.ProbeRefused, match="SCREEN_ARMS_CHANGED"):
        R.stage_jobs(reg, "screen", ["V142"])


@pytest.mark.parametrize(
    "change",
    [
        {"rounds": 301},
        {"limits": {**R.LIMITS, "max_workers": True}},
        {"weight_definition": {**R.WEIGHT_DEFINITION, "V142": "weighted"}},
    ],
)
def test_registration_refuses_changed_design(registered, change):
    path, reg, _ = registered
    write(path, bind({**reg, **change}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
        R.validate_registration(path)


def test_recipe_comparison_requires_common_data(registered):
    path, reg, _ = registered
    data = {k: dict(v) for k, v in reg["dataset"].items()}
    data["C144"]["file_sha"] = "0" * 64
    write(path, bind({**reg, "dataset": data}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="COMMON_DATASET_REQUIRED"):
        R.validate_registration(path)


def test_all_arms_remain_strictly_unweighted_and_training_only():
    frame = pd.DataFrame(
        {
            "race_id": ["old", "new", "new"],
            "race_date": pd.to_datetime(["2016-01-01", "2020-12-31", "2020-12-31"]),
        }
    )
    for arm in R.FIT_ARMS:
        job = {"arm": arm, "year": 2021, "seed": 1}
        weights, audit = R.training_weights(frame, job)
        assert weights is None and not audit["applied_to_dataset"]
        assert audit["min"] == audit["max"] == audit["mean"] == 1
        assert audit["definition"] == "uniform"
        for date in ("2021-01-01", "2006-12-31"):
            changed = frame.copy()
            changed.loc[0, "race_date"] = pd.Timestamp(date)
            with pytest.raises(R.ProbeRefused, match="WEIGHT_TRAINING_WINDOW_INVALID"):
                R.training_weights(changed, job)
    changed = frame.copy()
    changed.loc[1, "race_date"] = pd.Timestamp("2020-12-30")
    with pytest.raises(R.ProbeRefused, match="WEIGHT_RACE_DATE_CONFLICT"):
        R.training_weights(changed, job)


@pytest.mark.parametrize("arm", R.FIT_ARMS)
def test_fake_fit_weights_train_only_dictionary_and_native_replay(registered, fake_native, arm):
    _path, reg, _ = registered
    job = {"arm": arm, "year": 2021, "seed": 1}
    train, target, _, _, first = R.fit_inputs(reg, job)
    assert len(train) == 50012 and first == 2007
    assert pd.to_datetime(train.race_date).max().year < 2021
    assert set(pd.to_datetime(target.race_date).dt.year) == {2021}
    output = Path(reg["artifact_root"]) / "attempts/000001/fit"
    manifest = R.fit_one(reg, job, output)
    assert len(fake_native) == 1
    params, dataset, rounds = fake_native[0]
    assert params == {**R.RECIPES[arm]["params"], "seed": 1} and rounds == 300
    assert manifest["recipe"] == R.RECIPES[arm]
    assert len(dataset.kwargs["label"]) == len(train)
    assert "unseen-target" not in manifest["cat_maps"]["sex"]
    assert manifest["production_activation_allowed"] is False
    assert manifest["train_from"] == "2007-01-01"
    assert manifest["native_roundtrip_max_abs_diff"] == 0
    assert "weight" not in dataset.kwargs
    R._verify_fit(reg, job, output, replay=True)
    assert len(fake_native) == 1
    changed = R.read(output / "manifest.json")
    changed["training_weights"]["mean"] = 2
    changed = bind(changed, "manifest_sha")
    write(output / "manifest.json", changed)
    with pytest.raises(R.ProbeRefused):
        R._verify_fit(reg, job, output, replay=True)


def test_confirmation_requires_sealed_development_selection_and_report(registered):
    _path, reg, _ = registered
    with pytest.raises(R.ProbeRefused, match="SCREEN_SELECTION_REQUIRED"):
        R.selection_context(reg, "confirm")
    path = selection(reg)
    arms, context = R.selection_context(reg, "confirm", path)
    assert arms == ("V142",)
    assert context["selection_file_sha"] == R.file_sha(path)
    with pytest.raises(R.ProbeRefused, match="SCREEN_SELECTION_NOT_ALLOWED"):
        R.selection_context(reg, "screen", path)
    report = Path(reg["artifact_root"]) / "evaluation/screen/report.json"
    value = R.read(report)
    write(report, bind({**value, "different": True}, "report_sha"))
    with pytest.raises(R.ProbeRefused, match="SCREEN_SELECTION_REPORT_CHANGED"):
        R.selection_context(reg, "confirm", path)


def test_no_selection_never_starts_confirmation(registered, monkeypatch):
    path, reg, _ = registered
    chosen = selection(reg)
    value = R.read(chosen)
    write(
        chosen,
        bind({**value, "status": "NO_SELECTION", "selected_arm": None}, "selection_sha"),
    )
    monkeypatch.setattr(R.subprocess, "Popen", lambda *a, **k: pytest.fail("child started"))
    with pytest.raises(R.ProbeRefused, match="SCREEN_SELECTION_INVALID"):
        R.run_stage(path, "confirm", selection_path=chosen)


def test_confirmation_requires_every_screen_receipt(registered, monkeypatch):
    _path, reg, _ = registered
    selected = selection(reg)
    jobs = R.stage_jobs(reg, "screen")
    store = R.ArtifactStore(reg["artifact_root"])
    R.write_sealed(
        store,
        "stages/screen.json",
        {
            "status": "STAGE_COMPLETE",
            "stage": "screen",
            "registration_sha": reg["registration_sha"],
            "jobs": len(jobs),
            "receipts": [R.identity_sha(job) for job in jobs],
        },
        "stage_sha",
    )
    seen = []

    def completed(_reg, job, *, replay):
        assert not replay
        seen.append(job)
        return {"receipt_sha": R.identity_sha(job)}

    monkeypatch.setattr(R, "completed_job", completed)
    monkeypatch.setattr(E, "read_report", lambda *_: None)
    R._stage_dependency(reg, "confirm", selected)
    assert seen == jobs
    monkeypatch.setattr(R, "completed_job", lambda *a, **k: None)
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_NOT_COMPLETE"):
        R._stage_dependency(reg, "confirm", selected)


def test_attempt_selection_cannot_change(registered):
    _path, reg, _ = registered
    selected = selection(reg)
    arms, context = R.selection_context(reg, "confirm", selected)
    start = {"stage": "confirm", **context}
    assert R._start_jobs(reg, start) == R.stage_jobs(reg, "confirm", arms)
    with pytest.raises(R.ProbeRefused, match="START_SELECTION_CHANGED"):
        R._start_jobs(reg, {**start, "selection_file_sha": "0" * 64})


def test_completed_attempt_reuse_requires_full_closure_and_native_replay(registered, fake_native):
    _path, reg, _ = registered
    job = {"arm": "V142", "year": 2021, "seed": 1}
    root = Path(reg["artifact_root"])
    output = root / "attempts/000001/fit"
    manifest = R.fit_one(reg, job, output)
    store = R.ArtifactStore(root)
    R.write_sealed(
        store,
        "attempts/000001/start.json",
        {
            "status": "STARTED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "stage": "screen",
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
                str((output / name).relative_to(root)): R.file_sha(output / name)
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
    assert len(fake_native) == 1
    value = R.read(output.parent / "start.json")
    value["selection_file_sha"] = "0" * 64
    write(output.parent / "start.json", bind(value, "start_sha"))
    with pytest.raises(R.ProbeRefused, match="START_SELECTION_CHANGED"):
        R.completed_job(reg, job, replay=True)


def test_final_requires_selected_confirmation_closure(registered, monkeypatch):
    _path, reg, _ = registered
    selected = selection(reg)
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_NOT_COMPLETE"):
        R._stage_dependency(reg, "final", selected)
    jobs = R.stage_jobs(reg, "confirm", ["V142"])
    _, context = R.selection_context(reg, "final", selected)
    store = R.ArtifactStore(reg["artifact_root"])
    report = {
        "status": "STAGE_COMPLETE",
        "stage": "confirm",
        "registration_sha": reg["registration_sha"],
        "jobs": len(jobs),
        "receipts": [R.identity_sha(job) for job in jobs],
        **context,
    }
    R.write_sealed(store, "stages/confirm.json", report, "stage_sha")
    seen = []

    def completed(_reg, job, *, replay):
        seen.append(job)
        return {"receipt_sha": R.identity_sha(job)}

    monkeypatch.setattr(R, "completed_job", completed)
    monkeypatch.setattr(E, "read_report", lambda *_: None)
    R._stage_dependency(reg, "final", selected)
    assert seen == jobs
    write(
        store.path("stages/confirm.json"),
        bind({**report, "receipts": report["receipts"][::-1]}, "stage_sha"),
    )
    with pytest.raises(R.ProbeRefused, match="PREVIOUS_STAGE_RECEIPTS_CHANGED"):
        R._stage_dependency(reg, "final", selected)


def test_launch_failure_charged_and_never_retried_or_logged_raw(registered, monkeypatch, capsys):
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


@pytest.mark.parametrize("kind", ["starts", "seconds"])
def test_global_budget_refused_before_child(registered, monkeypatch, kind):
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
    monkeypatch.setattr(R.subprocess, "Popen", lambda *a, **k: pytest.fail("child started"))
    with pytest.raises(R.ProbeRefused, match="BUDGET_EXHAUSTED"):
        R._launch(path, reg, "screen", {"arm": "V142", "year": 2021, "seed": 1})


@pytest.mark.parametrize("boundary", ["time", "rss"])
def test_supervisor_kills_only_its_child_on_registered_limits(registered, monkeypatch, boundary):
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
        R._launch(path, reg, "screen", {"arm": "V142", "year": 2021, "seed": 1})
    assert child.killed
    store = R.ArtifactStore(reg["artifact_root"])
    assert R.budget(store, reg)["failed_starts"] == 1
    assert not list(store.path("completed").glob("**/*.json"))


def test_accounting_refuses_an_unfinished_or_modified_attempt(registered):
    _path, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    prefix = "attempts/000001"
    job = {"arm": "V142", "year": 2021, "seed": 1}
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


def test_recipe_changes_refused_even_with_new_registration_seal(registered):
    path, reg, _ = registered
    recipes = copy.deepcopy(reg["recipes"])
    recipes["PL31"]["params"]["num_leaves"] = 63
    write(path, bind({**reg, "recipes": recipes}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
        R.validate_registration(path)


def test_only_requested_hyperparameters_change():
    for arm in ("V142", "C144", "VC158"):
        assert R.RECIPES[arm]["params"] == R.FIXED_PARAMS
    for arm, change in {
        "PL31": {"num_leaves": 31},
        "PM2K": {"min_data_in_leaf": 2000},
        "L250": {"lambda_l2": 50},
        "M31": {"num_leaves": 31},
        "MF1": {"feature_fraction": 1.0},
    }.items():
        assert R.RECIPES[arm]["params"] == {**R.FIXED_PARAMS, **change}
    assert all(r["rounds"] == 300 for r in R.RECIPES.values())
    recipe = R.recipe_for("V142")
    recipe["params"]["num_leaves"] = 1
    recipe["numeric"].clear()
    assert R.RECIPES["V142"]["params"]["num_leaves"] == 63
    assert len(R.RECIPES["V142"]["numeric"]) == len(R.P_NUM) + len(R.V_NUM)


def test_unsupported_arm_cannot_launch_a_fit(registered):
    _path, reg, _ = registered
    selected = selection(reg, arm="B25")
    with pytest.raises(R.ProbeRefused, match="SCREEN_SELECTION_INVALID"):
        R.selection_context(reg, "confirm", selected)
    with pytest.raises(R.ProbeRefused, match="JOB_NOT_REGISTERED"):
        R.validate_job({"arm": "B50", "year": 2026, "seed": 1})


@pytest.mark.parametrize("arm", ["M31", "MF1"])
def test_reused_screen_arms_only_allocate_new_fits_after_screen(registered, arm):
    _, reg, _ = registered
    assert all(job["arm"] not in R.REUSED_SCREEN_ARMS for job in R.stage_jobs(reg, "screen"))
    for year in (2021, 2022, 2023):
        with pytest.raises(R.ProbeRefused, match="JOB_NOT_REGISTERED"):
            R.validate_job({"arm": arm, "year": year, "seed": 1})
    for year in (2024, 2025, 2026):
        R.validate_job({"arm": arm, "year": year, "seed": 1})
    _, numeric, categorical = R.input_schema(reg, arm)
    assert numeric == list(R.BASELINE_NUM) and categorical == list(R.BASELINE_CAT)
    assert len(R.stage_jobs(reg, "confirm", [arm])) == 6
    assert len(R.stage_jobs(reg, "final", [arm])) == 15


def test_resealed_nonoptimal_selection_cannot_allocate_confirmation(registered):
    _, reg, _ = registered
    path = selection(reg, arm="V142")
    value = R.read(path)
    write(path, bind({**value, "selected_arm": "PL31"}, "selection_sha"))
    with pytest.raises(R.ProbeRefused, match="SCREEN_SELECTION_RULE_CHANGED"):
        R.selection_context(reg, "confirm", path)
