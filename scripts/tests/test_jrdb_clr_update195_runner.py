"""195 generated-data fits: temporal window, capacity, selection and immutable reuse."""

import datetime as dt
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_update195 import runner as R


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def bind(value, key):
    value = {k: v for k, v in value.items() if k != key}
    return {**value, key: R.identity_sha(value)}


@pytest.fixture
def fake_evaluate(monkeypatch):
    import scripts.jrdb_clr_update195 as package

    E = types.ModuleType("scripts.jrdb_clr_update195.evaluate")
    E.GATE = {"generated": True}
    E.BLENDS = {"fixed112": 0.5, "conditional": 0.5}
    E.CONTROL_DEFINITION = {"business": True}
    E.SELECTION_POLICY = {
        "test_profile": "conservative FULL_STD and two-early-fold selection"
    }
    monkeypatch.setitem(sys.modules, E.__name__, E)
    monkeypatch.setattr(package, "evaluate", E, raising=False)
    return E


@pytest.fixture
def registered(tmp_path, monkeypatch, fake_evaluate):
    monkeypatch.setattr(R, "SAFE_ARTIFACT_ROOT", tmp_path)
    dates = [("2020-01-07", 25001)] + [
        (d, 1)
        for d in (
            "2010-01-01",
            "2017-12-31",
            "2018-01-01",
            "2018-12-31",
            "2019-01-01",
            "2019-06-30",
            "2019-07-01",
            "2019-11-01",
            "2019-11-02",
            "2024-12-31",
            "2025-01-10",
            "2025-01-11",
            "2025-06-30",
            "2025-07-01",
            "2025-12-31",
            "2026-01-09",
            "2026-01-10",
            "2026-06-30",
            "2026-07-10",
            "2026-07-11",
            "2026-11-01",
            "2026-11-02",
            "2026-11-14",
            "2026-11-15",
        )
    ]
    rows = []
    for day, n in dates:
        for i in range(n):
            for number in (1, 2):
                rows.append(
                    {
                        "race_id": day.replace("-", "") + f"{i:04d}",
                        "horse_id": f"2020{i * 2 + number:06d}",
                        "horse_number": number,
                        "race_date": dt.date.fromisoformat(day),
                        "won": int(number == 1),
                        "finish_order": number,
                        "result_status": "finished",
                        "odds": 3.0,
                        "field_size": 2,
                        "race_ok": True,
                        "complete_results": True,
                        "sex": day,
                    }
                )
    frame = pd.DataFrame(rows)
    cols = {c: 0.3 for c in R.BASELINE_NUM + R.P_NUM + R.R_NUM if c not in frame}
    cols.update({c: "known" for c in R.BASELINE_CAT if c not in frame})
    frame = pd.concat([frame, pd.DataFrame(cols, index=frame.index)], axis=1)
    data = tmp_path / "rows.parquet"
    frame.to_parquet(data, index=False)
    manifest = write(tmp_path / "manifest.json", {"synthetic": True})
    proof = write(tmp_path / "source-proof.json", {"synthetic": True})
    parents = write(tmp_path / "parent-snapshot.json", {"synthetic": True})
    reuse = write(tmp_path / "reuse.json", {"training_projection_identical": True})
    guard = write(tmp_path / "guard.json", bind({"protected_files": {}}, "guard_sha"))
    E = fake_evaluate
    v = {
        "experiment_contract_version": "jrdb-clr-update195-v1",
        "source_contract_version": R.VERSION,
        "source_contract_sha": R.CONTRACT_SHA,
        "runtime": R.runtime(),
        "params": R.FIXED_PARAMS,
        "rounds": 300,
        "configs": list(R.CONFIGS),
        "fit_arms": list(R.FIT_ARMS),
        "recipes": R.RECIPES,
        "folds": R.FOLDS,
        "stages": R.STAGES,
        "limits": R.LIMITS,
        "smoke_reserved_starts": 6,
        "smoke_reserved_seconds": 120,
        "weight_definition": R.WEIGHT_DEFINITION,
        "conditional_objective_profile": R.O.PROFILE,
        "evaluation_gate": E.GATE,
        "blend_definitions": E.BLENDS,
        "control_definition": E.CONTROL_DEFINITION,
        "selection_policy": E.SELECTION_POLICY,
        "dataset_manifest_path": str(manifest),
        "dataset_manifest_file_sha": R.file_sha(manifest),
        "source_proofs": [{"path": str(proof), "file_sha": R.file_sha(proof)}],
        "parent_snapshots": [{"path": str(parents), "file_sha": R.file_sha(parents)}],
        "reuse_proof": {"path": str(reuse), "file_sha": R.file_sha(reuse)},
        "before_research_path": str(guard),
        "before_research_file_sha": R.file_sha(guard),
        "before_research_guard_sha": R.read(guard)["guard_sha"],
        "dataset": {
            c: {
                "path": str(data),
                "file_sha": R.file_sha(data),
                "numeric": R.RECIPES[c]["numeric"],
                "categorical": [],
            }
            for c in R.FIT_ARMS
        },
        "code_hashes": {str(Path(R.__file__).resolve()): R.file_sha(R.__file__)},
        "artifact_root": str(tmp_path / "training"),
        "automatic_adoption": False,
        "historical_revised": True,
        "unseen_holdout": False,
        "historical_point_in_time_proven": False,
    }
    reg = bind(v, "registration_sha")
    path = write(tmp_path / "registration.json", reg)
    return path, reg, frame


def freeze_selection(reg, E, config="FULL_STD", reason="generated rule decision"):
    root = Path(reg["artifact_root"])
    decision = {
        "selected_config": config,
        "selection_policy": reg["selection_policy"],
        "eligibility": {c: c == config for c in R.CONFIGS},
        "scores": {c: 1.0 for c in R.CONFIGS},
        "reason": reason,
    }
    report = bind(
        {
            "registration_sha": reg["registration_sha"],
            "stage": "early",
            "fake_controls_valid": True,
            "expected_decision": decision,
        },
        "report_sha",
    )
    p = write(root / "evaluation/early/report.json", report)
    E.read_report = lambda _reg, stage: R.sealed(R.read(p), "report_sha")
    E.selection_from_report = lambda report: report["expected_decision"]
    selected = bind(
        {
            "status": "SELECTED",
            "registration_sha": reg["registration_sha"],
            **decision,
            "early_report_file_shas": {"early": R.file_sha(p)},
            "early_report_shas": {"early": report["report_sha"]},
        },
        "selection_sha",
    )
    write(root / "selection.json", selected)
    return selected


@pytest.fixture
def fake_native(monkeypatch):
    calls = []

    class Dataset:
        def __init__(self, matrix, **kw):
            self.matrix, self.kwargs = matrix, kw

        def get_label(self):
            return self.kwargs["label"]

        def get_weight(self):
            return self.kwargs.get("weight")

    class Booster:
        def __init__(self, *, features=None, rounds=None, model_str=None):
            saved = (
                json.loads(model_str)
                if model_str
                else {"features": features, "rounds": rounds}
            )
            self.names, self.rounds = saved["features"], saved["rounds"]

        def feature_name(self):
            return self.names

        def num_feature(self):
            return len(self.names)

        def current_iteration(self):
            return self.rounds

        def model_to_string(self, *, num_iteration):
            assert num_iteration == self.rounds
            return json.dumps({"features": self.names, "rounds": num_iteration})

        def predict(self, matrix, *, raw_score=False, num_threads, num_iteration):
            assert num_threads == 1 and num_iteration <= self.rounds
            score = (
                matrix[:, 0].astype(float)
                + np.arange(len(matrix)) % 2 * num_iteration / 600
            )
            return score if raw_score else 1 / (1 + np.exp(-score))

    def train(params, dataset, *, num_boost_round):
        assert (
            callable(params["objective"]) or params["objective"] == "binary"
        ) and "weight" not in dataset.kwargs
        calls.append((params, dataset, num_boost_round))
        return Booster(features=dataset.kwargs["feature_name"], rounds=num_boost_round)

    monkeypatch.setattr(R.lgb, "Dataset", Dataset)
    monkeypatch.setattr(R.lgb, "Booster", Booster)
    monkeypatch.setattr(R.lgb, "train", train)
    return calls


def allocate(reg, job, ordinal=1, choice=None):
    root = Path(reg["artifact_root"])
    folder = root / f"attempts/{ordinal:06d}"
    start = {
        "status": "STARTED",
        "registration_sha": reg["registration_sha"],
        "job": job,
        "stage": next(s for s, v in R.STAGES.items() if job["fold"] in v["folds"]),
        "selection_binding": choice or {},
        "controller_pid": 42,
        "started_at": "2026-11-18T00:00:00+00:00",
    }
    write(folder / "start.json", bind(start, "start_sha"))
    write(
        folder / "launch.json", {"pid": os.getpid(), "started_at": start["started_at"]}
    )
    write(
        folder / "worker.json",
        {"pid": os.getpid(), "registration_sha": reg["registration_sha"]},
    )
    return folder / "fit"


def close(reg, job, output, manifest):
    root = Path(reg["artifact_root"])
    folder = output.parent
    result = bind(
        {
            "status": "FIT_COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "manifest_sha": manifest["manifest_sha"],
            "peak_rss_bytes": 1000000,
        },
        "result_sha",
    )
    write(folder / "result.json", result)
    end = bind(
        {
            "status": "COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "start_file_sha": R.file_sha(folder / "start.json"),
            "elapsed_seconds": 500.0,
            "peak_rss_bytes": 1000000,
        },
        "end_sha",
    )
    write(folder / "end.json", end)
    done = bind(
        {
            "status": "COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "output": str(output.relative_to(root)),
            "files": {
                str((output / n).relative_to(root)): R.file_sha(output / n)
                for n in R.fit_files(job)
            },
            "start_file_sha": R.file_sha(folder / "start.json"),
            "end_file_sha": R.file_sha(folder / "end.json"),
            "worker_result_file_sha": R.file_sha(folder / "result.json"),
        },
        "receipt_sha",
    )
    write(root / f"completed/{R.job_id(job)}.json", done)
    return done


def test_fixed_2x2_schemas_and_no_new_FULL_STD_fit(registered, fake_evaluate):
    p, reg, _ = registered
    assert R.validate_registration(p) == reg
    assert tuple(R.CONFIGS) == ("FULL_STD", "Y7_STD", "FULL_SMALL", "Y7_SMALL")
    assert [len(R.stage_jobs(reg, s)) for s in ("early", "h2")] == [18, 9]
    assert all(
        len(R.input_schema(reg, c)[1] + R.input_schema(reg, c)[2]) == 146
        for c in R.FIT_ARMS
    )
    assert R.RECIPES["FULL_STD"]["params"]["num_leaves"] == 63
    assert {
        k: R.RECIPES["FULL_SMALL"]["params"][k]
        for k in ("num_leaves", "min_data_in_leaf", "lambda_l2")
    } == {"num_leaves": 31, "min_data_in_leaf": 2000, "lambda_l2": 50.0}
    freeze_selection(reg, fake_evaluate, "FULL_STD")
    assert R.stage_jobs(reg, "latest") == []
    with pytest.raises(R.ProbeRefused, match="JOB_NOT_REGISTERED"):
        R.validate_job({"config": "FULL_STD", "fold": "h1_2025", "seed": 1})


@pytest.mark.parametrize(
    "fold,start,end,targetstart,targetend",
    [
        ("h1_2025", "2018-01-01", "2024-12-31", "2025-01-11", "2025-06-30"),
        ("h1_2026", "2019-01-01", "2025-12-31", "2026-01-10", "2026-06-30"),
        ("h2_2026", "2019-07-01", "2026-06-30", "2026-07-11", "2026-11-01"),
        ("latest", "2019-11-02", "2026-11-01", "2026-11-14", "2026-11-15"),
    ],
)
def test_exact_7calendar_year_inclusive_window_and_gap(
    registered, fold, start, end, targetstart, targetend
):
    _, reg, _ = registered
    job = {"config": "Y7_STD", "fold": fold, "seed": 1}
    train, target, *_ = R.fit_inputs(reg, job)
    assert str(train.race_date.min()) == start and str(train.race_date.max()) == end
    assert (
        str(target.race_date.min()) == targetstart
        and str(target.race_date.max()) == targetend
    )
    assert R.training_weights(train, job)[1]["cutoff"] == end
    assert not set(train.race_id) & set(target.race_id)
    with pytest.raises(R.ProbeRefused, match="WEIGHT_TRAINING_WINDOW_INVALID"):
        R.training_weights(target, job)


def test_full_window_keeps_old_rows_while7y_drops_them(registered):
    _, reg, _ = registered
    full = R.fit_inputs(reg, {"config": "FULL_SMALL", "fold": "h1_2025", "seed": 1})[0]
    seven = R.fit_inputs(reg, {"config": "Y7_STD", "fold": "h1_2025", "seed": 1})[0]
    assert full.race_date.min() == dt.date(
        2010, 1, 1
    ) and seven.race_date.min() == dt.date(2018, 1, 1)
    assert len(full) > len(seven)


@pytest.mark.parametrize("config", R.FIT_ARMS)
def test_fake_native300_capacity_and_trainonly_category_replay(
    registered, fake_native, config
):
    _, reg, _ = registered
    job = {"config": config, "fold": "h1_2025", "seed": 1}
    out = allocate(reg, job)
    m = R.fit_one(reg, job, out)
    assert (
        len(fake_native) == 1
        and fake_native[0][2] == 300
        and callable(fake_native[0][0]["objective"])
    )
    assert (
        m["rounds"] == m["actual_iterations"] == 300
        and set(p.name for p in out.iterdir()) == R.FIT_FILES
    )
    assert m["selection_binding"] == {} and "2025-01-11" not in m["cat_maps"]["sex"]
    assert ("2010-01-01" in m["cat_maps"]["sex"]) is (config == "FULL_SMALL")
    assert m["params"]["num_leaves"] == (63 if config == "Y7_STD" else 31)
    done = close(reg, job, out, m)
    assert R.completed_job(reg, job, replay=True) == done and len(fake_native) == 1
    pred = pd.read_parquet(out / "predictions.parquet")
    assert np.allclose(pred.groupby("race_id").p_raw.sum(), 1)
    pred.loc[0, "odds"] += 1
    pred.to_parquet(out / "predictions.parquet", index=False)
    with pytest.raises(R.ProbeRefused):
        R.completed_job(reg, job, replay=True)


def test_latest_new_config15only_and_selection_is_manifest_bound(
    registered, fake_evaluate, fake_native
):
    _, reg, _ = registered
    freeze_selection(reg, fake_evaluate, "Y7_SMALL")
    jobs = R.stage_jobs(reg, "latest")
    assert len(jobs) == 15 and {j["config"] for j in jobs} == {"Y7_SMALL"}
    job = jobs[0]
    binding = R.selection_binding(reg, job)
    out = allocate(reg, job, choice=binding)
    m = R.fit_one(reg, job, out)
    assert m["selection_binding"] == binding and m["train_from"] == "2019-11-02"
    R._verify_fit(reg, job, out, replay=True)
    with pytest.raises(R.ProbeRefused, match="LATEST_CONFIG_NOT_SELECTED"):
        R.selection_binding(reg, {"config": "Y7_STD", "fold": "latest", "seed": 1})


def test_selection_required_before_H2_or_latest(registered):
    _, reg, _ = registered
    for fold in ("h2_2026", "latest"):
        with pytest.raises((OSError, R.ProbeRefused)):
            R.selection_binding(reg, {"config": "Y7_STD", "fold": fold, "seed": 1})


def test_resealed_selection_cannot_change_early_report_binding(
    registered, fake_evaluate
):
    _, reg, _ = registered
    selected = freeze_selection(reg, fake_evaluate, "Y7_STD")
    selected["early_report_file_shas"] = {"early": "a" * 64}
    write(
        Path(reg["artifact_root"]) / "selection.json", bind(selected, "selection_sha")
    )
    with pytest.raises(R.ProbeRefused, match="SELECTION_EARLY_REPORT_BINDING_CHANGED"):
        R.load_selection(reg)


@pytest.mark.parametrize("field", ["parent_snapshots", "source_proofs", "reuse_proof"])
def test_parent_and_reuse_physical_drift_refuses_beforefit(registered, field):
    p, reg, _ = registered
    ref = reg[field][0] if isinstance(reg[field], list) else reg[field]
    Path(ref["path"]).write_text("changed")
    with pytest.raises(R.ProbeRefused):
        R.validate_registration(p)


@pytest.mark.parametrize(
    "change",
    [
        {"rounds": 600},
        {"folds": {}},
        {"limits": {**R.LIMITS, "max_workers": True}},
        {"recipes": {}},
        {"selection_policy": {}},
    ],
)
def test_changed_preregistered_design_refused(registered, change):
    p, reg, _ = registered
    write(p, bind({**reg, **change}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
        R.validate_registration(p)


def test_actual_failed_start_is_durable_and_never_automatically_retried(
    registered, monkeypatch
):
    path, reg, _ = registered
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise OSError("private provider detail")

    monkeypatch.setattr(R.subprocess, "Popen", fail)
    job = {"config": "Y7_STD", "fold": "h1_2025", "seed": 1}
    with pytest.raises(OSError):
        R._launch(path, reg, "early", job)
    ledger = R.budget(R.ArtifactStore(reg["artifact_root"]), reg)
    assert (
        ledger["actual_starts"]
        == ledger["failed_starts"]
        == ledger["historical_starts"]
        == 1
        and ledger["charged_starts"] == 7
    )
    with pytest.raises(R.ProbeRefused, match="FAILED_ATTEMPT_REQUIRES_REVIEW"):
        R._launch(path, reg, "early", job)
    assert len(calls) == 1


@pytest.mark.parametrize("boundary", ["time", "rss"])
def test_supervisor_stops_only_owned_child_on_limit(registered, monkeypatch, boundary):
    path, reg, _ = registered
    child = SimpleNamespace(pid=999999, returncode=None, killed=False)

    def kill():
        child.killed = True
        child.returncode = -9

    child.kill = kill
    child.poll = lambda: child.returncode
    child.wait = lambda **k: child.returncode
    monkeypatch.setattr(R.subprocess, "Popen", lambda *a, **k: child)
    if boundary == "time":
        stamps = iter([0, 601, 601])
        monkeypatch.setattr(R.time, "monotonic", lambda: next(stamps))
    else:
        monkeypatch.setattr(R.time, "monotonic", lambda: 0)
        monkeypatch.setattr(
            R.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(
                returncode=0, stdout=str(R.LIMITS["max_rss_bytes"] // 1024 + 1)
            ),
        )
    with pytest.raises(
        R.ProbeRefused,
        match="FIT_TIMEOUT" if boundary == "time" else "FIT_RSS_EXCEEDED",
    ):
        R._launch(
            path, reg, "early", {"config": "Y7_STD", "fold": "h1_2025", "seed": 1}
        )
    assert (
        child.killed
        and R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["failed_starts"] == 1
    )


def test_controller_lock_prevents_concurrent_lookup(registered, monkeypatch):
    path, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    monkeypatch.setattr(
        R,
        "completed_job",
        lambda *a, **k: pytest.fail("foreign controller cache lookup"),
    )
    with store.path("controller.lock").open("a") as lock:
        R.fcntl.flock(lock.fileno(), R.fcntl.LOCK_EX | R.fcntl.LOCK_NB)
        with pytest.raises(R.ProbeRefused, match="CONTROLLER_ALREADY_ACTIVE"):
            R.execute_job(path, {"config": "Y7_STD", "fold": "h1_2025", "seed": 1})


@pytest.mark.parametrize(
    "winner,wrong,reason",
    [
        ("Y7_STD", "FULL_SMALL", "improved two early folds"),
        ("FULL_STD", "Y7_STD", "conservative fallback no eligible improvement"),
        ("FULL_STD", "Y7_SMALL", "fixed tie order FULL_STD first"),
    ],
)
def test_resealed_wrong_selected_config_cannot_start_latest(
    registered, fake_evaluate, winner, wrong, reason
):
    _, reg, _ = registered
    selection = freeze_selection(reg, fake_evaluate, winner, reason)
    selection["selected_config"] = wrong
    write(
        Path(reg["artifact_root"]) / "selection.json", bind(selection, "selection_sha")
    )
    with pytest.raises(R.ProbeRefused, match="SELECTION_RULE_DECISION_CHANGED"):
        R.stage_jobs(reg, "latest")


def real_selection_report_fixture(path, reg, monkeypatch, mode):
    """Real evaluator+selection+metrics, with generated full-field vectors and fake native loading."""
    import importlib.util
    import scripts.jrdb_clr_update195 as package

    source = Path(R.__file__).with_name("evaluate.py")
    spec = importlib.util.spec_from_file_location(
        "scripts.jrdb_clr_update195._evaluate_real_test_instance", source
    )
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    monkeypatch.setattr(package, "evaluate", E)
    monkeypatch.setitem(sys.modules, "scripts.jrdb_clr_update195.evaluate", E)
    reg = bind(
        {
            **reg,
            "evaluation_gate": E.GATE,
            "blend_definitions": E.BLENDS,
            "control_definition": E.CONTROL_DEFINITION,
            "selection_policy": E.SELECTION_POLICY,
        },
        "registration_sha",
    )
    write(path, reg)
    root = Path(reg["artifact_root"])
    receipts = []
    for i, job in enumerate(R.stage_jobs(reg, "early")):
        receipt = bind(
            {
                "status": "COMPLETED",
                "registration_sha": reg["registration_sha"],
                "job": job,
                "output": f"generated/{i}",
                "files": {},
            },
            "receipt_sha",
        )
        write(root / f"completed/{R.job_id(job)}.json", receipt)
        receipts.append(receipt["receipt_sha"])
    monkeypatch.setattr(
        R,
        "completed_job",
        lambda reg, job, *, replay: R.sealed(
            R.read(root / f"completed/{R.job_id(job)}.json"), "receipt_sha"
        ),
    )
    closure = write(
        root / "stages/early.json",
        bind(
            {
                "status": "STAGE_COMPLETE",
                "stage": "early",
                "registration_sha": reg["registration_sha"],
                "jobs": 18,
                "receipts": receipts,
                "selection_binding": {},
            },
            "stage_sha",
        ),
    )
    files = {}
    by_fold = {}
    pooled = {}
    for fold in ("h1_2025", "h1_2026"):
        first = pd.Timestamp(R.FOLDS[fold]["target_start"])
        rows = []
        for race in range(100):
            day = first + pd.Timedelta(days=race // 5)
            for horse in (1, 2):
                rows.append(
                    {
                        "race_id": f"{day.year}{race:08d}",
                        "horse_id": f"2000{race * 2 + horse:06d}",
                        "horse_number": horse,
                        "race_date": day,
                        "won": int(horse == 1),
                        "finish_order": horse,
                        "result_status": "finished",
                        "odds": 3.0,
                        "field_size": 2,
                    }
                )
        target = pd.DataFrame(rows)
        outputs = {}
        for config in ("FROZEN_112", "FROZEN_CLR", *R.CONFIGS):
            probability = 0.6
            if config in R.FIT_ARMS and mode != "fallback":
                probability = (
                    0.602
                    if config == "Y7_STD" or mode == "tie" and config == "FULL_SMALL"
                    else 0.601
                )
            frame = E.scoring.fields(
                target.assign(
                    p_raw=np.where(target.won.eq(1), probability, 1 - probability)
                )
            )
            outputs[config] = frame
            file = root / f"evaluation/early/{fold}/{config}-ensemble.parquet"
            file.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(file, index=False)
            files[str(file.relative_to(root))] = R.file_sha(file)
            pooled.setdefault(config, []).append(frame)
        by_fold[fold] = {
            "summaries": {
                name: {**E.scoring.summary(frame)[0], "top1": E.scoring.top1(frame)}
                for name, frame in outputs.items()
            },
            "comparisons": E._score(outputs, list(R.CONFIGS), False),
            "factor_diagnostics_vs_updated_standard": {
                c: E.scoring.compare(
                    outputs[c],
                    outputs["FULL_STD"],
                    outputs["FROZEN_112"],
                    inferential=False,
                    primary=False,
                )
                for c in R.CONFIGS
            },
            "seeds": 3,
        }
    combined = {
        name: E.scoring.fields(pd.concat(parts, ignore_index=True))
        for name, parts in pooled.items()
    }
    comparisons = E._score(combined, list(R.CONFIGS), False)
    report = bind(
        {
            "status": "SCORED",
            "stage": "early",
            "registration_sha": reg["registration_sha"],
            "gate": E.GATE,
            "selection_policy": E.SELECTION_POLICY,
            "stage_file_sha": R.file_sha(closure),
            "by_fold": by_fold,
            "comparisons": comparisons,
            "ensemble_files": files,
            "selection_binding": {},
            "latest_input_and_score_provisional": False,
            "historical_revised": True,
            "unseen_holdout": False,
            "automatic_adoption": False,
            "overall_conclusion": E._conclusion("early", None, comparisons),
        },
        "report_sha",
    )
    reportpath = write(root / "evaluation/early/report.json", report)
    decision = E.selection_from_report(report)
    selection = bind(
        {
            "status": "SELECTED",
            "registration_sha": reg["registration_sha"],
            **decision,
            "early_report_file_shas": {"early": R.file_sha(reportpath)},
            "early_report_shas": {"early": report["report_sha"]},
        },
        "selection_sha",
    )
    write(root / "selection.json", selection)
    assert R.validate_registration(path) == reg
    return E, reg, selection


@pytest.mark.parametrize(
    "mode,winner", [("winner", "Y7_STD"), ("fallback", "FULL_STD"), ("tie", "Y7_STD")]
)
def test_real_E_selection_reader_rule_and_resealed_wrong_choice(
    registered, monkeypatch, mode, winner
):
    path, reg, _ = registered
    E, reg, selected = real_selection_report_fixture(path, reg, monkeypatch, mode)
    assert R.load_selection(reg)["selected_config"] == winner
    assert E.read_report(reg, "early")["stage"] == "early"
    selected["selected_config"] = "FULL_SMALL" if winner != "FULL_SMALL" else "Y7_SMALL"
    write(
        Path(reg["artifact_root"]) / "selection.json", bind(selected, "selection_sha")
    )
    with pytest.raises(R.ProbeRefused, match="SELECTION_RULE_DECISION_CHANGED"):
        R.stage_jobs(reg, "latest")


@pytest.mark.parametrize("change", ["empty_vectors", "metric", "result"])
def test_real_E_reader_rejects_resealed_missing_or_altered_evidence(
    registered, monkeypatch, change
):
    path, reg, _ = registered
    E, reg, _ = real_selection_report_fixture(path, reg, monkeypatch, "winner")
    reportpath = Path(reg["artifact_root"]) / "evaluation/early/report.json"
    report = R.read(reportpath)
    if change == "empty_vectors":
        report["ensemble_files"] = {}
    elif change == "metric":
        report["by_fold"]["h1_2025"]["summaries"]["Y7_STD"]["winner_nll"] += 0.01
    else:
        report["overall_conclusion"]["status"] = "CHANGED_RESULT"
    write(reportpath, bind(report, "report_sha"))
    with pytest.raises(
        ValueError,
        match="REPORT_ENSEMBLE_SET_CHANGED|REPORT_METRIC_OR_GATE_CHANGED|REPORT_CONCLUSION_CHANGED",
    ):
        E.read_report(reg, "early")
