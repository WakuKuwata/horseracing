"""Generated data and fake native backend only: no actual LightGBM fits."""

import copy
import datetime as dt
import json
import os
import types
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts.jrdb_clr_confirm196 import common as C
from scripts.jrdb_clr_confirm196 import runner as R


def write(path, value, seal=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if seal:
        value = {k: v for k, v in value.items() if k != seal}
        value = {**value, seal: R.identity_sha(value)}
    path.write_text(json.dumps(value, sort_keys=True))
    return value


@pytest.fixture(scope="module")
def rows():
    dates = ["2010-01-02"] * 50000 + [
        d
        for d in (
            "2026-06-30",
            "2026-07-10",
            "2026-07-11",
            "2026-11-01",
            "2026-11-02",
            "2026-11-14",
            "2026-11-15",
        )
        for _ in range(2)
    ]
    n = len(dates)
    base = {c: np.full(n, 0.3) for c in C.NUMERIC}
    base.update({c: np.full(n, "train", dtype=object) for c in C.CATEGORICAL})
    base.update(
        race_id=[f"{i // 2:012d}" for i in range(n)],
        horse_id=[f"{i:010d}" for i in range(n)],
        horse_number=np.arange(n) % 2 + 1,
        race_date=[dt.date.fromisoformat(d) for d in dates],
        won=(np.arange(n) % 2 == 0).astype(int),
        finish_order=np.arange(n) % 2 + 1,
        result_status="finished",
        field_size=2,
        race_ok=True,
        complete_results=True,
    )
    f = pd.DataFrame(base)
    f.loc[f.race_date >= dt.date(2026, 7, 11), "sex"] = "target_only"
    f.loc[f.race_date >= dt.date(2026, 11, 14), "sex"] = "latest_only"
    return f


@pytest.fixture
def registered(tmp_path, monkeypatch, rows):
    reg = {
        "registration_sha": "generated196",
        "artifact_root": str(tmp_path / "training"),
        "dataset": {"path": "never-read", "file_sha": "a" * 64},
        "recipe": copy.deepcopy(C.RECIPE),
        "folds": copy.deepcopy(C.FOLDS),
        "comparison_profile": copy.deepcopy(C.COMPARISON_PROFILE),
    }
    monkeypatch.setattr(C, "load_rows", lambda _: rows)
    monkeypatch.setattr(C, "validate_registration", lambda _: reg)
    return tmp_path / "registration.json", reg


@pytest.fixture
def native(monkeypatch):
    calls = []

    class Dataset:
        def __init__(self, matrix, **kwargs):
            self.matrix, self.kwargs = matrix, kwargs

        def get_label(self):
            return self.kwargs["label"]

        def get_weight(self):
            return self.kwargs.get("weight")

    class Booster:
        def __init__(
            self, *, model_str=None, model_file=None, features=None, rounds=300
        ):
            raw = (
                json.loads(Path(model_file).read_text() if model_file else model_str)
                if (model_file or model_str)
                else {"features": features, "rounds": rounds}
            )
            self.features, self.rounds = raw["features"], raw["rounds"]

        def feature_name(self):
            return self.features

        def num_feature(self):
            return len(self.features)

        def current_iteration(self):
            return self.rounds

        def model_to_string(self, *, num_iteration):
            return json.dumps({"features": self.features, "rounds": num_iteration})

        def predict(self, matrix, *, raw_score, num_threads, num_iteration):
            assert raw_score is True and num_threads == 1 and num_iteration == 300
            return np.arange(len(matrix)) % 2 * 0.5

    def train(params, dataset, *, num_boost_round):
        assert callable(params["objective"]) and "weight" not in dataset.kwargs
        gradient, hessian = params["objective"](np.zeros(len(dataset.matrix)), dataset)
        assert np.isfinite(gradient).all() and (hessian > 0).all()
        calls.append((params, dataset, num_boost_round))
        return Booster(features=dataset.kwargs["feature_name"], rounds=num_boost_round)

    monkeypatch.setattr(R.lgb, "Dataset", Dataset)
    monkeypatch.setattr(R.lgb, "Booster", Booster)
    monkeypatch.setattr(R.lgb, "train", train)
    return calls


def allocate(reg, job, ordinal=1):
    a = Path(reg["artifact_root"]) / f"attempts/{ordinal:06d}"
    start = write(
        a / "start.json",
        {
            "status": "STARTED",
            "job": job,
            "stage": job["fold"],
            "registration_sha": reg["registration_sha"],
            "controller_pid": 42,
            "started_at": "2026-11-18T00:00:00+00:00",
        },
        "start_sha",
    )
    write(a / "launch.json", {"pid": os.getpid(), "started_at": start["started_at"]})
    write(
        a / "worker.json",
        {"pid": os.getpid(), "registration_sha": reg["registration_sha"]},
    )
    return a / "fit"


def close(reg, job, output, m):
    a, root = output.parent, Path(reg["artifact_root"])
    write(
        a / "result.json",
        {
            "status": "FIT_COMPLETED",
            "job": job,
            "registration_sha": reg["registration_sha"],
            "manifest_sha": m["manifest_sha"],
            "peak_rss_bytes": 1000000,
        },
        "result_sha",
    )
    write(
        a / "end.json",
        {
            "status": "COMPLETED",
            "job": job,
            "registration_sha": reg["registration_sha"],
            "start_file_sha": C.sha(a / "start.json"),
            "elapsed_seconds": 500.0,
            "peak_rss_bytes": 1100000,
        },
        "end_sha",
    )
    return write(
        root / f"completed/{C.job_id(job)}.json",
        {
            "status": "COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "output": str(output.relative_to(root)),
            "files": {
                str((output / n).relative_to(root)): C.sha(output / n)
                for n in R.FIT_FILES
            },
            "start_file_sha": C.sha(a / "start.json"),
            "end_file_sha": C.sha(a / "end.json"),
            "worker_result_file_sha": C.sha(a / "result.json"),
        },
        "receipt_sha",
    )


def test_27_new_jobs_foreign3_never_fit_or_charged(registered):
    _, reg = registered
    assert [len(R.stage_jobs(reg, s)) for s in C.STAGES] == [12, 15]
    assert [len(C.all_jobs(reg, s)) for s in C.STAGES] == [15, 15]
    for j in C.all_jobs(reg, "h2_2026")[:3]:
        assert R.completed_job(reg, j) is None
        with pytest.raises(R.ProbeRefused, match="FOREIGN_OR_UNREGISTERED_FIT"):
            R.fit_one(reg, j, Path(reg["artifact_root"]) / "attempts/000001/fit")
    assert R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["charged_starts"] == 0


@pytest.mark.parametrize(
    "fold,seed,train_end,target_start,target_end",
    [
        ("h2_2026", 15, "2026-06-30", "2026-07-11", "2026-11-01"),
        ("latest", 1, "2026-11-01", "2026-11-14", "2026-11-15"),
    ],
)
def test_exact_full_training_cutoffs_and_excluded_gap(
    registered, fold, seed, train_end, target_start, target_end
):
    _, reg = registered
    j = {"config": "FULL_SMALL", "fold": fold, "seed": seed}
    train, target = C.fit_inputs(reg, j)
    assert str(train.race_date.min()) == "2010-01-02"
    assert str(train.race_date.max()) == train_end
    assert (
        str(target.race_date.min()) == target_start
        and str(target.race_date.max()) == target_end
    )
    assert not set(train.race_id) & set(target.race_id)
    with pytest.raises(R.ProbeRefused, match="TRAINING_WEIGHT_WINDOW_INVALID"):
        R.training_weights(target, reg, j)


@pytest.mark.parametrize("fold,seed", [("h2_2026", 15), ("latest", 15)])
def test_fake_native300_small_parameters_trainonly_maps_and_replay(
    registered, native, fold, seed
):
    _, reg = registered
    j = {"config": "FULL_SMALL", "fold": fold, "seed": seed}
    out = allocate(reg, j)
    m = R.fit_one(reg, j, out)
    assert len(native) == 1 and native[0][2] == 300
    assert {
        k: native[0][0][k]
        for k in ("num_leaves", "min_data_in_leaf", "lambda_l2", "seed")
    } == {"num_leaves": 31, "min_data_in_leaf": 2000, "lambda_l2": 50.0, "seed": seed}
    assert len(m["numeric"]) == 120 and len(m["categorical"]) == 26
    assert "latest_only" not in m["cat_maps"]["sex"]
    assert ("target_only" in m["cat_maps"]["sex"]) is (fold == "latest")
    done = close(reg, j, out, m)
    assert R.completed_job(reg, j, replay=True) == done and len(native) == 1
    pred = pd.read_parquet(out / "predictions.parquet")
    assert np.allclose(pred.groupby("race_id").p_raw.sum(), 1)
    assert R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["charged_starts"] == 1


@pytest.mark.parametrize(
    "change", ["bytes", "params", "features", "pid", "result", "elapsed", "rss"]
)
def test_completed_profile_byte_process_and_resource_tamper_refused(
    registered, native, change
):
    _, reg = registered
    j = {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 4}
    out = allocate(reg, j)
    m = R.fit_one(reg, j, out)
    close(reg, j, out, m)
    if change == "bytes":
        (out / "model.txt").write_text("changed")
    elif change in ("params", "features"):
        modified = copy.deepcopy(m)
        if change == "params":
            modified["params"]["num_leaves"] = 63
        else:
            modified["numeric"] = list(reversed(modified["numeric"]))
        write(out / "manifest.json", modified, "manifest_sha")
    elif change == "pid":
        worker = C.read(out.parent / "worker.json")
        write(out.parent / "worker.json", {**worker, "pid": worker["pid"] + 1})
    else:
        end = C.read(out.parent / "end.json")
        if change == "result":
            result = C.read(out.parent / "result.json")
            write(
                out.parent / "result.json",
                {**result, "manifest_sha": "f" * 64},
                "result_sha",
            )
        elif change == "elapsed":
            write(out.parent / "end.json", {**end, "elapsed_seconds": 601}, "end_sha")
        else:
            write(out.parent / "end.json", {**end, "peak_rss_bytes": 100}, "end_sha")
    with pytest.raises((R.ProbeRefused, ValueError)):
        R.completed_job(reg, j, replay=True)


def test_unallocated_and_partial_fit_never_invokes_backend(registered, native):
    _, reg = registered
    j = {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 4}
    with pytest.raises(ValueError, match="REGULAR_INPUT_REQUIRED"):
        R.fit_one(reg, j, Path(reg["artifact_root"]) / "attempts/000001/fit")
    assert native == []
    out = allocate(reg, j)
    out.mkdir()
    (out / "partial").write_text("leftover")
    with pytest.raises(R.ProbeRefused, match="INCOMPLETE_FIT_OUTPUT"):
        R.fit_one(reg, j, out)
    assert native == []


def test_failed_actual_launch_is_durable_and_no_automatic_retry(
    registered, monkeypatch
):
    path, reg = registered
    starts = []

    def fail(*a, **kw):
        starts.append(1)
        raise OSError("private text must not be logged")

    monkeypatch.setattr(R.subprocess, "Popen", fail)
    j = {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 4}
    with pytest.raises(OSError):
        R._launch(path, reg, "h2_2026", j)
    b = R.budget(R.ArtifactStore(reg["artifact_root"]), reg)
    assert b["actual_starts"] == b["failed_starts"] == b["charged_starts"] == 1
    with pytest.raises(R.ProbeRefused, match="FAILED_ATTEMPT_REQUIRES_REVIEW"):
        R._launch(path, reg, "h2_2026", j)
    assert len(starts) == 1
    assert (
        "private text"
        not in (Path(reg["artifact_root"]) / "attempts/000001/end.json").read_text()
    )


@pytest.mark.parametrize("boundary", ["time", "rss"])
def test_supervisor_limits_kill_only_owned_fake_child(
    registered, monkeypatch, boundary
):
    path, reg = registered
    child = types.SimpleNamespace(pid=999999, returncode=None, killed=False)

    def kill():
        child.killed = True
        child.returncode = -9

    child.kill, child.poll = kill, lambda: child.returncode
    child.wait = lambda **kw: child.returncode
    monkeypatch.setattr(R.subprocess, "Popen", lambda *a, **kw: child)
    if boundary == "time":
        times = iter([0, 601, 601])
        monkeypatch.setattr(R.time, "monotonic", lambda: next(times))
    else:
        monkeypatch.setattr(R.time, "monotonic", lambda: 0)
        monkeypatch.setattr(
            R.subprocess,
            "run",
            lambda *a, **kw: types.SimpleNamespace(
                returncode=0, stdout=str(R.LIMITS["max_rss_bytes"] // 1024 + 1)
            ),
        )
    with pytest.raises(R.ProbeRefused, match="FIT_TIMEOUT|FIT_RSS_EXCEEDED"):
        R._launch(
            path, reg, "h2_2026", {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 4}
        )
    assert (
        child.killed
        and R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["failed_starts"] == 1
    )


@pytest.mark.parametrize(
    "b",
    [
        {
            "charged_starts": 27,
            "charged_worker_seconds": 0,
            "actual_starts": 27,
            "failed_starts": 0,
        },
        {
            "charged_starts": 0,
            "charged_worker_seconds": 17401,
            "actual_starts": 0,
            "failed_starts": 0,
        },
    ],
)
def test_hard_start_and_reserved_runtime_capacity_no_launch(registered, monkeypatch, b):
    path, reg = registered
    monkeypatch.setattr(R, "budget", lambda *a: b)
    monkeypatch.setattr(
        R.subprocess,
        "Popen",
        lambda *a, **kw: pytest.fail("launched after budget exceeded"),
    )
    with pytest.raises(R.ProbeRefused, match="FIT_BUDGET_EXHAUSTED"):
        R._launch(
            path, reg, "h2_2026", {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 4}
        )
    assert not (Path(reg["artifact_root"]) / "attempts").exists()


@pytest.mark.parametrize("kind", ["gap", "orphan", "duplicate"])
def test_ledger_gap_orphan_and_duplicate_job_refusal(registered, kind):
    _, reg = registered
    j = {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 4}
    out = allocate(reg, j, 2 if kind == "gap" else 1)
    if kind == "duplicate":
        a = out.parent
        write(
            a / "end.json",
            {
                "status": "FAILED",
                "job": j,
                "registration_sha": reg["registration_sha"],
                "start_file_sha": C.sha(a / "start.json"),
                "elapsed_seconds": 1,
            },
            "end_sha",
        )
        allocate(reg, j, 2)
    with pytest.raises((OSError, ValueError)):
        R.budget(R.ArtifactStore(reg["artifact_root"]), reg)


def test_unknown_seed_or_arm_refusal(registered):
    _, reg = registered
    for j in (
        {"config": "FULL_SMALL", "fold": "latest", "seed": True},
        {"config": "FULL_SMALL", "fold": "latest", "seed": 16},
        {"config": "FULL_STD", "fold": "latest", "seed": 1},
    ):
        with pytest.raises(ValueError):
            R.completed_job(reg, j)


def test_run_stage_resumes_12_new_receipts_only_with_immutable_closure(
    registered, monkeypatch
):
    path, reg = registered
    receipts = {
        C.job_id(j): {"receipt_sha": C.job_id(j)} for j in C.new_jobs(reg, "h2_2026")
    }
    monkeypatch.setattr(R, "completed_job", lambda _r, j, **kw: receipts[C.job_id(j)])
    monkeypatch.setattr(R, "_launch", lambda *a: pytest.fail("resume invoked a fit"))
    monkeypatch.setattr(R, "budget", lambda *a: {"actual_starts": 12})
    one = R.run_stage(path, "h2_2026")
    two = R.run_stage(path, "h2_2026")
    assert one == two and one["jobs"] == one["resumed_new_jobs"] == 12
    assert one["logical_parent_jobs"] == 15 and one["foreign_reused_jobs"] == 3


def test_cli_no_allocated_attempt_returns_failure_without_fit(registered, native):
    p, _ = registered
    assert R.main(["fit", "--registration", str(p)]) == 2 and not native


def test_public_stage_cli_refused_before_fit_or_internal_stage(
    registered, native, monkeypatch
):
    p, _ = registered
    monkeypatch.setattr(
        R, "run_stage", lambda *a: pytest.fail("public stage bypassed prefit")
    )
    with pytest.raises(SystemExit) as error:
        R.main(["run", "--registration", str(p), "--stage", "h2_2026"])
    assert error.value.code == 2 and not native


@pytest.fixture
def actual_h2_report(registered, monkeypatch):
    from scripts.jrdb_clr_confirm196 import evaluate as E

    _, reg = registered
    root = Path(reg["artifact_root"])
    monkeypatch.setattr(C, "TRAIN", root)
    receipts = {
        C.job_id(j): {"receipt_sha": C.job_id(j)} for j in C.new_jobs(reg, "h2_2026")
    }
    monkeypatch.setattr(R, "completed_job", lambda _r, j, **kw: receipts[C.job_id(j)])
    closure = {
        "status": "STAGE_COMPLETE",
        "stage": "h2_2026",
        "registration_sha": reg["registration_sha"],
        "jobs": 12,
        "receipts": [
            receipts[C.job_id(j)]["receipt_sha"] for j in C.new_jobs(reg, "h2_2026")
        ],
        "logical_parent_jobs": 15,
        "foreign_reused_jobs": 3,
    }
    cp = root / "stages/h2_2026.json"
    write(cp, closure, "stage_sha")
    frame = []
    for i in range(100):
        for number in (1, 2):
            frame.append(
                {
                    "race_id": f"{i:012d}",
                    "horse_id": f"{i * 2 + number:010d}",
                    "horse_number": number,
                    "race_date": dt.date(2026, 7, 11) + dt.timedelta(days=i // 5),
                    "won": int(number == 1),
                    "finish_order": number,
                    "result_status": "finished",
                    "odds": 3.0,
                    "field_size": 2,
                    "p_raw": 0.55 if number == 1 else 0.45,
                }
            )
    base = pd.DataFrame(frame)
    # Match production prediction Parquet's ISO string dates, including units.
    base["race_date"] = base.race_date.astype(str)
    reg["reused_small"] = []
    for job in C.all_jobs(reg, "h2_2026"):
        output = f"generated-parents/seed={job['seed']}"
        relative = output + "/predictions.parquet"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        parent = base.copy()
        parent["seed"] = job["seed"]
        parent.to_parquet(path, index=False)
        if job["seed"] <= 3:
            reg["reused_small"].append({"job": job, "predictions": C.descriptor(path)})
        else:
            receipts[C.job_id(job)].update(output=output, files={relative: C.sha(path)})
    reg["fixed_parents"] = {
        "h2_2026": {
            role: [{"seed": s, "generated": True} for s in range(1, 16)]
            for role in ("112", "business_clr")
        }
    }

    def check_generated_controls(registration, stage, outputs):
        assert registration is reg and stage == "h2_2026"
        assert set(outputs) == set(E.NAMES)
        assert outputs["FROZEN_112"][E.FIELDS].equals(E.S.fields(base)[E.FIELDS])

    monkeypatch.setattr(E, "_verify_control_replay", check_generated_controls)
    outputs, files = {}, {}
    for name in E.NAMES:
        rel = f"evaluation/h2_2026/{name}-ensemble.parquet"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        outputs[name] = E.S.fields(base)
        outputs[name].to_parquet(p, index=False)
        files[rel] = C.sha(p)
    q = E.comparison(
        outputs["FULL_SMALL"],
        outputs["FROZEN_CLR"],
        outputs["FROZEN_112"],
        inferential=True,
    )
    _, small_audit = E._small(reg, "h2_2026", outputs["FROZEN_112"])
    report = {
        "status": "SCORED",
        "stage": "h2_2026",
        "registration_sha": reg["registration_sha"],
        "comparison_profile": C.COMPARISON_PROFILE,
        "evaluation_gate": C.GATE,
        "automatic_adoption": False,
        "posthoc_followup": True,
        "unseen_holdout": False,
        "small_parent_audit": small_audit,
        "native_parent_audit": [
            {**p, "native_target_replay": True, "new_fits": 0}
            for role in ("112", "business_clr")
            for p in reg["fixed_parents"]["h2_2026"][role]
        ],
        "stage_file_sha": C.sha(cp),
        "ensembles": files,
        "summaries": {name: E.summarize(f) for name, f in outputs.items()},
        "comparison": q,
        "overall_conclusion": E.conclusion(q),
        "latest_input_and_score_provisional": False,
    }
    rp = root / "evaluation/h2_2026/report.json"
    write(rp, report, "report_sha")
    return reg, E, rp, cp


def test_latest_dependency_uses_actual_sealed_evaluation_reader(actual_h2_report):
    reg, E, _, _ = actual_h2_report
    assert E.read_report(reg, "h2_2026")["comparison"]["noninferiority_pass"] is True
    assert R._stage_dependency(reg, "latest") is None


@pytest.mark.parametrize(
    "tamper", ["metric", "receipt", "ensemble", "parent_audit", "source_prediction"]
)
def test_actual_read_report_refuses_resealed_metric_receipt_and_bytes(
    actual_h2_report, tamper
):
    reg, _, rp, cp = actual_h2_report
    if tamper == "metric":
        report = C.read(rp)
        report["comparison"]["delta_nll"] = 1.0
        write(rp, report, "report_sha")
    elif tamper == "receipt":
        closure = C.read(cp)
        closure["receipts"][0] = "wrong"
        write(cp, closure, "stage_sha")
    elif tamper == "ensemble":
        p = rp.parent / "FULL_SMALL-ensemble.parquet"
        f = pd.read_parquet(p)
        f.loc[0, "p_raw"] = 0.99
        f.to_parquet(p, index=False)
    elif tamper == "parent_audit":
        report = C.read(rp)
        report["small_parent_audit"][0]["foreign_reused"] = False
        write(rp, report, "report_sha")
    else:
        source = Path(reg["reused_small"][0]["predictions"]["path"])
        f = pd.read_parquet(source)
        f.loc[0, "p_raw"] = 0.99
        f.to_parquet(source, index=False)
    with pytest.raises(ValueError):
        R._stage_dependency(reg, "latest")
