"""193 temporal windows, actual-mixture checkpoint selection and immutable fake fits."""

import datetime as dt
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scripts.jrdb_refresh193 import runner as R
from scripts.jrdb_refresh193 import evaluate as E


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
    days = [("2014-01-07", 25001, "old")] + [
        (d, 1, d)
        for d in (
            "2026-03-31",
            "2026-04-01",
            "2026-04-10",
            "2026-04-11",
            "2026-06-30",
            "2026-07-01",
            "2026-07-10",
            "2026-07-11",
            "2026-08-31",
            "2026-09-01",
            "2026-09-11",
            "2026-09-12",
            "2026-10-25",
            "2026-10-26",
            "2026-11-01",
            "2026-11-02",
            "2026-11-08",
            "2026-11-14",
            "2026-11-15",
        )
    ]
    for day, n, category in days:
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
                        "sex": category,
                    }
                )
    frame = pd.DataFrame(rows)
    cols = {
        c: 0.3
        for c in R.BASELINE_NUM + R.P_NUM + R.R_NUM + R.W_NUM + R.OPP_NUM
        if c not in frame
    }
    cols.update({c: "known" for c in R.BASELINE_CAT if c not in frame})
    frame = pd.concat([frame, pd.DataFrame(cols, index=frame.index)], axis=1)
    path = tmp_path / "rows.parquet"
    frame.to_parquet(path, index=False)
    manifest = write(tmp_path / "manifest.json", {"status": "FAKE"})
    proof = write(tmp_path / "source-proof.json", {"synthetic": True})
    guard = write(tmp_path / "guard.json", bind({"protected_files": {}}, "guard_sha"))
    v = {
        "experiment_contract_version": "jrdb-refresh193-v1",
        "source_contract_version": R.VERSION,
        "source_contract_sha": R.CONTRACT_SHA,
        "runtime": R.runtime(),
        "params": R.FIXED_PARAMS,
        "rounds": 300,
        "round_policy": R.ROUND_POLICY,
        "cohorts": R.COHORTS,
        "limits": R.LIMITS,
        "weight_definition": R.WEIGHT_DEFINITION,
        "recipes": R.RECIPES,
        "conditional_objective_profile": R.O.PROFILE,
        "evaluation_gate": E.GATE,
        "blend_definitions": E.BLENDS,
        "control_definition": E.CONTROL_DEFINITION,
        "smoke_reserved_starts": 6,
        "smoke_reserved_seconds": 120,
        "dataset_manifest_path": str(manifest),
        "dataset_manifest_file_sha": R.file_sha(manifest),
        "source_proofs": [{"path": str(proof), "file_sha": R.file_sha(proof)}],
        "before_research_path": str(guard),
        "before_research_file_sha": R.file_sha(guard),
        "before_research_guard_sha": R.read(guard)["guard_sha"],
        "dataset": {
            arm: {
                "path": str(path),
                "file_sha": R.file_sha(path),
                "numeric": R.RECIPES[arm]["numeric"],
                "categorical": [],
            }
            for arm in R.ARMS
        },
        "code_hashes": {str(Path(R.__file__).resolve()): R.file_sha(R.__file__)},
        "artifact_root": str(tmp_path / "training"),
    }
    for field, arm in (("baseline", "C112"), ("blend_parent", "CLR")):
        old = bind({"synthetic": field}, "registration_sha")
        p = write(tmp_path / (field + ".json"), old)
        v[field] = {
            "registration_path": str(p),
            "registration_file_sha": R.file_sha(p),
            "registration_sha": old["registration_sha"],
            "receipts": {f"{arm}/year=2026/seed={s}": "a" * 64 for s in range(1, 16)},
        }
    reg = bind(v, "registration_sha")
    p = write(tmp_path / "registration.json", reg)
    return p, reg, frame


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
        "stage": "inner" if R.is_inner(job) else job["cohort"],
        "round_choice": choice or {},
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


def test_registration_schema_counts_and_frozen_params(registered):
    path, reg, _ = registered
    assert R.validate_registration(path) == reg
    assert {
        a: len(R.input_schema(reg, a)[1] + R.input_schema(reg, a)[2]) for a in R.ARMS
    } == {"C112": 112, "CLR": 146, "RND": 146, "W": 160, "OPP": 152}
    assert [len(R.cohort_jobs(reg, c)) for c in R.COHORTS] == [15, 75]
    assert sum(len(R.inner_jobs(c)) for c in R.COHORTS) == 12
    assert R.LIMITS["max_starts"] == 108
    assert R.RECIPES["C112"]["params"] == R.FIXED_PARAMS
    with pytest.raises(R.ProbeRefused, match="ALL_FIXED_ARMS_REQUIRED"):
        R.cohort_jobs(reg, "latest", ["W"])


@pytest.mark.parametrize(
    "cohort,inner,end,start,last",
    [
        ("broad", False, "2026-06-30", "2026-07-11", "2026-11-01"),
        ("broad", True, "2026-03-31", "2026-04-11", "2026-06-30"),
        ("latest", False, "2026-11-01", "2026-11-14", "2026-11-15"),
        ("latest", True, "2026-08-31", "2026-09-12", "2026-10-25"),
    ],
)
def test_exact_inclusive_windows_exclude_gap_and_future(
    registered, cohort, inner, end, start, last
):
    _, reg, _ = registered
    job = {
        "arm": "RND",
        "cohort": cohort,
        "seed": 1,
        **({"role": "inner"} if inner else {}),
    }
    train, target, *_ = R.fit_inputs(reg, job)
    assert str(train.race_date.max()) == end
    assert str(target.race_date.min()) == start and str(target.race_date.max()) == last
    assert not set(train.race_id) & set(target.race_id)
    assert R.training_weights(train, job)[1]["cutoff"] == end
    with pytest.raises(R.ProbeRefused, match="WEIGHT_TRAINING_WINDOW_INVALID"):
        R.training_weights(target, job)


@pytest.mark.parametrize(
    "arm,cohort,inner",
    [
        ("C112", "latest", False),
        ("CLR", "broad", False),
        ("W", "latest", False),
        ("OPP", "broad", False),
        ("C112", "latest", True),
        ("RND", "broad", True),
    ],
)
def test_native_fake_roundtrip_train_only_maps_and_roles(
    registered, fake_native, arm, cohort, inner
):
    _, reg, _ = registered
    job = {
        "arm": arm,
        "cohort": cohort,
        "seed": 1,
        **({"role": "inner"} if inner else {}),
    }
    out = allocate(reg, job)
    m = R.fit_one(reg, job, out)
    rounds = 600 if inner and arm == "RND" else 300
    assert len(fake_native) == 1 and fake_native[0][2] == rounds
    assert set(p.name for p in out.iterdir()) == R.fit_files(job)
    assert m["training_cutoff"] == R.job_window(job)["training_cutoff"]
    assert R.job_window(job)["target_end"] not in m["cat_maps"]["sex"]
    if arm == "C112":
        assert fake_native[0][0]["objective"] == "binary"
    else:
        assert callable(fake_native[0][0]["objective"])
    done = close(reg, job, out, m)
    assert R.completed_job(reg, job, replay=True) == done and len(fake_native) == 1
    predictions = pd.read_parquet(out / "predictions.parquet")
    sums = predictions.groupby("race_id").p_raw.sum().to_numpy()
    assert (not np.allclose(sums, 1)) if arm == "C112" else np.allclose(sums, 1)
    ledger = R.budget(R.ArtifactStore(reg["artifact_root"]), reg)
    assert ledger["actual_starts"] == 1 and ledger["actual_inner_starts"] == int(inner)
    predictions.loc[0, "odds"] += 1
    predictions.to_parquet(out / "predictions.parquet", index=False)
    with pytest.raises(R.ProbeRefused):
        R.completed_job(reg, job, replay=True)


@pytest.mark.parametrize("chosen", [150, 300, 600])
def test_RND_outer_saved_exact_selected_iterations(
    registered, fake_native, monkeypatch, chosen
):
    _, reg, _ = registered
    job = {"arm": "RND", "cohort": "latest", "seed": 1}
    choice = {
        "path": "frozen",
        "file_sha": "a" * 64,
        "selection_sha": "b" * 64,
        "selected_round": chosen,
    }
    monkeypatch.setattr(R, "round_binding", lambda *a: choice)
    out = allocate(reg, job, choice=choice)
    m = R.fit_one(reg, job, out)
    assert (
        m["actual_iterations"] == m["rounds"] == chosen and fake_native[0][2] == chosen
    )
    assert (
        m["checkpoint_rounds"] == [chosen]
        and set(p.name for p in out.iterdir()) == R.FIT_FILES
    )
    R._verify_fit(reg, job, out, replay=True)
    monkeypatch.setattr(
        R,
        "round_binding",
        lambda *a: {**choice, "selected_round": 150 if chosen != 150 else 300},
    )
    with pytest.raises(R.ProbeRefused, match="CACHED_FIT_CONTRACT_CHANGED"):
        R._verify_fit(reg, job, out, replay=False)


@pytest.mark.parametrize(
    "change",
    [
        {"round_policy": {}},
        {"cohorts": {}},
        {"limits": {**R.LIMITS, "max_workers": True}},
    ],
)
def test_registered_policy_tampering_refused(registered, change):
    p, reg, _ = registered
    write(p, bind({**reg, **change}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
        R.validate_registration(p)


def test_source_proof_drift_refused_beforefit(registered):
    p, reg, _ = registered
    Path(reg["source_proofs"][0]["path"]).write_text("changed")
    with pytest.raises(R.ProbeRefused, match="FEATURE_LINEAGE_SIDECAR_CHANGED"):
        R.validate_registration(p)


def test_round_tie_order_and_invalid_values():
    assert R.choose_round({"150": 1.0, "300": 1.0 + 5e-13, "600": 1.0}) == 300
    assert R.choose_round({"150": 0.9, "300": 1.0, "600": 0.9}) == 150
    with pytest.raises(R.ProbeRefused):
        R.choose_round({"150": float("nan"), "300": 1.0, "600": 1.0})


def test_inner_prefix_single_fit_and_actual_updated_blend_selection(
    registered, fake_native
):
    _, reg, _ = registered
    for index, job in enumerate(R.inner_jobs("broad"), 1):
        out = allocate(reg, job, ordinal=index)
        m = R.fit_one(reg, job, out)
        close(reg, job, out, m)
    scores, receipts, prefixes, base = R._choice_material(reg, "broad")
    assert len(fake_native) == 6 and len(receipts) == len(base) == 3
    assert set(scores) == {"150", "300", "600"} and len(prefixes) == 3
    expected = []
    for n in (150, 300, 600):
        parents = []
        binaries = []
        for j in R.inner_jobs("broad"):
            done = R.completed_job(reg, j, replay=False)
            folder = Path(reg["artifact_root"]) / done["output"]
            f = (
                "predictions.parquet"
                if j["arm"] == "C112" or n == 600
                else f"predictions{n}.parquet"
            )
            (binaries if j["arm"] == "C112" else parents).append(
                pd.read_parquet(folder / f)
            )
        binary = R.ensemble(binaries, [1, 2, 3])
        conditional = R.ensemble(parents, [1, 2, 3])
        blend = binary.assign(
            p_raw=0.5 * binary.p_raw.to_numpy() + 0.5 * conditional.p_raw.to_numpy()
        )
        p = blend.p_raw / blend.groupby("race_id").p_raw.transform("sum")
        expected.append(-np.log(p[blend.won.eq(1)]).mean())
    assert np.allclose(list(scores.values()), expected, rtol=0, atol=1e-15)
    value = R._choice_document(reg, "broad")
    write(
        Path(reg["artifact_root"]) / "round-choices/cohort=broad.json",
        bind(value, "selection_sha"),
    )
    assert R.load_round_choice(reg, "broad")["selected_round"] == R.choose_round(scores)
    assert (
        R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["actual_inner_starts"] == 6
    )


def test_actual_start_failure_is_durable_charged_once_and_never_retried(
    registered, monkeypatch, capsys
):
    path, reg, _ = registered
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise ValueError("PRIVATE_PAYLOAD_NEVER_PRINT")

    monkeypatch.setattr(R.subprocess, "Popen", fail)
    job = R.inner_jobs("broad")[0]
    with pytest.raises(ValueError):
        R._launch(path, reg, "inner", job)
    ledger = R.budget(R.ArtifactStore(reg["artifact_root"]), reg)
    assert (
        ledger["actual_starts"] == ledger["actual_inner_starts"] == 1
        and ledger["actual_outer_starts"] == 0
        and ledger["failed_starts"] == 1
    )
    assert ledger["charged_starts"] == 7 and ledger["charged_worker_seconds"] >= 120
    with pytest.raises(R.ProbeRefused, match="FAILED_ATTEMPT_REQUIRES_REVIEW"):
        R._launch(path, reg, "inner", job)
    assert len(calls) == 1 and "PRIVATE_PAYLOAD" not in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["starts", "seconds"])
def test_global_limits_refuse_before_any_new_process(registered, monkeypatch, kind):
    path, reg, _ = registered
    ledger = {
        "actual_starts": 0,
        "charged_starts": 6,
        "failed_starts": 0,
        "charged_worker_seconds": 120,
    }
    ledger["charged_starts" if kind == "starts" else "charged_worker_seconds"] = (
        108 if kind == "starts" else 18000 - 600 + 1
    )
    monkeypatch.setattr(R, "budget", lambda *_: ledger)
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected process")
    )
    with pytest.raises(R.ProbeRefused, match="BUDGET_EXHAUSTED"):
        R._launch(path, reg, "broad", {"arm": "W", "cohort": "broad", "seed": 1})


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
        R._launch(path, reg, "broad", {"arm": "W", "cohort": "broad", "seed": 1})
    assert (
        child.killed
        and R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["failed_starts"] == 1
    )


def sample(year=2020, wonprob=(0.5, 0.5)):
    return pd.DataFrame(
        [
            {
                "race_id": f"{year}{race:08d}",
                "horse_id": f"20000000{race}{horse}",
                "horse_number": horse,
                "race_date": pd.Timestamp(f"{year}-01-01"),
                "won": int(horse == 1),
                "finish_order": horse,
                "result_status": "finished",
                "odds": 3.0,
                "field_size": 2,
                "p_raw": p,
            }
            for race, w in enumerate(wonprob)
            for horse, p in ((1, w), (2, 1 - w))
        ]
    )


def choice_material_fixture(tmp_path, monkeypatch, prefixes, baseline=(0.01, 0.99)):
    reg = {"artifact_root": str(tmp_path), "registration_sha": "reg"}
    monkeypatch.setattr(
        R,
        "_inner112",
        lambda *_: (R.fields(sample(wonprob=baseline)), [{"frozen112": "yes"}]),
    )
    completed = {}
    for seed in (1, 2, 3):
        job = [j for j in R.inner_jobs("broad") if j["arm"] == "RND"][seed - 1]
        directory = tmp_path / f"fits/{seed}"
        directory.mkdir(parents=True)
        for k, name in R.prediction_names(job, 600).items():
            frame = sample(wonprob=prefixes[k][seed - 1])
            frame["seed"] = seed
            frame.to_parquet(directory / name, index=False)
        receipt = tmp_path / f"completed/{R.job_id(job)}.json"
        write(receipt, {"seed": seed})
        completed[seed] = {
            "output": str(directory.relative_to(tmp_path)),
            "receipt_sha": f"receipt-{seed}",
        }
    monkeypatch.setattr(
        R, "completed_job", lambda reg, job, *, replay: completed[job["seed"]]
    )
    return reg


def test_round_score_optimizes_updated112_blend_not_parent_only(tmp_path, monkeypatch):
    prefixes = {150: [(0.99, 0.4)] * 3, 300: [(0.7, 0.6)] * 3, 600: [(0.5, 0.5)] * 3}
    reg = choice_material_fixture(tmp_path, monkeypatch, prefixes)
    scores, *_ = R._choice_material(reg, "broad")
    assert -np.log(0.7 * 0.6) < -np.log(0.99 * 0.4)  # parent alone prefers300
    assert R.choose_round(scores) == 150  # actual updated112/CLR blend prefers150
    expected = -np.log([(0.01 + 0.99) / 2, (0.99 + 0.4) / 2]).mean()
    assert scores["150"] == pytest.approx(expected)


def test_round_score_ensembles_probabilities_before_log(tmp_path, monkeypatch):
    prefixes = {
        150: [(0.1, 0.1), (0.9, 0.9), (0.9, 0.9)],
        300: [(0.6, 0.6)] * 3,
        600: [(0.5, 0.5)] * 3,
    }
    reg = choice_material_fixture(tmp_path, monkeypatch, prefixes, baseline=(0.5, 0.5))
    scores, *_ = R._choice_material(reg, "broad")
    assert scores["150"] == pytest.approx(
        -np.log(0.5 * 0.5 + 0.5 * (0.1 + 0.9 + 0.9) / 3)
    )
    assert R.choose_round(scores) == 150
    assert -np.log([0.3, 0.7, 0.7]).mean() > -np.log(
        0.55
    )  # averaging seed-NLL would choose300


def test_pid_mismatch_refuses_completed_reuse(registered, fake_native):
    _, reg, _ = registered
    job = {"arm": "C112", "cohort": "broad", "seed": 1}
    out = allocate(reg, job)
    m = R.fit_one(reg, job, out)
    close(reg, job, out, m)
    write(
        out.parent / "worker.json",
        {"pid": os.getpid() + 1, "registration_sha": reg["registration_sha"]},
    )
    with pytest.raises(R.ProbeRefused, match="COMPLETED_PROCESS_BINDING_CHANGED"):
        R.completed_job(reg, job, replay=False)


def test_unknown_attempt_directory_is_not_free_budget(registered):
    _, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    store.path("attempts/000001").mkdir(parents=True)
    with pytest.raises(R.ProbeRefused, match="UNACCOUNTED_ATTEMPT_DIRECTORY"):
        R.budget(store, reg)


def test_controller_lock_refuses_concurrent_caller_before_lookup(
    registered, monkeypatch
):
    path, reg, _ = registered
    store = R.ArtifactStore(reg["artifact_root"])
    monkeypatch.setattr(
        R,
        "completed_job",
        lambda *a, **k: pytest.fail("lookup under foreign controller"),
    )
    with store.path("controller.lock").open("a") as lock:
        R.fcntl.flock(lock.fileno(), R.fcntl.LOCK_EX | R.fcntl.LOCK_NB)
        with pytest.raises(R.ProbeRefused, match="CONTROLLER_ALREADY_ACTIVE"):
            R.execute_job(path, {"arm": "C112", "cohort": "broad", "seed": 1})


def test_execute_job_reuses_completed_receipt_without_new_fit(registered, monkeypatch):
    path, _, _ = registered
    expected = {"status": "COMPLETED", "receipt_sha": "cached"}
    observed = []
    monkeypatch.setattr(
        R,
        "completed_job",
        lambda reg, job, *, replay: observed.append(replay) or expected,
    )
    monkeypatch.setattr(
        R, "_launch", lambda *a, **k: pytest.fail("cached job relaunched")
    )
    assert (
        R.execute_job(path, {"arm": "C112", "cohort": "broad", "seed": 1}) == expected
    )
    assert observed == [True]


def real_report_fixture(reg, monkeypatch):
    """Only native loading is stubbed; real E.read_report validates all on-disk seals/files."""
    root = Path(reg["artifact_root"])
    receipts = []
    for i, job in enumerate(R.cohort_jobs(reg, "broad"), 1):
        fit = root / f"attempts/{i:06d}/fit"
        fit.mkdir(parents=True)
        files = {}
        for name in R.FIT_FILES:
            p = fit / name
            p.write_bytes(b"generated interface fixture, no model")
            files[str(p.relative_to(root))] = R.file_sha(p)
        receipt = bind(
            {
                "status": "COMPLETED",
                "job": job,
                "registration_sha": reg["registration_sha"],
                "output": str(fit.relative_to(root)),
                "files": files,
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
    closure = root / "cohorts/broad.json"
    write(
        closure,
        bind(
            {
                "status": "COHORT_COMPLETE",
                "cohort": "broad",
                "registration_sha": reg["registration_sha"],
                "jobs": 15,
                "receipts": receipts,
            },
            "cohort_sha",
        ),
    )
    ensembles = {}
    for arm in (
        "FROZEN_112",
        "FROZEN_CLR",
        "UPDATED_112",
        "CLR",
        "RND",
        "W",
        "OPP",
        "FROZEN_112_15",
        "FROZEN_CLR_15",
    ):
        p = root / f"evaluation/broad/{arm}-ensemble.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"generated frozen ensemble")
        ensembles[str(p.relative_to(root))] = R.file_sha(p)
    report = bind(
        {
            "registration_sha": reg["registration_sha"],
            "cohort": "broad",
            "gate": E.GATE,
            "cohort_file_sha": R.file_sha(closure),
            "primary_comparisons": {k: {} for k in E.GATE["primary_comparisons"]},
            "latest_input_and_score_provisional": False,
            "quote_status": "FROZEN_FORMAL_HISTORICAL",
            "ensemble_files": ensembles,
        },
        "report_sha",
    )
    write(root / "evaluation/broad/report.json", report)
    return root, report


def test_latest_dependency_calls_real_sealed_broad_read_report(registered, monkeypatch):
    _, reg, _ = registered
    _, expected = real_report_fixture(reg, monkeypatch)
    assert E.read_report(reg, "broad") == expected
    R._stage_dependency(reg, "latest")


def test_real_broad_read_report_rejects_ensemble_drift_beforelatest(
    registered, monkeypatch
):
    _, reg, _ = registered
    root, _ = real_report_fixture(reg, monkeypatch)
    (root / "evaluation/broad/CLR-ensemble.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="193_REPORT_ENSEMBLE_CHANGED"):
        R._stage_dependency(reg, "latest")


def test_real_broad_read_report_rejects_resealed_gate_change(registered, monkeypatch):
    _, reg, _ = registered
    root, report = real_report_fixture(reg, monkeypatch)
    report["gate"] = {}
    write(root / "evaluation/broad/report.json", bind(report, "report_sha"))
    with pytest.raises(ValueError, match="193_REPORT_BINDING_CHANGED"):
        R._stage_dependency(reg, "latest")
