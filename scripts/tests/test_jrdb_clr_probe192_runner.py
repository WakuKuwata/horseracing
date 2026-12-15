"""192 allocated fake fits and temporal checkpoint selection; zero actual model fits."""

import datetime as dt
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_probe192 import runner as R
from scripts.jrdb_clr_probe192 import evaluate as E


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
    for year, count in ((2013, 5), (2014, 25001), (2020, 3), (2021, 10), (2022, 2)):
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
                        "sex": "train-known"
                        if year < 2020
                        else "inner-only"
                        if year == 2020
                        else "unseen-target",
                        "e_p": 0.3,
                        "e_t": 0.4,
                        "e_tcat": "known" if year < 2021 else "unknown",
                    }
                )
    frame = pd.DataFrame(rows)
    columns = {
        c: 0.3
        for c in R.BASELINE_NUM + R.P_NUM + R.R_NUM + R.W_NUM + R.OPP_NUM
        if c not in frame
    }
    columns.update(
        {
            c: frame.race_date.map(
                lambda day: "known" if day.year < 2021 else "unknown"
            )
            for c in R.BASELINE_CAT
            if c not in frame
        }
    )
    frame = pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
    path = tmp_path / "rows.parquet"
    frame.to_parquet(path, index=False)
    dataset_manifest = write(tmp_path / "dataset-manifest.json", {"status": "FAKE"})
    value = {
        "experiment_contract_version": "jrdb-clr-probe192-v1",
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
        "round_policy": R.ROUND_POLICY,
        "limits": R.LIMITS,
        "stages": R.STAGES,
        "weight_definition": R.WEIGHT_DEFINITION,
        "recipes": R.RECIPES,
        "conditional_objective_profile": R.O.PROFILE,
        "dataset_manifest_path": str(dataset_manifest),
        "dataset_manifest_file_sha": R.file_sha(dataset_manifest),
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
    for key in ("feature_source_audit", "opponent_events", "formal_labels"):
        sidecar = write(tmp_path / (key + ".json"), {"synthetic": key})
        value[key] = {"path": str(sidecar), "file_sha": R.file_sha(sidecar)}
    guard = write(
        tmp_path / "before-research.json",
        bind({"pins": {}, "protected_files": 0}, "guard_sha"),
    )
    value.update(
        before_research_path=str(guard),
        before_research_file_sha=R.file_sha(guard),
        before_research_guard_sha=R.read(guard)["guard_sha"],
    )
    for field, arm, first in (
        ("baseline", "C112", 2020),
        ("blend_parent", "CLR", 2021),
    ):
        old = bind({"synthetic": field}, "registration_sha")
        oldpath = write(tmp_path / (field + "-registration.json"), old)
        value[field] = {
            "registration_path": str(oldpath),
            "registration_file_sha": R.file_sha(oldpath),
            "registration_sha": old["registration_sha"],
            "receipts": {
                f"{arm}/year={year}/seed={seed}": "a" * 64
                for year in range(first, 2027)
                for seed in range(1, (15 if year == 2026 else 3) + 1)
            },
        }
    reg = bind(value, "registration_sha")
    file = write(tmp_path / "registration.json", reg)
    return file, reg, frame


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

        def predict(self, matrix, *, raw_score, num_threads, num_iteration):
            assert (
                raw_score is True and num_threads == 1 and num_iteration <= self.rounds
            )
            return (
                matrix[:, 0].astype(float)
                + np.arange(len(matrix)) % 2 * num_iteration / 600
            )

    def train(params, dataset, *, num_boost_round):
        assert callable(params["objective"]) and "weight" not in dataset.kwargs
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
        "stage": "inner" if R.is_inner(job) else "screen",
        "round_choice": choice or {},
    }
    write(folder / "start.json", bind(start, "start_sha"))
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
            "elapsed_seconds": 1.0,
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


def test_fixed_schemas_all_arms_all_stages_and_108_budget(registered):
    path, reg, _ = registered
    assert R.validate_registration(path) == reg
    assert {
        a: len(R.input_schema(reg, a)[1] + R.input_schema(reg, a)[2]) for a in R.ARMS
    } == {"RND146": 146, "W": 160, "OPP": 152}
    assert [len(R.stage_jobs(reg, s)) for s in R.STAGES] == [27, 18, 45]
    assert sum(len(R.inner_jobs(y)) for y in range(2021, 2027)) == 18
    assert R.LIMITS == {
        "max_workers": 1,
        "max_starts": 114,
        "worker_seconds": 18000,
        "max_fit_seconds": 600,
        "max_rss_bytes": 16 * 1024**3,
    }
    with pytest.raises(R.ProbeRefused, match="ALL_FIXED_ARMS_REQUIRED"):
        R.stage_jobs(reg, "final", ["W"])


@pytest.mark.parametrize(
    "change",
    [
        {"round_policy": {}},
        {"rounds": 600},
        {"limits": {**R.LIMITS, "max_workers": True}},
    ],
)
def test_changed_registered_design_rejected(registered, change):
    path, reg, _ = registered
    write(path, bind({**reg, **change}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
        R.validate_registration(path)


def test_inner_train_excludes_previous_validation_year_and_outer_includes_it(
    registered,
):
    _, reg, _ = registered
    inner = R.inner_jobs(2021)[0]
    outer = {"arm": "W", "year": 2021, "seed": 1}
    train, target, *_ = R.fit_inputs(reg, inner)
    assert pd.to_datetime(train.race_date).max().year <= 2019
    assert set(pd.to_datetime(target.race_date).dt.year) == {2020}
    assert R.training_weights(train, inner)[1]["cutoff"] == "2019-12-31"
    with pytest.raises(R.ProbeRefused, match="WEIGHT_TRAINING_WINDOW_INVALID"):
        R.training_weights(target, inner)
    train, target, *_ = R.fit_inputs(reg, outer)
    assert pd.to_datetime(train.race_date).max().year == 2020 and set(
        pd.to_datetime(target.race_date).dt.year
    ) == {2021}


@pytest.mark.parametrize("arm", ["W", "OPP"])
def test_outer_fake_fit300_has_four_files_and_strict_native_cache_replay(
    registered, fake_native, arm
):
    _, reg, _ = registered
    job = {"arm": arm, "year": 2021, "seed": 1}
    out = allocate(reg, job)
    manifest = R.fit_one(reg, job, out)
    assert (
        len(fake_native) == 1
        and fake_native[0][2] == 300
        and manifest["actual_iterations"] == 300
    )
    assert set(p.name for p in out.iterdir()) == R.FIT_FILES
    assert manifest["round_choice"] == {} and manifest["fit_role"] == "outer"
    assert (
        "inner-only" in manifest["cat_maps"]["sex"]
        and "unseen-target" not in manifest["cat_maps"]["sex"]
    )
    done = close(reg, job, out, manifest)
    assert R.completed_job(reg, job, replay=True) == done and len(fake_native) == 1
    ledger = R.budget(R.ArtifactStore(reg["artifact_root"]), reg)
    assert ledger["actual_outer_starts"] == 1 and ledger["actual_inner_starts"] == 0
    pred = pd.read_parquet(out / "predictions.parquet")
    pred.loc[0, "odds"] += 1
    pred.to_parquet(out / "predictions.parquet", index=False)
    with pytest.raises(R.ProbeRefused):
        R.completed_job(reg, job, replay=True)


def test_inner600_single_fit_emits_all_three_prefixes_six_files(
    registered, fake_native
):
    _, reg, _ = registered
    job = R.inner_jobs(2021)[0]
    out = allocate(reg, job)
    m = R.fit_one(reg, job, out)
    assert (
        len(fake_native) == 1
        and fake_native[0][2] == 600
        and m["actual_iterations"] == 600
    )
    assert set(p.name for p in out.iterdir()) == R.INNER_FIT_FILES
    assert m["training_cutoff"] == "2019-12-31" and m["target_year"] == 2020
    assert (
        "inner-only" not in m["cat_maps"]["sex"]
        and "unseen-target" not in m["cat_maps"]["sex"]
    )
    assert m["checkpoint_rounds"] == [150, 300, 600]
    p150 = pd.read_parquet(out / "predictions150.parquet")
    p600 = pd.read_parquet(out / "predictions.parquet")
    assert not np.allclose(p150.p_raw, p600.p_raw)
    done = close(reg, job, out, m)
    assert R.completed_job(reg, job, replay=True) == done
    assert (
        len(fake_native) == 1
        and R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["actual_inner_starts"]
        == 1
    )


@pytest.mark.parametrize("chosen_round", [150, 300, 600])
def test_RND_outer_saves_only_selected_round_and_binds_choice(
    registered, fake_native, monkeypatch, chosen_round
):
    _, reg, _ = registered
    job = {"arm": "RND146", "year": 2021, "seed": 1}
    choice = {
        "path": "frozen-round-choice",
        "file_sha": "a" * 64,
        "selection_sha": "b" * 64,
        "selected_round": chosen_round,
    }
    monkeypatch.setattr(R, "round_binding", lambda _reg, _job: choice)
    out = allocate(reg, job, choice=choice)
    m = R.fit_one(reg, job, out)
    assert (
        fake_native[0][2] == chosen_round
        and m["rounds"] == m["actual_iterations"] == chosen_round
    )
    assert m["round_choice"] == choice and m["checkpoint_rounds"] == [chosen_round]
    assert json.loads((out / "model.txt").read_text())["rounds"] == chosen_round
    R._verify_fit(reg, job, out, replay=True)
    monkeypatch.setattr(
        R,
        "round_binding",
        lambda _reg, _job: {
            **choice,
            "selected_round": 300 if chosen_round != 300 else 600,
        },
    )
    with pytest.raises(R.ProbeRefused, match="CACHED_FIT_CONTRACT_CHANGED"):
        R._verify_fit(reg, job, out, replay=False)


def test_unallocated_direct_fit_refused_before_LightGBM(registered, fake_native):
    _, reg, _ = registered
    with pytest.raises((OSError, R.ProbeRefused)):
        R.fit_one(
            reg,
            {"arm": "W", "year": 2021, "seed": 1},
            Path(reg["artifact_root"]) / "attempts/000001/fit",
        )
    assert fake_native == []


@pytest.mark.parametrize(
    "scores,expected",
    [
        ({"150": 1.0, "300": 1.0, "600": 1.0}, 300),
        ({"150": 0.9, "300": 1.0, "600": 1.1}, 150),
        ({"150": 1.0, "300": 1.0, "600": 0.8}, 600),
        ({"150": 1.0, "300": 1.0 + 5e-13, "600": 1.0}, 300),
    ],
)
def test_round_ties_are_fixed_300_150_600(scores, expected):
    assert R.choose_round(scores) == expected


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
        "_saved112_inner",
        lambda *_: (R.fields(sample(wonprob=baseline)), [{"frozen112": "yes"}]),
    )
    completed = {}
    for seed in (1, 2, 3):
        job = R.inner_jobs(2021)[seed - 1]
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


def test_round_score_optimizes_fixed112_blend_not_parent_only(tmp_path, monkeypatch):
    prefixes = {150: [(0.99, 0.4)] * 3, 300: [(0.7, 0.6)] * 3, 600: [(0.5, 0.5)] * 3}
    reg = choice_material_fixture(tmp_path, monkeypatch, prefixes)
    scores, *_ = R._choice_material(reg, 2021)
    assert -np.log(0.7 * 0.6) < -np.log(0.99 * 0.4)  # parent alone prefers300
    assert R.choose_round(scores) == 150  # actual fixed112/CLR blend prefers150
    expected = -np.log([(0.01 + 0.99) / 2, (0.99 + 0.4) / 2]).mean()
    assert scores["150"] == pytest.approx(expected)


def test_round_score_ensembles_probabilities_before_log(tmp_path, monkeypatch):
    prefixes = {
        150: [(0.1, 0.1), (0.9, 0.9), (0.9, 0.9)],
        300: [(0.6, 0.6)] * 3,
        600: [(0.5, 0.5)] * 3,
    }
    reg = choice_material_fixture(tmp_path, monkeypatch, prefixes, baseline=(0.5, 0.5))
    scores, *_ = R._choice_material(reg, 2021)
    assert scores["150"] == pytest.approx(
        -np.log(0.5 * 0.5 + 0.5 * (0.1 + 0.9 + 0.9) / 3)
    )
    assert R.choose_round(scores) == 150
    assert -np.log([0.3, 0.7, 0.7]).mean() > -np.log(
        0.55
    )  # averaging seed-NLL would choose300


def test_round_choice_resume_is_readonly_and_score_or_prefix_tamper_refused(
    tmp_path, monkeypatch
):
    prefixes = {150: [(0.8, 0.8)] * 3, 300: [(0.7, 0.7)] * 3, 600: [(0.6, 0.6)] * 3}
    reg = choice_material_fixture(tmp_path, monkeypatch, prefixes)
    result = R.ensure_round_choice("unused", reg, 2021)
    assert result["selected_round"] == 150
    monkeypatch.setattr(
        R, "_launch", lambda *a, **k: pytest.fail("cached inner fit relaunched")
    )
    assert R.ensure_round_choice("unused", reg, 2021) == result
    path = tmp_path / "round-choices/year=2021.json"
    changed = R.read(path)
    changed["selected_round"] = 600
    write(path, bind(changed, "selection_sha"))
    with pytest.raises(R.ProbeRefused, match="ROUND_CHOICE_CHANGED"):
        R.load_round_choice(reg, 2021)


def test_actual_start_failure_is_durable_charged_once_and_never_retried(
    registered, monkeypatch, capsys
):
    path, reg, _ = registered
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise ValueError("PRIVATE_PAYLOAD_NEVER_PRINT")

    monkeypatch.setattr(R.subprocess, "Popen", fail)
    job = R.inner_jobs(2021)[0]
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
        114 if kind == "starts" else 18000 - 600 + 1
    )
    monkeypatch.setattr(R, "budget", lambda *_: ledger)
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected process")
    )
    with pytest.raises(R.ProbeRefused, match="BUDGET_EXHAUSTED"):
        R._launch(path, reg, "screen", {"arm": "W", "year": 2021, "seed": 1})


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
        R._launch(path, reg, "screen", {"arm": "W", "year": 2021, "seed": 1})
    assert (
        child.killed
        and R.budget(R.ArtifactStore(reg["artifact_root"]), reg)["failed_starts"] == 1
    )


@pytest.mark.parametrize(
    "key", ["feature_source_audit", "opponent_events", "formal_labels"]
)
def test_feature_lineage_sidecar_drift_refuses_registration(registered, key):
    path, reg, _ = registered
    Path(reg[key]["path"]).write_text("changed")
    with pytest.raises(R.ProbeRefused, match="FEATURE_LINEAGE_SIDECAR_CHANGED"):
        R.validate_registration(path)


def test_baseline2020_required_and_guard_file_frozen(registered):
    path, reg, _ = registered
    reg["baseline"]["receipts"].pop("C112/year=2020/seed=1")
    write(path, bind(reg, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="SAVED_PARENT_RECEIPT_SCOPE_CHANGED"):
        R.validate_registration(path)
    Path(reg["before_research_path"]).write_text("changed")
    with pytest.raises(R.ProbeRefused, match="BEFORE_RESEARCH_GUARD_CHANGED"):
        R.validate_registration(path)


def test_round_policy_integer_types_cannot_be_resealed_as_booleans(registered):
    path, reg, _ = registered
    policy = json.loads(json.dumps(R.ROUND_POLICY))
    policy["inner_seeds"][0] = True
    write(path, bind({**reg, "round_policy": policy}, "registration_sha"))
    with pytest.raises(R.ProbeRefused, match="REGISTERED_DESIGN_CHANGED"):
        R.validate_registration(path)


def test_resealed_registration_cannot_change_semantic_before_guard(registered):
    path, reg, _ = registered
    write(
        path, bind({**reg, "before_research_guard_sha": "a" * 64}, "registration_sha")
    )
    with pytest.raises(R.ProbeRefused, match="BEFORE_RESEARCH_SEMANTIC_GUARD_CHANGED"):
        R.validate_registration(path)
