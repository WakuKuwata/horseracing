"""179: fit allocation and resumption never expand the registered experiment."""

from __future__ import annotations

import pytest

from horseracing_training.jrdb_feature_cycle179 import runner


def registration():
    return {
        "years": [2019, 2020],
        "ready_groups": list(runner.GROUP_ORDER),
        "feature_groups": {
            g: {"numeric": [f"jrdb179_{g}"], "categorical": []} for g in runner.GROUP_ORDER
        },
        "seeds_screen": [1, 2, 3],
        "seeds_full": list(range(1, 16)),
        "limits": {
            "max_fits": 552,
            "max_attempts": 564,
            "worker_seconds": 43200,
            "rss_bytes": 16 * 1024**3,
        },
        "mode": "historical_revised",
    }


def test_job_plan_reuses_screen_members_without_changing_seed_family():
    reg = registration()
    screen = runner.plan_jobs("screen", reg["years"], reg["ready_groups"])
    full = runner.plan_jobs("confirm", reg["years"], reg["ready_groups"], selected=["T1", "E1"])
    union = runner.plan_jobs("union", reg["years"], reg["ready_groups"], selected=["T1", "E1"])
    assert len(screen) == 36
    assert len(full) == 90
    assert len(union) == 30
    assert len(set(screen + full + union)) == 138  # 69 F; seeds 1..3 are reused
    assert {j.seed for j in union} == set(range(1, 16))
    assert runner.fit_budget(8, 5, 2, union=True) == 552
    with pytest.raises(ValueError):
        runner.plan_jobs("confirm", [2019], ["T1"], selected=["E1"])


def test_budget_accounts_for_failed_attempts_before_retry():
    budget = runner.ResourceBudget(max_fits=2, max_attempts=2, max_worker_seconds=10)
    budget.start()
    budget.finish(elapsed_s=2, succeeded=False)
    budget.start()
    budget.finish(elapsed_s=3, succeeded=True)
    assert budget.snapshot()["attempts"] == 2
    assert budget.snapshot()["successful_fits"] == 1
    assert budget.snapshot()["worker_seconds"] == 5
    with pytest.raises(runner.BudgetExhausted):
        budget.start()


def test_fake_trainer_resume_validates_identity_and_does_not_refit(tmp_path):
    calls = []

    def train(job, output):
        calls.append(job)
        return {"prediction": [0.2], "seed": job.seed}

    jobs = runner.plan_jobs("screen", [2019], ["T1"])
    budget = runner.ResourceBudget(max_fits=10, max_attempts=10)
    out = runner.run_jobs(
        jobs, trainer=train, output=tmp_path, identity={"schema": "a"}, budget=budget
    )
    assert out["status"] == "COMPLETE"
    again = runner.run_jobs(
        jobs, trainer=train, output=tmp_path, identity={"schema": "a"}, budget=budget
    )
    assert len(calls) == 6 and again["reused"] == 6
    with pytest.raises(ValueError, match="identity"):
        runner.run_jobs(
            jobs, trainer=train, output=tmp_path, identity={"schema": "b"}, budget=budget
        )


def test_failed_job_remains_in_event_history_and_resumes_only_unfinished(tmp_path):
    calls = []

    def train(job, output):
        calls.append(job)
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption")
        return {"seed": job.seed}

    jobs = runner.plan_jobs("screen", [2019], [])
    budget = runner.ResourceBudget(max_fits=10, max_attempts=10)
    failed = runner.run_jobs(jobs, trainer=train, output=tmp_path, identity={}, budget=budget)
    assert failed["status"] == "FAILED"
    resumed = runner.run_jobs(jobs, trainer=train, output=tmp_path, identity={}, budget=budget)
    assert resumed["status"] == "COMPLETE" and len(calls) == 4
    assert resumed["attempts"] == 4


def test_actual_worker_rss_bound_terminates_child_without_training(monkeypatch):
    processes = []

    class Queue:
        def close(self):
            pass

    class Process:
        pid = 999999

        def __init__(self, **kwargs):
            self.alive = False
            processes.append(self)

        def start(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            pass

        def terminate(self):
            self.alive = False

    Context = type("Context", (), {"Queue": Queue, "Process": Process})
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda mode: Context)
    monkeypatch.setattr(runner, "_rss_bytes", lambda pid: 1024)
    with pytest.raises(runner.BudgetExhausted):
        runner.run_isolated_fit({}, seconds_remaining=10, max_rss_bytes=100)
    assert processes and not processes[0].is_alive()


def test_completed_prediction_artifact_tamper_is_not_a_cache_hit(tmp_path):
    jobs = runner.plan_jobs("screen", [2019], [])
    runner.run_jobs(
        jobs, trainer=lambda job, path: {"seed": job.seed}, output=tmp_path, identity={}
    )
    artifact = tmp_path / "attempts/000001/result.json"
    artifact.write_text('{"seed":99}\n')
    with pytest.raises(ValueError, match="artifact changed"):
        runner.run_jobs(
            jobs, trainer=lambda job, path: {"seed": job.seed}, output=tmp_path, identity={}
        )
