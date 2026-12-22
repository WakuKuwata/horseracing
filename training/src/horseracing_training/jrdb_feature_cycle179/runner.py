"""Bounded, manual 179 job planning, selection and append-only resumption.

The same years are deliberately used for screen and confirm: neither stage is
described as an untouched holdout. Union results are always exploratory.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import math
import multiprocessing
import queue
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .records import identity_sha, sha256_bytes
from .store import ArtifactStore

GROUP_ORDER = ("T1", "T2", "M1", "M2", "E1")
SCREEN_SEEDS = (1, 2, 3)
FULL_SEEDS = tuple(range(1, 16))


@dataclass(frozen=True)
class Job:
    recipe: str
    year: int
    seed: int
    groups: tuple[str, ...] = ()

    @property
    def key(self):
        return f"{self.recipe}/year={self.year}/seed={self.seed}"


def fit_budget(years: int, groups: int, selected: int, *, union: bool) -> int:
    if not (0 < years <= 8 and 0 <= groups <= 5 and 0 <= selected <= min(2, groups)):
        raise ValueError("fit allocation exceeds the fixed experiment")
    if union and selected != 2:
        raise ValueError("union requires exactly two selected groups")
    return (3 * (groups + 1) + 12 * (selected + 1) + (15 if union else 0)) * years


def _groups(values):
    values = list(values)
    if len(set(values)) != len(values) or set(values) - set(GROUP_ORDER):
        raise ValueError("unknown/duplicate group")
    return tuple(g for g in GROUP_ORDER if g in values)


def plan_jobs(stage, years, ready_groups, *, selected=()):
    years = list(years)
    if (
        not years
        or len(years) > 8
        or years != sorted(set(years))
        or any(
            isinstance(y, bool) or not isinstance(y, int) or y not in range(2019, 2027)
            for y in years
        )
    ):
        raise ValueError("invalid common exact-year folds")
    ready, selected = _groups(ready_groups), _groups(selected)
    if len(selected) > 2 or set(selected) - set(ready):
        raise ValueError("selection outside the READY groups or above two")
    if stage == "screen":
        recipes, seeds = [("B179", ())] + [(g, (g,)) for g in ready], SCREEN_SEEDS
    elif stage in {"confirm", "full"}:
        recipes, seeds = [("B179", ())] + [(g, (g,)) for g in selected], FULL_SEEDS
    elif stage == "union":
        if len(selected) != 2:
            raise ValueError("union requires the two fixed selected groups")
        recipes, seeds = [("union-" + "-".join(selected), selected)], FULL_SEEDS
    else:
        raise ValueError("unknown research stage")
    return [
        Job(recipe, year, seed, groups)
        for year in years
        for recipe, groups in recipes
        for seed in seeds
    ]


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class ResourceBudget:
    max_fits: int = 552
    max_attempts: int = 564
    max_worker_seconds: float = 43200.0
    max_rss_bytes: int = 16 * 1024**3
    attempts: int = 0
    successful_fits: int = 0
    worker_seconds: float = 0.0
    running: int = 0

    def __post_init__(self):
        if (
            isinstance(self.max_fits, bool)
            or not 0 < self.max_fits <= 552
            or isinstance(self.max_attempts, bool)
            or not 0 < self.max_attempts <= 564
            or not 0 < self.max_worker_seconds <= 43200
            or not 0 < self.max_rss_bytes <= 16 * 1024**3
        ):
            raise ValueError("budget must stay inside the registered hard limits")

    def start(self, *, rss_bytes=0):
        if (
            self.attempts >= self.max_attempts
            or self.successful_fits >= self.max_fits
            or self.worker_seconds >= self.max_worker_seconds
            or rss_bytes > self.max_rss_bytes
            or self.running >= 2
        ):
            raise BudgetExhausted("BUDGET_EXHAUSTED")
        self.attempts += 1
        self.running += 1

    def finish(self, *, elapsed_s, succeeded, rss_bytes=0):
        if self.running <= 0 or not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("invalid resource completion")
        self.running -= 1
        self.worker_seconds += elapsed_s
        if succeeded:
            self.successful_fits += 1
        if self.worker_seconds > self.max_worker_seconds or rss_bytes > self.max_rss_bytes:
            raise BudgetExhausted("BUDGET_EXHAUSTED")

    def snapshot(self):
        return asdict(self)


def _delta(item, short, long):
    value = item.get(short, item.get(long))
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def point_quality(item):
    nll = _delta(item, "delta_nll", "nll_difference")
    ll = _delta(item, "delta_logloss", "logloss_difference")
    ece = _delta(item, "delta_ece", "ece_difference")
    return (
        nll is not None
        and nll < 0
        and ll is not None
        and ll <= 0
        and ece is not None
        and ece <= 0.001
    )


def support_quality(item):
    upper = _delta(item, "ci_high", "nll_ci_high")
    sums = _delta(item, "delta_mean_sum_p", "mean_sum_difference")
    return (
        point_quality(item)
        and upper is not None
        and upper < 0
        and sums is not None
        and abs(sums) <= 0.01
    )


def select_screen(metrics_by_group):
    """Fixed-family cost allocation; this never returns an adoption verdict."""
    if set(metrics_by_group) - set(GROUP_ORDER):
        raise ValueError("extra candidate outside fixed five hypotheses")
    states, passed = {}, []
    for group in GROUP_ORDER:
        item = metrics_by_group.get(group)
        if item is None or item.get("status") in {"DATA_NOT_READY", "INCOMPARABLE"}:
            states[group] = {"status": "DATA_NOT_READY", "reason": "NO_COMPARABLE_SCORE"}
            continue
        seed_diff = item.get("seed_delta_nll", item.get("seed_nll_differences", []))
        if isinstance(seed_diff, dict):
            seed_diff = [seed_diff.get(str(s), seed_diff.get(s)) for s in SCREEN_SEEDS]
        try:
            seed_ok = len(seed_diff) == 3 and all(math.isfinite(float(d)) for d in seed_diff)
            seed_ok = seed_ok and sum(float(d) < 0 for d in seed_diff) >= 2
        except (TypeError, ValueError):
            seed_ok = False
        ok = point_quality(item) and seed_ok
        states[group] = {
            "status": "SCREEN_PASS" if ok else "SCREEN_STOP",
            "delta_nll": _delta(item, "delta_nll", "nll_difference"),
        }
        if ok:
            passed.append(group)
    passed.sort(key=lambda g: (states[g]["delta_nll"], GROUP_ORDER.index(g)))
    selected = passed[:2]
    return {
        "selected": selected,
        "groups": states,
        "family_size": 5,
        "status": "CONFIRM" if selected else "SCREEN_STOP",
        "can_adopt": False,
        "formal_display_eligibility": False,
    }


def select_shadow(single_metrics, *, union=None):
    if set(single_metrics) - set(GROUP_ORDER):
        raise ValueError("unknown single candidate")
    candidates = [
        g for g in GROUP_ORDER if g in single_metrics and support_quality(single_metrics[g])
    ]
    if candidates:
        chosen = min(
            candidates,
            key=lambda g: (
                _delta(single_metrics[g], "delta_nll", "nll_difference"),
                GROUP_ORDER.index(g),
            ),
        )
        return {
            "status": "SHADOW",
            "recipe": chosen,
            "kind": "single",
            "formal_display_eligibility": False,
        }
    if union is not None:
        sums = _delta(union, "delta_mean_sum_p", "mean_sum_difference")
        if point_quality(union) and sums is not None and abs(sums) <= 0.01:
            return {
                "status": "SHADOW",
                "recipe": union.get("recipe", "union"),
                "kind": "union",
                "evidence": "EXPLORATORY_ONLY",
                "formal_display_eligibility": False,
            }
    return {"status": "NO_SHADOW_CANDIDATE", "recipe": None, "formal_display_eligibility": False}


def _utc_now():
    return dt.datetime.now(dt.UTC).isoformat()


def _restore_budget(store, budget):
    attempts = successes = 0
    seconds = 0.0
    for path in sorted(store.root.glob("attempts/*/start.json")):
        attempts += 1
        start = store.read_json(path)
        end_path = path.with_name("end.json")
        if end_path.exists():
            end = store.read_json(end_path)
            seconds += float(end["elapsed_s"])
            successes += int(end.get("status") == "SUCCEEDED")
        else:
            # A killed worker has unknown CPU usage. Charge the full wall time
            # conservatively; no free retry/reset after a process crash.
            elapsed = max(
                0.0,
                (
                    dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(start["started_at"])
                ).total_seconds(),
            )
            seconds += elapsed
            store.write_json(
                end_path,
                {
                    "status": "CRASHED",
                    "elapsed_s": elapsed,
                    "reason": "UNCLOSED_ATTEMPT",
                    "ended_at": _utc_now(),
                },
            )
    budget.attempts = max(budget.attempts, attempts)
    budget.successful_fits = max(budget.successful_fits, successes)
    budget.worker_seconds = max(budget.worker_seconds, seconds)


def _run_jobs_locked(
    jobs, *, trainer: Callable, output, identity, budget=None, resource_probe=None
):
    """Execute serially (one heavy worker), with immutable per-attempt outputs.

    ``trainer(job, attempt_output)`` is injectable for state-machine tests. A
    successful receipt binds the outer identity and every returned artifact.
    Failed attempts are retained and receive a fresh namespace on resumption.
    """
    jobs = list(jobs)
    if len(set(jobs)) != len(jobs):
        raise ValueError("duplicate fit job")
    store = ArtifactStore(Path(output).resolve())
    root_identity = {"schema_version": "179-v1", "identity": identity}
    identity_path = store.root / "identity.json"
    if identity_path.exists() and store.read_json("identity.json") != root_identity:
        raise ValueError("runner identity differs")
    store.write_json("identity.json", root_identity)
    budget = budget or ResourceBudget()
    _restore_budget(store, budget)
    completed, reused, outputs = 0, 0, []
    status, reason = "COMPLETE", None
    for job in jobs:
        job_identity = identity_sha({"job": asdict(job), "outer": identity})
        success = f"completed/{job.key}.json"
        if (store.root / success).exists():
            saved = store.read_json(success)
            if saved.get("job_identity") != job_identity:
                raise ValueError("completed job identity differs")
            for item in saved.get("artifacts", []):
                path = store.path(item["path"])
                if not path.is_file() or sha256_bytes(path.read_bytes()) != item["sha256"]:
                    raise ValueError("completed job artifact changed")
            outputs.append(saved)
            completed += 1
            reused += 1
            continue
        rss = resource_probe() if resource_probe else 0
        try:
            budget.start(rss_bytes=rss)
        except BudgetExhausted:
            status, reason = "PARTIAL", "BUDGET_EXHAUSTED"
            break
        attempt = budget.attempts
        prefix = f"attempts/{attempt:06d}"
        store.write_json(
            f"{prefix}/start.json",
            {"job": asdict(job), "job_identity": job_identity, "started_at": _utc_now()},
        )
        started = time.monotonic()
        succeeded = False
        try:
            result = trainer(job, store.root / prefix / "fit")
            if hasattr(result, "manifest"):
                result = {"manifest": result.manifest}
            if result is None:
                result = {}
            result_sha = identity_sha(result)
            store.write_json(f"{prefix}/result.json", result)
            artifacts = [
                {"path": str(p.relative_to(store.root)), "sha256": sha256_bytes(p.read_bytes())}
                for p in sorted((store.root / prefix).rglob("*"))
                if p.is_file()
            ]
            elapsed = time.monotonic() - started
            store.write_json(
                f"{prefix}/end.json",
                {"status": "SUCCEEDED", "elapsed_s": elapsed, "ended_at": _utc_now()},
            )
            saved = {
                "job": asdict(job),
                "job_identity": job_identity,
                "attempt": attempt,
                "output": prefix + "/fit",
                "result_sha": result_sha,
                "artifacts": artifacts,
            }
            store.write_json(success, saved)
            outputs.append(saved)
            completed += 1
            succeeded = True
        except Exception as exc:
            elapsed = time.monotonic() - started
            # Error type only: raw observations/credentials in arbitrary
            # downstream exception strings are never copied to metadata logs.
            store.write_json(
                f"{prefix}/end.json",
                {
                    "status": "FAILED",
                    "elapsed_s": elapsed,
                    "error_type": type(exc).__name__,
                    "ended_at": _utc_now(),
                },
            )
            status, reason = (
                ("PARTIAL", "BUDGET_EXHAUSTED")
                if isinstance(exc, BudgetExhausted)
                else ("FAILED", type(exc).__name__)
            )
        try:
            budget.finish(
                elapsed_s=elapsed,
                succeeded=succeeded,
                rss_bytes=resource_probe() if resource_probe else 0,
            )
        except BudgetExhausted:
            status, reason = "PARTIAL", "BUDGET_EXHAUSTED"
        if status != "COMPLETE":
            break
    return {
        "status": status,
        "reason": reason,
        "completed": completed,
        "reused": reused,
        "jobs": len(jobs),
        "attempts": budget.attempts,
        "resources": budget.snapshot(),
        "outputs": outputs,
        "formal_display_eligibility": False,
    }


def run_jobs(jobs, *, trainer: Callable, output, identity, budget=None, resource_probe=None):
    """One writer per batch prevents duplicate starts and budget-counter races."""
    root = ArtifactStore(Path(output).resolve()).root
    with (root / ".runner.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("runner already active for this batch") from exc
        return _run_jobs_locked(
            jobs,
            trainer=trainer,
            output=root,
            identity=identity,
            budget=budget,
            resource_probe=resource_probe,
        )


def _fit_worker(arguments, completion):
    """Spawn target: only a bounded research fit, never arbitrary CLI code."""
    from .model import fit_model

    try:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            result = fit_model(**arguments)
        completion.put({"status": "SUCCEEDED", "manifest_sha": identity_sha(result.manifest)})
    except BaseException as exc:
        completion.put({"status": "FAILED", "error_type": type(exc).__name__})


def _rss_bytes(pid):
    """macOS/Linux RSS without an additional package or business process access."""
    command = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=3, check=False
    )
    if command.returncode != 0:
        return 0  # process exited between is_alive and ps
    try:
        return sum(int(x) for x in command.stdout.split()) * 1024
    except ValueError as exc:
        raise RuntimeError("RSS monitor unavailable") from exc


def run_isolated_fit(arguments, *, seconds_remaining, max_rss_bytes):
    """Kill the one fit child if either bound is exceeded; no free retry.

    Only the trusted fit function is dispatched. An injected fake trainer is
    used exclusively by in-process contract tests, never exposed in the CLI.
    """
    import os

    if seconds_remaining <= 0:
        raise BudgetExhausted("worker time exhausted")
    context = multiprocessing.get_context("spawn")
    completion = context.Queue()
    process = context.Process(target=_fit_worker, args=(arguments, completion))
    started = time.monotonic()
    try:
        process.start()
        while process.is_alive():
            if time.monotonic() - started > seconds_remaining:
                raise BudgetExhausted("worker time exhausted")
            if _rss_bytes(process.pid) + _rss_bytes(os.getpid()) > max_rss_bytes:
                raise BudgetExhausted("combined RSS exhausted")
            process.join(timeout=0.1)
        process.join(timeout=1)
        try:
            result = completion.get(timeout=2)
        except queue.Empty as exc:
            raise RuntimeError("fit worker exited without a complete receipt") from exc
        if process.exitcode != 0 or result.get("status") != "SUCCEEDED":
            raise RuntimeError("fit worker failed; incomplete outputs are not reusable")
        store = ArtifactStore(Path(arguments["output"]).resolve())
        manifest = store.read_json("manifest.json")
        if identity_sha(manifest) != result["manifest_sha"]:
            raise ValueError("fit worker manifest changed")
        return {
            "manifest_sha": result["manifest_sha"],
            "manifest_path": str(store.root / "manifest.json"),
        }
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join(timeout=3)
        completion.close()


def run_stage(
    registration, rows, labels=None, *, stage, output, selected=(), trainer=None, budget=None
):
    """Bridge a frozen registration/data set into the injectable job executor."""
    from .features import CATEGORICAL_FEATURES
    from .registration import registration_identity, validate_registration

    validate_registration(registration)
    if registration.get("registration_sha") != registration_identity(registration):
        raise ValueError("frozen registration identity mismatch")
    jobs = plan_jobs(stage, registration["years"], registration["ready_groups"], selected=selected)
    definitions = registration["feature_groups"]
    if labels is not None:
        if labels.duplicated(["race_id", "horse_id"]).any():
            raise ValueError("duplicate label keys")
        keep = [
            c
            for c in ("race_id", "horse_id", "won", "complete_results", "eligible_nll")
            if c in labels
        ]
        rows = rows.drop(
            columns=[c for c in keep if c not in ("race_id", "horse_id") and c in rows]
        ).merge(
            labels[keep], on=["race_id", "horse_id"], how="left", validate="one_to_one", sort=False
        )
    if "complete_results" not in rows or "eligible_nll" not in rows:
        raise ValueError("explicit primary-training and complete-target masks required")
    rows = rows.loc[rows.complete_results.eq(True)].copy()
    if rows.empty:
        raise ValueError("no complete primary fit population")
    limits = registration.get("limits", {})
    budget = budget or ResourceBudget(
        max_fits=limits.get("max_successful_fits", 552),
        max_attempts=limits.get("max_attempts", 564),
        max_worker_seconds=limits.get("max_worker_seconds", 43200),
        max_rss_bytes=int(limits.get("max_rss_gib", 16) * 1024**3),
    )

    def train(job, target_dir):
        numeric, categorical = [], []
        for group in job.groups:
            definition = definitions[group]
            if isinstance(definition, list):
                numeric += [c for c in definition if c not in CATEGORICAL_FEATURES]
                categorical += [c for c in definition if c in CATEGORICAL_FEATURES]
            else:
                numeric += list(definition.get("numeric", []))
                categorical += list(definition.get("categorical", []))
        train_rows = rows.loc[(rows.year < job.year) & rows.eligible_nll.eq(True)].copy()
        target = rows.loc[rows.year == job.year].copy()
        args = dict(
            train=train_rows,
            target=target,
            recipe=job.recipe,
            year=job.year,
            seed=job.seed,
            output=target_dir,
            identity=registration,
            extra_numeric=numeric,
            extra_categorical=categorical,
        )
        fitted = (
            trainer(**args)
            if trainer is not None
            else run_isolated_fit(
                args,
                seconds_remaining=budget.max_worker_seconds - budget.worker_seconds,
                max_rss_bytes=budget.max_rss_bytes,
            )
        )
        return {"manifest": fitted.manifest} if hasattr(fitted, "manifest") else fitted

    # The outer identity is intentionally independent of stage: identical
    # screen seed/year fits can be verified and reused during confirm.
    return run_jobs(jobs, trainer=train, output=output, identity=registration, budget=budget)
