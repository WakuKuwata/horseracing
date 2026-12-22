"""Manual, future-only horizon connection to the already frozen observer contract."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import re
import time

import pandas as pd

from horseracing_live.jrdb_feature_shadow179 import (
    horizon_report,
    load_quote_snapshots,
    register_horizon,
    save_shadow_record,
)
from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from .common import ART, ROOT, read, require, sha
from .provision import observer_engine
from .qualify import JST, load_qualified_input, qualify_day
from .runtime import DEFAULT_RUNTIME, GROUPS, RECIPE, load_predictors, verify_runtime


def register_forward(
    qualification_path,
    dates,
    *,
    runtime_path=DEFAULT_RUNTIME,
    store=None,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    runtime = verify_runtime(runtime_path)
    store = store or ArtifactStore(ART, owner_root=ROOT)
    qualification_path = store.path(qualification_path)
    qualification = read(qualification_path)
    require(
        qualification["kind"] == "JRDB179_INPUT_QUALIFICATION_V1"
        and qualification["status"] == "READY_FOR_FORWARD_REGISTRATION"
        and qualification["operational_registration_sha"]
        == runtime["operational_registration_sha"]
        and qualification["horizon_started"] is False
        and qualification["formal_display_eligibility"] is False,
        "REAL_INPUT_QUALIFICATION_REQUIRED",
    )
    manifest_path = qualification["input_manifest"]
    require(
        sha(manifest_path) == qualification["input_manifest_file_sha"],
        "QUALIFICATION_INPUT_CHANGED",
    )
    require(
        sha(Path(manifest_path).parent / "completion-witness.json")
        == qualification["completion_witness_file_sha"],
        "QUALIFICATION_WITNESS_CHANGED",
    )
    sealed, _, _ = load_qualified_input(manifest_path, runtime, store)
    passed = [r for r in qualification["records"] if r.get("eligible")]
    require(
        passed
        and len(passed) == qualification["eligible_records"]
        and sealed["input_seal_sha"] == qualification["input_seal_sha"]
        and all(
            r.get("qualification_only") is True
            and r.get("horizon_started") is False
            and r.get("input_seal_sha") == sealed["input_seal_sha"]
            and r.get("baseline_replay_max_abs_diff", 1) <= 1e-12
            for r in passed
        ),
        "QUALIFICATION_RECORDS_NOT_PROVEN",
    )
    now = aware_utc(clock())
    require(aware_utc(qualification["checked_at"]) <= now, "QUALIFICATION_FROM_FUTURE")
    parsed = [dt.date.fromisoformat(str(d)) for d in dates]
    policy = read(ROOT / "config/source-operations.json")
    require(
        len(parsed) == 12
        and parsed == sorted(set(parsed))
        and all(
            d
            > max(
                now.astimezone(JST).date(), dt.date.fromisoformat(qualification["day"])
            )
            and d.year == runtime["year"]
            and d.isoformat() in policy.get("capture_only_dates", [])
            for d in parsed
        ),
        "TWELVE_FUTURE_APPROVED_EXACT_YEAR_DATES_REQUIRED",
    )
    candidate = register_horizon(
        {
            "candidate_id": runtime["operational_registration_sha"][:24],
            "operational_registration_sha": runtime["operational_registration_sha"],
            "runtime_path": str(Path(runtime_path).resolve()),
            "training_registration_sha": runtime["training_registration_sha"],
            "qualification_path": str(qualification_path),
            "qualification_file_sha": sha(qualification_path),
            "qualification_input_seal_sha": sealed["input_seal_sha"],
            "recipe": RECIPE,
            "groups": list(GROUPS),
            "exploratory": True,
            "baseline_version": runtime["v5_version"],
            "baseline_feature_contract_sha": runtime["baseline_feature_contract_sha"],
            "schema_sha": runtime["schema_sha"],
            "builder_sha": runtime["builder_sha"],
            "model_hashes": runtime["model_files"],
            "formal_display_eligibility": False,
        },
        [d.isoformat() for d in parsed],
        registered_at=now,
    )
    verify_runtime(runtime_path)
    path = store.write_json(
        f"shadow/{candidate['candidate_id']}/horizon.json", candidate
    )
    return {
        "status": "REGISTERED_FUTURE_HORIZON",
        "candidate_path": str(path),
        "horizon_dates": candidate["horizon_dates"],
        "formal_display_eligibility": False,
    }


def verify_forward(path, store=None):
    store = store or ArtifactStore(ART, owner_root=ROOT)
    candidate = store.read_json(path)
    require(
        candidate["candidate_sha"]
        == identity_sha({k: v for k, v in candidate.items() if k != "candidate_sha"}),
        "FORWARD_CANDIDATE_CHANGED",
    )
    runtime = verify_runtime(candidate["runtime_path"])
    require(
        candidate["operational_registration_sha"]
        == runtime["operational_registration_sha"]
        and candidate["model_hashes"] == runtime["model_files"]
        and candidate["groups"] == list(GROUPS)
        and candidate["formal_display_eligibility"] is False
        and sha(candidate["qualification_path"]) == candidate["qualification_file_sha"],
        "FORWARD_CANDIDATE_SCOPE_CHANGED",
    )
    qualification = read(candidate["qualification_path"])
    require(
        sha(qualification["input_manifest"]) == qualification["input_manifest_file_sha"]
        and sha(
            Path(qualification["input_manifest"]).parent / "completion-witness.json"
        )
        == qualification["completion_witness_file_sha"],
        "REGISTERED_QUALIFICATION_INPUT_CHANGED",
    )
    sealed, _, _ = load_qualified_input(qualification["input_manifest"], runtime, store)
    require(
        sealed["input_seal_sha"] == candidate["qualification_input_seal_sha"],
        "REGISTERED_QUALIFICATION_SEAL_CHANGED",
    )
    return candidate, runtime


def observe_forward(
    path,
    day,
    *,
    input_manifest,
    engine=None,
    store=None,
    clock=lambda: dt.datetime.now(dt.UTC),
    sleep=time.sleep,
    poll_seconds=1,
):
    store = store or ArtifactStore(ART, owner_root=ROOT)
    candidate, runtime = verify_forward(path, store)
    day = pd.Timestamp(day).date()
    require(
        day.isoformat() in candidate["horizon_dates"]
        and aware_utc(clock()).astimezone(JST).date() == day,
        "NOT_CURRENT_REGISTERED_HORIZON_DAY",
    )
    require(0 < poll_seconds <= 10, "OBSERVER_POLL_INTERVAL_INVALID")
    sealed, _, _ = load_qualified_input(input_manifest, runtime, store)
    require(sealed["day"] == day.isoformat(), "INPUT_DAY_MISMATCH")
    engine = engine or observer_engine()
    predictors = load_predictors(runtime)
    prefix = f"shadow/{candidate['candidate_id']}/{day}"
    existing = [store.read_json(p) for p in store.path(prefix).glob("*.json")]
    require(
        all(
            r.get("candidate_sha") == candidate["candidate_sha"]
            and r.get("qualification_only") is False
            for r in existing
        ),
        "EXISTING_FORWARD_RECORD_SCOPE_CHANGED",
    )
    seen = {str(r["decision_quote_id"]) for r in existing}
    end = dt.datetime.combine(day, dt.time(19), JST).astimezone(dt.UTC)
    while aware_utc(clock()) < end:
        verify_forward(path, store)
        for quote in load_quote_snapshots(engine, day):
            key = str(quote["decision_quote_id"])
            if key in seen:
                continue
            refusal = {
                "race_id": str(quote["race_id"]),
                "decision_quote_id": key,
                "quote_sha": identity_sha(quote),
                "eligible": False,
                "status": "REFUSED",
                "formal_display_eligibility": False,
            }
            try:
                result = qualify_day(
                    day,
                    input_manifest=input_manifest,
                    runtime_path=candidate["runtime_path"],
                    engine=engine,
                    store=store,
                    clock=clock,
                    quote_batch=[quote],
                    predictors=predictors,
                )
                record = (
                    result["records"]
                    or [{**refusal, "reason": "NO_SAVED_V5_DECISION_QUOTE"}]
                )[0]
            except ValueError as error:
                reason = str(error)
                record = {
                    **refusal,
                    "reason": reason
                    if re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", reason)
                    else "INPUT_QUALIFICATION_REFUSED",
                }
            record.update(
                candidate_id=candidate["candidate_id"],
                candidate_sha=candidate["candidate_sha"],
                race_date=day.isoformat(),
                operational_registration_sha=runtime["operational_registration_sha"],
                qualification_only=False,
                horizon_started=True,
                input_seal_sha=sealed["input_seal_sha"],
            )
            verify_forward(path, store)
            save_shadow_record(store, record)
            seen.add(key)
        sleep(poll_seconds)
    return forward_status(path, store=store, clock=clock)


def forward_status(path, *, store=None, clock=lambda: dt.datetime.now(dt.UTC)):
    store = store or ArtifactStore(ART, owner_root=ROOT)
    candidate, _ = verify_forward(path, store)
    records = [
        store.read_json(p)
        for p in store.path(f"shadow/{candidate['candidate_id']}").glob(
            "????-??-??/*.json"
        )
    ]
    require(
        all(
            r.get("candidate_sha") == candidate["candidate_sha"]
            and r.get("qualification_only") is False
            for r in records
        ),
        "FORWARD_RECORD_SCOPE_CHANGED",
    )
    report = horizon_report(candidate, records, now=clock())
    report.update(
        candidate_sha=candidate["candidate_sha"],
        records_sha=identity_sha(records),
        qualification_records_included=False,
        new_fits=0,
    )
    store.write_json(
        f"forward-reports/{candidate['candidate_id']}/{identity_sha(report)}.json",
        report,
    )
    return report
