"""Idempotent native morning orchestration; supplier access exists only in NativeBackend.

The caller schedules bounded attempts. This module never retries a failed supplier
request itself and never substitutes a historical or later original for a morning
proof. READY_* describes registered input eligibility, not a live-price forecast.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace

JST = dt.timezone(dt.timedelta(hours=9))
CODE = re.compile(r"[A-Z][A-Z0-9_]{0,95}")
ROOT = Path(__file__).resolve().parents[2]


class PipelineNotReady(ValueError):
    """Only a first-party fixed reason code is exposed by the orchestration."""


def require(value, code):
    if not value:
        raise PipelineNotReady(code)


def read(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "MORNING_PIPELINE_REGULAR_FILE_REQUIRED",
    )
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), "MORNING_PIPELINE_JSON_OBJECT_REQUIRED")
    return value


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not path.is_symlink(), "MORNING_PIPELINE_STATE_SYMLINK")
    descriptor, temporary = tempfile.mkstemp(prefix=".morning184-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(
                json.dumps(
                    value,
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
                + b"\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_state(path, state):
    state["state_sha"] = identity({k: v for k, v in state.items() if k != "state_sha"})
    atomic_json(path, state)


def _now(clock, day, *, before_nine=False, requests=False, settings=None):
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None and now.utcoffset() is not None,
        "MORNING_PIPELINE_AWARE_CLOCK_REQUIRED",
    )
    local = now.astimezone(JST)
    require(local.date() == day, "MORNING_PIPELINE_CURRENT_DAY_REQUIRED")
    if before_nine:
        require(
            local.time().replace(tzinfo=None) <= dt.time(9),
            "MORNING_PIPELINE_AFTER_0900",
        )
    if requests:
        cutoff = dt.time.fromisoformat((settings or {}).get("request_cutoff", "08:55"))
        require(
            local.time().replace(tzinfo=None) <= cutoff,
            "MORNING_PIPELINE_REQUEST_CUTOFF",
        )
    return now


def _reason(error, default):
    candidate = str(error)
    return candidate if CODE.fullmatch(candidate) else default


def run_service_native(
    action, day, race_id, out, settings, *, clock=lambda: dt.datetime.now(dt.UTC), backend=None
):
    """Shared bounded native service call; it never constructs a legacy fetcher."""
    from scripts.source_exclusive180 import service

    with service.runtime_deadline(send=True, day_scope=race_id is None):
        return service.run_service(
            action,
            day,
            race_id=race_id,
            policy_path=settings["policy_path"],
            database_profile=settings["database_profile"],
            output=Path(out).absolute(),
            model_config=settings["model_config_path"],
            send=True,
            clock=clock,
            **({"backend": backend} if backend is not None else {}),
        )


class NativeBackend:
    """Actual production composition. Construction reads no credential or database."""

    def ensure_history(self, settings, day, out, clock):
        from .history import ensure_history

        def results(past_day, race_id, target, current_clock):
            return run_service_native(
                "results", past_day, race_id, target, settings, clock=current_clock
            )

        return ensure_history(settings, day, out, clock=clock, results_runner=results)

    def preflight(self, settings, day, clock):
        from horseracing_eval import source_exclusive180 as contract

        from scripts.source_exclusive180 import manual

        require(
            Path(settings["owner_root"]).resolve() == ROOT,
            "MORNING_PIPELINE_OWNER_ROOT_DIFFERS",
        )
        _now(clock, day)
        policy, policy_sha = manual.strict_policy(settings["policy_path"])
        require(
            policy.get("collection_paused") is False
            and day.isoformat() in policy.get("capture_only_dates", []),
            "MORNING_PIPELINE_DAY_NOT_APPROVED",
        )
        config = read(settings["model_config_path"])
        require(
            config.get("deployment_release") in {"source-adoption183", "source-adoption187", "source-adoption191"}
            and config.get("jrdb112_adoption") is not None,
            "MORNING_PIPELINE_112_NOT_ADOPTED",
        )
        require(
            all(file_sha(p) == h for p, h in config["code_hashes"].items()),
            "MORNING_PIPELINE_RUNTIME_SOURCE_CHANGED",
        )
        require(
            file_sha(settings["anchor_path"]) == settings["anchor_file_sha"],
            "MORNING_PIPELINE_PUBLIC_ANCHOR_CHANGED",
        )
        anchor = read(settings["anchor_path"])
        require(
            anchor.get("trusted_review_sha") == config.get("trusted_t2_review_sha")
            and file_sha(anchor["review_path"]) == anchor["trusted_review_sha"],
            "MORNING_PIPELINE_PUBLIC_REVIEW_CHANGED",
        )
        review = read(anchor["review_path"])
        require(
            file_sha(anchor["component_path"]) == review["component_audit_sha"]
            and file_sha(anchor["revision_path"]) == review["revision_audit_sha"],
            "MORNING_PIPELINE_PUBLIC_AUDIT_CHANGED",
        )
        quality = read(config["quality_path"])
        require(
            file_sha(config["quality_path"]) == config["quality_file_sha"],
            "MORNING_PIPELINE_QUALITY_CHANGED",
        )
        contract.validate_activation(
            config,
            policy=policy,
            quality=quality,
            quality_file_sha=config["quality_file_sha"],
            day=day,
        )
        require(
            day.isoformat() in config["official_calendar"]["venues_by_day"],
            "MORNING_PIPELINE_NOT_OFFICIAL_MEETING",
        )
        return {
            "policy_file_sha": policy_sha,
            "model_config_file_sha": file_sha(settings["model_config_path"]),
        }

    def collect(self, settings, day, out, prior_path, clock):
        from horseracing_scrape.jrdb.request_gate import RequestGate

        from scripts.jrdb179_forward.capture import (
            _credentials,
            _fetcher,
            _quiet_http_logs,
        )
        from scripts.source_exclusive180.manual import strict_policy

        from .collector import collect_daily

        _now(clock, day, before_nine=True, requests=True, settings=settings)
        policy_path = Path(settings["policy_path"]).absolute()
        startup, env = _credentials(policy_path, clock)
        gate = RequestGate(
            ROOT / "artifacts/jrdb/control",
            policy_path,
            owner_root=ROOT,
            clock=clock,
            env=env,
        )

        def request_window(_url):
            # JrdbFetcher calls this after the shared limiter wait, immediately
            # before transport. A five-GET cohort cannot run past the last slot.
            _now(clock, day, before_nine=True, requests=True, settings=settings)

        with (
            _quiet_http_logs(),
            _fetcher(startup, gate, clock, request_window) as fetcher,
        ):
            return collect_daily(
                day,
                policy_path=policy_path,
                expected_policy_sha=strict_policy(policy_path)[1],
                fetcher=fetcher,
                artifact_root=out,
                prior_result_path=prior_path,
                clock=clock,
            )

    def entries(self, settings, day, collection, out, clock):
        from scripts.source_exclusive180 import activate

        with activate.entry_registration_lock(settings["model_config_path"]):
            return self._entries_locked(settings, day, collection, out, clock)

    def _entries_locked(self, settings, day, collection, out, clock):
        from scripts.source_exclusive180 import activate, service

        manifest_path = Path(collection["entry_manifest_path"])
        require(
            file_sha(manifest_path) == collection["entry_manifest_file_sha"],
            "MORNING_PIPELINE_ENTRY_MANIFEST_CHANGED",
        )
        manifest = read(manifest_path)
        raw_shas = {k: v["sha256"] for k, v in manifest["files"].items()}
        config = read(settings["model_config_path"])
        metadata = config.get("entry_receipts", {}).get(day.isoformat())
        if metadata is not None:
            require(
                file_sha(metadata["path"]) == metadata["file_sha"],
                "MORNING_PIPELINE_ENTRY_RECEIPT_CHANGED",
            )
            receipt = read(metadata["path"])
            require(
                identity(receipt) == metadata["semantic_sha"],
                "MORNING_PIPELINE_ENTRY_RECEIPT_CHANGED",
            )
            if receipt["raw_sha256"] == raw_shas:
                return {
                    "path": metadata["path"],
                    "file_sha": metadata["file_sha"],
                    "reused": True,
                }
            # A fresh morning edition can replace an early day-refresh import or a
            # previous-day registration while no morning inputs have been sealed.
            observed = dt.datetime.fromisoformat(receipt["observed_at"])
            require(
                observed.tzinfo is not None
                and (
                    observed.astimezone(JST).date() < day
                    or observed.astimezone(JST).date() == day
                    and receipt.get("entry_import_origin") == "day_refresh"
                )
                and all(day.isoformat() not in config.get(key, {}) for key in (
                    "morning_inputs", "workout_inputs", "past_inputs", "relative_inputs",
                )),
                "MORNING_PIPELINE_REGISTERED_ENTRY_CONFLICT",
            )
        out = Path(out)
        attempts = sorted(out.glob("attempt-*")) if out.exists() else []
        attempt = attempts[-1] if attempts else None
        receipt_path = attempt / "entry-receipt.json" if attempt else None
        if attempt is not None and not receipt_path.exists():
            previous = read(attempt / "result.json") if (attempt / "result.json").is_file() else {}
            require(
                previous.get("business_write_state") == "NOT_STARTED",
                "MORNING_PIPELINE_ENTRY_COMMIT_UNCONFIRMED",
            )
            receipt_path = None
        if receipt_path is None:
            _now(clock, day, before_nine=True)
            require(
                len(attempts) < settings.get("max_morning_attempts", 4),
                "MORNING_PIPELINE_ENTRY_ATTEMPT_BUDGET_EXHAUSTED",
            )
            attempt = out / f"attempt-{len(attempts) + 1:04d}"
            receipt_path = attempt / "entry-receipt.json"
            atomic_json(
                attempt / "entry-intent.json",
                {
                    "day": day.isoformat(),
                    "entry_manifest_file_sha": file_sha(manifest_path),
                },
            )
            with service.runtime_deadline(send=True, day_scope=False):
                result = service.run_service(
                    "entries",
                    day,
                    policy_path=settings["policy_path"],
                    database_profile=settings["database_profile"],
                    output=attempt,
                    model_config=settings["model_config_path"],
                    entry_manifest=manifest_path,
                    expected_entry_manifest_sha=file_sha(manifest_path),
                    write_profile="current",
                    collect_entries=False,
                    send=True,
                    clock=clock,
                )
            if result.get("status") != "NATIVE_ENTRIES_COMMITTED":
                require(
                    False,
                    "MORNING_PIPELINE_ENTRY_SAFE_FAILURE"
                    if result.get("business_write_state") == "NOT_STARTED"
                    else "MORNING_PIPELINE_ENTRY_COMMIT_UNCONFIRMED",
                )
        receipt = read(receipt_path)
        require(
            receipt.get("day") == day.isoformat()
            and receipt.get("raw_sha256") == raw_shas,
            "MORNING_PIPELINE_ENTRY_RECEIPT_RAW_DIFFERS",
        )
        _now(clock, day, before_nine=True)
        activate._register_entry_locked(
            config_path=settings["model_config_path"],
            receipt_path=receipt_path,
            expected_receipt_sha=file_sha(receipt_path),
            expected_entry=metadata,
        )
        return {
            "path": str(receipt_path),
            "file_sha": file_sha(receipt_path),
            "reused": False,
        }

    def t2(self, settings, day, collection, out, clock):
        from scripts.source_exclusive180 import morning as morning

        require(
            file_sha(collection["capture_path"]) == collection["capture_file_sha"],
            "MORNING_PIPELINE_T2_CAPTURE_CHANGED",
        )
        config = read(settings["model_config_path"])
        existing = config.get("morning_inputs", {}).get(day.isoformat())
        if existing is not None:
            envelope = read(existing["manifest_path"])
            require(
                file_sha(existing["manifest_path"]) == existing["file_sha"],
                "MORNING_PIPELINE_T2_SEAL_CHANGED",
            )
            proof = read(Path(existing["manifest_path"]).parent / envelope["proof_path"])
            capture = read(collection["capture_path"])
            members = {r["kind"]: r for r in capture["member_receipts"]}
            require(
                all(
                    proof[k.lower() + "_member"]["member_sha256"] == members[k]["member_sha256"]
                    for k in ("KYI", "CYB")
                ),
                "MORNING_PIPELINE_T2_REGISTERED_RAW_CONFLICT",
            )
            return {**existing, "reused": True}
        _now(clock, day, before_nine=True)
        out = Path(out)
        proof_path = out / "proof/proof-bundle.json"
        if not proof_path.exists():
            # The 184 CAS holds current supplier originals. Public component and
            # revision evidence/codebooks come only from the already approved
            # raw CAS; no historical observations, frames or models are read.
            from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

            require(
                file_sha(settings["anchor_path"]) == settings["anchor_file_sha"],
                "MORNING_PIPELINE_PUBLIC_ANCHOR_CHANGED",
            )
            anchor = read(settings["anchor_path"])
            capture = read(collection["capture_path"])
            members = {r["kind"]: r for r in capture["member_receipts"]}
            archives = {r["receipt_id"]: r for r in capture["archive_receipts"]}
            inputs = {}
            for kind in ("KYI", "CYB"):
                inputs[kind.lower() + "_member"] = members[kind]
                inputs[kind.lower() + "_archive"] = archives[
                    members[kind]["parent_archive_receipt_id"]
                ]
            direct = {}
            for field, key in (
                ("component_path", "component_audit"),
                ("revision_path", "revision_audit"),
                ("review_path", "independent_review"),
            ):
                path = Path(anchor[field])
                direct[file_sha(path)] = path.read_bytes()
                inputs[key] = read(path)
            require(
                file_sha(anchor["review_path"])
                == anchor["trusted_review_sha"]
                == config["trusted_t2_review_sha"],
                "MORNING_PIPELINE_PUBLIC_REVIEW_CHANGED",
            )
            raw_keys = {
                ref[field]
                for ref in (*members.values(), *archives.values())
                for field in ("member_sha256", "archive_sha256")
                if field in ref
            }
            current = ArtifactStore(Path(collection["artifact_root"]).absolute())
            public = Path(
                settings.get("public_cas_root", ROOT / "artifacts/jrdb-feature-cycle179")
            ).absolute()
            for sha in morning._needed(inputs, anchor["trusted_review_sha"]) - raw_keys:
                require(
                    re.fullmatch(r"[a-f0-9]{64}", sha) is not None,
                    "MORNING_PIPELINE_PUBLIC_SHA_REQUIRED",
                )
                if sha in direct:
                    data = direct[sha]
                else:
                    blob = public / "blobs/sha256" / sha
                    require(
                        blob.is_file() and not any(p.is_symlink() for p in (blob, *blob.parents)),
                        "MORNING_PIPELINE_APPROVED_PUBLIC_BLOB_MISSING",
                    )
                    data = blob.read_bytes()
                require(
                    hashlib.sha256(data).hexdigest() == sha,
                    "MORNING_PIPELINE_PUBLIC_RAW_CHANGED",
                )
                current.put_blob(data)
            morning.prepare_proof_bundle(
                capture_path=collection["capture_path"],
                capture_file_sha=collection["capture_file_sha"],
                cas_root=collection["artifact_root"],
                anchor_path=settings["anchor_path"],
                anchor_file_sha=settings["anchor_file_sha"],
                out=out / "proof",
            )
        manifest = out / "frozen/morning-input.json"
        if not manifest.exists():
            require(
                not (manifest.parent.exists() and any(manifest.parent.iterdir())),
                "MORNING_PIPELINE_T2_INCOMPLETE_FREEZE",
            )
            morning.create_from_config(
                config_path=settings["model_config_path"],
                policy_path=settings["policy_path"],
                day=day,
                proof_bundle_path=proof_path,
                proof_bundle_file_sha=file_sha(proof_path),
                out=manifest.parent,
                clock=clock,
            )
        _now(clock, day, before_nine=True)
        morning.register_native_morning(
            config_path=settings["model_config_path"],
            policy_path=settings["policy_path"],
            manifest_path=manifest,
            manifest_file_sha=file_sha(manifest),
            clock=clock,
        )
        return {
            "manifest_path": str(manifest),
            "file_sha": file_sha(manifest),
            "reused": False,
        }

    def t1(self, settings, day, collection, out, clock):
        from scripts.jrdb_production183 import morning as workout

        from .collector import load_workout_inputs

        config = read(settings["model_config_path"])
        entry_meta = config["entry_receipts"][day.isoformat()]
        entry = read(entry_meta["path"])
        existing = config.get("workout_inputs", {}).get(day.isoformat())
        require(
            file_sha(collection["workout_proof_path"]) == collection["workout_proof_file_sha"],
            "MORNING_PIPELINE_T1_PROOF_CHANGED",
        )
        inputs = load_workout_inputs(collection["workout_proof_path"])
        if existing is not None:
            loaded = workout.load_workout(
                existing,
                entry_receipt=entry,
                expected_entry_receipt_sha=entry_meta["semantic_sha"],
                activation=config,
                clock=clock,
            )
            proof = read(Path(existing["manifest_path"]).parent / loaded["seal"]["proof_path"])
            require(
                all(
                    proof[k + "_member"]["member_sha256"] == inputs[k + "_member"]["member_sha256"]
                    for k in ("kyi", "cha")
                ),
                "MORNING_PIPELINE_T1_REGISTERED_RAW_CONFLICT",
            )
            return {**existing, "reused": True}
        _now(clock, day, before_nine=True)
        manifest = Path(out) / "workout-input.json"
        if not manifest.exists():
            require(
                not (manifest.parent.exists() and any(manifest.parent.iterdir())),
                "MORNING_PIPELINE_T1_INCOMPLETE_FREEZE",
            )
            workout.create_workout(
                entry_receipt=entry,
                expected_entry_receipt_sha=entry_meta["semantic_sha"],
                proof_inputs=inputs,
                activation=config,
                out=out,
                clock=clock,
            )
        _now(clock, day, before_nine=True)
        metadata = workout.register_workout(settings["model_config_path"], manifest, clock=clock)
        return {**metadata, "reused": False}

    def past(self, settings, day, out, clock):
        from scripts.jrdb_production187.past import prepare_day

        return prepare_day(settings, day, out, clock=clock)

    def relative(self, settings, day, out, clock):
        from horseracing_live.source_exclusive180_seal import (
            FAST_FRAME_CODEC,
            fast_seal_runtime,
        )
        from scripts.jrdb_production191 import relative
        from scripts.jrdb_production187 import past

        config = read(settings["model_config_path"])
        entry_meta = config["entry_receipts"][day.isoformat()]
        entry = read(entry_meta["path"])
        history = past._load_native_history(config)
        fast_path = config["history_fast_seal_path"]
        require(
            file_sha(fast_path) == config["history_fast_seal_file_sha"],
            "MORNING_RELATIVE_HISTORY_FAST_SEAL_CHANGED",
        )
        fast = past.sealed(read(fast_path), "seal_sha")
        require(
            fast.get("frame_sha_codec") == FAST_FRAME_CODEC
            and fast.get("frame_sha_runtime") == fast_seal_runtime()
            and fast.get("fast_frame_sha") == history.audit.get("fast_frame_sha")
            and fast.get("raw_rows_sha") == config["history_raw_rows_sha"]
            and fast.get("raw_file_sha") == config["history_raw_file_sha"],
            "MORNING_RELATIVE_HISTORY_FAST_SEAL_INVALID",
        )
        history.audit.update(
            frame_sha_codec=fast["frame_sha_codec"],
            frame_sha_runtime=fast["frame_sha_runtime"],
        )
        existing = config.get("relative_inputs", {}).get(day.isoformat())
        if existing is not None:
            relative.load_relative(existing, history=history, entry_receipt=entry,
                                   activation=config, clock=clock)
            return {"status": "READY_CLR_INPUTS", "metadata": existing, "reused": True,
                    "retryable": False, "requests_sent": 0, "reasons": []}
        _now(clock, day, before_nine=True)
        manifest = Path(out) / "relative-input.json"
        if not manifest.exists():
            relative.create_relative(
                history, entry_receipt=entry,
                expected_entry_receipt_sha=entry_meta["semantic_sha"], activation=config,
                morning_metadata=config["morning_inputs"][day.isoformat()],
                past_metadata=config["past_inputs"][day.isoformat()], out=out, clock=clock,
            )
        metadata = relative.register_relative(settings["model_config_path"], manifest,
                                               history=history, entry_receipt=entry, clock=clock)
        return {"status": "READY_CLR_INPUTS", "metadata": metadata, "reused": False,
                "retryable": False, "requests_sent": 0, "reasons": []}

    def verify(self, settings, day, clock):
        import pandas as pd
        from horseracing_training.source_exclusive180 import production

        from scripts.jrdb_production183 import morning as workout
        from scripts.source_exclusive180 import manual, service

        runtime = service.load_runtime(
            settings["model_config_path"],
            day=day,
            policy=manual.strict_policy(settings["policy_path"])[0],
            clock=clock,
        )
        entry = runtime["entry"]
        active = pd.DataFrame(entry["native_rows"])
        active = active.loc[active.entry_status.eq("started")].copy()
        projection = SimpleNamespace(
            current_rows=active,
            audit={
                "day": day.isoformat(),
                "cutoff": _now(clock, day).isoformat(),
                "entry_receipt_sha": runtime["entry_sha"],
                "entry_raw_sha256": entry["raw_sha256"],
                "history_raw_rows_sha": runtime["config"]["history_raw_rows_sha"],
                "history_fast_frame_sha": runtime["history"].audit.get("fast_frame_sha"),
            },
        )
        extra, reason = production._additions(projection, runtime["additions"], runtime["config"])
        head = "win77"
        if extra is not None and runtime["production"].quality["heads"]["win100"] == "PASS":
            head, reason = "win100", "VERIFIED_T2M1_NO_VERIFIED_T1"
            if runtime["additions"].get("workout") is not None:
                workout.validate_workout(
                    projection, runtime["additions"]["workout"], runtime["config"]
                )
                require(
                    runtime["production"].quality.get("adopted_heads", {}).get("win112") == "PASS",
                    "MORNING_PIPELINE_112_QUALITY_NOT_PASS",
                )
                head, reason = "win112", "VERIFIED_T2M1_T1"
                if runtime["config"].get("jrdb_b50_adoption") is not None:
                    from horseracing_eval.jrdb_production187 import head_quality
                    from scripts.jrdb_production187.past import validate_past

                    try:
                        validate_past(
                            projection, runtime["additions"].get("past"), runtime["config"]
                        )
                    except (ValueError, TypeError, KeyError, AttributeError):
                        reason = "VERIFIED_T2M1_T1_NO_VERIFIED_PAST"
                    else:
                        require(
                            head_quality(runtime["production"].quality, "winB50") == "PASS",
                            "MORNING_B50_QUALITY_NOT_PASS",
                        )
                        head, reason = "winB50", "VERIFIED_T2M1_T1_PAST_B50"
                        if runtime["config"].get("jrdb_clr_adoption") is not None:
                            from horseracing_eval.jrdb_production191 import head_quality as clr_quality
                            from scripts.jrdb_production191.relative import validate_relative

                            try:
                                validate_relative(projection, runtime["additions"].get("relative"), runtime["config"])
                            except (ValueError, TypeError, KeyError, AttributeError):
                                reason = "VERIFIED_B50_NO_VERIFIED_RELATIVE"
                            else:
                                require(clr_quality(runtime["production"].quality, "winCLR") == "PASS",
                                        "MORNING_CLR_QUALITY_NOT_PASS")
                                head, reason = "winCLR", "VERIFIED_FULL_KYI_T2_PAST_CLR"
                                if runtime.get("sk_input_status") == "VERIFIED":
                                    head, reason = "winSK", "VERIFIED_FORMAL_SED_KYI_SK"

        require(
            runtime["production"].quality["heads"]["win77"] == "PASS" or head != "win77",
            "MORNING_PIPELINE_77_QUALITY_NOT_PASS",
        )
        return {
            "status": {
                "winSK": "READY_SK",
                "winCLR": "READY_CLR",
                "winB50": "READY_B50",
                "win112": "READY_112",
                "win100": "READY_100",
                "win77": "READY_77",
            }[head],
            "head": head,
            "eligibility_reason": reason,
            "actual_prediction": False,
            "registered_entries": len(active),
            "race_ids": sorted(active.race_id.unique().tolist()),
            "model_config_file_sha": runtime["config_file_sha"],
        }


def run_morning(settings, day, *, clock=lambda: dt.datetime.now(dt.UTC), backend=None):
    """Run one scheduled attempt; resume only a persisted retryable missing-kind cohort."""
    day = dt.date.fromisoformat(day) if isinstance(day, str) else day
    require(type(day) is dt.date, "MORNING_PIPELINE_DAY_REQUIRED")
    _now(clock, day)
    backend = backend or NativeBackend()
    out = Path(settings["artifact_root"]).absolute() / day.isoformat() / "morning"
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(
        not any(p.is_symlink() for p in (out, *out.parents)),
        "MORNING_PIPELINE_OUTPUT_SYMLINK",
    )
    lock_path = out / "pipeline.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(descriptor)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "MORNING_PIPELINE_LOCK_INVALID",
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {
                "status": "NOT_READY",
                "day": str(day),
                "reasons": ["MORNING_PIPELINE_BUSY"],
                "retryable": True,
            }
        state_path = out / "pipeline-state.json"
        state = (
            read(state_path)
            if state_path.exists()
            else {"day": str(day), "attempts": 0, "steps": {}}
        )
        if state_path.exists():
            require(
                state.get("state_sha")
                == identity({k: v for k, v in state.items() if k != "state_sha"}),
                "MORNING_PIPELINE_STATE_CHANGED",
            )
        require(state.get("day") == str(day), "MORNING_PIPELINE_STATE_DAY_DIFFERS")
        stage = "history"
        reasons = []
        requested_this_attempt = 0
        history_requests_this_attempt = 0
        past_result = {}
        try:
            # After the creation window only re-verify already registered input;
            # an ordinary status/idempotence call must never create a new seal.
            if _now(clock, day).astimezone(JST).time().replace(tzinfo=None) >= dt.time(9):
                stage = "verification"
                state["preflight"] = backend.preflight(settings, day, clock)
                verified = backend.verify(settings, day, clock)
                result = {
                    **verified,
                    "day": str(day),
                    "reasons": [],
                    "retryable": False,
                    "actual_prediction": False,
                    "requests_sent_this_attempt": 0,
                }
                state["result"] = result
                state["updated_at"] = _now(clock, day).isoformat()
                write_state(state_path, state)
                return {**result, "state_path": str(state_path)}
            history = state.get("history", {})
            if history.get("status") not in {"READY", "UNCHANGED"}:
                require(
                    history.get("status") != "NOT_READY" or history.get("retryable") is True,
                    history.get("reason") or "MORNING_PIPELINE_HISTORY_REFUSED",
                )
                require(
                    state.get("failed_history_attempts", 0)
                    < settings.get("max_morning_attempts", 4),
                    "MORNING_PIPELINE_HISTORY_ATTEMPT_BUDGET_EXHAUSTED",
                )
                history = backend.ensure_history(settings, day, out / "history", clock)
                state["history"] = history
                history_requests_this_attempt = history.get("requests_sent", 0)
                if history.get("status") not in {"READY", "UNCHANGED"}:
                    state["failed_history_attempts"] = state.get("failed_history_attempts", 0) + 1
            require(
                history.get("status") in {"READY", "UNCHANGED"},
                history.get("reason") or "MORNING_PIPELINE_HISTORY_NOT_READY",
            )
            stage = "preflight"
            state["preflight"] = backend.preflight(settings, day, clock)
            collection = None
            prior_path = state.get("collection_path")
            if prior_path is None and state["attempts"]:
                pending = Path(state.get("pending_collection_out", "")) / "capture-result.json"
                require(pending.is_file(), "MORNING_PIPELINE_COLLECTION_UNCONFIRMED")
                prior_path = str(pending)
                state["collection_path"] = prior_path
                state["collection_file_sha"] = file_sha(pending)
            if prior_path is not None:
                require(
                    file_sha(prior_path) == state["collection_file_sha"],
                    "MORNING_PIPELINE_COLLECTION_CHANGED",
                )
                collection = read(prior_path)
            request_more = (
                collection is None
                or collection.get("status") == "PARTIAL"
                and bool(collection.get("retryable_missing"))
            )
            if request_more and collection is not None:
                if state["attempts"] >= settings.get("max_morning_attempts", 4):
                    request_more = False
                    reasons.append("MORNING_PIPELINE_ATTEMPT_BUDGET_EXHAUSTED")
                elif _now(clock, day).astimezone(JST).time().replace(
                    tzinfo=None
                ) > dt.time.fromisoformat(settings.get("request_cutoff", "08:55")):
                    request_more = False
                    reasons.append("MORNING_PIPELINE_REQUEST_CUTOFF")
            if request_more:
                stage = "collection"
                _now(clock, day, before_nine=True, requests=True, settings=settings)
                require(
                    state["attempts"] < settings.get("max_morning_attempts", 4),
                    "MORNING_PIPELINE_ATTEMPT_BUDGET_EXHAUSTED",
                )
                state["attempts"] += 1
                target = out / (
                    "collector"
                    if state["attempts"] == 1
                    else f"collector-resume-{state['attempts']:04d}"
                )
                # A prior in-flight request without a result is deliberately not repeated.
                require(not target.exists(), "MORNING_PIPELINE_COLLECTION_UNCONFIRMED")
                state["pending_collection_out"] = str(target)
                write_state(state_path, state)
                collection, path = backend.collect(settings, day, target, prior_path, clock)
                requested_this_attempt = collection.get("requests_sent", 0)
                state["collection_path"] = str(path)
                state["collection_file_sha"] = file_sha(path)
                collection = read(path)  # Never retain secret raw bytes in the mutable state.
                write_state(state_path, state)
            require(collection is not None, "MORNING_PIPELINE_COLLECTION_REQUIRED")
            if not collection.get("entry_manifest_path"):
                require(
                    False,
                    collection.get("reason") or "MORNING_PIPELINE_ENTRY_RAW_INCOMPLETE",
                )
            for name, enabled, target in (
                ("entries", True, out / "entries"),
                ("t2", bool(collection.get("capture_path")), out / "t2"),
                ("t1", bool(collection.get("workout_proof_path")), out / "workout"),
            ):
                if not enabled:
                    continue
                stage = name
                _now(clock, day, before_nine=True)
                try:
                    state["steps"][name] = getattr(backend, name)(
                        settings, day, collection, target, clock
                    )
                    state["entry_manifest_path"] = collection["entry_manifest_path"]
                    write_state(state_path, state)
                except Exception as error:
                    if name == "entries":
                        raise
                    reasons.append(_reason(error, f"MORNING_PIPELINE_{name.upper()}_NOT_READY"))
            if (
                settings.get("b50_enabled")
                and not collection.get("terminal_refusal", False)
                and {"t2", "t1"} <= set(state["steps"])
            ):
                stage = "past"
                try:
                    if state.get("past", {}).get("terminal_refusal"):
                        past_result = {**state["past"], "requests_sent": 0}
                    else:
                        past_result = backend.past(settings, day, out / "past", clock)
                except Exception:
                    past_result = {
                        "status": "NOT_READY",
                        "reasons": ["MORNING_PAST_INPUTS_FAILED"],
                        "retryable": False,
                        "terminal_refusal": True,
                        "requests_sent": 0,
                    }
                state["past"] = past_result
                reasons.extend(
                    r if CODE.fullmatch(str(r)) else "MORNING_PAST_INPUTS_UNAVAILABLE"
                    for r in past_result.get("reasons", [])
                )
                write_state(state_path, state)
            if settings.get("clr_enabled") and past_result.get("status") == "READY_B50_INPUTS":
                stage = "relative"
                try:
                    relative_result = backend.relative(
                        settings, day, ROOT / "artifacts/source-adoption191/relative" / day.isoformat(), clock
                    )
                except Exception as error:
                    relative_result = {"status": "NOT_READY", "retryable": False, "requests_sent": 0,
                                       "reasons": [_reason(error, "MORNING_RELATIVE_INPUTS_UNAVAILABLE")]}
                state["relative"] = relative_result
                reasons.extend(relative_result.get("reasons", []))
                write_state(state_path, state)
            stage = "verification"
            verified = backend.verify(settings, day, clock)
            result = {
                **verified,
                "day": str(day),
                "reasons": reasons,
                "retryable": (
                    bool(collection.get("retryable_missing"))
                    and state["attempts"] < settings.get("max_morning_attempts", 4)
                    or bool(past_result.get("retryable"))
                )
                and not collection.get("terminal_refusal", False)
                and not past_result.get("terminal_refusal", False)
                and _now(clock, day).astimezone(JST).time().replace(tzinfo=None)
                <= dt.time.fromisoformat(settings.get("request_cutoff", "08:55")),
                "terminal_refusal": bool(
                    collection.get("terminal_refusal", False)
                    or past_result.get("terminal_refusal", False)
                ),
                "collection_path": state["collection_path"],
                "actual_prediction": False,
                "requests_sent_this_attempt": requested_this_attempt
                + history_requests_this_attempt
                + past_result.get("requests_sent", 0),
                "jrdb_requests_sent_this_attempt": requested_this_attempt
                + past_result.get("requests_sent", 0),
                "past_requests_sent_this_attempt": past_result.get("requests_sent", 0),
                "history_requests_sent_this_attempt": history_requests_this_attempt,
            }
            if collection.get("reason"):
                result["reasons"].append(
                    collection["reason"]
                    if CODE.fullmatch(collection["reason"])
                    else "MORNING_SUPPLIER_INPUT_INCOMPLETE"
                )
        except Exception as error:
            code = _reason(error, f"MORNING_PIPELINE_{stage.upper()}_FAILED")
            result = {
                "status": "NOT_READY",
                "day": str(day),
                "failed_stage": stage,
                "reasons": [*reasons, code],
                "retryable": (
                    code == "MORNING_PIPELINE_ENTRY_SAFE_FAILURE"
                    or stage == "history"
                    and bool(state.get("history", {}).get("retryable"))
                    and state.get("failed_history_attempts", 0)
                    < settings.get("max_morning_attempts", 4)
                    and _now(clock, day).astimezone(JST).time().replace(tzinfo=None)
                    <= dt.time.fromisoformat(settings.get("request_cutoff", "08:55"))
                ),
                "actual_prediction": False,
                "terminal_refusal": stage == "history"
                and state.get("history", {}).get("status") == "NOT_READY"
                and not state.get("history", {}).get("retryable", False),
                "requests_sent_this_attempt": requested_this_attempt
                + history_requests_this_attempt
                + past_result.get("requests_sent", 0),
                "jrdb_requests_sent_this_attempt": requested_this_attempt
                + past_result.get("requests_sent", 0),
                "past_requests_sent_this_attempt": past_result.get("requests_sent", 0),
                "history_requests_sent_this_attempt": history_requests_this_attempt,
            }
        state["result"] = result
        state["updated_at"] = _now(clock, day).isoformat()
        write_state(state_path, state)
        number = len(list(out.glob("attempt-result-*.json"))) + 1
        result_path = out / f"attempt-result-{number:04d}.json"
        atomic_json(result_path, result)
        return {
            **result,
            "state_path": str(state_path),
            "result_path": str(result_path),
        }
    finally:
        os.close(descriptor)
