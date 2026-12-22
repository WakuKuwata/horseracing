"""Actual-time input sealing and passive qualification; never manufactures a V5 quote."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import time

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from horseracing_live.jrdb_feature_shadow179 import (
    evaluate_shadow_quote,
    load_quote_snapshots,
)
from horseracing_live.jrdb_shadow_identity179 import (
    apply_identity_bridge,
    build_identity_bridge,
    decode_selected_kyi,
)
from horseracing_live.jrdb_shadow_index179 import (
    authorize_cyb_batch,
    strict_morning_seal,
)
from horseracing_live.near_post import frame_sha256
from horseracing_training.jrdb_feature_cycle179.availability import morning_cutoff
from horseracing_training.jrdb_feature_cycle179.datasets import build_baseline_rows
from horseracing_training.jrdb_feature_cycle179.features import (
    load_morning_freeze,
    make_morning_freeze,
    save_morning_freeze,
)
from horseracing_training.jrdb_feature_cycle179.records import (
    aware_utc,
    canonical_frame_sha,
    identity_sha,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from .common import ART, ROOT, read, require, sha
from .provision import observer_engine
from .runtime import (
    DEFAULT_RUNTIME,
    GROUPS,
    baseline_parity,
    load_predictors,
    verify_runtime,
)

JST = dt.timezone(dt.timedelta(hours=9))


def same_day_before_cutoff(day, at):
    day, at = pd.Timestamp(day).date(), aware_utc(at)
    require(
        at.astimezone(JST).date() == day and at <= morning_cutoff(day),
        "NOT_CURRENT_MORNING_BEFORE_0900",
    )
    return day, at


def _readonly_session(engine):
    session = Session(engine, autoflush=False)
    connection = session.connection()
    if connection.dialect.name == "postgresql":
        connection.execute(
            text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        )
    elif connection.dialect.name == "sqlite":
        connection.exec_driver_sql("PRAGMA query_only=ON")
    else:
        session.close()
        raise ValueError("UNSUPPORTED_READ_ONLY_DATABASE")
    return session


def _members(capture, day):
    require(
        capture.get("status") == "COMPLETE" and not capture["errors"],
        "CAPTURE_NOT_COMPLETE",
    )
    members = {}
    archives = {x["receipt_id"]: x for x in capture["archive_receipts"]}
    for member in capture["member_receipts"]:
        kind = member["kind"]
        require(
            kind in {"KYI", "CYB"}
            and kind not in members
            and member["filename_date"] == str(day),
            "AMBIGUOUS_CAPTURE_MEMBERS",
        )
        members[kind] = member
    require(set(members) == {"KYI", "CYB"}, "DAILY_KYI_AND_CYB_REQUIRED")
    return members, archives


def _kyi_source(store, member):
    return decode_selected_kyi(
        store.get_blob(member["member_sha256"]),
        member,
        selected_member_sha=member["member_sha256"],
        expected_receipt_sha=identity_sha(member),
    )


def _regular_input(path, root):
    original = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (original, *original.parents)),
        "INPUT_SYMLINK_REFUSED",
    )
    resolved = original.resolve(strict=True)
    require(
        resolved.is_file() and resolved.is_relative_to(root.resolve()),
        "INPUT_OUTSIDE_ARTIFACT_ROOT",
    )
    return resolved


def freeze_day(
    day,
    *,
    morning_path,
    capture_path,
    decode_path,
    runtime_path=DEFAULT_RUNTIME,
    engine=None,
    store=None,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    day, started = same_day_before_cutoff(day, clock())
    runtime = verify_runtime(runtime_path)
    require(day.year == runtime["year"], "NO_EXACT_YEAR_MODEL")
    store = store or ArtifactStore(ART, owner_root=ROOT)
    prefix = (
        f"forward-inputs/{runtime['operational_registration_sha']}/{day.isoformat()}"
    )
    require(
        not store.path(prefix + "/qualified-input.json").exists(), "DAY_ALREADY_SEALED"
    )
    morning_path = _regular_input(morning_path, ROOT / "artifacts/near_post")
    capture_path = _regular_input(capture_path, ART)
    decode_path = _regular_input(decode_path, ART)
    raw_base = morning_path.read_bytes()
    base = pd.read_parquet(morning_path)
    require(
        len(base) > 0 and pd.to_datetime(base.race_date).dt.date.eq(day).all(),
        "MORNING_DATE_OR_FIELD_INVALID",
    )
    require(
        not base.duplicated(["race_id", "horse_id"]).any()
        and not base.duplicated(["race_id", "horse_number"]).any(),
        "MORNING_FIELD_AMBIGUOUS",
    )
    base_sha = frame_sha256(base)
    require(
        morning_path.name == f"features-{base_sha[:12]}.parquet",
        "MORNING_FEATURES_HASH_CHANGED",
    )
    observed_base_at = aware_utc(clock())
    same_day_before_cutoff(day, observed_base_at)
    parity = baseline_parity(base, build_baseline_rows(base, mode="point_in_time"))
    capture, decoded = read(capture_path), read(decode_path)
    require(
        capture.get("runtime_registration_sha")
        == runtime["operational_registration_sha"],
        "CAPTURE_RUNTIME_IDENTITY_DIFFERS",
    )
    require(
        capture.get("runtime_file_sha") == sha(runtime_path),
        "CAPTURE_RUNTIME_FILE_CHANGED",
    )
    require(
        decoded["status"] == "COMPLETE"
        and not decoded["rejected"]
        and not decoded["join_unresolved"],
        "DECODE_NOT_COMPLETE",
    )
    members, archives = _members(capture, day)
    source = _kyi_source(store, members["KYI"])
    observations = store.read_parquet(decoded["observations_path"])
    require(
        canonical_frame_sha(observations) == decoded["rows_sha"],
        "BOUND_OBSERVATIONS_CHANGED",
    )
    require(set(observations.kind) <= {"KYI", "CYB"}, "UNREGISTERED_SOURCE_KIND")
    model_keys = set(zip(base.race_id.astype(str), base.horse_number.astype(int)))
    observations = observations.loc[
        [
            key in model_keys
            for key in zip(
                observations.race_id.astype(str), observations.horse_number.astype(int)
            )
        ]
    ].copy()
    require(
        not observations.duplicated(["race_id", "horse_number", "kind"]).any(),
        "AMBIGUOUS_SOURCE_EDITION",
    )
    require(
        observations.evidence_class.eq("ORIGINAL_OBSERVED").all(),
        "ORIGINAL_DAILY_OBSERVATIONS_REQUIRED",
    )
    require(
        pd.to_datetime(observations.ready_at, utc=True).le(morning_cutoff(day)).all(),
        "SOURCE_DECODE_COMPLETED_AFTER_0900",
    )
    anchor = runtime["index_proof_anchor"]
    component, revision, review = [
        read(anchor[name])
        for name in ("component_path", "revision_path", "review_path")
    ]
    blobs = {}
    for audit in (component, revision):
        for reference in audit["sources"]:
            blobs[reference["blob_sha"]] = store.get_blob(reference["blob_sha"])
    for path in (
        anchor["component_path"],
        anchor["revision_path"],
        anchor["review_path"],
    ):
        blobs[sha(path)] = Path(path).read_bytes()
    for kind in ("CYB", "KYI"):
        member = members[kind]
        archive = archives[member["parent_archive_receipt_id"]]
        for digest in (member["member_sha256"], archive["archive_sha256"]):
            blobs[digest] = store.get_blob(digest)
    authorized_at = aware_utc(clock())
    decisions = authorize_cyb_batch(
        observations.loc[observations.kind.eq("CYB")].to_dict("records"),
        day=day,
        cyb_member=members["CYB"],
        cyb_archive=archives[members["CYB"]["parent_archive_receipt_id"]],
        kyi_member=members["KYI"],
        kyi_archive=archives[members["KYI"]["parent_archive_receipt_id"]],
        component_audit=component,
        revision_audit=revision,
        independent_review=review,
        trusted_review_sha=anchor["trusted_review_sha"],
        blobs=blobs,
        authorized_at=authorized_at,
    )
    require(
        decisions and all(d.status == "AUTHORIZED" for d in decisions),
        "T2_INDEX_PROOF_NOT_AUTHORIZED",
    )
    authorized = pd.concat(
        [
            observations.loc[observations.kind.eq("KYI")],
            pd.DataFrame([d.observation for d in decisions]),
        ],
        ignore_index=True,
    )
    engine = engine or observer_engine()
    bridged, bridge_refs = [], {}
    with _readonly_session(engine) as session:
        for race_id in sorted(base.race_id.astype(str).unique()):
            bridge = build_identity_bridge(
                session, source=source, morning_rows=base, race_id=race_id, clock=clock
            )
            checked = aware_utc(bridge["checked_at"])
            same_day_before_cutoff(day, checked)
            relative = f"{prefix}/identity/{race_id}.json"
            store.write_json(relative, bridge)
            bridge_refs[race_id] = {
                "path": relative,
                "file_sha": sha(store.path(relative)),
                "bridge_sha": bridge["bridge_sha"],
            }
            mine = authorized.loc[authorized.race_id.astype(str).eq(race_id)]
            bridged.append(
                apply_identity_bridge(
                    mine, bridge, expected_bridge_sha=bridge["bridge_sha"]
                )
            )
        session.rollback()
    linked = pd.concat(bridged, ignore_index=True)
    core = make_morning_freeze(
        base,
        linked,
        day=day,
        groups=GROUPS,
        mode="point_in_time",
        started_at=started,
        completed_at=clock(),
    )
    require(
        core.eligible and core.audit.get("unproven_indices", 0) == 0,
        "CORE_MORNING_NOT_ELIGIBLE",
    )
    require(
        core.schema_sha == runtime["schema_sha"]
        and core.builder_sha == runtime["builder_sha"],
        "MORNING_CONTRACT_CHANGED",
    )
    core_path = save_morning_freeze(core, store)
    store.write_bytes(f"{prefix}/base.parquet", raw_base)
    store.write_parquet(f"{prefix}/observations.parquet", linked)
    store.write_json(f"{prefix}/baseline-parity.json", parity)
    proof_path = f"{prefix}/index-authorizations.json"
    store.write_json(proof_path, list(decisions))
    completed = aware_utc(clock())
    strict = strict_morning_seal(
        day=day,
        started_at=started,
        completed_at=completed,
        frame_sha=canonical_frame_sha(core.frame),
        trusted_review_sha=anchor["trusted_review_sha"],
        authorization_decisions=decisions,
    )
    require(strict.status == "SEALED", strict.reason)
    strict_path = f"{prefix}/strict-index-seal.json"
    store.write_json(strict_path, strict.manifest)
    # Witness after fsync of all input artifacts: the witness is not a new feature value.
    verify_runtime(runtime_path)
    durable_at = aware_utc(clock())
    same_day_before_cutoff(day, durable_at)
    envelope = {
        "kind": "JRDB179_QUALIFIED_INPUT_V1",
        "status": "SEALED_ORIGINAL_INPUT",
        "day": day.isoformat(),
        "operational_registration_sha": runtime["operational_registration_sha"],
        "observed_base_at": observed_base_at,
        "input_artifacts_durable_at": durable_at,
        "cutoff_at": morning_cutoff(day),
        "base_path": f"{prefix}/base.parquet",
        "base_file_sha": sha(store.path(f"{prefix}/base.parquet")),
        "base_features_sha": base_sha,
        "core_freeze_path": core_path,
        "core_freeze_file_sha": sha(store.path(core_path)),
        "strict_seal_path": strict_path,
        "strict_seal_file_sha": sha(store.path(strict_path)),
        "index_authorizations_path": proof_path,
        "index_authorizations_file_sha": sha(store.path(proof_path)),
        "identity_bridges": bridge_refs,
        "selected_kyi_member": members["KYI"],
        "capture_path": str(capture_path),
        "capture_file_sha": sha(capture_path),
        "decode_path": str(decode_path),
        "decode_file_sha": sha(decode_path),
        "source_indices_authorized": len(decisions),
        "model_field_rows": len(base),
        "new_fits": 0,
        "may_start_horizon": False,
        "formal_display_eligibility": False,
    }
    envelope["input_seal_sha"] = identity_sha(envelope)
    path = store.write_json(f"{prefix}/qualified-input.json", envelope)
    # Observe the clock after the input manifest itself is durable. A late write
    # remains an unusable partial preparation without this completion witness.
    finished_at = aware_utc(clock())
    same_day_before_cutoff(day, finished_at)
    store.write_json(
        f"{prefix}/completion-witness.json",
        {
            "input_seal_sha": envelope["input_seal_sha"],
            "input_manifest_file_sha": sha(path),
            "input_manifest_durable_at": finished_at,
            "operational_registration_sha": runtime["operational_registration_sha"],
        },
    )
    return {
        "status": "SEALED_ORIGINAL_INPUT",
        "input_manifest": str(path),
        "model_field_rows": len(base),
        "new_fits": 0,
    }


def load_qualified_input(path, runtime, store):
    manifest = read(path)
    witness = store.read_json(Path(path).parent / "completion-witness.json")
    require(
        witness["input_manifest_file_sha"] == sha(path)
        and witness["input_seal_sha"] == manifest["input_seal_sha"]
        and witness["operational_registration_sha"]
        == runtime["operational_registration_sha"],
        "INPUT_COMPLETION_WITNESS_CHANGED",
    )
    require(
        manifest["input_seal_sha"]
        == identity_sha({k: v for k, v in manifest.items() if k != "input_seal_sha"}),
        "INPUT_SEAL_CHANGED",
    )
    require(
        manifest["status"] == "SEALED_ORIGINAL_INPUT"
        and manifest["operational_registration_sha"]
        == runtime["operational_registration_sha"],
        "INPUT_RUNTIME_MISMATCH",
    )
    for name in ("base", "core_freeze", "strict_seal", "index_authorizations"):
        require(
            sha(store.path(manifest[name + "_path"])) == manifest[name + "_file_sha"],
            "SEALED_INPUT_BYTES_CHANGED",
        )
    for name in ("capture", "decode"):
        require(
            sha(manifest[name + "_path"]) == manifest[name + "_file_sha"],
            "INPUT_SOURCE_RECEIPT_CHANGED",
        )
    for ref in manifest["identity_bridges"].values():
        require(
            sha(store.path(ref["path"])) == ref["file_sha"], "IDENTITY_BRIDGE_CHANGED"
        )
    cutoff = morning_cutoff(manifest["day"])
    require(
        aware_utc(manifest["observed_base_at"])
        <= aware_utc(manifest["input_artifacts_durable_at"])
        <= aware_utc(witness["input_manifest_durable_at"])
        <= cutoff,
        "SEALED_INPUT_LATE",
    )
    strict = store.read_json(manifest["strict_seal_path"])
    require(
        strict["seal_sha"]
        == identity_sha({k: v for k, v in strict.items() if k != "seal_sha"})
        and aware_utc(strict["completed_at"]) <= cutoff,
        "STRICT_SEAL_CHANGED_OR_LATE",
    )
    base = store.read_parquet(manifest["base_path"])
    require(
        frame_sha256(base) == manifest["base_features_sha"],
        "SEALED_BASE_FEATURES_CHANGED",
    )
    addition = load_morning_freeze(store, manifest["core_freeze_path"])
    require(
        addition.completed_at <= cutoff
        and addition.schema_sha == runtime["schema_sha"]
        and addition.day.isoformat() == manifest["day"]
        and addition.builder_sha == runtime["builder_sha"],
        "CORE_FREEZE_CHANGED_OR_LATE",
    )
    proofs = store.read_json(manifest["index_authorizations_path"])
    require(
        proofs
        and strict["trusted_review_sha"]
        == runtime["index_proof_anchor"]["trusted_review_sha"]
        and strict["day"] == manifest["day"]
        and strict["frame_sha"] == canonical_frame_sha(addition.frame),
        "STRICT_SEAL_SCOPE_CHANGED",
    )
    for proof in proofs:
        require(
            proof["status"] == "AUTHORIZED"
            and proof["trusted_review_sha"] == strict["trusted_review_sha"]
            and aware_utc(proof["source_ready_at"]) <= aware_utc(strict["completed_at"])
            and proof["proof_binding_sha"]
            == identity_sha(
                {
                    "observation": proof["observation"],
                    "independent_review_sha": proof["trusted_review_sha"],
                    "authorized_at": aware_utc(proof["source_ready_at"]),
                }
            ),
            "INDEX_AUTHORIZATION_CHANGED",
        )
    require(
        sorted(p["proof_binding_sha"] for p in proofs) == strict["authorization_shas"],
        "INDEX_AUTHORIZATION_SET_CHANGED",
    )
    return manifest, base, addition


def qualify_day(
    day,
    *,
    input_manifest=None,
    runtime_path=DEFAULT_RUNTIME,
    output=None,
    engine=None,
    store=None,
    clock=lambda: dt.datetime.now(dt.UTC),
    quote_batch=None,
    predictors=None,
):
    runtime = verify_runtime(runtime_path)
    day = pd.Timestamp(day).date()
    require(day.year == runtime["year"], "NO_EXACT_YEAR_MODEL")
    store = store or ArtifactStore(ART, owner_root=ROOT)
    engine = engine or observer_engine()
    quotes = load_quote_snapshots(engine, day) if quote_batch is None else quote_batch
    v5_quotes = [q for q in quotes if q["ensemble_version"] == runtime["v5_version"]]
    result = {
        "kind": "JRDB179_INPUT_QUALIFICATION_V1",
        "day": day.isoformat(),
        "checked_at": aware_utc(clock()),
        "operational_registration_sha": runtime["operational_registration_sha"],
        "quotes": len(quotes),
        "v5_quotes": len(v5_quotes),
        "records": [],
        "new_fits": 0,
        "database_writes": 0,
        "formal_display_eligibility": False,
        "horizon_started": False,
    }
    missing = []
    if input_manifest is None or not Path(input_manifest).is_file():
        missing.append("NO_ORIGINAL_0900_INPUT_SEAL")
    if not v5_quotes:
        missing.append("NO_SAVED_V5_DECISION_QUOTE")
    if missing:
        result.update(
            status="WAITING_ORIGINAL_INPUT", reasons=missing, eligible_records=0
        )
    else:
        manifest, base, addition = load_qualified_input(input_manifest, runtime, store)
        require(manifest["day"] == day.isoformat(), "INPUT_DAY_MISMATCH")
        result.update(
            input_manifest=str(Path(input_manifest).resolve()),
            input_manifest_file_sha=sha(input_manifest),
            input_seal_sha=manifest["input_seal_sha"],
            completion_witness_file_sha=sha(
                Path(input_manifest).parent / "completion-witness.json"
            ),
        )
        source = _kyi_source(store, manifest["selected_kyi_member"])
        predictors = predictors or load_predictors(runtime)
        candidate = {
            "candidate_id": runtime["operational_registration_sha"][:24],
            "baseline_feature_contract_sha": runtime["baseline_feature_contract_sha"],
            "schema_sha": runtime["schema_sha"],
            "builder_sha": runtime["builder_sha"],
            "baseline_version": runtime["v5_version"],
            "formal_display_eligibility": False,
            "model_hashes": runtime["model_files"],
        }
        for quote in v5_quotes:
            manifest_path = str(
                Path(runtime["v5_dir"]) / f"ensemble_{runtime['year']}.json"
            )
            if (
                quote.get("ensemble_manifest_sha256")
                != runtime["model_files"][manifest_path]
            ):
                result["records"].append(
                    {
                        "decision_quote_id": quote["decision_quote_id"],
                        "race_id": quote["race_id"],
                        "eligible": False,
                        "status": "REFUSED",
                        "reason": "V5_MANIFEST_IDENTITY_DIFFERS",
                        "qualification_only": True,
                        "horizon_started": False,
                        "formal_display_eligibility": False,
                    }
                )
                continue
            reference = manifest["identity_bridges"].get(str(quote["race_id"]))
            require(reference is not None, "QUOTE_NOT_IN_SEALED_FIELD")
            sealed_bridge = store.read_json(reference["path"])
            with _readonly_session(engine) as session:
                current_bridge = build_identity_bridge(
                    session,
                    source=source,
                    morning_rows=base,
                    race_id=quote["race_id"],
                    quote=quote,
                    clock=clock,
                )
                require(
                    current_bridge["rows"] == sealed_bridge["rows"]
                    and current_bridge["database_snapshot_sha"]
                    == sealed_bridge["database_snapshot_sha"],
                    "IDENTITY_CHANGED_SINCE_MORNING",
                )
                session.rollback()
            record = evaluate_shadow_quote(
                quote=quote,
                base_rows=base,
                addition=addition,
                candidate=candidate,
                baseline_feature_contract_sha=runtime["baseline_feature_contract_sha"],
                predict_v5=predictors["v5"],
                predict_b179=predictors["b179"],
                predict_candidate=predictors["candidate"],
                clock=clock,
            )
            record.update(
                qualification_only=True,
                input_seal_sha=manifest["input_seal_sha"],
                live_identity_bridge_sha=current_bridge["bridge_sha"],
                horizon_started=False,
            )
            result["records"].append(record)
        passed = [r for r in result["records"] if r["eligible"]]
        result.update(
            status="READY_FOR_FORWARD_REGISTRATION"
            if passed
            else "INPUT_QUALIFICATION_REFUSED",
            eligible_records=len(passed),
            actual_saved_v5_parity_verified=bool(passed),
        )
    verify_runtime(runtime_path)
    output = output or store.path(
        f"forward-qualification/{runtime['operational_registration_sha']}/{day}/{identity_sha(result)}.json"
    )
    store.write_json(output, result)
    return result


def watch_day(
    day,
    *,
    input_manifest,
    runtime_path=DEFAULT_RUNTIME,
    engine=None,
    store=None,
    clock=lambda: dt.datetime.now(dt.UTC),
    sleep=time.sleep,
    poll_seconds=1,
):
    """Manually watch one current day until the first valid operational qualification.

    This starts no performance horizon and never reads labels. Every quote is
    attempted once; a restart reuses its durable receipt instead of predicting again.
    """
    runtime = verify_runtime(runtime_path)
    day = pd.Timestamp(day).date()
    require(
        aware_utc(clock()).astimezone(JST).date() == day,
        "WATCH_MUST_START_ON_TARGET_DAY",
    )
    require(0 < poll_seconds <= 10, "QUALIFICATION_POLL_INTERVAL_INVALID")
    store = store or ArtifactStore(ART, owner_root=ROOT)
    load_qualified_input(input_manifest, runtime, store)
    engine = engine or observer_engine()
    prefix = (
        f"forward-qualification-watch/{runtime['operational_registration_sha']}/{day}"
    )
    prior = [store.read_json(p) for p in store.path(prefix).glob("quote-*.json")]
    for receipt in prior:
        require(
            sha(store.path(receipt["result_path"])) == receipt["result_file_sha"],
            "QUALIFICATION_RECEIPT_CHANGED",
        )
    if any(x["status"] == "READY_FOR_FORWARD_REGISTRATION" for x in prior):
        return {
            "status": "READY_FOR_FORWARD_REGISTRATION",
            "reused_completed_qualification": True,
            "horizon_started": False,
        }
    seen = {x["decision_quote_id"] for x in prior}
    predictors = load_predictors(runtime)
    end = dt.datetime.combine(day, dt.time(19), JST).astimezone(dt.UTC)
    while aware_utc(clock()) < end:
        for quote in load_quote_snapshots(engine, day):
            key = str(quote["decision_quote_id"])
            if key in seen:
                continue
            result_path = f"{prefix}/result-{key}.json"
            result = qualify_day(
                day,
                input_manifest=input_manifest,
                runtime_path=runtime_path,
                output=store.path(result_path),
                engine=engine,
                store=store,
                clock=clock,
                quote_batch=[quote],
                predictors=predictors,
            )
            store.write_json(
                f"{prefix}/quote-{key}.json",
                {
                    "decision_quote_id": key,
                    "status": result["status"],
                    "result_path": result_path,
                    "result_file_sha": sha(store.path(result_path)),
                    "recorded_at": aware_utc(clock()),
                    "horizon_started": False,
                    "formal_display_eligibility": False,
                },
            )
            seen.add(key)
            if result["status"] == "READY_FOR_FORWARD_REGISTRATION":
                return {
                    "status": result["status"],
                    "output": str(store.path(result_path)),
                    "horizon_started": False,
                }
        sleep(poll_seconds)
    return {
        "status": "WAITING_ORIGINAL_INPUT",
        "reason": "NO_VALID_QUALIFICATION_BY_DAY_END",
        "quotes_seen": len(seen),
        "horizon_started": False,
    }
