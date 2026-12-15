"""One original five-file daily capture, shared by entries, T2/M1 and T1.

Only the caller constructs the credentialled/shared-gate fetcher. This collector
never retries, changes a URL, reads a database or imports historical data.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

from horseracing_scrape.fetch import FetchRefused
from horseracing_scrape.jrdb.archive import extract
from horseracing_scrape.jrdb.errors import JrdbNotFound
from horseracing_scrape.jrdb.fetch import JrdbFetcher, source_url_sha256, url_single
from horseracing_scrape.jrdb.files import parse_file_name
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.layouts import research_layout_sha
from horseracing_scrape.jrdb.research179.receipts import (
    digest as receipt_digest,
)
from horseracing_scrape.jrdb.research179.receipts import (
    make_archive_receipt,
    make_member_receipt,
)
from horseracing_training.jrdb_feature_cycle179.availability import morning_cutoff
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from scripts.source_exclusive180.entries import _prepare, decode_native_entries
from scripts.source_exclusive180.entries_collect import _policy

JST = dt.timezone(dt.timedelta(hours=9))
REQUEST_KINDS = ("BAC", "KYI", "UKC", "CYB", "CHA")
ENTRY_KINDS = REQUEST_KINDS[:3]
RESEARCH_KINDS = {"KYI", "CYB", "CHA"}
MAX_GETS = len(REQUEST_KINDS)
SHA = re.compile(r"[a-f0-9]{64}")


class CollectionNotReady(ValueError):
    """Fixed first-party reason codes only."""


def require(value, reason):
    if not value:
        raise CollectionNotReady(reason)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _now(day, clock):
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None and now.utcoffset() is not None,
        "MORNING_AWARE_CLOCK_REQUIRED",
    )
    require(now.astimezone(JST).date() == day, "MORNING_ACTUAL_DAY_REQUIRED")
    require(now <= morning_cutoff(day), "MORNING_CAPTURE_AFTER_0900")
    return now


def _guard(day, policy_path, expected, fetcher, clock):
    now = _now(day, clock)
    policy = _policy(policy_path, expected, day, now)
    require(
        math.isfinite(fetcher.min_interval_s)
        and fetcher.min_interval_s >= policy["jrdb_interval_seconds"],
        "MORNING_SHARED_INTERVAL_TOO_SHORT",
    )
    return now


def _unpack(raw, name, kind, day):
    require(name == f"{kind}{day:%y%m%d}.zip", "MORNING_ARCHIVE_NAME_DIFFERS")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as packed:
            names = packed.namelist()
            require(
                len(names) == len(set(names))
                and all("/" not in n and "\\" not in n for n in names),
                "MORNING_ARCHIVE_BASENAMES_REQUIRED",
            )
            text_names = [n for n in names if n.lower().endswith(".txt")]
            require(len(text_names) == 1, "MORNING_EXACTLY_ONE_TEXT_MEMBER_REQUIRED")
        parts = extract(raw, name)
        members = [(n, b) for n, b in parts if n.lower().endswith(".txt")]
        require(len(members) == 1, "MORNING_EXACTLY_ONE_TEXT_MEMBER_REQUIRED")
        member_name, content = members[0]
        require(
            member_name.lower() == f"{kind}{day:%y%m%d}.txt".lower(),
            "MORNING_MEMBER_NAME_DIFFERS",
        )
        parsed_kind, _, parsed_day, _ = parse_file_name(member_name, reference=day)
        require(parsed_kind == kind and parsed_day == day, "MORNING_MEMBER_TARGET_DIFFERS")
        if kind in RESEARCH_KINDS:
            decoded = decode_research_bytes(content, kind, data_date=day)
            require(not decoded.rejected_rows, "MORNING_MEMBER_ROWS_REJECTED")
        return member_name, content
    except CollectionNotReady:
        raise
    except Exception:
        raise CollectionNotReady("MORNING_ARCHIVE_OR_MEMBER_INVALID") from None


def _entry_manifest(day, store, selected, archives, policy_sha):
    files = {k: selected[k] for k in ENTRY_KINDS}
    bundle = decode_native_entries(
        files={k: v["path"] for k, v in files.items()},
        approved_shas={k: v["sha256"] for k, v in files.items()},
        day=day,
    )
    programs = _prepare(bundle, day)
    value = {
        "kind": "SOURCE_EXCLUSIVE180_RAW_ENTRY_MANIFEST_V1",
        "status": "RAW_APPROVED",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "decode_profile": "jrdb_canonical",
        "observed_at": max(
            dt.datetime.fromisoformat(v["observed_at"]) for v in files.values()
        ).isoformat(),
        "source_policy_sha256": policy_sha,
        "files": files,
        "races": len(programs),
        "entries": sum(len(es) for _, es in programs.values()),
        "archives": {k: archives[k] for k in ENTRY_KINDS},
        "unselected_members": [],
        "requests_sent": 3,
        "maximum_gets": 3,
        "request_order": list(ENTRY_KINDS),
        "shared_daily_capture": "NATIVE_MORNING184_FIVE_GETS",
        "retry_allowed": False,
        "fallback_allowed": False,
        "business_rows_written": 0,
        "legacy_mapping_reads": 0,
        "new_fits": 0,
    }
    value["manifest_sha"] = identity_sha(value)
    return store.write_json("entry-manifest.json", value)


def _capture_pair(store, members, archives):
    return store.write_json(
        "t2-capture.json",
        {
            "status": "COMPLETE",
            "errors": [],
            "requests_sent": 2,
            "member_receipts": [members[k] for k in ("KYI", "CYB")],
            "archive_receipts": [archives[k] for k in ("KYI", "CYB")],
            "shared_daily_capture": "NATIVE_MORNING184_FIVE_GETS",
            "new_fits": 0,
            "business_rows_written": 0,
        },
    )


def load_workout_inputs(proof_path):
    """Load the saved receipt objects and immutable original byte blobs."""
    proof = json.loads(Path(proof_path).read_bytes())
    require(
        proof.get("proof_sha")
        == identity_sha({k: v for k, v in proof.items() if k != "proof_sha"}),
        "MORNING_WORKOUT_PROOF_CHANGED",
    )
    blobs = {}
    for sha, path in proof["blob_paths"].items():
        p = Path(path)
        require(
            p.is_absolute() and p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
            "MORNING_RAW_REGULAR_FILE_REQUIRED",
        )
        raw = p.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == sha, "MORNING_RAW_BLOB_CHANGED")
        blobs[sha] = raw
    return {
        **{k: proof[k] for k in ("cha_member", "cha_archive", "kyi_member", "kyi_archive")},
        "blobs": blobs,
    }


def _workout_proof(store, members, archives):
    value = {
        kind.lower() + "_" + part: source[kind]
        for kind in ("KYI", "CHA")
        for part, source in (("member", members), ("archive", archives))
    }
    shas = {
        source[k][field]
        for k in ("KYI", "CHA")
        for source, field in ((members, "member_sha256"), (archives, "archive_sha256"))
    }
    value["blob_paths"] = {sha: str(store.path("blobs/sha256/" + sha)) for sha in sorted(shas)}
    value["proof_sha"] = identity_sha(value)
    return store.write_json("workout-proof.json", value)


def _read_regular(path):
    path = Path(path)
    require(
        path.is_absolute()
        and ".." not in path.parts
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "MORNING_REGULAR_PRIOR_FILE_REQUIRED",
    )
    return path


def _restore_prior(path, day, policy_sha, store, now):
    """Copy verified original bytes without changing a single source timestamp."""
    path = _read_regular(path)
    prior = json.loads(path.read_bytes())
    require(
        prior.get("result_sha")
        == identity_sha({k: v for k, v in prior.items() if k != "result_sha"}),
        "MORNING_PRIOR_RESULT_CHANGED",
    )
    require(
        prior.get("kind") == "NATIVE_MORNING184_CAPTURE_V1"
        and prior.get("day") == day.isoformat()
        and prior.get("source_policy_sha256") == policy_sha
        and prior.get("source_contract_version") == VERSION
        and prior.get("source_contract_sha") == CONTRACT_SHA
        and Path(prior["artifact_root"]) == path.parent
        and not prior.get("terminal_refusal")
        and not prior.get("terminal_blocked"),
        "MORNING_PRIOR_COHORT_NOT_REUSABLE",
    )
    completed = dt.datetime.fromisoformat(prior["completed_at"])
    require(
        completed.tzinfo is not None
        and completed <= now
        and completed.astimezone(JST).date() == day
        and completed <= morning_cutoff(day),
        "MORNING_PRIOR_CAPTURE_NOT_PRE0900",
    )
    archives = {r["requested_kind"]: r for r in prior["archive_receipts"]}
    members = {r["kind"]: r for r in prior["member_receipts"]}
    require(
        len(archives) == len(prior["archive_receipts"])
        and len(members) == len(prior["member_receipts"])
        and set(archives) == set(members) <= set(REQUEST_KINDS),
        "MORNING_PRIOR_KIND_SET_INVALID",
    )
    files, entry_archives = {}, {}
    for kind, archive in archives.items():
        member = members[kind]
        require(
            all(
                SHA.fullmatch(str(v))
                for v in (archive.get("archive_sha256"), member.get("member_sha256"))
            ),
            "MORNING_PRIOR_BLOB_SHA_INVALID",
        )
        require(
            archive.get("receipt_id")
            == receipt_digest({k: v for k, v in archive.items() if k != "receipt_id"})
            and member.get("member_receipt_id")
            == receipt_digest({k: v for k, v in member.items() if k != "member_receipt_id"}),
            "MORNING_PRIOR_SOURCE_RECEIPT_CHANGED",
        )
        times = [
            dt.datetime.fromisoformat(archive[k])
            for k in ("requested_at", "fetched_at", "processing_completed_at")
        ]
        require(
            all(t.tzinfo is not None for t in times)
            and times == sorted(times)
            and times[0].astimezone(JST).date() == day
            and times[-1] <= completed <= now,
            "MORNING_PRIOR_SOURCE_TIME_INVALID",
        )
        require(
            archive.get("requested_variant") == "daily"
            and archive.get("source_stage") == "SINGLE_FILE"
            and archive.get("requested_date") == day.isoformat()
            and archive.get("requested_year") is None
            and archive.get("source_url_sha256") == source_url_sha256(url_single(kind, day))
            and archive.get("policy_sha") == policy_sha
            and member.get("parent_archive_receipt_id") == archive["receipt_id"]
            and member.get("archive_sha256") == archive["archive_sha256"]
            and member.get("target_match") is True,
            "MORNING_PRIOR_SOURCE_TARGET_INVALID",
        )
        raw = _read_regular(path.parent / "blobs/sha256" / archive["archive_sha256"]).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == archive["archive_sha256"],
            "MORNING_PRIOR_ARCHIVE_CHANGED",
        )
        name, content = _unpack(raw, f"{kind}{day:%y%m%d}.zip", kind, day)
        require(
            name == member["member_name"]
            and hashlib.sha256(content).hexdigest() == member["member_sha256"]
            and _read_regular(path.parent / "blobs/sha256" / member["member_sha256"]).read_bytes()
            == content,
            "MORNING_PRIOR_MEMBER_CHANGED",
        )
        expected_member = make_member_receipt(
            archive,
            name,
            content,
            kind=kind,
            data_date=day,
            layout_sha=research_layout_sha(kind) if kind in RESEARCH_KINDS else None,
        )
        require(member == expected_member, "MORNING_PRIOR_MEMBER_METADATA_CHANGED")
        require(
            store.put_blob(raw) == archive["archive_sha256"]
            and store.put_blob(content) == member["member_sha256"],
            "MORNING_PRIOR_COPY_CHANGED",
        )
        ap = store.write_bytes(f"archives/{kind}{day:%y%m%d}.zip", raw)
        mp = store.write_bytes("members/" + name, content)
        store.write_json("receipts/archive-" + archive["receipt_id"] + ".json", archive)
        store.write_json("receipts/member-" + member["member_receipt_id"] + ".json", member)
        files[kind] = {
            "path": str(mp),
            "sha256": member["member_sha256"],
            "bytes": len(content),
            "source": "jrdb",
            "archive_kind": kind,
            "archive_sha256": archive["archive_sha256"],
            "observed_at": archive["fetched_at"],
        }
        entry_archives[kind] = {
            "path": str(ap),
            "sha256": archive["archive_sha256"],
            "source_url_sha256": archive["source_url_sha256"],
            "bytes": len(raw),
            "source": "jrdb",
            "observed_at": archive["fetched_at"],
        }
    for field, pin in (
        ("entry_manifest_path", "entry_manifest_file_sha"),
        ("capture_path", "capture_file_sha"),
        ("workout_proof_path", "workout_proof_file_sha"),
    ):
        if prior.get(field) is not None:
            require(
                file_sha(_read_regular(prior[field])) == prior.get(pin),
                "MORNING_PRIOR_OUTPUT_CHANGED",
            )
    if prior.get("entry_manifest_path"):
        manifest = json.loads(Path(prior["entry_manifest_path"]).read_bytes())
        require(
            manifest.get("manifest_sha")
            == identity_sha({k: v for k, v in manifest.items() if k != "manifest_sha"})
            and manifest.get("status") == "RAW_APPROVED"
            and manifest.get("day") == day.isoformat()
            and manifest.get("source_contract_sha") == CONTRACT_SHA
            and manifest.get("source_policy_sha256") == policy_sha
            and manifest.get("decode_profile") == "jrdb_canonical"
            and set(manifest.get("files", {})) == set(ENTRY_KINDS)
            and set(ENTRY_KINDS) <= set(members),
            "MORNING_PRIOR_ENTRY_MANIFEST_INVALID",
        )
        for kind, info in manifest["files"].items():
            require(
                info["sha256"] == members[kind]["member_sha256"]
                and file_sha(_read_regular(info["path"])) == info["sha256"],
                "MORNING_PRIOR_ENTRY_RAW_CHANGED",
            )
        programs = _prepare(
            decode_native_entries(
                files={k: v["path"] for k, v in manifest["files"].items()},
                approved_shas={k: v["sha256"] for k, v in manifest["files"].items()},
                day=day,
            ),
            day,
        )
        require(
            manifest["races"] == len(programs)
            and manifest["entries"] == sum(len(es) for _, es in programs.values()),
            "MORNING_PRIOR_ENTRY_FIELD_CHANGED",
        )
    if prior.get("capture_path"):
        capture = json.loads(Path(prior["capture_path"]).read_bytes())
        require(
            {"KYI", "CYB"} <= set(members)
            and capture.get("status") == "COMPLETE"
            and capture.get("errors") == []
            and capture.get("member_receipts") == [members[k] for k in ("KYI", "CYB")]
            and capture.get("archive_receipts") == [archives[k] for k in ("KYI", "CYB")],
            "MORNING_PRIOR_T2_CAPTURE_CHANGED",
        )
    if prior.get("workout_proof_path"):
        proof = load_workout_inputs(prior["workout_proof_path"])
        require(
            {"KYI", "CHA"} <= set(members)
            and all(
                proof[k.lower() + "_member"] == members[k]
                and proof[k.lower() + "_archive"] == archives[k]
                for k in ("KYI", "CHA")
            ),
            "MORNING_PRIOR_WORKOUT_CONTEXT_CHANGED",
        )
    return prior, archives, members, files, entry_archives


def collect_daily(
    day,
    *,
    policy_path,
    expected_policy_sha,
    fetcher,
    artifact_root,
    clock=lambda: dt.datetime.now(dt.UTC),
    prior_result_path=None,
):
    """Return a JSON receipt plus an in-memory-only ``workout_proof_inputs`` key.

    Successful runs use five GETs. A failed GET stops this attempt and publishes
    PARTIAL with capabilities for the already verified entry/T2 prefixes. The
    persisted JSON remains self-sealed; raw proof bytes are only added to the
    returned mapping and are never printed or JSON encoded.
    """
    require(type(day) is dt.date, "MORNING_DATE_REQUIRED")
    require(isinstance(fetcher, JrdbFetcher), "MORNING_JRDB_FETCHER_REQUIRED")
    require(
        getattr(fetcher._client, "follow_redirects", True) is False,
        "MORNING_REDIRECTS_REFUSED",
    )
    policy_path = Path(policy_path).absolute()
    started = _guard(day, policy_path, expected_policy_sha, fetcher, clock)
    store = ArtifactStore(Path(artifact_root).absolute())
    require(not any(store.root.iterdir()), "MORNING_CAPTURE_OUTPUT_ALREADY_USED")
    targets = {kind: url_single(kind, day) for kind in REQUEST_KINDS}
    store.write_json(
        "capture-plan.json",
        {
            "status": "PLAN_FIXED",
            "day": day.isoformat(),
            "maximum_gets": MAX_GETS,
            "request_order": list(REQUEST_KINDS),
            "source_policy_sha256": expected_policy_sha,
            "target_url_shas": {k: source_url_sha256(v) for k, v in targets.items()},
            "retry_allowed": False,
            "historical_import_allowed": False,
        },
    )
    before, sent_before = fetcher._before_send, fetcher.requests_sent
    dispatched, requested, archives, members, files, entry_archives = (
        set(),
        {},
        {},
        {},
        {},
        {},
    )
    entry_path = capture_path = workout_path = None
    active_kind, failed_kind, reason, terminal_refusal = None, None, None, False
    prior = None
    if prior_result_path is not None:
        try:
            prior, archives, members, files, entry_archives = _restore_prior(
                prior_result_path, day, expected_policy_sha, store, started
            )
        except CollectionNotReady:
            raise
        except Exception:
            raise CollectionNotReady("MORNING_PRIOR_INPUT_INVALID") from None
        entry_path = (
            Path(prior["entry_manifest_path"]) if prior.get("entry_manifest_path") else None
        )
        capture_path = Path(prior["capture_path"]) if prior.get("capture_path") else None
        workout_path = (
            Path(prior["workout_proof_path"]) if prior.get("workout_proof_path") else None
        )

    def gate(url):
        require(
            active_kind in targets and url == targets[active_kind],
            "MORNING_UNREGISTERED_REQUEST_REFUSED",
        )
        require(
            active_kind not in dispatched and len(dispatched) < MAX_GETS,
            "MORNING_REQUEST_BUDGET_EXHAUSTED",
        )
        _guard(day, policy_path, expected_policy_sha, fetcher, clock)
        dispatched.add(active_kind)
        if before is not None:
            before(url)
        requested[active_kind] = _guard(day, policy_path, expected_policy_sha, fetcher, clock)

    fetcher._before_send = gate
    try:
        for active_kind in REQUEST_KINDS:
            if active_kind in members:
                continue
            target = targets[active_kind]
            count = fetcher.requests_sent
            try:
                response = fetcher.get(target)
            except JrdbNotFound:
                _guard(day, policy_path, expected_policy_sha, fetcher, clock)
                reason, failed_kind = "NOT_PUBLISHED", active_kind
                if active_kind in ENTRY_KINDS:
                    break
                continue
            require(
                response is not None
                and fetcher.requests_sent - count == 1
                and active_kind in requested,
                "MORNING_EXACTLY_ONE_GET_REQUIRED",
            )
            # Preserve supplier bytes before any identity, format or late-clock refusal.
            archive_sha = store.put_blob(response.raw)
            archive_path = store.write_bytes(
                f"archives/{active_kind}{day:%y%m%d}.zip", response.raw
            )
            fetched = response.fetched_at
            require(
                isinstance(fetched, dt.datetime)
                and fetched.tzinfo is not None
                and fetched.utcoffset() is not None,
                "MORNING_FETCH_CLOCK_INVALID",
            )
            try:
                require(
                    response.url_sha256 == source_url_sha256(target),
                    "MORNING_FETCH_URL_DIFFERS",
                )
                member_name, raw = _unpack(response.raw, response.name, active_kind, day)
                member_sha = store.put_blob(raw)
                member_path = store.write_bytes(f"members/{member_name}", raw)
            finally:
                # Network capture is real even when a supplied ZIP/member is invalid.
                # Finish its raw processing receipt at the actual checkpoint, not at
                # an invented publication time or a later reconstruction.
                processed = clock()
                receipt = make_archive_receipt(
                    response.raw,
                    source_url_sha256=response.url_sha256,
                    fetched_at=fetched,
                    requested_at=requested[active_kind],
                    processing_completed_at=processed,
                    last_modified=response.last_modified,
                    policy_sha=expected_policy_sha,
                    requested_variant="daily",
                    source_stage="SINGLE_FILE",
                    requested_kind=active_kind,
                    requested_date=day,
                )
                archives[active_kind] = receipt
                store.write_json("receipts/archive-" + receipt["receipt_id"] + ".json", receipt)
            member = make_member_receipt(
                receipt,
                member_name,
                raw,
                kind=active_kind,
                data_date=day,
                layout_sha=research_layout_sha(active_kind)
                if active_kind in RESEARCH_KINDS
                else None,
            )
            members[active_kind] = member
            store.write_json("receipts/member-" + member["member_receipt_id"] + ".json", member)
            require(
                requested[active_kind] <= fetched <= processed,
                "MORNING_FETCH_PROCESS_ORDER_INVALID",
            )
            _guard(day, policy_path, expected_policy_sha, fetcher, clock)
            files[active_kind] = {
                "path": str(member_path),
                "sha256": member_sha,
                "bytes": len(raw),
                "source": "jrdb",
                "archive_kind": active_kind,
                "archive_sha256": archive_sha,
                "observed_at": fetched.isoformat(),
            }
            entry_archives[active_kind] = {
                "path": str(archive_path),
                "sha256": archive_sha,
                "source_url_sha256": response.url_sha256,
                "bytes": len(response.raw),
                "observed_at": fetched.isoformat(),
                "source": "jrdb",
            }
            if entry_path is None and set(ENTRY_KINDS) <= set(members):
                candidate = _entry_manifest(day, store, files, entry_archives, expected_policy_sha)
                _guard(day, policy_path, expected_policy_sha, fetcher, clock)
                entry_path = candidate
            if capture_path is None and {"KYI", "CYB"} <= set(members):
                candidate = _capture_pair(store, members, archives)
                _guard(day, policy_path, expected_policy_sha, fetcher, clock)
                capture_path = candidate
            if workout_path is None and {"KYI", "CHA"} <= set(members):
                candidate = _workout_proof(store, members, archives)
                _guard(day, policy_path, expected_policy_sha, fetcher, clock)
                workout_path = candidate
    except Exception as error:
        terminal_refusal = not isinstance(error, JrdbNotFound)
        failed_kind = active_kind
        reason = (
            "NOT_PUBLISHED"
            if isinstance(error, JrdbNotFound)
            else "SOURCE_REFUSED"
            if isinstance(error, FetchRefused)
            else str(error)
            if isinstance(error, CollectionNotReady)
            else "CAPTURE_OR_SOURCE_POLICY_INVALID"
        )
    finally:
        fetcher._before_send = before
    result = {
        "kind": "NATIVE_MORNING184_CAPTURE_V1",
        "status": "PARTIAL" if reason else "COMPLETE",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "started_at": started.isoformat(),
        "completed_at": clock().isoformat(),
        "source_policy_sha256": expected_policy_sha,
        "artifact_root": str(store.root),
        "requests_sent": fetcher.requests_sent - sent_before,
        "maximum_gets": MAX_GETS,
        "request_order": list(REQUEST_KINDS),
        "failed_kind": failed_kind,
        "reason": reason,
        "terminal_refusal": terminal_refusal,
        "retry_allowed": False,
        "terminal_blocked": terminal_refusal,
        "missing_kinds": [k for k in REQUEST_KINDS if k not in members],
        "retryable_missing": [k for k in REQUEST_KINDS if k not in members]
        if reason == "NOT_PUBLISHED" and not terminal_refusal
        else [],
        "reused_from_path": str(Path(prior_result_path).absolute()) if prior else None,
        "reused_from_file_sha": file_sha(prior_result_path) if prior else None,
        "reused_kinds": sorted({r["kind"] for r in prior["member_receipts"]}) if prior else [],
        "entry_manifest_path": str(entry_path) if entry_path else None,
        "entry_manifest_file_sha": file_sha(entry_path) if entry_path else None,
        "capture_path": str(capture_path) if capture_path else None,
        "capture_file_sha": file_sha(capture_path) if capture_path else None,
        "workout_proof_path": str(workout_path) if workout_path else None,
        "workout_proof_file_sha": file_sha(workout_path) if workout_path else None,
        "archive_receipts": list(archives.values()),
        "member_receipts": list(members.values()),
        "business_rows_written": 0,
        "database_connections": 0,
        "new_fits": 0,
        "legacy_mapping_reads": 0,
        "historical_imports": 0,
    }
    require(
        reason is not None
        or (
            set(members) == set(REQUEST_KINDS)
            and result["requests_sent"] <= MAX_GETS
            and entry_path
            and capture_path
            and workout_path
        ),
        "MORNING_COMPLETE_CAPTURE_CLOSURE_REQUIRED",
    )
    result["result_sha"] = identity_sha(result)
    path = store.write_json("capture-result.json", result)
    returned = dict(result)
    returned["workout_proof_inputs"] = load_workout_inputs(workout_path) if workout_path else None
    return returned, path
