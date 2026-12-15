"""Three dedicated JRDB daily ZIPs; no retries, fallback, mapping, DB or models.

The caller owns the JrdbFetcher and its credentials/shared request gate. This
collector fixes at most one GET per BAC/KYI/UKC URL before dispatch. Co-delivered
other kinds are retained as metadata and never replace their dedicated inputs.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from pathlib import Path
import re

from horseracing_scrape.jrdb.archive import extract
from horseracing_scrape.jrdb.blackout import is_archive_blackout, is_archive_target
from horseracing_scrape.jrdb.errors import JrdbError
from horseracing_scrape.jrdb.fetch import JrdbFetcher, source_url_sha256, url_single
from horseracing_scrape.jrdb.files import parse_file_name
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from . import manual as M
from .entries import KINDS, _prepare, decode_native_entries

JST = dt.timezone(dt.timedelta(hours=9))
SHA = re.compile(r"[a-f0-9]{64}")
REQUEST_KINDS = ("BAC", "KYI", "UKC")
MAX_GETS = len(REQUEST_KINDS)


class EntryCollectionNotReady(ValueError):
    """Fixed code only; member data, URLs and credentials never enter errors."""


def require(value, reason):
    if not value:
        raise EntryCollectionNotReady(reason)


def _aware(value):
    require(
        isinstance(value, dt.datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None,
        "ENTRY_AWARE_CLOCK_REQUIRED",
    )
    return value


def _policy(path, expected, day, now):
    require(SHA.fullmatch(str(expected)) is not None, "ENTRY_POLICY_PIN_REQUIRED")
    try:
        policy, actual = M.strict_policy(path)
    except ValueError:
        raise EntryCollectionNotReady("ENTRY_SOURCE_POLICY_INVALID") from None
    require(actual == expected, "ENTRY_SOURCE_POLICY_CHANGED")
    require(
        policy.get("collection_paused") is False
        and policy.get("jrdb_archive_blackout") is True,
        "ENTRY_COLLECTION_NOT_ALLOWED",
    )
    try:
        dates = policy["capture_only_dates"]
        require(isinstance(dates, list) and dates, "ENTRY_APPROVED_CALENDAR_REQUIRED")
        calendar = {dt.date.fromisoformat(value) for value in dates}
        approved = _aware(dt.datetime.fromisoformat(policy["capture_only_approved_at"]))
        require(
            len(calendar) == len(dates)
            and isinstance(policy.get("capture_only_approved_by"), str)
            and bool(policy["capture_only_approved_by"].strip())
            and approved <= now,
            "ENTRY_APPROVED_CALENDAR_REQUIRED",
        )
    except (KeyError, TypeError, ValueError):
        raise EntryCollectionNotReady("ENTRY_APPROVED_CALENDAR_REQUIRED") from None
    require(type(day) is dt.date and day in calendar, "ENTRY_DAY_NOT_APPROVED")
    require(day >= now.astimezone(JST).date(), "ENTRY_PAST_DAY_REFUSED")
    require(
        not (is_archive_target(day.year, now) and is_archive_blackout(now, calendar)),
        "ENTRY_ARCHIVE_BLACKOUT",
    )
    return policy


def collect_entry_bundle(
    day,
    *,
    policy_path,
    expected_policy_sha,
    fetcher,
    artifact_root,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    """Return ``(manifest, path)`` for service's explicit approved-entry input.

    A missing member or failed GET never triggers a retry or alternate request. Use a
    dedicated fetcher: its existing before_send guard is preserved and restored.
    """
    require(isinstance(fetcher, JrdbFetcher), "ENTRY_JRDB_FETCHER_REQUIRED")
    policy_path = Path(policy_path).absolute()
    policy = _policy(policy_path, expected_policy_sha, day, _aware(clock()))
    require(
        math.isfinite(fetcher.min_interval_s)
        and fetcher.min_interval_s >= policy["jrdb_interval_seconds"],
        "ENTRY_INTERVAL_TOO_SHORT",
    )
    require(
        getattr(fetcher._client, "follow_redirects", True) is False,
        "ENTRY_REDIRECTS_REFUSED",
    )
    store = ArtifactStore(Path(artifact_root).absolute())
    require(not any(store.root.iterdir()), "ENTRY_CAPTURE_OUTPUT_NOT_EMPTY")
    targets = {kind: url_single(kind, day) for kind in REQUEST_KINDS}
    store.write_json(
        "capture-plan.json",
        {
            "status": "PLAN_FIXED",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "day": day.isoformat(),
            "maximum_gets": MAX_GETS,
            "request_order": list(REQUEST_KINDS),
            "target_url_shas": {
                kind: source_url_sha256(url) for kind, url in targets.items()
            },
            "source_policy_sha256": expected_policy_sha,
            "retry_allowed": False,
            "fallback_allowed": False,
        },
    )
    before = fetcher._before_send
    active_kind = None
    dispatched = set()
    sent_before = fetcher.requests_sent
    archives, selected, others = {}, {}, []

    def gate(url):
        require(
            active_kind in targets and url == targets[active_kind],
            "ENTRY_UNREGISTERED_REQUEST_REFUSED",
        )
        require(
            len(dispatched) < MAX_GETS and active_kind not in dispatched,
            "ENTRY_REQUEST_BUDGET_EXHAUSTED",
        )
        current = _policy(policy_path, expected_policy_sha, day, _aware(clock()))
        require(
            math.isfinite(fetcher.min_interval_s)
            and fetcher.min_interval_s >= current["jrdb_interval_seconds"],
            "ENTRY_INTERVAL_TOO_SHORT",
        )
        dispatched.add(active_kind)
        if before is not None:
            before(url)
        _policy(policy_path, expected_policy_sha, day, _aware(clock()))
        require(
            math.isfinite(fetcher.min_interval_s)
            and fetcher.min_interval_s >= current["jrdb_interval_seconds"],
            "ENTRY_INTERVAL_TOO_SHORT",
        )

    fetcher._before_send = gate
    try:
        for active_kind in REQUEST_KINDS:
            target = targets[active_kind]
            count_before = fetcher.requests_sent
            response = fetcher.get(target)
            require(
                fetcher.requests_sent - count_before == 1,
                "ENTRY_EXACTLY_ONE_GET_PER_KIND_REQUIRED",
            )
            # Preserve every successfully obtained original even if its identity,
            # post-fetch policy, or archive layout subsequently fails validation.
            archive_sha = hashlib.sha256(response.raw).hexdigest()
            archive_path = store.write_bytes(
                f"archives/{active_kind}{day:%y%m%d}.zip", response.raw
            )
            observed = _aware(response.fetched_at)
            archives[active_kind] = {
                "path": str(archive_path),
                "sha256": archive_sha,
                "source_url_sha256": response.url_sha256,
                "bytes": len(response.raw),
                "observed_at": observed.isoformat(),
                "source": "jrdb",
            }
            _policy(policy_path, expected_policy_sha, day, _aware(clock()))
            require(
                response.url_sha256 == source_url_sha256(target)
                and response.name == f"{active_kind}{day:%y%m%d}.zip"
                and observed <= _aware(clock())
                and observed.astimezone(JST).date() <= day,
                "ENTRY_FETCH_RECEIPT_INVALID",
            )
            try:
                members = extract(response.raw, response.name)
            except (ValueError, OSError, RuntimeError):
                raise EntryCollectionNotReady("ENTRY_ARCHIVE_DECODE_FAILED") from None
            matches = []
            for name, raw in members:
                proof = {
                    "archive_kind": active_kind,
                    "name_sha256": hashlib.sha256(name.encode()).hexdigest(),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                try:
                    kind, _version, member_day, _variant = parse_file_name(
                        name, reference=day
                    )
                except (ValueError, JrdbError):
                    others.append(proof)
                    continue
                if kind != active_kind:
                    others.append(
                        {**proof, "kind": kind, "data_date": member_day.isoformat()}
                    )
                    continue
                require(member_day == day, "ENTRY_MEMBER_DAY_DIFFERS")
                require(
                    name.lower() == f"{active_kind}{day:%y%m%d}.txt".lower(),
                    "ENTRY_MEMBER_NAME_INVALID",
                )
                matches.append(raw)
            require(
                len(matches) == 1,
                "ENTRY_TARGET_MEMBER_MISSING"
                if not matches
                else "ENTRY_MEMBER_KIND_AMBIGUOUS",
            )
            raw = matches[0]
            path = store.write_bytes(f"members/{active_kind}{day:%y%m%d}.txt", raw)
            selected[active_kind] = {
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "source": "jrdb",
                "archive_kind": active_kind,
                "archive_sha256": archive_sha,
                "observed_at": observed.isoformat(),
            }
        require(
            set(selected) == KINDS and fetcher.requests_sent - sent_before == MAX_GETS,
            "ENTRY_BUNDLE_INCOMPLETE",
        )
        bundle = decode_native_entries(
            files={k: v["path"] for k, v in selected.items()},
            approved_shas={k: v["sha256"] for k, v in selected.items()},
            day=day,
        )
        programs = _prepare(bundle, day)
        _policy(policy_path, expected_policy_sha, day, _aware(clock()))
    except Exception as error:
        partial = {
            "status": "RAW_INCOMPLETE",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "day": day.isoformat(),
            "source_policy_sha256": expected_policy_sha,
            "archives": archives,
            "files": selected,
            "unselected_members": others,
            "failed_kind": active_kind,
            "failure_type": type(error).__name__,
            "requests_sent": fetcher.requests_sent - sent_before,
            "maximum_gets": MAX_GETS,
            "usable_for_entries": False,
            "business_rows_written": 0,
            "retry_allowed": False,
            "fallback_allowed": False,
        }
        store.write_json("capture-incomplete.json", partial)
        raise
    finally:
        fetcher._before_send = before
    manifest = {
        "kind": "SOURCE_EXCLUSIVE180_RAW_ENTRY_MANIFEST_V1",
        "status": "RAW_APPROVED",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "decode_profile": "jrdb_canonical",
        "observed_at": max(
            dt.datetime.fromisoformat(v["observed_at"]) for v in archives.values()
        ).isoformat(),
        "source_policy_sha256": expected_policy_sha,
        "files": selected,
        "races": len(programs),
        "venues": sorted({program.key.venue for program, _entries in programs.values()}),
        "entries": sum(len(entries) for _race, entries in programs.values()),
        "archives": archives,
        "unselected_members": others,
        "requests_sent": MAX_GETS,
        "maximum_gets": MAX_GETS,
        "request_order": list(REQUEST_KINDS),
        "retry_allowed": False,
        "fallback_allowed": False,
        "business_rows_written": 0,
        "legacy_mapping_reads": 0,
        "new_fits": 0,
    }
    manifest["manifest_sha"] = identity_sha(manifest)
    path = store.write_json("entry-manifest.json", manifest)
    return manifest, path
