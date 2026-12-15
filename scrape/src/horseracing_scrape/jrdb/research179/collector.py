"""Bounded, explicitly planned research capture; no business DB or production decoder.

URL construction remains in the existing fetch module. Plans contain only request metadata,
not member URLs. Archive existence must be confirmed before a yearly request is planned.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from pathlib import Path

from ..archive import extract
from ..errors import JrdbNotFound
from ..fetch import url_single, url_yearly
from .layouts import research_layout, research_layout_sha
from .receipts import digest, make_archive_receipt, make_member_receipt

_MEMBER = re.compile(r"^([A-Z]{2,3})(\d{6})(?:\.[a-f0-9]{12})?\.txt$", re.IGNORECASE)


class _TargetMismatch(ValueError):
    pass


def _day(value):
    return dt.date.fromisoformat(value) if isinstance(value, str) else value


def member_identity(name: str, reference_year: int):
    match = _MEMBER.fullmatch(name)
    if not match:
        raise ValueError("unsupported member name")
    kind, ymd = match.groups()
    century = reference_year // 100 * 100
    yy = int(ymd[:2])
    year = min(
        (century + yy - 100, century + yy, century + yy + 100),
        key=lambda x: abs(x - reference_year),
    )
    return kind.upper(), dt.date(year, int(ymd[2:4]), int(ymd[4:]))


def build_capture_plan(
    kinds,
    start,
    through,
    *,
    existing_files=(),
    confirmed_years=None,
    confirmed_daily_dates=None,
    max_requests=100,
):
    start, through = _day(start), _day(through)
    if start < dt.date(2007, 1, 1) or through < start:
        raise ValueError("invalid research date range")
    if not isinstance(max_requests, int) or isinstance(max_requests, bool) or max_requests < 0:
        raise ValueError("invalid request bound")
    kinds = tuple(dict.fromkeys(k.upper() for k in kinds))
    for kind in kinds:
        research_layout(kind)
    refs, existing_dates = [], set()
    for filename in sorted(Path(p).resolve() for p in existing_files):
        kind, day = member_identity(filename.name, through.year)
        if kind not in kinds or not start <= day <= through:
            continue
        sha = hashlib.sha256(filename.read_bytes()).hexdigest()
        refs.append(
            {
                "kind": kind,
                "data_date": day.isoformat(),
                "path": str(filename),
                "member_sha256": sha,
            }
        )
        existing_dates.add((kind, day))
    targets, unresolved = [], []
    for kind in kinds:
        for year in range(start.year, through.year + 1):
            lo, hi = max(start, dt.date(year, 1, 1)), min(through, dt.date(year, 12, 31))
            known = sorted(
                _day(x) for x in (confirmed_daily_dates or {}).get(kind, []) if lo <= _day(x) <= hi
            )
            present = {day for k, day in existing_dates if k == kind and day.year == year}
            if lo == hi and lo in present:
                continue
            if known and all(day in present for day in known):
                continue
            if present and not known:
                unresolved.append(
                    {"kind": kind, "year": year, "reason": "EXISTING_COVERAGE_UNVERIFIED"}
                )
                continue
            if year in (confirmed_years or {}).get(kind, []):
                targets.append({"kind": kind, "variant": "archive", "year": year})
            elif known:
                targets.extend(
                    {"kind": kind, "variant": "daily", "data_date": day.isoformat()}
                    for day in known
                    if day not in present
                )
            else:
                unresolved.append({"kind": kind, "year": year, "reason": "UNCONFIRMED_ARCHIVE"})
    if len(targets) > max_requests:
        raise ValueError("capture request budget exceeded")
    payload = {
        "schema_version": "179-capture-v1",
        "from": start.isoformat(),
        "through": through.isoformat(),
        "kinds": list(kinds),
        "targets": targets,
        "existing": refs,
        "unresolved": unresolved,
        "max_requests": max_requests,
    }
    return {"plan_sha256": digest(payload), **payload}


def collect(plan: dict, *, fetcher, store, dry_run=False, clock=None):
    frozen = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != digest(frozen):
        raise ValueError("capture plan digest mismatch")
    if len(plan["targets"]) > plan["max_requests"]:
        raise ValueError("capture request budget exceeded")
    result = {
        "plan_sha256": plan["plan_sha256"],
        "requests_sent": 0,
        "members": 0,
        "member_receipts": [],
        "archive_receipts": [],
        "errors": [],
        "unresolved": list(plan["unresolved"]),
        "dry_run": dry_run,
    }
    if dry_run:
        return result
    clock = clock or (lambda: dt.datetime.now(dt.UTC))
    start, through = _day(plan["from"]), _day(plan["through"])

    def save_member(name, raw, parent=None, imported_at=None):
        sha = store.put_blob(raw)
        kind, day = member_identity(name, through.year)
        member = make_member_receipt(
            parent,
            name,
            raw,
            kind=kind,
            data_date=day,
            layout_sha=research_layout_sha(kind),
            imported_at=imported_at,
            source_ref=sha if parent is None else None,
        )
        if parent and member["target_match"] is not True:
            raise _TargetMismatch("requested target and member disagree")
        if kind not in plan["kinds"] or not start <= day <= through:
            return
        store.write_json(f"receipts/member-{member['member_receipt_id']}.json", member)
        result["member_receipts"].append(member)
        result["members"] += 1

    for ref in plan["existing"]:
        path = Path(ref["path"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref["member_sha256"]:
            raise ValueError("existing member changed after capture plan")
        save_member(path.name, raw, imported_at=clock())
    for target in plan["targets"]:
        if target["variant"] == "archive":
            url = url_yearly(target["kind"], target["year"])
        elif target["variant"] == "daily":
            url = url_single(target["kind"], _day(target["data_date"]))
        else:
            raise ValueError("unknown capture variant")
        requested_at = clock()
        try:
            result["requests_sent"] += 1
            fetched = fetcher.get(url)
        except JrdbNotFound:
            result["errors"].append({"kind": target["kind"], "reason": "NOT_PUBLISHED"})
            continue
        if fetched is None:
            result["errors"].append({"kind": target["kind"], "reason": "NO_CONTENT"})
            continue
        store.put_blob(fetched.raw)
        receipt = make_archive_receipt(
            fetched.raw,
            source_url_sha256=fetched.url_sha256,
            fetched_at=fetched.fetched_at,
            requested_at=requested_at,
            processing_completed_at=clock(),
            last_modified=fetched.last_modified,
            requested_variant=target["variant"],
            source_stage="YEARLY_ARCHIVE" if target["variant"] == "archive" else "SINGLE_FILE",
            requested_kind=target["kind"],
            requested_date=target.get("data_date"),
            requested_year=target.get("year"),
        )
        store.write_json(f"receipts/archive-{receipt['receipt_id']}.json", receipt)
        result["archive_receipts"].append(receipt)
        seen = set()
        for name, raw in extract(fetched.raw, fetched.name):
            if not name.lower().endswith(".txt"):
                continue
            if name in seen:
                raise ValueError("duplicate archive member basename")
            seen.add(name)
            try:
                save_member(name, raw, receipt)
            except _TargetMismatch:
                result["errors"].append({"kind": target["kind"], "reason": "TARGET_MISMATCH"})
            except ValueError:
                result["errors"].append({"kind": target["kind"], "reason": "REJECTED_MEMBER"})
    return result
