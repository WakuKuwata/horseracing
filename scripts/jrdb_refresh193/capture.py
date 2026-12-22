"""Bounded latest research capture; no ingest, fit, or production configuration edits."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from horseracing_scrape.jrdb import archive, fetch, files
from horseracing_scrape.jrdb.errors import JrdbNotFound
from horseracing_scrape.jrdb.research179.receipts import make_archive_receipt, make_member_receipt
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb179_forward import capture as credentials

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/jrdb-refresh193/capture"
POLICY = ROOT / "config/source-operations.json"
TARGETS = tuple((kind, day) for kind in ("CYB", "CHA", "SED")
                for day in ("2026-11-14", "2026-11-15"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan():
    value = {
        "schema": "jrdb-refresh193-capture-v1", "targets": list(TARGETS),
        "max_GET_requests": 6, "retry": False, "shared_gate_required": True,
        "minimum_interval_seconds": 5, "policy_path": str(POLICY),
        "policy_file_sha": sha(POLICY), "source_sha": sha(__file__),
        "source_contract": "JRDB and JRA official only; target-only research quarantine",
        "SED_edition": "actual fetched-time classification; sokuho is never formal",
        "database_connections": 0, "database_writes": 0, "fits": 0,
        "production_changes": 0,
    }
    value["plan_sha"] = identity_sha(value)
    return value


def run(*, execute=False):
    store = ArtifactStore(OUT, owner_root=ROOT)
    proposed = plan()
    if not execute:
        path = store.write_json("plan.json", proposed)
        return {"status": "PLAN_ONLY", "path": str(path), "plan_sha": proposed["plan_sha"]}
    saved = store.read_json("plan.json")
    assert identity_sha(saved) == identity_sha(proposed), "CAPTURE_PLAN_CHANGED"
    store.write_json("started.json", {"plan_sha": proposed["plan_sha"], "at": dt.datetime.now(dt.UTC).isoformat()})
    result = {"plan_sha": proposed["plan_sha"], "status": "STARTED", "requests_sent": 0,
              "files": [], "unavailable": [], "database_connections": 0,
              "database_writes": 0, "fits": 0, "production_changes": 0}
    requester = None
    try:
        startup, _secret_env = credentials._credentials(POLICY, lambda: dt.datetime.now(dt.UTC))
        assert startup.interval_s >= 5

        def before_send(_url):
            assert sha(POLICY) == proposed["policy_file_sha"] and sha(__file__) == proposed["source_sha"]

        with credentials._quiet_http_logs(), credentials._fetcher(
            startup, None, lambda: dt.datetime.now(dt.UTC), before_send
        ) as requester:
            for index, (kind, text_day) in enumerate(TARGETS, 1):
                day = dt.date.fromisoformat(text_day)
                requested = dt.datetime.now(dt.UTC)
                store.write_json(f"requests/{index:02d}/start.json", {"kind": kind, "day": text_day, "at": requested.isoformat()})
                try:
                    item = requester.get(fetch.url_single(kind, day))
                except JrdbNotFound:
                    unavailable = {"kind": kind, "day": text_day, "reason": "HTTP404_NOT_PUBLISHED"}
                    store.write_json(f"requests/{index:02d}/result.json", unavailable)
                    result["unavailable"].append(unavailable)
                    continue
                assert item is not None
                store.put_blob(item.raw)
                receipt = make_archive_receipt(item.raw, source_url_sha256=item.url_sha256,
                    fetched_at=item.fetched_at, requested_at=requested, last_modified=item.last_modified,
                    policy_sha=proposed["policy_file_sha"], requested_variant="daily",
                    source_stage="SINGLE_FILE", requested_kind=kind, requested_date=day)
                store.write_json(f"receipts/archive-{receipt['receipt_id']}.json", receipt)
                members = [(name, raw) for name, raw in archive.extract(item.raw, item.name)
                           if name.upper() == f"{kind}{day:%y%m%d}.TXT"]
                assert len(members) == 1, "EXACT_TARGET_MEMBER_REQUIRED"
                name, raw = members[0]
                store.put_blob(raw)
                member = make_member_receipt(receipt, name, raw, kind=kind, data_date=day)
                assert member["target_match"] is True
                store.write_json(f"receipts/member-{member['member_receipt_id']}.json", member)
                facts = {"kind": kind, "day": text_day, "archive_receipt_id": receipt["receipt_id"],
                         "member_receipt_id": member["member_receipt_id"],
                         "member_sha": member["member_sha256"], "bytes": len(raw),
                         "fetched_at": item.fetched_at.isoformat(),
                         "SED_edition": files.sed_edition(day, item.fetched_at) if kind == "SED" else None,
                         "quarantined_not_training_ready": True}
                store.write_json(f"requests/{index:02d}/result.json", facts)
                result["files"].append(facts)
                print(json.dumps({"status": "CAPTURED_QUARANTINED", "kind": kind, "day": text_day,
                                  "SED_edition": facts["SED_edition"]}), flush=True)
        result["status"] = "CAPTURE_COMPLETE_QUARANTINED" if not result["unavailable"] else "CAPTURE_PARTIAL_QUARANTINED"
    except Exception as error:
        result["status"] = "CAPTURE_STOPPED"
        result["error_type"] = type(error).__name__
    finally:
        result["requests_sent"] = 0 if requester is None else requester.requests_sent
        result["at"] = dt.datetime.now(dt.UTC).isoformat()
        result["result_sha"] = identity_sha(result)
        store.write_json("result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    value = run(execute=args.execute)
    print(json.dumps({k: value[k] for k in ("status", "requests_sent", "plan_sha") if k in value}), flush=True)
    return 2 if value["status"] == "CAPTURE_STOPPED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
