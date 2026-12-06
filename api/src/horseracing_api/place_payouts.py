"""Read JRA place dividends saved by the native settlement jobs."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from horseracing_db.enums import EntryStatus, ResultStatus, Source
from horseracing_eval import source_exclusive180 as contract
from horseracing_eval.independent_heads import ROOT

ARTIFACTS = ROOT / "artifacts/source-exclusive180"
_MARKER = "settlement-receipt.committed.json"


@dataclass(frozen=True)
class PlacePayouts:
    state: str
    yen_by_horse: dict[int, int]
    refunds: frozenset[int]


_UNVERIFIED = PlacePayouts("unverified", {}, frozenset())


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("invalid native place settlement evidence")


def _sealed(path: Path, key: str, expected_file_sha: str | None = None) -> dict:
    _require(not any(p.is_symlink() for p in (path, *path.parents)))
    raw = path.read_bytes()
    if expected_file_sha is not None:
        _require(hashlib.sha256(raw).hexdigest() == expected_file_sha)
    record = json.loads(raw)
    _require(isinstance(record, dict))
    _require(record[key] == contract.digest({k: v for k, v in record.items() if k != key}))
    _require(record["source_contract_version"] == contract.VERSION)
    _require(record["source_contract_sha"] == contract.CONTRACT_SHA)
    return record


def _read_bundle(marker_path: Path, race_id: str, day: dt.date, field: dict) -> tuple[
    dt.datetime, PlacePayouts
]:
    marker = _sealed(marker_path, "commit_sha")
    source_path = marker_path.with_name("settlement-source.json")
    write_path = marker_path.with_name("settlement-receipt.json")
    _require(
        marker["source_path"] == str(source_path) and marker["receipt_path"] == str(write_path)
    )
    _require(all(re.fullmatch(r"[0-9a-f]{64}", marker[key]) is not None
                 for key in ("source_file_sha", "receipt_file_sha")))
    source = _sealed(source_path, "receipt_sha", marker["source_file_sha"])
    write = _sealed(write_path, "receipt_sha", marker["receipt_file_sha"])
    for record, kind, status in (
        (marker, "COMMIT", "COMMITTED"),
        (source, "SOURCE", "PREPARED"),
        (write, "WRITE", "STAGED"),
    ):
        _require(record["kind"] == f"SOURCE_EXCLUSIVE180_SETTLEMENT_{kind}_V1"
                 and record["status"] == status and record["day"] == day.isoformat())
    _require(marker["race_id"] == source["race_id"] == race_id and write["race_ids"] == [race_id])
    _require(marker["receipt_sha"] == write["receipt_sha"]
             and write["payout_unit"] == "JPY_PER_100_YEN")
    for key in ("entry_receipt_sha", "official_receipt_shas", "source_policy_sha256"):
        _require(write[key] == source[key])
    written_field = {
        (r["horse_id"], r["horse_number"]): (r["result_status"], r["finish_order"])
        for r in write["field"] if r["race_id"] == race_id
    }
    _require(written_field == field and len(write["field"]) == len(field))
    committed_at = dt.datetime.fromisoformat(marker["committed_at"])
    _require(committed_at <= dt.datetime.now(dt.UTC))

    official = {r["kind"]: r for r in source["official_receipts"]}
    _require(set(official) == {"results", "payouts"} and len(source["official_receipts"]) == 2)
    _require([contract.digest(r) for r in source["official_receipts"]]
             == source["official_receipt_shas"])
    payouts = official["payouts"]
    _require(payouts["block_state"] == "published" and payouts["source"] == Source.JRA_OFFICIAL
             and payouts["race_id"] == race_id and payouts["race_date"] == day.isoformat()
             and payouts["source_contract_version"] == contract.VERSION
             and payouts["source_contract_sha"] == contract.CONTRACT_SHA
             and payouts["source_policy_sha256"] == source["source_policy_sha256"]
             and dt.datetime.fromisoformat(payouts["observed_at"]) <= committed_at)
    try:
        return committed_at, _parse_block(payouts["payouts"]["by_bet_type"]["place"], field)
    except (KeyError, TypeError, ValueError):
        return committed_at, _UNVERIFIED


def _parse_block(block: dict, field: dict) -> PlacePayouts:
    _require(isinstance(block, dict) and block["bet_type"] == "place")
    statuses = {n: status for (_, n), (status, _) in field.items()}
    _require(isinstance(block["refunds"], list) and isinstance(block["lines"], list))
    refunds = frozenset(block["refunds"])
    _require(all(type(n) is int and statuses.get(n) in EntryStatus.NON_STARTERS for n in refunds))
    paid = {}
    for line in block["lines"]:
        n, = line["numbers"]
        yen = line["payout_yen"]
        _require(type(n) is int and statuses.get(n) == ResultStatus.FINISHED and n not in paid)
        _require(type(yen) is int and yen >= 100)
        paid[n] = yen
    state = block["state"]
    if state == "complete":
        started = sum(status in ResultStatus.ALL for status in statuses.values())
        finish = {n: rank for (_, n), (status, rank) in field.items()
                  if status == ResultStatus.FINISHED}
        depths = []
        if started <= 7 and len(field) >= 5:
            depths.append(2)
        if len(field) >= 8:
            depths.append(3)
        _require(bool(paid) and any(
            set(paid) == {n for n, rank in finish.items() if rank <= depth} for depth in depths
        ))
    elif state == "not_sold":
        _require(not paid and not refunds)
    elif state == "refund_only":
        _require(not paid and bool(refunds))
    else:
        state = "unverified"
    return PlacePayouts(state, paid, refunds)


def load_place_payouts(race_id: str, day: dt.date, field: dict) -> PlacePayouts | None:
    """Select the latest committed official block whose result field matches the database."""
    if re.fullmatch(r"[0-9]{12}", race_id) is None:
        return None
    automatic = ARTIFACTS / "service" / day.isoformat() / "automatic184"
    paths = [*automatic.glob(f"results-{race_id}-*/{_MARKER}"),
             *(ARTIFACTS / "ops").glob(f"*/*/races/{race_id}/{_MARKER}")]
    latest = None
    for path in paths:
        try:
            candidate = _read_bundle(path, race_id, day, field)
        except (KeyError, OSError, TypeError, ValueError):
            continue
        if latest is None or candidate[0] > latest[0]:
            latest = candidate
        elif candidate[0] == latest[0] and candidate[1] != latest[1]:
            latest = (candidate[0], _UNVERIFIED)
    if latest is not None:
        return latest[1]
    return _UNVERIFIED if paths else None
