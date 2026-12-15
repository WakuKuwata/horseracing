"""Audit one meeting's T15 odds, production probabilities and official payouts."""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict
from pathlib import Path

from . import common as C


FILENAME = "t15-save-audit.json"
JST = dt.timezone(dt.timedelta(hours=9))


def _time(value):
    time = dt.datetime.fromisoformat(value)
    C.require(time.tzinfo is not None, "T15_AUDIT_TIME_UNZONED")
    return time


def _quote(output, event, day, rid, post, now):
    meta = event["official_win_place_snapshot"]
    path = output / "official-win-place-odds.json"
    quote = C.sealed(C.read(path), "quote_sha")
    C.require(
        path == Path(meta["path"]) and C.file_sha(path) == meta["file_sha"]
        and meta["quote_sha"] == quote["quote_sha"]
        and quote["event_key"] == output.name and quote["race_id"] == rid
        and quote["race_date"] == day and quote["nominal_offset_minutes"] == 15
        and quote["source"] == "jra_official" and quote["kind"] == "win_place_odds"
        and _time(quote["scheduled_post_at"]) == _time(event["reference_post"])
        and _time(quote["official_at"]) <= _time(quote["observed_at"]) <= _time(meta["available_at"])
        and _time(meta["available_at"]) <= now
        and _time(meta["available_at"]) < min(post, _time(event["reference_post"])),
        "T15_AUDIT_OFFICIAL_ODDS_UNVERIFIED",
    )
    coverage = quote["coverage"]
    C.require(coverage == meta["coverage"] and coverage["active_horses"] > 0,
              "T15_AUDIT_OFFICIAL_ODDS_COVERAGE_DIFFERS")
    prices = {
        (row["horse_id"], row["horse_number"]): row["values"]["win_odds"]
        for row in quote["rows"] if row["values"]["entry_status"] == "started"
    }
    C.require(len(prices) == coverage["active_horses"],
              "T15_AUDIT_OFFICIAL_ODDS_FIELD_DIFFERS")
    return ({
        "status": "SAVED" if coverage["win_quoted_horses"] == coverage["place_quoted_horses"]
        == coverage["active_horses"] else "PARTIAL",
        "path": str(path),
        "official_at": quote["official_at"],
        "observed_at": quote["observed_at"],
        "saved_at": meta["available_at"],
        "coverage": coverage,
    }, prices)


def _prediction(output, event, day, rid, post, now, prices):
    from horseracing_eval.source_exclusive180 import MODEL_VERSIONS

    if event["observed_head"] != "winSK":
        return {"status": "OTHER_MODEL", "head": event["observed_head"]}
    path = output / "compute-receipt.json"
    marker_path = output / "compute-receipt.committed.json"
    receipt = C.sealed(C.read(path), "receipt_sha")
    marker = C.sealed(C.read(marker_path), "commit_sha")
    prediction = receipt["predictions"]
    C.require(
        path == Path(event["receipt_path"]) == Path(marker["receipt_path"])
        and C.file_sha(path) == marker["receipt_file_sha"] == event["receipt_file_sha"]
        and receipt["receipt_sha"] == marker["receipt_sha"]
        and receipt["run_id"] == marker["run_id"]
        and receipt["race_id"] == marker["race_id"] == rid and receipt["race_date"] == day
        and receipt["model_version"] == marker["model_version"] == MODEL_VERSIONS["winSK"]
        and receipt["prediction_audit"]["head"] == "winSK"
        and marker["status"] == "COMMITTED" and marker["written"] == len(prediction) == len(prices)
        and _time(receipt["computed_at"]) <= _time(marker["committed_at"]) <= now
        and _time(marker["committed_at"]) < min(post, _time(event["reference_post"]))
        and all(0 < row["p_raw"] <= 1 for row in prediction)
        and {(row["horse_id"], row["horse_number"]): row["odds"] for row in prediction} == prices,
        "T15_AUDIT_SK_COMMIT_OR_ODDS_UNVERIFIED",
    )
    return {"status": "SAVED", "path": str(marker_path), "committed_at": marker["committed_at"],
            "head": "winSK", "horses": marker["written"]}


def _payout(output, event, day, rid, now):
    from scripts.jrdb_clr_shadow199 import score
    from scripts.jrdb_expected_payout_score import _win_payout

    marker = output / "settlement-receipt.committed.json"
    official = score._settlement(day, rid, output, output / "settlement-source.json", marker, now, {})
    C.require(
        official["receipt"]["receipt_sha"] == official["marker"]["receipt_sha"]
        and official["marker"]["receipt_file_sha"] == event["receipt_file_sha"],
        "T15_AUDIT_SETTLEMENT_RECEIPT_DIFFERS",
    )
    field = [{**row, "display_selected": False, "payout_selected": False} for row in official["labels"]]
    wins, refunds = _win_payout(official, {"paired": field})
    return {"status": "SAVED", "path": str(marker), "official_at": official["observed_at"].isoformat(),
            "committed_at": official["marker"]["committed_at"], "winners": len(wins),
            "refund_horses": len(refunds)}


def _pending(now, start, deadline, attempts):
    if now < start:
        return {"status": "NOT_DUE"}
    if now >= deadline:
        return {"status": "MISSING"}
    if any(event["status"] == "STARTED_REQUIRES_RECONCILIATION" for event in attempts):
        return {"status": "IN_PROGRESS"}
    return {"status": "AWAITING_SAVE"}


def _attempts(events):
    return [
        {key: event[key] for key in (
            "event_key", "offset_minutes", "status", "reasons", "reason", "started_at", "completed_at",
        ) if key in event}
        for event in events
    ]


def _audit_race(service, day, rid, post, now, predictions, results, result_offsets):
    from scripts.jrdb_clr_shadow199.score import ScoreRefused

    due = post - dt.timedelta(minutes=15)
    end = post - dt.timedelta(minutes=5)
    price = _pending(now, due, end, predictions)
    sk = dict(price)
    payout = _pending(now, post + dt.timedelta(minutes=min(result_offsets)),
                      post + dt.timedelta(minutes=max(result_offsets)), results)
    issues = []
    for event in predictions:
        output = service / event["event_key"]
        prices = {}
        if event.get("official_win_place_snapshot", {}).get("status") == "CAPTURED":
            try:
                found, prices = _quote(output, event, day, rid, post, now)
                if price["status"] != "SAVED" or found["status"] == "SAVED":
                    price = found
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append({"stage": "official_odds", "event": output.name, "reason": C.safe_reason(error)})
        if event.get("verified_committed"):
            try:
                found = _prediction(output, event, day, rid, post, now, prices)
                if sk["status"] != "SAVED" or found["status"] == "SAVED":
                    sk = found
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append({"stage": "s_and_k_win_probability", "event": output.name, "reason": C.safe_reason(error)})
    for event in results:
        if event["status"] != "NATIVE_RESULTS_COMMITTED":
            continue
        output = service / event["event_key"]
        try:
            payout = _payout(output, event, day, rid, now)
        except (OSError, ValueError, TypeError, KeyError) as error:
            reason = str(error) if isinstance(error, ScoreRefused) else C.safe_reason(error)
            issues.append({"stage": "official_win_payout", "event": output.name, "reason": reason})
    return {
        "race_id": rid,
        "scheduled_post_at": post.astimezone(JST).isoformat(),
        "t15_at": due.astimezone(JST).isoformat(),
        "official_odds": price,
        "s_and_k_win_probability": sk,
        "official_win_payout": payout,
        "prediction_attempts": _attempts(predictions),
        "settlement_attempts": _attempts(results),
        "receipt_issues": issues,
    }


def report(day, races, events, now, result_offsets, *, service):
    """Read evidence only. Retries or post-time revisions still count once per race."""
    grouped = defaultdict(list)
    for event in events.values():
        kind, offset = event["kind"], event.get("offset_minutes")
        if kind == "results" or (kind == "prediction" and offset == 15):
            grouped[event["race_id"], kind].append(event)
    for attempts in grouped.values():
        attempts.sort(key=lambda event: _time(event["started_at"]))
    rows = [
        _audit_race(Path(service), day.isoformat(), rid, post, now,
                    grouped[rid, "prediction"], grouped[rid, "results"], result_offsets)
        for rid, post in sorted(races.items(), key=lambda item: (item[1], item[0]))
    ]
    return {
        "schema_version": "jrdb-morning184-t15-save-audit-v1",
        "day": day.isoformat(),
        "as_of": now.isoformat(),
        "status": "AUDITED" if rows else "AWAITING_REGISTERED_RACES",
        "planned_races": len(rows),
        "complete_races": sum(all(row[key]["status"] == "SAVED" for key in (
            "official_odds", "s_and_k_win_probability", "official_win_payout")) for row in rows),
        "counts": {
            key: dict(Counter(row[key]["status"] for row in rows))
            for key in ("official_odds", "s_and_k_win_probability", "official_win_payout")
        },
        "races": rows,
    }
