"""Read-only, paired virtual-ticket scoring against committed official JRA payouts.

Each horizon is a separate experiment. The cross-horizon total represents repeated
exposures to the same races, not independent races or a combined betting strategy.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
import re

from horseracing_eval.source_exclusive180 import MODEL_VERSIONS
from scripts.jrdb_clr_shadow199 import score as S

ARMS = ("display", "payout")
OFFSETS = (90, 15, 5)
HEADS = {90: "winSK204", 15: "winSK", 5: "winSK"}


def _inside(path, root):
    p = Path(path)
    S.require(p.is_absolute() and ".." not in p.parts, "EVIDENCE_PATH_INVALID")
    S.require(p.is_relative_to(root) and p != root, "EVIDENCE_OUTSIDE_SERVICE")
    S.require(not any(x.is_symlink() for x in (p, *p.parents)), "EVIDENCE_SYMLINK")
    return p


def _ref(item, service, seal, refs):
    S.require(isinstance(item, dict), "EVIDENCE_REFERENCE_REQUIRED")
    S.require(S.SHA.fullmatch(str(item.get("sha256"))), "EVIDENCE_SHA_REQUIRED")
    p = _inside(item["path"], service)
    return p, S.read(p, seal, expected=item["sha256"], refs=refs)


def _number(value, lower, upper=math.inf):
    return (
        type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper
    )


def _validate_pair(path, service, reg, now, refs):
    pair = S.read(path, "pair_sha", refs=refs)
    day, rid, offset = pair["race_date"], pair["race_id"], pair["offset_minutes"]
    S.require(
        re.fullmatch(r"[0-9]{12}", rid)
        and type(offset) is int
        and offset in OFFSETS
        and dt.date.fromisoformat(day).isoformat() == day
        and path.parent.name == day
        and path.name == f"{rid}-{offset}.json"
        and pair["registration_sha"] == reg["registration_sha"]
        and reg["first_day"] <= day <= reg["last_day"],
        "PAIR_SCOPE_CHANGED",
    )
    ppath, production = _ref(pair["baseline"], service, "receipt_sha", refs)
    cpath, commit = _ref(pair["baseline_commit"], service, "commit_sha", refs)
    qpath, quote = _ref(pair["quote"], service, "quote_sha", refs)
    for obj in (production, commit, quote):
        S._contract(obj)
    head = HEADS[offset]
    S.require(
        ppath.name == "compute-receipt.json"
        and cpath.parent == qpath.parent == ppath.parent
        and cpath.name == "compute-receipt.committed.json"
        and qpath.name == "official-win-place-odds.json"
        and production.get("kind") == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1"
        and production.get("status") == "PREPARED"
        and commit.get("kind") == "SOURCE_EXCLUSIVE180_COMMIT_V1"
        and commit.get("status") == "COMMITTED"
        and production.get("race_id")
        == commit.get("race_id")
        == quote.get("race_id")
        == rid
        and production.get("race_date") == quote.get("race_date") == day
        and production.get("run_id") == commit.get("run_id")
        and isinstance(production.get("run_id"), str)
        and commit.get("receipt_path") == str(ppath)
        and commit.get("receipt_sha") == production["receipt_sha"]
        and commit.get("receipt_file_sha") == pair["baseline"]["sha256"]
        and production.get("model_version")
        == commit.get("model_version")
        == pair.get("win_model_version")
        == MODEL_VERSIONS[head]
        and production.get("prediction_audit", {}).get("head") == head
        and production.get("legacy_model_fallback") is False
        and production.get("probabilities_normalized") is False,
        "BASELINE_COMMIT_OR_HEAD_CHANGED",
    )
    config_path = _inside(production["model_config_snapshot_path"], service)
    S.require(
        config_path == ppath.parent / "model-config.snapshot.json",
        "CONFIG_PATH_CHANGED",
    )
    config = S.read(
        config_path,
        "activation_sha",
        expected=production["model_config_file_sha"],
        refs=refs,
    )
    S.require(
        config["activation_sha"] == production["activation_sha"]
        and all(config.get(k) == v for k, v in reg["baseline_policies"].items()),
        "REGISTERED_BASELINE_POLICY_CHANGED",
    )
    qref = production["official_win_place_snapshot"]
    post, saved = S.aware(pair["scheduled_post_at"]), S.aware(pair["recorded_at"])
    official, observed = S.aware(quote["official_at"]), S.aware(quote["observed_at"])
    S.require(
        quote.get("source") == "jra_official"
        and quote.get("kind") == "win_place_odds"
        and quote.get("nominal_offset_minutes") == offset
        and qref.get("status") == "CAPTURED"
        and qref.get("path") == str(qpath)
        and qref.get("file_sha") == pair["quote"]["sha256"]
        and qref.get("quote_sha") == quote["quote_sha"]
        and quote.get("win_odds_receipt_sha")
        in production.get("official_receipt_shas", [])
        and post
        == S.aware(quote["scheduled_post_at"])
        == S.aware(production["projection_audit"]["post_times"][rid])
        and post.astimezone(S.JST).date().isoformat() == day
        and S.aware(reg["frozen_at"])
        <= official
        <= observed
        <= S.aware(qref["available_at"])
        <= S.aware(production["computed_at"])
        <= S.aware(commit["committed_at"])
        <= saved
        < post
        and saved <= now
        and S.aware(pair["official_quote_at"]) == official
        and S.aware(pair["observed_at"]) == observed,
        "PRE_RACE_QUOTE_TIME_UNPROVEN",
    )
    # Capture uses the production floor-to-whole-minute lead convention.
    lead = int((post - official).total_seconds() // 60)
    S.require(
        pair.get("actual_quote_lead_minutes") == lead
        and pair.get("lead_below_training_range")
        is (lead < reg["minimum_training_lead_minutes"]),
        "LEAD_SUPPORT_METADATA_CHANGED",
    )
    rows = S._field(pair.get("paired"))
    predictions, field = (
        S._field(production.get("predictions")),
        S._field(production.get("field")),
    )
    quote_field = S._field(quote.get("rows"))
    S.require(
        all(
            x.get("values", {}).get("entry_status")
            in {"started", "cancelled", "excluded"}
            for x in quote_field.values()
        ),
        "QUOTE_ENTRY_STATUS_INVALID",
    )
    active = {
        k: v for k, v in quote_field.items() if v["values"]["entry_status"] == "started"
    }
    S.require(
        len(rows) >= 2
        and set(rows) == set(predictions) == set(field) == set(active)
        and type(commit.get("written")) is int
        and commit["written"] == len(rows),
        "PAIRED_FULL_FIELD_CHANGED",
    )
    for key, row in rows.items():
        p, price, forecast = (
            row.get("p_win"),
            row.get("odds"),
            row.get("predicted_payout_ratio"),
        )
        S.require(
            row.get("race_id") == rid
            and predictions[key].get("race_id") == rid
            and _number(p, 0, 1)
            and _number(price, 1)
            and _number(forecast, 1)
            and p == predictions[key].get("p_raw")
            and price
            == predictions[key].get("odds")
            == field[key].get("odds_used")
            == active[key]["values"].get("win_odds"),
            "PAIRED_PROBABILITY_OR_PRICE_CHANGED",
        )
        for arm, amount in (("display", price), ("payout", forecast)):
            selected = row.get(f"{arm}_selected")
            S.require(
                type(selected) is bool and selected == (p * amount > reg["threshold"]),
                "PAIRED_DECISION_CHANGED",
            )
    return pair, production


def _win_payout(official, pair):
    payouts = next(
        x for x in official["source"]["official_receipts"] if x["kind"] == "payouts"
    )
    win = payouts.get("payouts", {}).get("by_bet_type", {}).get("win", {})
    S.require(
        win.get("bet_type") == "win"
        and win.get("error") is None
        and win.get("state") in {"complete", "refund_only"},
        "OFFICIAL_WIN_PAYOUT_UNCONFIRMED",
    )
    labels = S._field(official["labels"])
    rows = S._field(pair["paired"])
    refunds = win.get("refunds")
    S.require(
        isinstance(refunds, list)
        and all(type(n) is int for n in refunds)
        and len(set(refunds)) == len(refunds),
        "OFFICIAL_WIN_REFUNDS_INVALID",
    )
    refunds = set(refunds)
    cancelled = {
        n
        for (_, n), row in labels.items()
        if row["result_status"] in {"cancelled", "excluded"}
    }
    selected_cancelled = {
        n
        for (_, n), row in rows.items()
        if n in cancelled and any(row[f"{arm}_selected"] for arm in ARMS)
    }
    # A horse withdrawn before this quote may never have had a ticket issued.
    # Require explicit official refunds for our selected tickets only, while
    # rejecting any purported refund for a horse that actually started.
    S.require(
        refunds <= cancelled and selected_cancelled <= refunds,
        "OFFICIAL_REFUND_STATUS_MISMATCH",
    )
    S.require(
        set(rows) <= set(labels)
        and all(
            labels[k]["result_status"] in {"cancelled", "excluded"}
            for k in set(labels) - set(rows)
        ),
        "SETTLEMENT_FULL_FIELD_CHANGED",
    )
    winners = {
        n
        for (_, n), row in labels.items()
        if row["result_status"] == "finished" and row.get("finish_order") == 1
    }
    lines = win.get("lines")
    S.require(isinstance(lines, list), "OFFICIAL_WIN_LINES_INVALID")
    values = {}
    for line in lines:
        numbers, amount = line.get("numbers"), line.get("payout_yen")
        S.require(
            isinstance(numbers, list)
            and len(numbers) == 1
            and type(numbers[0]) is int
            and numbers[0] not in values
            and type(amount) is int
            and amount >= 100
            and amount % 10 == 0,
            "OFFICIAL_WIN_LINES_INVALID",
        )
        values[numbers[0]] = amount
    S.require(
        set(values) == winners
        and not set(values) & refunds
        and (
            (win["state"] == "complete" and bool(winners))
            or (
                win["state"] == "refund_only"
                and not winners
                and cancelled == {n for _, n in labels}
            )
        ),
        "OFFICIAL_WINNER_PAYOUT_MISMATCH",
    )
    return values, refunds


def _empty():
    return {
        "race_exposures": 0,
        "arms": {
            a: {
                "bets": 0,
                "hits": 0,
                "refunds": 0,
                "skipped_races": 0,
                "stake_yen": 0,
                "return_yen": 0,
                "profit_yen": 0,
            }
            for a in ARMS
        },
    }


def _merge(target, value):
    target["race_exposures"] += value["race_exposures"]
    for arm in ARMS:
        for key in target["arms"][arm]:
            target["arms"][arm][key] += value["arms"][arm][key]


def _ratios(value):
    for arm in value["arms"].values():
        arm["roi"] = arm["return_yen"] / arm["stake_yen"] if arm["stake_yen"] else None
        arm["hit_rate"] = arm["hits"] / arm["bets"] if arm["bets"] else None
    return value


def _score(pair, values, refunds, stake):
    result = _empty()
    result["race_exposures"] = 1
    for arm in ARMS:
        tickets = [r for r in pair["paired"] if r[f"{arm}_selected"]]
        counts = result["arms"][arm]
        counts["bets"] = len(tickets)
        counts["hits"] = sum(r["horse_number"] in values for r in tickets)
        counts["refunds"] = sum(r["horse_number"] in refunds for r in tickets)
        counts["skipped_races"] = int(not tickets)
        counts["stake_yen"] = stake * len(tickets)
        counts["return_yen"] = sum(
            stake
            if r["horse_number"] in refunds
            else values.get(r["horse_number"], 0) * (stake // 100)
            for r in tickets
        )
        counts["profit_yen"] = counts["return_yen"] - counts["stake_yen"]
    return result


def evaluate(base, service, reg, now):
    """Return plain JSON data; never write files or query services or databases.

    Unconfirmed or invalid evidence remains explicitly unscored. Both arms always
    share one verified race/horizon and the original (unnormalized) probabilities.
    """
    base, service, now = Path(base).absolute(), Path(service).absolute(), S.aware(now)
    S.require(
        isinstance(reg, dict)
        and S.SHA.fullmatch(str(reg.get("registration_sha")))
        and reg.get("threshold") == 1.2
        and type(reg.get("stake_yen")) is int
        and reg["stake_yen"] == 100
        and tuple(reg.get("offsets_minutes", ())) == OFFSETS
        and isinstance(reg.get("baseline_policies"), dict)
        and reg["baseline_policies"],
        "REGISTERED_PROTOCOL_REQUIRED",
    )
    S.require(
        not any(
            p.is_symlink() for root in (base, service) for p in (root, *root.parents)
        ),
        "EVIDENCE_ROOT_SYMLINK",
    )
    refs, outcomes, days = {}, [], {}
    slots = {str(o): _empty() for o in OFFSETS}
    on_time_slots = {str(o): _empty() for o in OFFSETS}
    combined, unique_races, seen = _empty(), set(), set()
    settlements = {}
    for path in sorted((base / "pairs").glob("*/*.json")):
        record = {"path": str(path), "status": "UNCONFIRMED"}
        try:
            pair, production = _validate_pair(path, service, reg, now, refs)
            day, rid, offset = (
                pair["race_date"],
                pair["race_id"],
                pair["offset_minutes"],
            )
            record.update(
                race_date=day,
                race_id=rid,
                offset_minutes=offset,
                actual_quote_lead_minutes=pair["actual_quote_lead_minutes"],
                quote_matches_planned_minute=pair["actual_quote_lead_minutes"] == offset,
                lead_below_training_range=pair["lead_below_training_range"],
            )
            key = day, rid, offset
            S.require(key not in seen, "DUPLICATE_RACE_HORIZON")
            seen.add(key)
            if (day, rid) not in settlements:
                candidates = []
                for marker_path in sorted(
                    (service / day).rglob("settlement-receipt.committed.json")
                ):
                    marker = S.read(marker_path, "commit_sha", refs=refs)
                    if marker.get("race_id") == rid:
                        out = marker_path.parent
                        _inside(marker_path, service)
                        candidates.append(
                            S._settlement(
                                day,
                                rid,
                                out,
                                out / "settlement-source.json",
                                marker_path,
                                now,
                                refs,
                            )
                        )
                settlements[day, rid] = candidates
            candidates = settlements[day, rid]
            S.require(candidates, "OFFICIAL_SETTLEMENT_NOT_COMMITTED")
            expected = None
            for official in candidates:
                S.require(
                    official["post"] == S.aware(pair["scheduled_post_at"]),
                    "POST_TIME_CHANGED",
                )
                S.require(
                    official["source"]["entry_receipt_sha"]
                    == production["entry_receipt_sha"],
                    "SETTLEMENT_ENTRY_BINDING_CHANGED",
                )
                values, refunds = _win_payout(official, pair)
                signature = official["label_sha"], values, refunds
                S.require(
                    expected is None or signature == expected,
                    "OFFICIAL_SETTLEMENTS_CONFLICT",
                )
                expected = signature
            value = _score(pair, values, refunds, reg["stake_yen"])
            _merge(slots[str(offset)], value)
            if record["quote_matches_planned_minute"]:
                _merge(on_time_slots[str(offset)], value)
            daily = days.setdefault(day, {str(o): _empty() for o in OFFSETS})
            _merge(daily[str(offset)], value)
            _merge(combined, value)
            unique_races.add((day, rid))
            record.update(status="SCORED", result=_ratios(value))
        except S.ScoreRefused as exc:
            record["reason"] = str(exc)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            StopIteration,
        ):
            record["reason"] = "MALFORMED_OR_MISSING_EVIDENCE"
        outcomes.append(record)
    scored = sum(r["status"] == "SCORED" for r in outcomes)
    return {
        "status": "NO_PAIRED_RECORDS"
        if not outcomes
        else "SCORED"
        if scored == len(outcomes)
        else "PARTIALLY_UNCONFIRMED",
        "registration_sha": reg["registration_sha"],
        "as_of": now.isoformat(),
        "settlement_basis": "OFFICIAL_JRA_WIN_PAYOUT_JPY_PER_100_YEN_AND_REFUNDS",
        "captured_pairs": len(outcomes),
        "scored_pairs": scored,
        "unconfirmed_pairs": len(outcomes) - scored,
        "unique_scored_races": len(unique_races),
        "slots": {o: _ratios(v) for o, v in slots.items()},
        "matching_planned_minute_slots": {o: _ratios(v) for o, v in on_time_slots.items()},
        "days": {
            d: {o: _ratios(v) for o, v in groups.items()} for d, groups in days.items()
        },
        "all_offsets_repeated_exposures": {
            "interpretation": "REPEATED_RACE_EXPOSURES_NOT_INDEPENDENT_RACES_OR_A_COMBINED_STRATEGY",
            **_ratios(combined),
        },
        "pairs": outcomes,
        "physical_references": refs,
        "new_fits": 0,
        "database_writes": 0,
        "network_requests": 0,
    }
