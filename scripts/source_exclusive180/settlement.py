"""Insert official settlement facts into an already staged native field, atomically.

No connection, fetch, aliases, ID mappings, planned-person substitution or model
work occurs here. Caller owns the outer transaction and must publish the returned
receipt only after commit. A correction/conflict is refused rather than updated.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
import hashlib
import inspect
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from sqlalchemy import select

from horseracing_db.models.core import Race, RaceHorse, RaceResult
from horseracing_db.models.market import OfficialWinPayout, RaceLaps
from horseracing_db.models.provenance import (
    RaceFieldProvenance,
    RaceHorseFieldProvenance,
)
from horseracing_scrape.jra.parse.results import parse_results_day
from horseracing_scrape.jra.parse.payouts import parse_payouts_day
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
)

from scripts.source_exclusive180.serving_policy import validate_serving_policy

JST = dt.timezone(dt.timedelta(hours=9))
SHA = re.compile(r"[a-f0-9]{64}")
KEY = re.compile(r"[0-9]{10}")
TIME = re.compile(r"(\d{1,2}):([0-5]\d)\.(\d{1,3})")
RESULT = {"finished", "stopped", "disqualified"}
NONSTART = {"cancelled", "excluded"}
ALLOWED = {"jrdb", "jra_official"}
JRA_JOCKEY_DISPLAY = ("jra_jockey_name", "jra_jockey_weight")


class SettlementNotReady(ValueError):
    pass


def require(value, reason):
    if not value:
        raise SettlementNotReady(reason)


def aware(value):
    try:
        stamp = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
        require(
            isinstance(stamp, dt.datetime)
            and stamp.tzinfo is not None
            and stamp.utcoffset() is not None,
            "SETTLEMENT_AWARE_TIME_REQUIRED",
        )
        return stamp
    except (ValueError, TypeError):
        raise SettlementNotReady("SETTLEMENT_AWARE_TIME_REQUIRED") from None


def _day(value):
    return value if type(value) is dt.date else dt.date.fromisoformat(value)


def _time(value):
    require(isinstance(value, str), "SETTLEMENT_FINISH_TIME_REQUIRED")
    m = TIME.fullmatch(value)
    require(m is not None, "SETTLEMENT_FINISH_TIME_INVALID")
    seconds = Decimal(m[1]) * 60 + Decimal(m[2]) + Decimal("0." + m[3])
    require(seconds > 0, "SETTLEMENT_FINISH_TIME_INVALID")
    return dt.timedelta(microseconds=int(seconds * 1000000))


def _number(value, reason, *, allow_none=True):
    if value is None and allow_none:
        return None
    require(
        type(value) in (int, float, Decimal)
        and math.isfinite(float(value))
        and value >= 0,
        reason,
    )
    return Decimal(str(value))


def _receipt(value, pin, kind, policy_sha, now):
    require(
        isinstance(value, dict)
        and SHA.fullmatch(str(pin)) is not None
        and identity_sha(value) == pin,
        "SETTLEMENT_RECEIPT_CHANGED",
    )
    require(
        value.get("source_contract_version") == VERSION
        and value.get("source_contract_sha") == CONTRACT_SHA
        and value.get("source") == "jra_official"
        and value.get("kind") == kind
        and value.get("block_state") == "published",
        "SETTLEMENT_PUBLISHED_OFFICIAL_REQUIRED",
    )
    require(
        value.get("source_policy_sha256") == policy_sha
        and SHA.fullmatch(str(value.get("body_sha256"))) is not None,
        "SETTLEMENT_SOURCE_PIN_REQUIRED",
    )
    url = urlsplit(value.get("source_url", ""))
    require(
        url.scheme == "https"
        and url.hostname in {"jra.go.jp", "www.jra.go.jp"}
        and url.username is None
        and url.password is None
        and url.port in (None, 443),
        "SETTLEMENT_OFFICIAL_ORIGIN_REQUIRED",
    )
    parser = parse_results_day if kind == "results" else parse_payouts_day
    path = inspect.getsourcefile(parser)
    require(
        value.get("parser_source_sha256")
        == {kind: hashlib.sha256(Path(path).read_bytes()).hexdigest()},
        "SETTLEMENT_PARSER_SOURCE_CHANGED",
    )
    observed = aware(value.get("observed_at"))
    require(observed <= now, "SETTLEMENT_FUTURE_OBSERVATION")
    return observed


def _prepare(entry, entry_pin, receipts, pins, policy, policy_sha, now):
    validate_serving_policy(policy)
    require(
        policy.get("collection_paused") is False
        and SHA.fullmatch(str(policy_sha)) is not None,
        "SETTLEMENT_SOURCE_POLICY_REQUIRED",
    )
    require(
        isinstance(entry, dict)
        and identity_sha(entry) == entry_pin
        and SHA.fullmatch(str(entry_pin)) is not None,
        "SETTLEMENT_ENTRY_RECEIPT_CHANGED",
    )
    require(
        entry.get("source_contract_version") == VERSION
        and entry.get("source_contract_sha") == CONTRACT_SHA
        and entry.get("decode_profile") == "jrdb_canonical"
        and entry.get("legacy_mapping_dependency") is False
        and entry.get("status") in {"STAGED", "COMMITTED"},
        "SETTLEMENT_NATIVE_ENTRY_REQUIRED",
    )
    raw = entry.get("raw_sha256", {})
    require(
        set(raw) == {"BAC", "KYI", "UKC"}
        and all(SHA.fullmatch(str(v)) for v in raw.values()),
        "SETTLEMENT_NATIVE_RAW_PINS_REQUIRED",
    )
    rows = entry.get("native_rows", [])
    require(
        rows
        and len(rows) == entry.get("entries")
        and len({r["race_id"] for r in rows}) == entry.get("races"),
        "SETTLEMENT_NATIVE_FIELD_INCOMPLETE",
    )
    day = _day(entry["day"])
    entry_observed = aware(entry.get("observed_at"))
    require(
        day <= now.astimezone(JST).date()
        and entry_observed <= now
        and day.isoformat() in policy.get("capture_only_dates", []),
        "SETTLEMENT_DAY_NOT_APPROVED",
    )
    fields = {}
    for row in rows:
        rid, hid, n = row["race_id"], row["horse_id"], row["horse_number"]
        require(
            isinstance(rid, str)
            and re.fullmatch(r"[0-9]{12}", rid)
            and isinstance(hid, str)
            and KEY.fullmatch(hid)
            and type(n) is int
            and 1 <= n <= 18
            and _day(row["race_date"]) == day,
            "SETTLEMENT_CANONICAL_KEYS_REQUIRED",
        )
        field = fields.setdefault(rid, {})
        require(
            n not in field and hid not in field.values(),
            "SETTLEMENT_NATIVE_FIELD_AMBIGUOUS",
        )
        field[n] = hid
    require(
        len(receipts) == len(pins) and len(set(pins)) == len(pins) and receipts,
        "SETTLEMENT_RECEIPT_SET_INVALID",
    )
    grouped = {}
    for value, pin in zip(receipts, pins, strict=True):
        kind = value.get("kind")
        require(kind in {"results", "payouts"}, "SETTLEMENT_KIND_INVALID")
        observed = _receipt(value, pin, kind, policy_sha, now)
        rid = value["race_id"]
        require(
            rid in fields and _day(value["race_date"]) == day,
            "SETTLEMENT_SCOPE_DIFFERS",
        )
        require(
            kind not in grouped.setdefault(rid, {}), "SETTLEMENT_RACE_RECEIPT_AMBIGUOUS"
        )
        grouped[rid][kind] = (value, pin, observed)
    prepared = {}
    for rid, pair in grouped.items():
        require(
            set(pair) == {"results", "payouts"},
            "SETTLEMENT_RESULT_PAYOUT_PAIR_REQUIRED",
        )
        result, rpin, observed = pair["results"]
        pay, ppin, pobserved = pair["payouts"]
        field = fields[rid]
        header = result.get("race_header", {})
        post = aware(header.get("post_time"))
        require(
            header.get("race_id") == rid
            and _day(header.get("race_date")) == day
            and post.astimezone(JST).date() == day
            and post < observed
            and post < pobserved
            and post < now,
            "SETTLEMENT_NOT_AFTER_OFFICIAL_POST",
        )
        require(entry_observed < post, "SETTLEMENT_ENTRY_NOT_PRE_RACE")
        supplied = result.get("rows", [])
        values = {}
        nonstarted = set()
        finished = []
        for row in supplied:
            hid, n, v = row["horse_id"], row["horse_number"], row["values"]
            require(
                type(n) is int
                and n in field
                and field[n] == hid
                and n not in values
                and v.get("horse_id") == hid
                and v.get("horse_number") in (None, n),
                "SETTLEMENT_OFFICIAL_FIELD_DIFFERS",
            )
            status, rank = v.get("result_status"), v.get("finish_order")
            require(status in RESULT | NONSTART, "SETTLEMENT_RESULT_STATUS_INVALID")
            if status == "finished":
                require(
                    type(rank) is int and 1 <= rank <= len(field),
                    "SETTLEMENT_FINISH_ORDER_INVALID",
                )
                timed = _time(v.get("finish_time"))
                finished.append((rank, timed, n))
            else:
                require(
                    rank is None and v.get("finish_time") is None,
                    "SETTLEMENT_NONFINISHER_HAS_RANK",
                )
                timed = None
            corners = v.get("corner_orders")
            require(
                corners is None
                or isinstance(corners, (list, tuple))
                and all(isinstance(x, str) for x in corners),
                "SETTLEMENT_CORNER_VALUES_INVALID",
            )
            weight, weight_diff = v.get("weight"), v.get("weight_diff")
            require(
                (weight is None and weight_diff is None)
                or (
                    type(weight) is int and weight > 0
                    and (weight_diff is None or type(weight_diff) is int)
                ),
                "SETTLEMENT_BODY_WEIGHT_INVALID",
            )
            jockey_name = v.get("jockey_name")
            require(
                jockey_name is None or isinstance(jockey_name, str) and bool(jockey_name.strip()),
                "SETTLEMENT_JOCKEY_NAME_INVALID",
            )
            values[n] = {
                "status": status,
                "rank": rank,
                "time": timed,
                "last_3f": _number(v.get("last_3f"), "SETTLEMENT_LAST3F_INVALID"),
                "corners": list(corners) if corners else None,
                "body_weight": (weight, weight_diff),
                "jra_jockey_name": jockey_name.strip() if jockey_name is not None else None,
                "jra_jockey_weight": _number(
                    v.get("jockey_weight"), "SETTLEMENT_JOCKEY_WEIGHT_INVALID"
                ),
            }
            if status in NONSTART:
                nonstarted.add(n)
        require(
            set(values) == set(field) and len(supplied) == len(field) and finished,
            "SETTLEMENT_COMPLETE_FIELD_REQUIRED",
        )
        rank_counts = {}
        for rank, _t, _n in sorted(finished):
            rank_counts[rank] = rank_counts.get(rank, 0) + 1
        position = 1
        for rank, count in sorted(rank_counts.items()):
            require(rank == position, "SETTLEMENT_RANK_SEQUENCE_INVALID")
            position += count
        winners = {n for rank, _t, n in finished if rank == 1}
        winner_time = min(t for rank, t, _n in finished if rank == 1)
        require(
            all(t >= winner_time for _rank, t, _n in finished),
            "SETTLEMENT_RESULT_TIME_ORDER_INVALID",
        )
        rr = {}
        for n, v in values.items():
            if v["status"] not in RESULT:
                continue
            rr[field[n]] = dict(
                finish_order=v["rank"],
                finish_time=v["time"],
                finish_time_diff=v["time"] - winner_time if v["time"] else None,
                corner_orders=v["corners"],
                last_3f=v["last_3f"],
                first_3f=None,
                result_status=v["status"],
                **{column: v[column] for column in JRA_JOCKEY_DISPLAY},
            )
        win = pay.get("payouts", {}).get("by_bet_type", {}).get("win", {})
        require(
            win.get("state") == "complete"
            and win.get("bet_type") == "win"
            and not win.get("error"),
            "SETTLEMENT_WIN_PAYOUT_NOT_COMPLETE",
        )
        payouts = {}
        for line in win.get("lines", []):
            nums, amount = line.get("numbers"), line.get("payout_yen")
            require(
                isinstance(nums, (list, tuple))
                and len(nums) == 1
                and type(nums[0]) is int
                and nums[0] in winners
                and nums[0] not in payouts
                and type(amount) is int
                and amount >= 100,
                "SETTLEMENT_WIN_PAYOUT_INVALID",
            )
            payouts[nums[0]] = amount
        require(
            set(payouts) == winners and set(win.get("refunds", [])) <= nonstarted,
            "SETTLEMENT_WINNERS_PAYOUTS_DIFFER",
        )
        laps = result.get("lap_times", [])
        require(
            isinstance(laps, (list, tuple))
            and all(
                type(v) in (int, float) and math.isfinite(v) and v > 0 for v in laps
            ),
            "SETTLEMENT_LAPS_INVALID",
        )
        lap = None
        if laps:
            distance = header.get("distance")
            require(
                type(distance) is int
                and distance > 0
                and len(laps) == math.ceil(distance / 200),
                "SETTLEMENT_LAP_FIELD_INCOMPLETE",
            )
            lap = dict(
                lap_times=list(laps),
                pace_first_3f=sum(Decimal(str(v)) for v in laps[:3])
                if distance % 200 == 0 and len(laps) >= 3
                else None,
                pace_last_3f=_number(
                    result.get("pace_last_3f"), "SETTLEMENT_PACE_INVALID"
                ),
                source="jra_official",
            )
        prepared[rid] = dict(
            field=field,
            values=values,
            results=rr,
            payouts=payouts,
            laps=lap,
            observed=observed,
            payout_observed=pobserved,
            post=post,
            result_pin=rpin,
            payout_pin=ppin,
            result_body_sha=result["body_sha256"],
            payout_body_sha=pay["body_sha256"],
        )
    return day, prepared


def _same(row, values):
    return all(getattr(row, k) == v for k, v in values.items())


def _proof(session, model, keys, observed):
    row = session.get(model, keys)
    if row is None:
        session.add(model(**keys, source="jra_official", observed_at=observed))
    else:
        require(row.source in ALLOWED, "SETTLEMENT_LEGACY_PROVENANCE_REFUSED")
        row.source = "jra_official"
        row.observed_at = observed


def _fill_body_weights(session, entries, horse_proofs, prepared):
    filled = 0
    for entry in entries:
        result = prepared["values"][entry.horse_number]
        weight, weight_diff = result["body_weight"]
        if (
            result["status"] not in RESULT
            or weight is None
            or entry.weight is not None
            or entry.weight_diff is not None
            or (entry.horse_id, "body_weight") in horse_proofs
        ):
            continue
        entry.weight, entry.weight_diff = weight, weight_diff
        _proof(
            session,
            RaceHorseFieldProvenance,
            dict(race_id=entry.race_id, horse_id=entry.horse_id, field_group="body_weight"),
            prepared["observed"],
        )
        filled += 1
    return filled


def write_native_settlement(
    session,
    *,
    settlement_receipts,
    expected_receipt_shas,
    entry_receipt,
    expected_entry_receipt_sha,
    policy,
    expected_policy_sha,
    clock,
):
    """Stage all requested races or none; caller commits and writes a commit marker.

    Cancellation/exclusion creates no RaceResult. Unlinked actual people are NA;
    original scheduled JRDB codes remain in the immutable entry receipt only.
    """
    require(
        not session.new and not session.dirty and not session.deleted,
        "SETTLEMENT_CLEAN_SESSION_REQUIRED",
    )
    now = aware(clock())
    day, prepared = _prepare(
        entry_receipt,
        expected_entry_receipt_sha,
        settlement_receipts,
        expected_receipt_shas,
        policy,
        expected_policy_sha,
        now,
    )
    writes = 0
    result_rows_enriched = 0
    last_3f_filled = 0
    body_weight_rows_filled = 0
    reused = []
    with session.begin_nested():
        for rid, p in sorted(prepared.items()):
            race = session.scalar(
                select(Race).where(Race.race_id == rid).with_for_update()
            )
            require(
                race is not None and race.race_date == day,
                "SETTLEMENT_NATIVE_RACE_MISSING",
            )
            entries = list(
                session.scalars(select(RaceHorse).where(RaceHorse.race_id == rid))
            )
            require(
                {e.horse_number: e.horse_id for e in entries} == p["field"]
                and len(entries) == len(p["field"]),
                "SETTLEMENT_DATABASE_FIELD_DIFFERS",
            )
            hp = list(
                session.scalars(
                    select(RaceHorseFieldProvenance).where(
                        RaceHorseFieldProvenance.race_id == rid
                    )
                )
            )
            rp = list(
                session.scalars(
                    select(RaceFieldProvenance).where(
                        RaceFieldProvenance.race_id == rid
                    )
                )
            )
            require(
                all(x.source in ALLOWED for x in hp + rp),
                "SETTLEMENT_LEGACY_PROVENANCE_REFUSED",
            )
            hm = {(x.horse_id, x.field_group): x for x in hp}
            rm = {x.field_group: x for x in rp}
            require(
                "race_static" in rm
                and rm["race_static"].source in ALLOWED
                and all(
                    (e.horse_id, "entry_static") in hm
                    and hm[e.horse_id, "entry_static"].source == "jrdb"
                    for e in entries
                ),
                "SETTLEMENT_NATIVE_ENTRY_PROOF_REQUIRED",
            )
            old = list(
                session.scalars(select(RaceResult).where(RaceResult.race_id == rid))
            )
            oldpay = list(
                session.scalars(
                    select(OfficialWinPayout).where(OfficialWinPayout.race_id == rid)
                )
            )
            oldlap = session.get(RaceLaps, rid)
            if old or oldpay or oldlap:
                require(
                    "results" in rm
                    and rm["results"].source == "jra_official"
                    and "win_payouts" in rm
                    and rm["win_payouts"].source == "jra_official"
                    and {r.horse_id for r in old} == set(p["results"])
                    and {r.horse_number: r.payout_yen for r in oldpay} == p["payouts"]
                    and all(r.source == "jra_official_result" for r in oldpay),
                    "SETTLEMENT_EXISTING_OR_PARTIAL_RESULTS_REFUSED",
                )
                require(
                    (oldlap is None and "laps" not in rm)
                    or (oldlap is not None and "laps" in rm and rm["laps"].source == "jra_official"),
                    "SETTLEMENT_EXISTING_LAP_PROOF_MISSING",
                )
                pending_details = []
                for row in old:
                    values = p["results"][row.horse_id]
                    fills = {
                        field: values[field]
                        for field in ("last_3f", "corner_orders", *JRA_JOCKEY_DISPLAY)
                        if getattr(row, field) is None and values[field] is not None
                    }
                    if fills:
                        pending_details.append((row, fills))
                    existing_values = {
                        key: None if key in fills else value for key, value in values.items()
                    }
                    for field in JRA_JOCKEY_DISPLAY:
                        if values[field] is None:
                            existing_values[field] = getattr(row, field)
                    require(_same(row, existing_values), "SETTLEMENT_EXISTING_FACTS_DIFFER")
                require(
                    all(
                        e.entry_status
                        == (
                            "started"
                            if p["values"][e.horse_number]["status"] in RESULT
                            else p["values"][e.horse_number]["status"]
                        )
                        and e.jockey_id is None
                        and e.trainer_id is None
                        and all(
                            (e.horse_id, k) in hm
                            and hm[e.horse_id, k].source == "jra_official"
                            for k in ("jockey", "trainer")
                        )
                        for e in entries
                    ),
                    "SETTLEMENT_EXISTING_FACTS_DIFFER",
                )
                require(
                    oldlap is None or p["laps"] is not None and _same(oldlap, p["laps"]),
                    "SETTLEMENT_EXISTING_LAPS_DIFFER",
                )
                if oldlap is None and p["laps"] is not None:
                    session.add(RaceLaps(race_id=rid, **p["laps"]))
                    writes += 1
                    _proof(
                        session, RaceFieldProvenance, dict(race_id=rid, field_group="laps"),
                        p["observed"],
                    )
                for row, fills in pending_details:
                    for field, value in fills.items():
                        setattr(row, field, value)
                    last_3f_filled += int("last_3f" in fills)
                result_rows_enriched += len(pending_details)
                body_weight_rows_filled += _fill_body_weights(session, entries, hm, p)
                reused.append(rid)
                continue
            require(
                not {"results", "win_payouts", "laps"}.intersection(rm),
                "SETTLEMENT_ORPHANED_RESULT_PROOF_REFUSED",
            )
            require(aware(clock()) >= now, "SETTLEMENT_CLOCK_REVERSED")
            for e in entries:
                status = p["values"][e.horse_number]["status"]
                newstatus = "started" if status in RESULT else status
                require(
                    not (e.entry_status in NONSTART and newstatus == "started"),
                    "SETTLEMENT_CANCELLATION_REVERSAL_REFUSED",
                )
                e.entry_status = newstatus
                e.jockey_id = e.trainer_id = None
                for group in ("entry_status", "jockey", "trainer"):
                    _proof(
                        session,
                        RaceHorseFieldProvenance,
                        dict(race_id=rid, horse_id=e.horse_id, field_group=group),
                        p["observed"],
                    )
            for hid, values in p["results"].items():
                session.add(RaceResult(race_id=rid, horse_id=hid, **values))
                writes += 1
            for number, amount in p["payouts"].items():
                session.add(
                    OfficialWinPayout(
                        race_id=rid,
                        horse_number=number,
                        payout_yen=amount,
                        source="jra_official_result",
                        observed_at=p["payout_observed"],
                        html_sha256=p["payout_body_sha"],
                    )
                )
                writes += 1
            if p["laps"] is not None:
                session.add(RaceLaps(race_id=rid, **p["laps"]))
                writes += 1
                _proof(
                    session,
                    RaceFieldProvenance,
                    dict(race_id=rid, field_group="laps"),
                    p["observed"],
                )
            for group, observed in [
                ("results", p["observed"]),
                ("win_payouts", p["payout_observed"]),
            ]:
                _proof(
                    session,
                    RaceFieldProvenance,
                    dict(race_id=rid, field_group=group),
                    observed,
                )
            body_weight_rows_filled += _fill_body_weights(session, entries, hm, p)
        session.flush()
    receipt = {
        "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_WRITE_V1",
        "status": "STAGED",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "entry_receipt_sha": expected_entry_receipt_sha,
        "official_receipt_shas": list(expected_receipt_shas),
        "source_policy_sha256": expected_policy_sha,
        "payout_unit": "JPY_PER_100_YEN",
        "fact_rows_inserted": writes,
        "result_rows_enriched": result_rows_enriched,
        "last_3f_rows_filled": last_3f_filled,
        "body_weight_rows_filled": body_weight_rows_filled,
        "reused_races": reused,
        "race_ids": sorted(prepared),
        "actual_people": "UNRESOLVED_NATIVE_IDS_ARE_NULL",
        "field": [
            {
                "race_id": rid,
                "horse_id": hid,
                "horse_number": n,
                "result_status": p["values"][n]["status"],
                "finish_order": p["values"][n]["rank"],
                "jockey_id": None,
                "trainer_id": None,
                "payout_yen": p["payouts"].get(n),
            }
            for rid, p in sorted(prepared.items())
            for n, hid in sorted(p["field"].items())
        ],
        "source_bodies": {
            rid: {"results": p["result_body_sha"], "payouts": p["payout_body_sha"]}
            for rid, p in prepared.items()
        },
        "legacy_results_modified": 0,
        "prediction_rows_written": 0,
        "decision_rows_written": 0,
        "purchase_rows_written": 0,
        "horse_rows_written": 0,
        "requests_sent": 0,
        "new_fits": 0,
    }
    receipt["receipt_sha"] = identity_sha(receipt)
    return receipt
