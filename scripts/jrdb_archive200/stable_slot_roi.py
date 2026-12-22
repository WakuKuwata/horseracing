"""Replay 1,000 purchase rules per slot using fixed JRDB probabilities and JRA settlements."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import datetime as dt
from decimal import Decimal
import itertools
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from horseracing_eval import stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_clr_shadow199.score import _settlement
from scripts.jrdb_morning184 import common as c

from . import candidate_sources, stable_slot_search as base

ROOT = base.ROOT
SERVICE = ROOT / "artifacts/source-exclusive180/service"
SLOTS = base.SLOTS
JST = base.morning.JST
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError)
NONSTARTERS = {"cancelled", "excluded"}
MARKETS = ("win", "place_low", "place_range_weighted", "best_per_horse", "both")
FLOORS = (1.05, 1.12, 1.20, 1.30, 1.40)
PORTFOLIOS = {
    "ev_top1": 1,
    "ev_top2": 2,
    "ev_top3": 3,
    "all": None,
    "highest_probability": 1,
}
FILTERS = (
    "any",
    "model_top3",
    "model_4_to_8",
    "model_9_plus",
    "minimum_probability",
    "high_probability",
    "mid_probability",
    "cap_expected_return",
)
AMOUNT = 100
MIN_TRAIN_TICKETS = 12
MIN_TRAIN_RACES = 6
MIN_HOLDOUT_TICKETS = 30
MIN_HOLDOUT_DAYS = 3


def proposals():
    items = []
    for market, floor, portfolio, filter_name in itertools.product(
        MARKETS, FLOORS, PORTFOLIOS, FILTERS
    ):
        rule = {
            "market": market,
            "expected_return_floor": floor,
            "portfolio": portfolio,
            "filter": filter_name,
        }
        items.append({**rule, "rule_id": c.digest(rule)})
    base.REQUIRE(
        len({rule["rule_id"] for rule in items}) == 1000, "SLOT_ROI_RULE_COUNT"
    )
    return items


def _proof_field(probability):
    return {
        (row["horse_id"], row["horse_number"]): tuple(
            row[k] for k in base.serving.PROBABILITIES
        )
        for row in probability
    }


def _saved_morning(active_path, refs):
    replay = base._sealed(base.REPLAY, "morning_sha")
    source = base.refine.rank._manifest(base.MORNING, "jrdb-morning-dataset-v1")
    base.REQUIRE(
        replay["odd_prices_at_target_used"] is False
        and replay["morning_manifest"] == c.file_sha(base.MORNING),
        "SLOT_ROI_MORNING_CHANGED",
    )
    rows = base.refine.rank._read(
        base.REPLAY, replay["files"]["morning-features.parquet"], None
    )
    rows = rows.sort_values(base.KEYS).reset_index(drop=True)
    history = base._sealed(base.refine.RELEASE / "manifest.json", "release_sha")
    archive_at = stable_slots.instant(history["archive_ready_at"])
    members_by_date = defaultdict(dict)
    for member in candidate_sources.morning_members(
        ROOT, base.forecast.KINDS, lambda _: False
    ):
        members_by_date[member.day.isoformat()][member.source_id] = member
    pins = {}
    ready = {}
    for day, frame in rows.groupby("race_date"):
        evidence = source["days"][day]
        deadline = stable_slots.instant(evidence["cutoff"])
        lag_date = (dt.date.fromisoformat(day) - dt.timedelta(days=7)).isoformat()
        references = evidence["morning_sources"]
        base.REQUIRE(set(references) == base.forecast.KINDS, "SLOT_ROI_MORNING_KINDS")
        for kind, ref in references.items():
            member = members_by_date[day][ref["source_id"]]
            base.REQUIRE(
                base.morning.reference(member) == ref and member.kind == kind,
                "SLOT_ROI_MORNING_MEMBER",
            )
        histories = evidence["history_sources"] + replay["recent_formal_sources"][day]
        base.REQUIRE(
            all(ref["data_date"] <= lag_date for ref in histories),
            "SLOT_ROI_HISTORY_DATE",
        )
        latest = max(
            archive_at,
            *(
                stable_slots.instant(ref["available_at"])
                for ref in [*references.values(), *histories]
            ),
        )
        base.REQUIRE(latest <= deadline, "SLOT_ROI_REPLAY_VINTAGE")
        raw = tuple(
            base.ApprovedRaw(
                kind,
                f"{kind}{dt.date.fromisoformat(day):%y%m%d}.txt",
                members_by_date[day][ref["source_id"]].raw,
                ref["member_sha256"],
            )
            for kind, ref in references.items()
            if kind in base.morning.KINDS
        )
        declared = base._prepare(
            base.NativeEntryBundle(dt.date.fromisoformat(day), raw),
            dt.date.fromisoformat(day),
        )
        for rid, field in frame.groupby("race_id"):
            program, entries = declared[rid]
            active = {
                (horse, entry.horse_number)
                for entry, _, horse, *_ in entries
                if not entry.cancelled
            }
            base.REQUIRE(
                set(field[base.KEYS[2:]].itertuples(index=False, name=None)) == active,
                "SLOT_ROI_MORNING_FIELD",
            )
            ready[day, rid] = (
                latest,
                dt.datetime.combine(dt.date.fromisoformat(day), program.post_time, JST),
            )
        pins[day] = {
            "ready_at": latest.isoformat(),
            "morning": references,
            "earlier_sed": histories,
        }
    spec = c.read(active_path.with_name("model-inputs.json"))
    raw = base._read_predictions(rows, spec, active_path.with_name("model.txt"))
    layout = base.refine.odds.sizes_from_ids(rows.race_id.to_numpy())
    values = base.refine._marginals(raw, layout, spec["temperatures"])
    forecasts = rows[base.KEYS].assign(
        **dict(zip(base.serving.PROBABILITIES, values.T, strict=True))
    )
    result = {
        key: _proof_field(part.to_dict("records"))
        for key, part in forecasts.groupby(base.KEYS[:2], sort=True)
    }
    refs.update(
        {
            str(path): c.file_sha(path)
            for path in (
                base.REPLAY,
                base.MORNING,
                base.refine.RELEASE / "manifest.json",
            )
        }
    )
    return result, ready, pins


def _outcome(day, rid, now):
    paths = sorted(
        (SERVICE / day / "automatic184").glob(
            f"results-{rid}-*/settlement-receipt.committed.json"
        )
    )
    verified = []
    for path in paths:
        try:
            refs = {}
            proof = _settlement(
                day,
                rid,
                path.parent,
                path.with_name("settlement-source.json"),
                path,
                now,
                refs,
            )
            verified.append(
                (stable_slots.instant(proof["marker"]["committed_at"]), proof, refs)
            )
        except ERRORS:
            continue
    return max(verified, key=lambda row: row[0])[1:] if verified else None


def _market_payout(proof, keys, market, depth):
    # Full official field binds post-quote scratches to the exact selections.
    labels = {(row["horse_id"], row["horse_number"]): row for row in proof["labels"]}
    starters = {
        key for key, row in labels.items() if row["result_status"] not in NONSTARTERS
    }
    if not starters <= keys <= labels.keys():
        return None
    numbers = {n for _, n in keys}
    if market == "place" and depth is None:
        return None
    source = next(
        r for r in proof["source"]["official_receipts"] if r["kind"] == "payouts"
    )
    block = source["payouts"]["by_bet_type"].get(market) or {}
    state = block.get("state")
    if state != "complete":
        return None
    line = {}
    for item in block["lines"]:
        if len(item["numbers"]) != 1:
            return None
        (n,) = item["numbers"]
        yen = item["payout_yen"]
        if n not in numbers or n in line or type(yen) is not int or yen < AMOUNT:
            return None
        line[n] = yen
    winners = {
        key[1]
        for key in starters
        if labels[key]["result_status"] == "finished"
        and labels[key]["finish_order"] is not None
        and labels[key]["finish_order"] <= depth
    }
    if not winners or set(line) != winners:
        return None
    refund = {n for _, n in keys - starters}
    declared_refunds = set(block.get("refunds") or ())
    official_numbers = {n for _, n in labels}
    final_nonstarter_numbers = {n for _, n in labels.keys() - starters}
    if not declared_refunds <= (official_numbers & final_nonstarter_numbers):
        return None
    return {
        n: (AMOUNT, True) if n in refund else (line.get(n, 0), False) for n in numbers
    }


def _quote_paths(day, rid, offset):
    folder = SERVICE / day
    if offset is None:
        return [folder / "automatic1000" / "races" / rid]
    return sorted((folder / "automatic184").glob(f"prediction-{rid}-*-{offset}"))


def _verify_quote_origin(quote):
    url = urlsplit(quote["source_url"])
    base.REQUIRE(
        re.fullmatch("[0-9a-f]{64}", quote["body_sha256"])
        and re.fullmatch("[0-9a-f]{64}", quote["win_odds_receipt_sha"])
        and url.scheme == "https"
        and url.hostname in {"jra.go.jp", "www.jra.go.jp"}
        and url.username is None
        and url.password is None
        and url.port in (None, 443),
        "SLOT_ROI_QUOTE_ORIGIN_INVALID",
    )


def _legacy_morning(path, day, rid, now):
    value = base._sealed(path, "decision_sha")
    quote = value["official_quote"]
    _verify_quote_origin(quote)
    published = stable_slots.instant(value["published_at"])
    official, observed, post, nominal, _ = stable_slots._official(
        quote, day, rid, None, published
    )
    version = value["schema_version"]
    base.REQUIRE(
        value["status"] == "PUBLISHED"
        and value["race_date"] == day.isoformat()
        and value["race_id"] == rid
        and stable_slots.instant(value["nominal_time"]) == nominal
        and stable_slots.instant(value["scheduled_post_at"]) == post
        and stable_slots.instant(value["prediction_as_of"]) == observed
        and observed
        <= stable_slots.instant(value["computation_started_at"])
        <= published
        <= now
        and quote["win_odds_receipt_sha"] in value["official_receipt_shas"],
        "SLOT_ROI_10AM_CAPTURE_INVALID",
    )
    if version == "jrdb-10am-purchase-v2":
        base.REQUIRE(
            official == nominal
            and observed < nominal + dt.timedelta(minutes=4)
            and published < nominal + dt.timedelta(minutes=8),
            "SLOT_ROI_10AM_V2_TIME",
        )
    else:
        timing = value["quote_timing"]
        base.REQUIRE(
            version == "jrdb-10am-purchase-v3"
            and tuple(
                stable_slots.instant(timing[k])
                for k in ("nominal_time", "official_at", "observed_at")
            )
            == (nominal, official, observed),
            "SLOT_ROI_10AM_V3_TIME",
        )
    return quote, published


def _legacy_commit(folder, path, quote, day, rid, observed, now):
    receipt_path = folder / "compute-receipt.json"
    marker = base._sealed(folder / "compute-receipt.committed.json", "commit_sha")
    receipt = base._sealed(receipt_path, "receipt_sha")
    qref = receipt["official_win_place_snapshot"]
    decided = stable_slots.instant(marker["committed_at"])
    base.REQUIRE(
        marker["kind"] == "SOURCE_EXCLUSIVE180_COMMIT_V1"
        and marker["status"] == "COMMITTED"
        and receipt["kind"] == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1"
        and receipt["status"] == "PREPARED"
        and marker["race_id"] == receipt["race_id"] == rid
        and receipt["race_date"] == day.isoformat()
        and marker["receipt_path"] == str(receipt_path)
        and marker["receipt_sha"] == receipt["receipt_sha"]
        and marker["receipt_file_sha"] == c.file_sha(receipt_path)
        and marker["run_id"] == receipt["run_id"]
        and qref["status"] == "CAPTURED"
        and qref["path"] == str(path)
        and qref["file_sha"] == c.file_sha(path)
        and qref["quote_sha"] == quote["quote_sha"]
        and quote["win_odds_receipt_sha"] in receipt["official_receipt_shas"]
        and observed
        <= stable_slots.instant(qref["available_at"])
        <= stable_slots.instant(receipt["computed_at"])
        <= decided
        <= now,
        "SLOT_ROI_QUOTE_COMMIT_INVALID",
    )
    return decided


def _quote_candidates(day, rid, offset, now, active_sha):
    for folder in _quote_paths(day.isoformat(), rid, offset):
        saved = folder / stable_slots.DECISION
        try:
            if saved.is_file():
                value = stable_slots.read_decision(
                    ROOT, saved, day, rid, offset, now=now
                )
                decided = stable_slots.instant(value["decided_at"])
                forecast = (
                    _proof_field(value["rows"])
                    if value["release_sha"] == active_sha
                    else None
                )
                yield value["quote"], decided, saved, "stable_slot", forecast
                continue
            if offset is None:
                path = folder / "decision.json"
                quote, published = _legacy_morning(path, day, rid, now)
                yield quote, published, path, "legacy_bound_quote", None
                continue
            path = folder / "official-win-place-odds.json"
            quote = base._sealed(path, "quote_sha")
            _verify_quote_origin(quote)
            observed = stable_slots.instant(quote["observed_at"])
            base.REQUIRE(
                re.fullmatch(
                    rf"prediction-{re.escape(rid)}-[a-f0-9]{{10}}-{offset}", folder.name
                )
                and quote["event_key"] == folder.name
                and observed <= now,
                "SLOT_ROI_OFFICIAL_CAPTURE_INVALID",
            )
            decision_time = _legacy_commit(folder, path, quote, day, rid, observed, now)
            yield quote, decision_time, path, "legacy_bound_quote", None
        except ERRORS:
            continue


@dataclass(frozen=True)
class Ticket:
    number: int
    market: str
    probability: float
    price_low: float
    price_high: float
    payout: int
    refunded: bool
    model_rank: int
    market_rank: int


@dataclass(frozen=True)
class Race:
    day: str
    race_id: str
    tickets: tuple[Ticket, ...]
    quote_evidence: dict


def _ranks(values, *, descending):
    return {
        key: 1
        + sum(
            other > value if descending else other < value for other in values.values()
        )
        for key, value in values.items()
    }


def _tickets(prices, probs, proof):
    win = _market_payout(proof, prices.keys(), "win", 1)
    if win is None:
        return
    has_ranges = all(
        low is not None and high is not None for _, low, high in prices.values()
    )
    depth = (
        3 if len(prices) >= 8 and has_ranges else None
    )  # same scope as the current stable forecast
    place = _market_payout(proof, prices.keys(), "place", depth)
    if depth is not None and place is None:
        return
    model = _ranks({k: v[0] for k, v in probs.items()}, descending=True)
    market = _ranks({k: v[0] for k, v in prices.items()}, descending=False)
    for key, (win_price, low, high) in sorted(prices.items(), key=lambda v: v[0][1]):
        _, n = key
        p_win, _, p_top3 = probs[key]
        yield Ticket(
            n, "win", p_win, win_price, win_price, *win[n], model[key], market[key]
        )
        if place is not None:
            yield Ticket(
                n, "place", p_top3, low, high, *place[n], model[key], market[key]
            )


def _observation(proofs, replay, ready, slot, offset, key, now, active):
    day, rid = key
    loaded = proofs.get(key)
    if loaded is None:
        return None, "official_settlement_unavailable"
    proof, refs = loaded
    date = dt.date.fromisoformat(day)
    plans = list(_quote_candidates(date, rid, offset, now, active))
    if not plans:
        return None, "no_saved_price_for_slot"
    matches = []
    earliest, expected_post = ready[key]
    for quote, decided, path, binding, saved in plans:
        try:
            official, observed, post, nominal, prices = stable_slots._official(
                quote, date, rid, offset, decided
            )
        except ERRORS:
            continue
        if offset is not None and decided >= post - dt.timedelta(
            minutes=stable_slots.NEXT_OFFSET[offset]
        ):
            continue
        if (
            post != proof["post"]
            or earliest > nominal
            or prices.keys() != replay.keys()
        ):
            continue
        probs = saved if saved is not None else replay
        if probs.keys() != prices.keys():
            continue
        tickets = tuple(_tickets(prices, probs, proof))
        if not tickets:
            continue
        matches.append(
            (
                observed,
                str(path),
                Race(
                    day,
                    rid,
                    tickets,
                    {
                        "slot": slot,
                        "nominal_at": nominal.isoformat(),
                        "official_at": official.isoformat(),
                        "observed_at": observed.isoformat(),
                        "observed_lag_seconds": (observed - nominal).total_seconds(),
                        "decision_at": decided.isoformat(),
                        "decision_lag_seconds": (decided - nominal).total_seconds(),
                        "post_at": post.isoformat(),
                        "bac_post_changed": post != expected_post,
                        "exact_10am_official_display": offset is None
                        and official == nominal,
                        "forecast": "saved_active_decision"
                        if saved is not None
                        else "fixed_jrdb_model_offline_replay",
                        "binding": binding,
                        "quote_path": str(path),
                        "quote_file_sha256": c.file_sha(path),
                        "quote_semantic_sha256": c.digest(quote),
                        "settlement_sources": refs,
                    },
                ),
            )
        )
    if not matches:
        return None, "price_time_field_or_payout_no_match"
    return min(matches, key=lambda row: row[:2])[2], None


def _eligible(ticket, restrict, ev):
    if restrict == "any":
        return True
    if restrict == "model_top3":
        return ticket.model_rank <= 3
    if restrict == "model_4_to_8":
        return 4 <= ticket.model_rank <= 8
    if restrict == "model_9_plus":
        return ticket.model_rank >= 9
    low, high = (0.10, 0.20) if ticket.market == "win" else (0.30, 0.45)
    if restrict == "minimum_probability":
        return ticket.probability >= low
    if restrict == "high_probability":
        return ticket.probability >= high
    if restrict == "mid_probability":
        return low <= ticket.probability < high
    return ev <= 2.5


def _score(ticket, market):
    price = ticket.price_low
    if market == "place_range_weighted" and ticket.market == "place":
        price += 0.25 * (ticket.price_high - price)
    return round(ticket.probability * price, 12)


def _selection(rule, tickets):
    market = rule["market"]
    required = (
        "win" if market == "win" else "place" if market.startswith("place_") else None
    )
    scored = [
        (ticket, _score(ticket, market))
        for ticket in tickets
        if required is None or required == ticket.market
    ]
    chosen = [
        (ticket, ev)
        for ticket, ev in scored
        if ev > rule["expected_return_floor"] and _eligible(ticket, rule["filter"], ev)
    ]
    chosen.sort(
        key=lambda row: (-row[1], -row[0].probability, row[0].number, row[0].market)
    )
    if market == "best_per_horse":
        by_horse = {}
        for ticket, ev in chosen:
            by_horse.setdefault(ticket.number, (ticket, ev))
        chosen = list(by_horse.values())
    portfolio = rule["portfolio"]
    if portfolio == "highest_probability":
        chosen.sort(
            key=lambda row: (-row[0].probability, -row[1], row[0].number, row[0].market)
        )
    return [ticket for ticket, _ in chosen[: PORTFOLIOS[portfolio]]]


def _baseline(slot, tickets):
    return [
        t
        for t in tickets
        if t.market == "win"
        and Decimal(str(t.probability)) * Decimal(str(t.price_low))
        > Decimal("1.40" if slot == "ten_am" and t.market_rank >= 10 else "1.20")
    ]


def _metrics(groups):
    tickets = [ticket for _, selected in groups for ticket in selected]
    count = len(tickets)
    paid = sum(t.payout for t in tickets)
    wagers = count * AMOUNT
    best = max((t.payout for t in tickets), default=0)
    net = paid - wagers
    profit = peak = drawdown = 0
    for _, selected in groups:
        profit += sum(t.payout - AMOUNT for t in selected)
        peak = max(peak, profit)
        drawdown = max(drawdown, peak - profit)
    return {
        "tickets": count,
        "eligible_races": len(groups),
        "races_bet": sum(bool(t) for _, t in groups),
        "bet_days": len({r.day for r, t in groups if t}),
        "hit_tickets": sum(t.payout > 0 and not t.refunded for t in tickets),
        "refunded_tickets": sum(t.refunded for t in tickets),
        "staked_yen": wagers,
        "paid_yen": paid,
        "result_yen": net,
        "result_yen_per_eligible_race": net / len(groups) if groups else None,
        "roi": paid / wagers if count else None,
        "roi_without_top_ticket": (paid - best) / (wagers - AMOUNT)
        if count > 1
        else None,
        "top_payout_yen": best,
        "max_race_end_drawdown_yen": drawdown,
    }


def _day_ci(rows, *, seed=20261130):
    by_day = defaultdict(lambda: [0, 0])
    for race, tickets in rows:
        by_day[race.day][0] += len(tickets) * AMOUNT
        by_day[race.day][1] += sum(t.payout for t in tickets)
    if len(by_day) < 3:
        return None
    values = np.asarray(list(by_day.values()))
    draw = np.random.default_rng(seed).integers(len(values), size=(10000, len(values)))
    stake, paid = values[draw].sum(axis=1).T
    use = stake > 0
    return (
        np.quantile(paid[use] / stake[use], [0.025, 0.975]).tolist()
        if use.any()
        else None
    )


def _paired_net(candidate, current):
    by_day = defaultdict(lambda: [0, 0])
    for (race, a), (_, b) in zip(candidate, current, strict=True):
        value = sum(t.payout - AMOUNT for t in a) - sum(t.payout - AMOUNT for t in b)
        by_day[race.day][0] += value
        by_day[race.day][1] += 1
    totals = np.asarray(list(by_day.values()))
    if not len(totals):
        return None, None
    mean = float(totals[:, 0].sum() / totals[:, 1].sum())
    if len(totals) < 3:
        return mean, None
    samples = np.random.default_rng(20261130).integers(
        len(totals), size=(10000, len(totals))
    )
    net, count = totals[samples].sum(axis=1).T
    return mean, np.quantile(net / count, [0.025, 0.975]).tolist()


def _training_score(result):
    # Prior centered at break-even, so a rare large payout does not rank like a broad edge.
    return (result["paid_yen"] / AMOUNT + 20) / (result["tickets"] + 20)


def _pick(rows, key):
    eligible = [
        row
        for row in rows
        if row[key]["tickets"] >= MIN_TRAIN_TICKETS
        and row[key]["races_bet"] >= MIN_TRAIN_RACES
    ]
    return max(
        eligible,
        default=None,
        key=lambda r: (_training_score(r[key]), r[key]["races_bet"], r["rule_id"]),
    )


def _evaluate_slot(slot, races, grid):
    days = sorted({race.day for race in races})
    split = len(days) // 2
    early = set(days[:split])
    betting = [
        [(race, _selection(rule, race.tickets)) for race in races] for rule in grid
    ]
    actual = [(race, _baseline(slot, race.tickets)) for race in races]

    def slices(results):
        return {
            "all_period": _metrics(results),
            "early": _metrics([row for row in results if row[0].day in early]),
            "later": _metrics([row for row in results if row[0].day not in early]),
        }

    board = [
        {"rule_id": rule["rule_id"], **slices(results)}
        for rule, results in zip(grid, betting, strict=True)
    ]
    overall = _pick(board, "all_period")
    first_pick = _pick(board, "early")
    by_rule = {
        rule["rule_id"]: (rule, results)
        for rule, results in zip(grid, betting, strict=True)
    }
    baseline = slices(actual)

    def describe(row, *, held):
        if row is None:
            return None
        rule, selections = by_rule[row["rule_id"]]
        outcome_str = "later" if held else "all_period"
        used = [entry for entry in selections if not held or entry[0].day not in early]
        ci = _day_ci(used)
        outcome = row[outcome_str]
        baseline_roi = baseline[outcome_str]["roi"]
        reference = [entry for entry in actual if not held or entry[0].day not in early]
        difference, interval = _paired_net(used, reference)
        supported = (
            held
            and outcome["tickets"] >= MIN_HOLDOUT_TICKETS
            and outcome["bet_days"] >= MIN_HOLDOUT_DAYS
            and ci is not None
            and ci[0] > 1
            and outcome["roi_without_top_ticket"] is not None
            and outcome["roi_without_top_ticket"] > 1
            and baseline_roi is not None
            and outcome["roi"] > baseline_roi
        )
        return {
            "rule": rule,
            "stats": row,
            "day_bootstrap95_roi": ci,
            "profit_yen_per_eligible_race_delta": difference,
            "day_bootstrap95_profit_per_race_delta": interval,
            "passes_sensitivity_gate": supported,
        }

    report = {
        "races": len(races),
        "by_day": dict(Counter(r.day for r in races)),
        "split": {"early": sorted(early), "later": days[split:]},
        "win_races": sum(any(t.market == "win" for t in r.tickets) for r in races),
        "place_races": sum(any(t.market == "place" for t in r.tickets) for r in races),
        "within_3_min_races": sum(
            r.quote_evidence["observed_lag_seconds"] <= 180 for r in races
        ),
        "decision_within_3_min_races": sum(
            r.quote_evidence["decision_lag_seconds"] <= 180 for r in races
        ),
        "races_with_official_nonstart_after_quote": sum(
            any(t.refunded for t in r.tickets) for r in races
        ),
        "exact_10am_official_display": sum(
            r.quote_evidence["exact_10am_official_display"] for r in races
        ),
        "saved_model_races": sum(
            r.quote_evidence["forecast"] == "saved_active_decision" for r in races
        ),
        "evaluation_count": len(board),
        "no_bet_rules": sum(row["all_period"]["tickets"] == 0 for row in board),
        "exploratory_roi_over_100": sum(
            (row["all_period"]["roi"] or 0) > 1 for row in board
        ),
        "baseline": baseline,
        "early_frozen_rule": describe(first_pick, held=True),
        "full_period_exploratory_best": describe(overall, held=False),
    }
    return report, board


def run(output):
    store = ArtifactStore(output.resolve())
    now = dt.datetime.now(dt.UTC)
    path = base.serving.refined_release_path(ROOT)
    active = base.serving.active_release(ROOT, now=now)
    release = base._sealed(path, "release_sha")
    base.REQUIRE(
        active and active["release_sha"] == release["release_sha"],
        "SLOT_ROI_ACTIVE_DIFFERS",
    )
    refs = {str(path): c.file_sha(path)}
    for name, sha in release["files"].items():
        inp = path.with_name(name)
        base.REQUIRE(c.file_sha(inp) == sha, "SLOT_ROI_MODEL_CHANGED")
        refs[str(inp)] = sha
    grid = proposals()
    registration = c.seal(
        {
            "baseline_model": release["model"],
            "release_sha": release["release_sha"],
            "slots": SLOTS,
            "stake_yen_per_ticket": AMOUNT,
            "policy": "Strict expected return floor, current JRA price only after predictions freeze.",
            "quote_selection": "Earliest valid same-slot capture with a bound publication. Capture and publication precede the next near-post slot. No final prices.",
            "place_scope": "Whole-field low/high price ranges and current 3-place support for at least eight priced starters.",
            "rank_scope": "Candidate filters use model win ranks. Only the existing 10am reference uses price ranks.",
            "refund_scope": "Official result scratch/exclusion after the quote returned at 100 yen under JRA rules. Paid amounts use the official payout lines.",
            "chronology": "Earlier half of available days selects a rule by return with 20 virtual break-even tickets. Later days evaluate it once.",
            "exploratory_ranking": "Same shrinkage and volume screen on the full sample; descriptive only.",
            "min_train_tickets": MIN_TRAIN_TICKETS,
            "min_train_races": MIN_TRAIN_RACES,
            "gate_holdout_min_tickets": MIN_HOLDOUT_TICKETS,
            "gate_holdout_min_days": MIN_HOLDOUT_DAYS,
            "prospective": False,
            "predictors_include_current_odds": False,
            "source_files": {
                str(p): c.file_sha(p)
                for p in (
                    Path(__file__),
                    Path(base.__file__),
                    Path(stable_slots.__file__),
                )
            },
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    store.write_json("proposals.json", grid)
    forecasts, ready, capture = _saved_morning(path, refs)
    store.write_json("morning-evidence.json", capture)
    proofs = {key: _outcome(*key, now) for key in forecasts}
    results, covered = {}, []
    for slot, offset in SLOTS.items():
        races, rejects = [], Counter()
        for key, probabilities in forecasts.items():
            race, excluded = _observation(
                proofs,
                probabilities,
                ready,
                slot,
                offset,
                key,
                now,
                release["release_sha"],
            )
            if race is None:
                rejects[excluded] += 1
                continue
            races.append(race)
        races.sort(
            key=lambda r: (
                r.day,
                stable_slots.instant(r.quote_evidence["post_at"]),
                r.race_id,
            )
        )
        covered.append({(race.day, race.race_id) for race in races})
        results[slot], board = _evaluate_slot(slot, races, grid)
        results[slot]["excluded"] = dict(rejects)
        store.write_json(f"slots/{slot}-1000.json", board)
        store.write_json(
            f"slots/{slot}-evidence.json",
            [
                {
                    "race_date": r.day,
                    "race_id": r.race_id,
                    **r.quote_evidence,
                    "tickets": [vars(t) for t in r.tickets],
                }
                for r in races
            ],
        )
        base.REQUIRE(
            len(board) == len({row["rule_id"] for row in board}) == 1000,
            "SLOT_ROI_INCOMPLETE",
        )
        print(f"{slot}: {len(races)} races | {len(board)}/1000", flush=True)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "model": release["model"],
            "eligible_morning_model_races_checked": len(forecasts),
            "covered_any_slot": len(set.union(*covered)),
            "common_races_all_slots": len(set.intersection(*covered)),
            "rule_slot_evaluations": sum(
                slot["evaluation_count"] for slot in results.values()
            ),
            "slots": results,
            "inputs": refs,
            "outputs": {
                str(p.relative_to(store.root)): c.file_sha(p)
                for p in store.root.rglob("*.json")
                if p.name != "report.json"
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
