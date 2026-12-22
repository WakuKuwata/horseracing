"""Test additional JRDB purchase rules against the current six-slot policy."""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_morning184 import common as c

from . import stable_slot_roi as roi

ROOT = roi.ROOT
PREVIOUS = ROOT / "artifacts/jrdb-morning-dataset/stable-slots-roi1000-20261130-v2"
T90_CURRENT = "8509a4fef96f7c5d7aedfc1af5cab144b10813780edeb16f62317767149169f2"
FLOORS = (1.00, 1.04, 1.08, 1.12, 1.18)
PORTFOLIOS = ("top_one", "top_two", "separated_single", "two_close_values")
LEVELS = {
    "place_range_cap": (0.15, 0.25, 0.40, 0.60, 0.90),
    "place_lower_after_drop": (0.02, 0.05, 0.08, 0.12, 0.18),
    "place_requires_win_value": (0.65, 0.80, 0.95, 1.10, 1.25),
    "win_requires_place_floor_value": (0.65, 0.80, 0.90, 1.00, 1.05),
    "win_after_drop": (0.05, 0.10, 0.15, 0.22, 0.30),
    "place_with_win_probability_share": (0.12, 0.18, 0.24, 0.30, 0.36),
    "place_probability_cut": (0.34, 0.40, 0.46, 0.52, 0.58),
    "place_value_retention": (0.82, 0.90, 0.95, 1.00, 1.05),
    "win_value_increase": (0.00, 0.025, 0.05, 0.10, 0.15),
    "best_market_after_drop": (0.03, 0.06, 0.10, 0.16, 0.24),
}
MOVEMENT = {"place_value_retention", "win_value_increase"}
WIN_FAMILIES = {
    "win_requires_place_floor_value",
    "win_after_drop",
    "win_value_increase",
}
FALLBACK = "best_market_after_drop"
CANDIDATE_TRAIN_TICKETS = 12
CANDIDATE_TRAIN_RACES = 6
CANDIDATE_TRAIN_DAYS = 2


def proposals():
    rules = []
    for family, levels in LEVELS.items():
        for floor, level, portfolio in itertools.product(FLOORS, levels, PORTFOLIOS):
            body = {
                "family": family,
                "minimum_ev": floor,
                "parameter": level,
                "portfolio": portfolio,
            }
            rules.append({**body, "rule_id": c.digest(body)})
    roi.base.REQUIRE(
        len(rules) == len({r["rule_id"] for r in rules}) == 1000, "FOLLOWUP_RULE_COUNT"
    )
    return rules


def _clock(value):
    return roi.stable_slots.instant(value)


def _morning8(key, field):
    """Read a genuine earlier capture with exactly the forecast's active field."""
    day, rid = key
    path = (
        ROOT
        / "artifacts/source-exclusive180/morning8"
        / day
        / "races"
        / rid
        / "official-win-place-odds.json"
    )
    try:
        raw = roi.base._sealed(path, "quote_sha")
        exact_day = dt.date.fromisoformat(day)
        nominal, official, captured, post = (
            _clock(raw[name])
            for name in (
                "nominal_time",
                "official_at",
                "observed_at",
                "scheduled_post_at",
            )
        )
        roi.base.REQUIRE(
            raw["schema_version"] == "jra-morning8-win-place-v1"
            and raw["quote_kind"] == "current"
            and raw["source"] == "jra_official"
            and raw["race_id"] == rid
            and raw["race_date"] == day
            and nominal == dt.datetime.combine(exact_day, dt.time(8), roi.JST)
            and nominal <= captured < post
            and official <= captured
            and all(
                instant.astimezone(roi.JST).date() == exact_day
                for instant in (official, captured, post)
            ),
            "FOLLOWUP_MORNING_QUOTE_INVALID",
        )
        active, numbers, horses = {}, set(), set()
        for row in raw["rows"]:
            n, h, status = row["horse_number"], row["horse_id"], row["entry_status"]
            roi.base.REQUIRE(
                type(n) is int
                and 1 <= n <= 18
                and n not in numbers
                and h not in horses
                and roi.base.serving.HORSE_ID.fullmatch(h)
                and status in {"started", *roi.NONSTARTERS},
                "FOLLOWUP_MORNING_FIELD_INVALID",
            )
            numbers.add(n)
            horses.add(h)
            if status == "started":
                win, low, high = map(
                    roi.stable_slots._price,
                    (row["win_odds"], row["place_low"], row["place_high"]),
                )
                roi.base.REQUIRE(
                    win is not None
                    and low is not None
                    and high is not None
                    and low <= high,
                    "FOLLOWUP_MORNING_PRICE_INVALID",
                )
                active[h, n] = win, low, high
        roi.base.REQUIRE(
            field.keys() == active.keys()
            and all(
                raw["coverage"][name] == len(active)
                for name in (
                    "active_horses",
                    "win_quoted_horses",
                    "place_quoted_horses",
                )
            ),
            "FOLLOWUP_MORNING_COVERAGE_INVALID",
        )
    except roi.ERRORS:
        return None
    prices = {
        (n, market): values
        for (_, n), (win, low, high) in active.items()
        for market, values in (("win", (win, win)), ("place", (low, high)))
    }
    return (
        captured,
        post,
        prices,
        {
            "slot": "8am",
            "at": captured.isoformat(),
            "quote_path": str(path),
            "quote_file_sha256": c.file_sha(path),
        },
    )


def _recent_prices(race, quotes, morning):
    evidence = race.quote_evidence
    nominal, observed, post = (
        _clock(evidence[name]) for name in ("nominal_at", "observed_at", "post_at")
    )
    before = min(nominal, observed)
    current = {(ticket.number, ticket.market) for ticket in race.tickets}
    possible = []
    if morning is not None:
        earlier, earlier_post, prices, proof = morning
        if earlier < before and earlier_post == post and current <= prices.keys():
            possible.append((earlier, prices, proof))
    for other in quotes:
        other_info = other.quote_evidence
        ready = _clock(other_info["decision_at"])
        if ready >= before or _clock(other_info["post_at"]) != post:
            continue
        prices = {
            (ticket.number, ticket.market): (ticket.price_low, ticket.price_high)
            for ticket in other.tickets
        }
        if current <= prices.keys():
            possible.append(
                (
                    ready,
                    prices,
                    {
                        "slot": other_info["slot"],
                        "at": ready.isoformat(),
                        "quote_path": other_info["quote_path"],
                        "quote_file_sha256": other_info["quote_file_sha256"],
                    },
                )
            )
    selected = max(possible, key=lambda p: (p[0], p[2]["slot"]), default=None)
    return selected[1:] if selected else ({}, None)


def _price_stress(price, haircut):
    return 1 + (price - 1) * (1 - haircut)


def _proposal_score(ticket, counterpart, prior, family, level):
    prob, low, high = ticket.probability, ticket.price_low, ticket.price_high
    place_value = prob * (low + 0.25 * (high - low))
    if family == "place_range_cap":
        return place_value if prob * (high - low) <= level else None
    if family == "place_lower_after_drop":
        return prob * _price_stress(low, level)
    if family == "place_requires_win_value":
        return (
            place_value
            if counterpart and counterpart.probability * counterpart.price_low >= level
            else None
        )
    if family == "win_requires_place_floor_value":
        return (
            prob * low
            if counterpart and counterpart.probability * counterpart.price_low >= level
            else None
        )
    if family == "win_after_drop":
        return prob * _price_stress(low, level)
    if family == "place_with_win_probability_share":
        return (
            place_value
            if counterpart and prob > 0 and counterpart.probability / prob >= level
            else None
        )
    if family == "place_probability_cut":
        return place_value if prob >= level else None
    if family == "place_value_retention":
        return prob * low if prior and prob * low >= level * prob * prior[0] else None
    if family == "win_value_increase":
        return (
            prob * low
            if prior and round(prob * (low - prior[0]), 12) >= level
            else None
        )
    return prob * _price_stress(low, level)


def _score_table(tickets, prior):
    lookup = {(ticket.number, ticket.market): ticket for ticket in tickets}
    output = {}
    for family, levels in LEVELS.items():
        market = "win" if family in WIN_FAMILIES else "place"
        eligible = [t for t in tickets if family == FALLBACK or t.market == market]
        for level in levels:
            evaluated = []
            for ticket in eligible:
                other = "place" if ticket.market == "win" else "win"
                key = ticket.number, ticket.market
                ev = _proposal_score(
                    ticket,
                    lookup.get((ticket.number, other)),
                    prior.get(key),
                    family,
                    level,
                )
                if ev is not None:
                    evaluated.append((ticket, round(ev, 12)))
            evaluated.sort(
                key=lambda row: (
                    -row[1],
                    -row[0].probability,
                    row[0].number,
                    row[0].market,
                )
            )
            if family == FALLBACK:
                picked = {}
                for ticket, score in evaluated:
                    picked.setdefault(ticket.number, (ticket, score))
                evaluated = list(picked.values())
            output[family, level] = evaluated
    return output


def _pick_tickets(rule, table):
    values = table[rule["family"], rule["parameter"]]
    qualified = [(ticket, ev) for ticket, ev in values if ev > rule["minimum_ev"]]
    if not qualified:
        return []
    policy = rule["portfolio"]
    if policy == "top_two":
        return [ticket for ticket, _ in qualified[:2]]
    if policy == "two_close_values":
        return [
            ticket
            for ticket, ev in qualified[:2]
            if round(qualified[0][1] - ev, 12) <= 0.04
        ]
    if (
        policy == "separated_single"
        and len(values) > 1
        and round(values[0][1] - values[1][1], 12) < 0.03
    ):
        return []
    return [qualified[0][0]]


def _stake_signature(chosen):
    return c.digest(
        [
            [r.day, r.race_id, sorted((t.market, t.number) for t in tickets)]
            for r, tickets in chosen
        ]
    )


def _choose(boards, key, *, min_days):
    def possible(row):
        return (
            row[key]["tickets"] >= CANDIDATE_TRAIN_TICKETS
            and row[key]["races_bet"] >= CANDIDATE_TRAIN_RACES
            and row[key]["bet_days"] >= min_days
        )

    def ranking(row):
        m = row[key]
        # Smooth small samples toward break-even and rank after removing the single largest payout.
        numerator = (m["paid_yen"] - m["top_payout_yen"]) / roi.AMOUNT + 20
        return (
            numerator / (m["tickets"] - 1 + 20),
            roi._training_score(m),
            m["races_bet"],
            row["rule_id"],
        )

    return max((row for row in boards if possible(row)), default=None, key=ranking)


def _relative(candidate, baseline):
    metrics = roi._metrics(candidate)
    reference = roi._metrics(baseline)
    candidate_roi, current_roi = metrics["roi"], reference["roi"]
    difference, ci = roi._paired_net(candidate, baseline)
    return {
        "candidate": metrics,
        "current": reference,
        "profit_delta_per_race_yen": difference,
        "day_bootstrap95_profit_delta_per_race_yen": ci,
        "roi_delta": candidate_roi - current_roi
        if candidate_roi is not None and current_roi is not None
        else None,
    }


def _evaluate(
    slot, races, prior_by_key, candidates, current_rule, holdout, previous_rules
):
    early_days = sorted({r.day for r in races if r.day < holdout})
    batches = [
        (r, _score_table(r.tickets, prior_by_key[r.day, r.race_id][0])) for r in races
    ]
    selections = [
        [(r, _pick_tickets(rule, table)) for r, table in batches] for rule in candidates
    ]
    all_signatures = set()
    prior_signatures = {
        _stake_signature([(r, roi._selection(rule, r.tickets)) for r in races])
        for rule in previous_rules
    }
    current = [
        (
            r,
            roi._selection(current_rule, r.tickets)
            if slot == "t90"
            else roi._baseline(slot, r.tickets),
        )
        for r in races
    ]

    def past(rows, day):
        return [pair for pair in rows if pair[0].day < day]

    def from_date(rows, day):
        return [pair for pair in rows if pair[0].day >= day]

    board = []
    variants = {}
    for rule, selected in zip(candidates, selections, strict=True):
        signature = _stake_signature(selected)
        all_signatures.add(signature)
        variants[rule["rule_id"]] = rule, selected
        board.append(
            {
                "rule_id": rule["rule_id"],
                "selection_sha": signature,
                "selection_seen_in_previous_grid": signature in prior_signatures,
                "all_period": roi._metrics(selected),
                "early": roi._metrics(past(selected, holdout)),
                "later": roi._metrics(from_date(selected, holdout)),
            }
        )
    fixed = _choose(board, "early", min_days=1)
    all_period = _choose(board, "all_period", min_days=2)
    aggregate, active_comparison, rounds = [], [], []
    for day in sorted({r.day for r in races}):
        learn = [
            {"rule_id": key, "train": roi._metrics(past(rows, day))}
            for key, (_, rows) in variants.items()
        ]
        chosen = _choose(learn, "train", min_days=CANDIDATE_TRAIN_DAYS)
        if chosen is None:
            rounds.append({"date": day, "rule": None})
            continue
        rule, rows = variants[chosen["rule_id"]]
        predicted = [pair for pair in rows if pair[0].day == day]
        reference = [pair for pair in current if pair[0].day == day]
        aggregate.extend(predicted)
        active_comparison.extend(reference)
        rounds.append(
            {"date": day, "rule": rule, "stats": _relative(predicted, reference)}
        )

    def describe(record, scope):
        if record is None:
            return None
        rule, rows = variants[record["rule_id"]]
        if scope == "later":
            rows = from_date(rows, holdout)
            reference = from_date(current, holdout)
        else:
            reference = current

        def on_time(items):
            return [
                item
                for item in items
                if item[0].quote_evidence["decision_lag_seconds"] <= 180
            ]

        return {
            "rule": rule,
            "early": record["early"],
            **_relative(rows, reference),
            "within_three_minutes": _relative(on_time(rows), on_time(reference)),
        }

    summary = {
        "races": len(races),
        "race_days": dict(Counter(r.day for r in races)),
        "train_dates": early_days,
        "price_movement_races": sum(
            prior_by_key[r.day, r.race_id][1] is not None for r in races
        ),
        "actual_saved_stable_decisions": sum(
            r.quote_evidence["forecast"] == "saved_active_decision" for r in races
        ),
        "completed": len(board),
        "unique_ticket_sets": len(all_signatures),
        "new_ticket_sets_relative_to_first_search": len(
            all_signatures - prior_signatures
        ),
        "rule_count_same_tickets_as_first_search": sum(
            row["selection_seen_in_previous_grid"] for row in board
        ),
        "no_ticket_rules": sum(row["all_period"]["tickets"] == 0 for row in board),
        "current_rule": current_rule
        if slot == "t90"
        else {
            "market": "win",
            "regular_ev_floor": 1.2,
            "10_am_rank_10_or_higher_floor": 1.4 if slot == "ten_am" else None,
        },
        "current": {
            "early": roi._metrics(past(current, holdout)),
            "later": roi._metrics(from_date(current, holdout)),
            "all_period": roi._metrics(current),
        },
        "fixed_from_early": describe(fixed, "later"),
        "exploratory_full_period": describe(all_period, "all"),
        "expanding_earlier_dates_only": {
            "daily": rounds,
            **_relative(aggregate, active_comparison),
        },
    }
    return summary, board


def run(output):
    store = ArtifactStore(output.resolve())
    previous_report = roi.base._sealed(PREVIOUS / "report.json", "report_sha")
    previous_path = PREVIOUS / "proposals.json"
    roi.base.REQUIRE(
        c.file_sha(previous_path) == previous_report["outputs"]["proposals.json"],
        "FOLLOWUP_FIRST_GRID_CHANGED",
    )
    previous_rules = json.loads(previous_path.read_bytes())
    active = roi.base.serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    release_path = roi.base.serving.refined_release_path(ROOT)
    release = roi.base._sealed(release_path, "release_sha")
    roi.base.REQUIRE(
        active
        and release["release_sha"] == active["release_sha"]
        and release["model"] == previous_report["model"],
        "FOLLOWUP_ACTIVE_RELEASE_CHANGED",
    )
    refs = {
        str(release_path): c.file_sha(release_path),
        str(previous_path): c.file_sha(previous_path),
    }
    for name, verified in release["files"].items():
        path = release_path.with_name(name)
        roi.base.REQUIRE(c.file_sha(path) == verified, "FOLLOWUP_RELEASE_FILES_CHANGED")
        refs[str(path)] = verified
    t90 = next(rule for rule in previous_rules if rule["rule_id"] == T90_CURRENT)
    rules = proposals()
    roi.base.REQUIRE(
        not {r["rule_id"] for r in previous_rules} & {r["rule_id"] for r in rules},
        "FOLLOWUP_DUPLICATE_GRID",
    )
    now = dt.datetime.now(dt.UTC)
    forecasts, ready, morning = roi._saved_morning(release_path, refs)
    holdout = max(day for day, _ in forecasts)
    registration = c.seal(
        {
            "release_sha": release["release_sha"],
            "first_report_sha": previous_report["report_sha"],
            "current_T90": t90,
            "proposal_count": len(rules),
            "expected_slot_count": len(roi.SLOTS),
            "thresholds": FLOORS,
            "levels": LEVELS,
            "rank_rules": PORTFOLIOS,
            "common_final_date": holdout,
            "odds_policy": "Fixed model probabilities by slot. Prior prices only affect purchase EV comparisons.",
            "cost": "100 yen per selected ticket. Official payouts and verified scratches as in prior replay.",
            "selection": "At least 12 tickets on 6 races. Earlier dates only, ordered by break-even shrinkage after the max payout is removed.",
            "walk_forward_min_purchase_days": CANDIDATE_TRAIN_DAYS,
            "prior_quote": "Latest complete same-field earlier verified quote; decision/capture must strictly precede the current nominal time.",
            "prospective": False,
            "source_shas": {
                str(path): c.file_sha(path)
                for path in (Path(__file__), Path(roi.__file__))
            },
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    store.write_json("proposals.json", rules)
    store.write_json("morning-evidence.json", morning)
    results = {slot: [] for slot in roi.SLOTS}
    by_key = defaultdict(list)
    coverage = []
    for key, forecasts_by_horse in forecasts.items():
        proof = {key: roi._outcome(*key, now)}
        checked = {"day": key[0], "race_id": key[1], "slots": {}}
        for slot, offset in roi.SLOTS.items():
            race, excluded = roi._observation(
                proof,
                forecasts_by_horse,
                ready,
                slot,
                offset,
                key,
                now,
                release["release_sha"],
            )
            checked["slots"][slot] = excluded or "verified"
            if race is not None:
                by_key[key].append(race)
                results[slot].append(race)
        coverage.append(checked)
    store.write_json("coverage.json", coverage)
    early_prices = {key: _morning8(key, fields) for key, fields in forecasts.items()}
    report = {}
    for slot, races in results.items():
        races.sort(
            key=lambda r: (r.day, _clock(r.quote_evidence["post_at"]), r.race_id)
        )
        prior_by_key = {
            (race.day, race.race_id): _recent_prices(
                race,
                by_key[race.day, race.race_id],
                early_prices[race.day, race.race_id],
            )
            for race in races
        }
        report[slot], board = _evaluate(
            slot, races, prior_by_key, rules, t90, holdout, previous_rules
        )
        store.write_json(f"slots/{slot}-1000.json", board)
        store.write_json(
            f"slots/{slot}-evidence.json",
            [
                {
                    "day": r.day,
                    "race_id": r.race_id,
                    **r.quote_evidence,
                    "prior_quote": prior_by_key[r.day, r.race_id][1],
                    "tickets": [vars(t) for t in r.tickets],
                }
                for r in races
            ],
        )
        print(f"{slot}: {len(races)} races | {len(board)}/1000", flush=True)
    covered = [{(r.day, r.race_id) for r in races} for races in results.values()]
    report = c.seal(
        {
            "model": release["model"],
            "registration_sha": registration["registration_sha"],
            "slots": report,
            "completed_rule_slot_runs": sum(
                row["completed"] for row in report.values()
            ),
            "eligible_morning_races_checked": len(forecasts),
            "official_quotes_and_payouts_at_any_slot": len(set.union(*covered)),
            "official_quotes_and_payouts_at_all_slots": len(set.intersection(*covered)),
            "inputs": refs,
            "outputs": {
                str(path.relative_to(store.root)): c.file_sha(path)
                for path in store.root.rglob("*.json")
                if path.name != "report.json"
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
