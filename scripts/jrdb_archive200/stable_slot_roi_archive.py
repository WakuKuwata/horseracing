"""Evaluate saved purchase patterns over forward-year JRDB archive predictions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import candidate_layout, candidate_sources, long_dataset, odds_ablation
from . import stable_slot_roi_followup as study

roi = study.roi
core = roi.base
ROOT = study.ROOT
STUDY = (
    ROOT / "artifacts/jrdb-morning-dataset/stable-slots-roi1000-followup-20261130-v2"
)
START_YEAR = 2023
MIN_TRAIN_TICKETS = 75
MIN_TRAIN_DAYS = 10
NO_RANGE = {"place_range_cap"}
SCALAR_PROXY = {
    "place_requires_win_value",
    "place_with_win_probability_share",
    "place_probability_cut",
}
SED_PROXY = SCALAR_PROXY | {
    "place_lower_after_drop",
    "win_requires_place_floor_value",
    "best_market_after_drop",
}


def _year_forecasts(release_path, release, refs, store):
    outcomes = {}
    columns = [*core.KEYS, "finish_order", "win", "top3", "place_training_eligible"]
    for year, batch in core.historic_batches(release_path, release, refs):
        rows = batch.rows[columns].assign(
            **dict(zip(core.serving.PROBABILITIES, batch.base.T, strict=True))
        )
        outcomes[year] = rows
    data = core.PRIOR / "features.parquet"
    registration = core._sealed(core.PRIOR / "registration.json", "registration_sha")
    original = core._sealed(core.PRIOR / "report.json", "report_sha")["selected"][
        "winner_nll"
    ]
    core.REQUIRE(
        original["id"] == release["recipe"], "ARCHIVE_ROI_REFIT_RECIPE_CHANGED"
    )
    trial = {k: original[k] for k in ("id", "config")}
    prefix = f"model-refit/{START_YEAR}"
    core.refine._init(data, registration["sources"][str(data)], registration)
    try:
        fit = core.refine._fit(trial, START_YEAR, store.root / prefix)
    finally:
        core.refine._STATE.clear()
    pred_path = store.root / prefix / "predictions.parquet"
    outputs = pd.read_parquet(pred_path)
    values = outputs[core.refine.rank.PREDICTIONS].to_numpy()
    core.REQUIRE(
        core._hash(values) == fit["prediction_values_sha256"]
        and fit["training_last_day"][:4] == str(START_YEAR - 2)
        and fit["calibration_year"] == START_YEAR - 1,
        "ARCHIVE_ROI_REFIT_NOT_REPRODUCIBLE",
    )
    labels = pd.read_parquet(data, columns=columns)
    labels = labels.loc[labels.race_date.str.startswith(str(START_YEAR))].reset_index(
        drop=True
    )
    core.REQUIRE(
        labels[core.KEYS].equals(outputs[core.KEYS]), "ARCHIVE_ROI_REFIT_FIELDS_DIFFER"
    )
    outcomes[START_YEAR] = labels.assign(
        **dict(zip(core.serving.PROBABILITIES, values.T, strict=True))
    )
    store.write_json(
        f"{prefix}/result.json",
        {
            **fit,
            "files": {
                file.name: c.file_sha(file)
                for file in (
                    pred_path,
                    pred_path.with_name("model.txt"),
                    pred_path.with_name("model-inputs.json"),
                )
            },
        },
    )
    return outcomes


def _payouts(inventory):
    outcomes = {}
    for day, source in sorted(inventory.items()):
        ref = long_dataset._single(source, "HJC")
        if ref is None:
            continue
        raw = long_dataset._member(ROOT, ref, day)
        for rec in long_dataset._decode(raw):
            rid = race_id_from_key(rec.key, file_year=day.year)
            if rid is None:
                continue
            key = day.isoformat(), rid
            core.REQUIRE(key not in outcomes, "ARCHIVE_ROI_AMBIGUOUS_HJC")
            outcomes[key] = rec.win, rec.place, raw.raw_sha256
    return outcomes


def _minutes(value):
    time = dt.time.fromisoformat(value)
    return time.hour * 60 + time.minute


def _offset_window(post, obtained):
    lead = post - obtained
    for offset, next_offset in roi.stable_slots.NEXT_OFFSET.items():
        if next_offset < lead <= offset:
            return f"t{offset}"
    return None


def _archived_quotes(eligible, from_day, last_day):
    approved = {"archive", "daily"}

    def include(rec):
        day = rec.get("day")
        return (
            rec["kind"] == "TYB"
            and rec["variant"] in approved
            and from_day.year <= rec["year"] <= last_day.year
            and (day is None or from_day.isoformat() <= day <= last_day.isoformat())
        )

    quotes = defaultdict(list)
    for receipt, members in candidate_sources.archive_members(
        ROOT, {"TYB"}, lambda _: False, include=include
    ):
        for member in members:
            day = member.day.isoformat()
            if not from_day <= member.day <= last_day:
                continue
            rows, rejected, _, _ = candidate_layout.decode_member(
                "TYB", member.day, member.raw
            )
            if rejected:
                continue
            columns = [
                "race_id",
                "number",
                "unused_horse_id",
                "line",
                *(field.name for field in candidate_layout.FIELDS["TYB"]),
            ]
            groups = defaultdict(list)
            for raw in rows:
                item = dict(zip(columns, raw, strict=True))
                key = day, item["race_id"]
                if key in eligible:
                    groups[key].append(item)
            for key, field in groups.items():
                expected, post = eligible[key]
                obtained = {r["odds_taken_at"] for r in field}
                planned = {r["post_time"] for r in field}
                if (
                    {r["number"] for r in field} != expected
                    or len(field) != len(expected)
                    or len(obtained) != 1
                    or None in obtained
                    or len(planned) != 1
                    or None in planned
                    or any(r["cancelled"] not in (False, 0) for r in field)
                ):
                    continue
                observed = _minutes(next(iter(obtained)))
                if _minutes(next(iter(planned))) != post:
                    continue
                slot = _offset_window(post, observed)
                price = {
                    r["number"]: (
                        roi.stable_slots._price(r["tyb_win_odds_snapshot"]),
                        roi.stable_slots._price(r["tyb_place_odds_snapshot"]),
                    )
                    for r in field
                }
                if slot is None or any(
                    win is None or (len(field) >= 8 and place is None)
                    for win, place in price.values()
                ):
                    continue
                quotes[key, slot].append(
                    (observed, price, receipt, core.morning.reference(member))
                )
    primary = {}
    ambiguous = Counter()
    for key, versions in quotes.items():
        chosen = min(versions, key=lambda v: (v[0], v[2]))
        if any(v[0] == chosen[0] and v[1] != chosen[1] for v in versions):
            ambiguous[key[1]] += 1
            continue
        observed, prices, receipt, member = chosen
        primary[key] = (
            prices,
            {
                "source": "JRDB_TYB_ARCHIVE",
                "obtained_minute": observed,
                "archive_receipt_sha": receipt,
                "member": member,
            },
        )
    return primary, dict(ambiguous)


def _book(pairs, winners):
    expected = {int(i) for i in winners}
    paid = dict(pairs)
    if not expected or len(paid) != len(pairs) or paid.keys() != expected:
        return None
    return (
        paid if all(type(v) is int and v >= roi.AMOUNT for v in paid.values()) else None
    )


def _tickets(field, prices, win_paid, place_paid):
    ranks = roi._ranks({k: v[0] for k, v in prices.items()}, descending=False)
    model = roi._ranks(
        dict(zip(field.horse_number, field.win_probability, strict=True)),
        descending=True,
    )
    for row in field.itertuples(index=False):
        n = row.horse_number
        win_price, place_price = prices[n]
        yield roi.Ticket(
            n,
            "win",
            row.win_probability,
            win_price,
            win_price,
            win_paid.get(n, 0),
            False,
            model[n],
            ranks[n],
        )
        if place_paid is not None:
            # Transport the only published place value. Width-sensitive rules are disabled separately.
            yield roi.Ticket(
                n,
                "place",
                row.top3_probability,
                place_price,
                place_price,
                place_paid.get(n, 0),
                False,
                model[n],
                ranks[n],
            )


def _price_inputs(forecasts, sed, payouts):
    selected = {}
    morning = {}
    exclusions = Counter()
    prices = dict(tuple(sed.groupby(core.KEYS[:2], sort=False)))
    for year, frame in sorted(forecasts.items()):
        for key, field in frame.groupby(core.KEYS[:2], sort=False):
            both = payouts.get(key)
            result = prices.get(key)
            if both is None or result is None:
                exclusions[year, "no_sed_or_hjc"] += 1
                continue
            expected = set(field[core.KEYS[2:]].itertuples(index=False, name=None))
            raw_keys = set(result[core.KEYS[2:]].itertuples(index=False, name=None))
            if (
                expected != raw_keys
                or result.abnormal_code.isin([1, 2]).any()
                or result.post_minutes.nunique() != 1
                or int(result.post_minutes.iloc[0]) < 0
            ):
                exclusions[year, "non_matching_or_unsuitable_active_field"] += 1
                continue
            win = _book(both[0], field.loc[field.win, "horse_number"])
            need_place = len(field) >= 8
            place = (
                _book(both[1], field.loc[field.top3, "horse_number"])
                if need_place
                else None
            )
            if (
                win is None
                or need_place
                and (place is None or not field.place_training_eligible.all())
            ):
                exclusions[year, "payout_not_exactly_reconciled"] += 1
                continue
            post = int(result.post_minutes.iloc[0])
            selected[key] = field, win, place, post, both[2]
            if (
                not odds_ablation.MIN_POST_MINUTES
                <= post
                <= odds_ablation.MAX_POST_MINUTES
            ):
                continue
            rates = {}
            for rec in result.itertuples(index=False):
                a, b = (
                    roi.stable_slots._price(getattr(rec, n))
                    for n in ("odds10_win", "odds10_place")
                )
                if a is not None and (b is not None or not need_place):
                    rates[rec.horse_number] = a, b
            if len(rates) == len(field):
                morning[key] = rates
    return (
        selected,
        morning,
        [
            {"year": year, "reason": reason, "races": count}
            for (year, reason), count in sorted(exclusions.items())
        ],
    )


def _prior_values(slot, key, post, observed, quotes, morning):
    if slot == "ten_am":
        return {}
    nominal = post - roi.SLOTS[slot]
    earlier = []
    if key in morning and nominal >= 615:
        earlier.append((600, morning[key], {"win"}))
    for other in roi.SLOTS:
        if other == "ten_am":
            continue
        quote = quotes.get((key, other))
        if quote is not None and quote[1]["obtained_minute"] < min(nominal, observed):
            earlier.append((quote[1]["obtained_minute"], quote[0], {"win", "place"}))
    if not earlier:
        return {}
    out = {}
    for _, prices, markets in sorted(earlier, key=lambda row: -row[0]):
        for n, (win, place) in prices.items():
            for market, value in (("win", win), ("place", place)):
                if market in markets and value is not None:
                    out.setdefault((n, market), (value, value))
    return out


def _score_set(races, rules):
    stakes = np.zeros((len(rules) + 1, len(races)), dtype=np.int8)
    payouts = np.zeros(stakes.shape, dtype=np.int32)
    maxima = np.zeros(stakes.shape, dtype=np.int32)
    eligible = np.zeros(len(rules), dtype=bool)
    for j, (race, prior) in enumerate(races):
        table = study._score_table(race.tickets, prior)
        prior_markets = {market for _, market in prior}
        for i, rule in enumerate(rules):
            family = rule["family"]
            if (
                family in NO_RANGE
                or family == "win_value_increase"
                and "win" not in prior_markets
                or family == "place_value_retention"
                and "place" not in prior_markets
            ):
                continue
            eligible[i] = True
            tickets = study._pick_tickets(rule, table)
            if tickets:
                stakes[i, j] = len(tickets)
                payouts[i, j] = sum(t.payout for t in tickets)
                maxima[i, j] = max(t.payout for t in tickets)
        baseline = roi._baseline(race.quote_evidence["slot"], race.tickets)
        stakes[-1, j] = len(baseline)
        payouts[-1, j] = sum(t.payout for t in baseline)
        maxima[-1, j] = max((t.payout for t in baseline), default=0)
    return stakes, payouts, maxima, eligible


def _summaries(stats, race_days, select):
    stakes, paid, max_ticket, _ = stats
    selected = np.flatnonzero(select)
    sums = stakes[:, selected].sum(axis=1)
    returns = paid[:, selected].sum(axis=1)
    maxima = (
        max_ticket[:, selected].max(axis=1)
        if len(selected)
        else np.zeros(len(sums), dtype=int)
    )
    bet_days = np.zeros(len(sums), dtype=int)
    for day in np.unique(race_days[selected]):
        bet_days += (stakes[:, race_days == day] > 0).any(axis=1)
    return [
        {
            "races": len(selected),
            "bet_days": int(days),
            "tickets": int(stake),
            "paid_yen": int(payout),
            "max_ticket_payout_yen": int(highest),
            "net_yen": int(payout - roi.AMOUNT * stake),
            "roi": float(payout / (roi.AMOUNT * stake)) if stake else None,
            "roi_excluding_top_ticket": float(
                (payout - highest) / (roi.AMOUNT * (stake - 1))
            )
            if stake > 1
            else None,
        }
        for stake, payout, highest, days in zip(
            sums, returns, maxima, bet_days, strict=True
        )
    ]


def _evaluate(slot, races, rules):
    stats = _score_set(races, rules)
    days = np.asarray([r.day for r, _ in races], dtype="U10")
    buckets = {
        str(y): _summaries(stats, days, np.char.startswith(days, str(y)))
        for y in range(START_YEAR, 2027)
    }
    baseline = {year: frame[-1] for year, frame in buckets.items()}
    result = []
    approximate = SED_PROXY if slot == "ten_am" else SCALAR_PROXY
    for index, rule in enumerate(rules):
        family = rule["family"]
        status = (
            "missing_place_range"
            if family in NO_RANGE
            else "no_eligible_price_pair"
            if family in study.MOVEMENT and not stats[3][index]
            else "no_price_sample"
            if not stats[3][index]
            else "single_price_variant"
            if family in approximate
            else "scored"
        )
        result.append(
            {
                "rule_id": rule["rule_id"],
                "status": status,
                "years": {year: summary[index] for year, summary in buckets.items()},
            }
        )
    viable = [
        v
        for v in result
        if v["years"][str(START_YEAR)]["tickets"] >= MIN_TRAIN_TICKETS
        and v["years"][str(START_YEAR)]["bet_days"] >= MIN_TRAIN_DAYS
    ]

    def key(v):
        m = v["years"][str(START_YEAR)]
        # Stabilize selection after removing the largest payout, as in the preceding study.
        roi_smoothed = (
            (m["paid_yen"] - m["max_ticket_payout_yen"]) / roi.AMOUNT + 20
        ) / (m["tickets"] - 1 + 20)
        return roi_smoothed, m["tickets"], v["rule_id"]

    winner = max(viable, key=key, default=None)
    return baseline, result, winner


def run(output):
    store = ArtifactStore(output.resolve())
    preceding = core._sealed(STUDY / "report.json", "report_sha")
    rules_path = STUDY / "proposals.json"
    core.REQUIRE(
        c.file_sha(rules_path) == preceding["outputs"]["proposals.json"],
        "ARCHIVE_ROI_RULES_UNVERIFIED",
    )
    rules = json.loads(rules_path.read_bytes())
    core.REQUIRE(len({r["rule_id"] for r in rules}) == 1000, "ARCHIVE_ROI_RULE_COUNT")
    release_path = core.serving.refined_release_path(ROOT)
    release = core._sealed(release_path, "release_sha")
    active = core.serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    core.REQUIRE(
        active and active["release_sha"] == release["release_sha"],
        "ARCHIVE_ROI_ACTIVE_RELEASE_CHANGED",
    )
    refs = {
        str(p): c.file_sha(p)
        for p in (
            Path(__file__),
            Path(study.__file__),
            release_path,
            rules_path,
            STUDY / "report.json",
        )
    }
    for name, expected in release["files"].items():
        core.REQUIRE(
            c.file_sha(release_path.with_name(name)) == expected,
            "ARCHIVE_ROI_RELEASE_BYTES_CHANGED",
        )
    forecasts = _year_forecasts(release_path, release, refs, store)
    start = dt.date(START_YEAR, 1, 1)
    end = dt.date.fromisoformat(
        max(frame.race_date.max() for frame in forecasts.values())
    )
    registration = c.seal(
        {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "first_selection_year": START_YEAR,
            "confirmation_years": list(range(START_YEAR + 1, 2027)),
            "rule_source_of_truth_sha": preceding["report_sha"],
            "model": release["model"],
            "release_sha": release["release_sha"],
            "predictions": "Frozen 2026 release and homologous earlier-year fits using preceding years alone; revised historical features.",
            "quotes": "SED ~10am single values; TYB recorded collection minute and complete pre-post field. No final odds.",
            "range": "Place upper unavailable. Width cap untestable, weighted-price rules evaluated at the one documented price and labeled.",
            "comparison": "Nominal live win thresholds on proxy prices. No reproduction of the live T90 place range rule.",
            "prior_pair": "An earlier quote before the nominal slot. SED ~10am is a win-only prior at 10:15 or later. Place movement requires two comparable TYB lower quotes.",
            "units": "100 JPY per ticket, paid amounts from reconciled HJC winner/place rows.",
            "year_selection_minimums": {
                "tickets": MIN_TRAIN_TICKETS,
                "days": MIN_TRAIN_DAYS,
            },
            "actual_live_reproduction": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    sed, source = odds_ablation._sed_prices(ROOT, start, end)
    inventory, independently = long_dataset._inventory(ROOT, start, end)
    core.REQUIRE(independently == source, "ARCHIVE_ROI_INVENTORY_DIFFERS")
    fields, morning, omitted = _price_inputs(forecasts, sed, _payouts(inventory))
    print(
        f"Archive price/result field matched for {len(fields)} races; JRDB 10am price: {len(morning)}",
        flush=True,
    )
    suitable = {
        key: (set(info[0].horse_number), info[3]) for key, info in fields.items()
    }
    quotes, ambiguous = _archived_quotes(suitable, start, end)
    slots = {}
    by_slot = {slot: [] for slot in roi.SLOTS}
    evidence = []
    print(f"JRDB TYB recorded quotes: {len(quotes)}", flush=True)
    quotes.update(
        {
            (key, "ten_am"): (
                price,
                {
                    "source": "JRDB_SED_ODDS10",
                    "nominal_minute": 600,
                    "obtained_minute": None,
                },
            )
            for key, price in morning.items()
        }
    )
    for (key, slot), (prices, quote) in sorted(quotes.items()):
        field, win, place, post, hjc = fields[key]
        prior = _prior_values(
            slot, key, post, quote["obtained_minute"], quotes, morning
        )
        race = roi.Race(
            *key, tuple(_tickets(field, prices, win, place)), {"slot": slot}
        )
        by_slot[slot].append((race, prior))
        evidence.append(
            {
                "day": key[0],
                "race_id": key[1],
                "slot": slot,
                "post_minute": post,
                "hjc_sha256": hjc,
                "prior_markets": sorted({market for _, market in prior}),
                **quote,
            }
        )
    store.write_json("coverage-evidence.json", evidence)
    for slot, races in by_slot.items():
        control, board, winner = _evaluate(slot, races, rules)
        rule = next(
            (q for q in rules if winner and q["rule_id"] == winner["rule_id"]), None
        )
        represented_years = dict(Counter(r.day[:4] for r, _ in races))
        preceding_pick = preceding["slots"][slot]["fixed_from_early"]
        preceding_id = preceding_pick["rule"]["rule_id"] if preceding_pick else None
        slots[slot] = {
            "races": len(races),
            "races_by_year": represented_years,
            "price_pairs": sum(bool(prior) for _, prior in races),
            "evaluated": dict(Counter(v["status"] for v in board)),
            "baseline": control,
            "frozen_rule": {**winner, "rule": rule} if winner else None,
            "short_sample_frozen_rule": next(
                (v for v in board if v["rule_id"] == preceding_id), None
            ),
            "rules_over_break_even_in_each_year_at_least_30_tickets": sum(
                all(
                    v["years"][year]["tickets"] >= 30 and v["years"][year]["roi"] > 1
                    for year in represented_years
                )
                for v in board
            )
            if represented_years
            else None,
        }
        store.write_json(f"slots/{slot}-1000.json", board)
        print(f"{slot}: {len(races)} races | {slots[slot]['evaluated']}", flush=True)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "source_inventory": source,
            "forecasts_by_year": {
                str(year): int(rows.race_id.nunique())
                for year, rows in forecasts.items()
            },
            "full_field_and_payout_matched": len(fields),
            "slots": slots,
            "unique_races_with_any_archive_price": len(
                {(r.day, r.race_id) for rows in by_slot.values() for r, _ in rows}
            ),
            "ambiguous_tyb_times": ambiguous,
            "excluded": omitted,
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
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
