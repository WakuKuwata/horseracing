"""Replay rank, confidence and market patterns using unmodified JRDB predictions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import itertools
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_morning184 import common as c

from . import stable_probability_audit as audit

archive, core, roi = audit.archive, audit.core, audit.roi
ROOT = audit.ROOT
FAMILIES = {
    "rank_agreement": (1, 2, 3, 4),
    "modest_market_discount": (2, 3, 4, 5),
    "large_market_discount": (2, 3, 4, 6),
    "market_over_model": (3, 4, 5, 6),
    "rank_sum": (4, 6, 8, 10),
    "clear_model_favorite": (0.03, 0.06, 0.10, 0.16),
    "close_model_field": (0.03, 0.06, 0.09, 0.14),
    "concentrated_market": (0.24, 0.30, 0.36, 0.42),
    "open_market": (0.16, 0.20, 0.24, 0.28),
    "place_strength": (0.35, 0.45, 0.50, 0.55),
    "top_two_strength": (0.25, 0.35, 0.45, 0.55),
    "vulnerable_market_favorite": (0.65, 0.80, 0.95, 1.10),
    "win_price_band": ((2, 5), (5, 10), (10, 25), (25, 60)),
    "shortening_since_prior_quote": (0.80, 0.88, 0.95, 1.00),
    "positive_model_market_probability_gap": (0.015, 0.03, 0.05, 0.08),
}
MODES = ("win", "place", "win_and_place", "choose_market_by_model")
TICKETS = (
    "best_one",
    "best_two",
    "highest_win_probability",
    "two_if_close",
    "one_if_clear",
)
YEARS = ("2023", "2024", "2025", "2026")
DEV = ("2023", "2024")
HELD = ("2025", "2026")
MIN_DEV_TICKETS = 100
MIN_DEV_DAYS = 20
MIN_HELD_TICKETS = 100


def proposals():
    out = []
    for family, levels in FAMILIES.items():
        for value, mode, portfolio in itertools.product(levels, MODES, TICKETS):
            rule = {
                "family": family,
                "level": value,
                "market": mode,
                "portfolio": portfolio,
            }
            out.append({**rule, "rule_id": c.digest(rule)})
    core.REQUIRE(
        len(out) == len({r["rule_id"] for r in out}) == 1200, "MARKET_PATTERN_COUNT"
    )
    return out


def _score(family, level, h, context):
    n, p, top2, top3, model, market, odds, implied, prior = h
    leader_gap, market_strength, favorite_model, favorite_implied = context
    gap = market - model
    if family == "rank_agreement":
        return -max(model, market) if max(model, market) <= level else None
    if family == "modest_market_discount":
        return -model if model <= 3 and 1 <= gap <= level else None
    if family == "large_market_discount":
        return gap if model <= 4 and gap >= level else None
    if family == "market_over_model":
        return (
            -market if market <= 2 and 2 <= model <= level and market < model else None
        )
    if family == "rank_sum":
        return -(model + market) if model + market <= level else None
    if family == "clear_model_favorite":
        return p if model == 1 and market <= 4 and leader_gap >= level else None
    if family == "close_model_field":
        return (
            -model
            if leader_gap <= level and model <= 3 and 1 <= gap and market <= 8
            else None
        )
    if family == "concentrated_market":
        return (
            -(model + market)
            if market_strength >= level and max(model, market) <= 2
            else None
        )
    if family == "open_market":
        return p if market_strength <= level and model <= 3 and market <= 8 else None
    if family == "place_strength":
        return top3 if model >= 2 and top3 >= level and market <= 8 else None
    if family == "top_two_strength":
        return top2 if top2 >= level and model <= 3 and market <= 6 else None
    if family == "vulnerable_market_favorite":
        return (
            p
            if favorite_model < level * favorite_implied
            and market > 1
            and model <= 3
            and market <= 7
            else None
        )
    if family == "win_price_band":
        return p if level[0] <= odds < level[1] and model <= 5 else None
    if family == "shortening_since_prior_quote":
        return (
            1 - odds / prior if prior and odds / prior <= level and model <= 5 else None
        )
    if family == "positive_model_market_probability_gap":
        return p - implied if model <= 6 and p - implied >= level else None
    raise ValueError("MARKET_PATTERN_UNKNOWN_FAMILY")


def _contexts(books, shape, prior):
    win, place = _books(books)
    total = sum(1 / t.price_low for t in win.values())
    leaders = sorted((t.probability for t in win.values()), reverse=True)
    market_favorite = min(win.values(), key=lambda t: (t.price_low, t.number))
    strongest = 1 / market_favorite.price_low / total
    context = leaders[0] - leaders[1], strongest, market_favorite.probability, strongest
    by_horse = [
        (
            n,
            t.probability,
            *shape[n],
            t.model_rank,
            t.market_rank,
            t.price_low,
            1 / t.price_low / total,
            prior.get((n, "win"), (None, None))[0],
        )
        for n, t in win.items()
    ]
    return by_horse, context, win, place


def _books(tickets):
    return (
        {t.number: t for t in tickets if t.market == kind} for kind in ("win", "place")
    )


def _ticket_options(horse, mode, win, place):
    n, p, _, top3, *_ = horse
    if mode == "win":
        return (win[n],)
    if mode == "place":
        return (place[n],) if n in place else ()
    if mode == "win_and_place":
        return (win[n], place[n]) if n in place else ()
    return (win[n],) if n not in place or p >= 0.45 * top3 else (place[n],)


def _portfolios(ranked):
    if not ranked:
        return ((),) * len(TICKETS)
    top, tickets = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    highest_win = max(ranked, key=lambda row: (row[0][1], -row[0][0]))[1]
    return (
        tickets,
        tickets + second[1] if second else tickets,
        highest_win,
        tickets + second[1] if second and top[1] - second[0][1] <= 0.04 else tickets,
        () if second and top[1] - second[0][1] < 0.03 else tickets,
    )


def _picks(books, shape, prior):
    by_horse, context, win, place = _contexts(books, shape, prior)
    for family, levels in FAMILIES.items():
        for value in levels:
            matched = [
                (score, h)
                for h in by_horse
                if (score := _score(family, value, h, context)) is not None
            ]
            matched.sort(key=lambda row: (-row[0], -row[1][1], row[1][0]))
            for market in MODES:
                usable = [
                    (h, bet)
                    for _, h in matched
                    if (bet := _ticket_options(h, market, win, place))
                ]
                yield from _portfolios(usable)


def _long_inputs(frames, report):
    protocol = core._sealed(audit.LONG / "registration.json", "registration_sha")
    start, end = (dt.date.fromisoformat(protocol[k]) for k in ("start", "end"))
    inventories, source = archive.long_dataset._inventory(ROOT, start, end)
    prices, price_source = archive.odds_ablation._sed_prices(ROOT, start, end)
    core.REQUIRE(
        source == price_source == report["source_inventory"],
        "PATTERNS_ARCHIVE_INVENTORY_CHANGED",
    )
    fields, morning, _ = archive._price_inputs(
        frames, prices, archive._payouts(inventories)
    )
    allowed = {
        key: (set(value[0].horse_number), value[3]) for key, value in fields.items()
    }
    tyb, _ = archive._archived_quotes(allowed, start, end)
    checked = audit._json(
        audit.LONG / "coverage-evidence.json",
        report["outputs"]["coverage-evidence.json"],
    )
    out = {slot: [] for slot in roi.SLOTS}
    for row in checked:
        key, slot = (row["day"], row["race_id"]), row["slot"]
        field, wins, places, post, sha = fields[key]
        core.REQUIRE(sha == row["hjc_sha256"], "PATTERNS_HJC_CHANGED")
        if slot == "ten_am":
            quote = morning[key]
        else:
            quote, proof = tyb[key, slot]
            core.REQUIRE(
                all(row[k] == v for k, v in proof.items()), "PATTERNS_TYB_CHANGED"
            )
        prior = archive._prior_values(
            slot, key, post, row["obtained_minute"], tyb, morning
        )
        ranks = {
            n: (p2, p3)
            for n, p2, p3 in field[
                ["horse_number", "top2_probability", "top3_probability"]
            ].itertuples(index=False, name=None)
        }
        out[slot].append(
            (
                roi.Race(
                    *key, tuple(archive._tickets(field, quote, wins, places)), row
                ),
                ranks,
                prior,
            )
        )
    core.REQUIRE(
        all(len(v) == report["slots"][slot]["races"] for slot, v in out.items()),
        "PATTERNS_ARCHIVE_COHORT_CHANGED",
    )
    return out


def _official_inputs(path, release, refs):
    report = core._sealed(audit.LIVE / "report.json", "report_sha")
    current_t90 = report["slots"]["t90"]["current_rule"]
    core.REQUIRE(
        current_t90["rule_id"] == archive.study.T90_CURRENT,
        "PATTERNS_CURRENT_T90_CHANGED",
    )
    now = dt.datetime.now(dt.UTC)
    model, _, _ = roi._saved_morning(path, refs)
    out, race_entries = {}, defaultdict(list)
    for slot, offset in roi.SLOTS.items():
        child = f"slots/{slot}-evidence.json"
        entries = audit._json(audit.LIVE / child, report["outputs"][child])
        out[slot] = []
        for row in entries:
            key = row["day"], row["race_id"]
            original = Path(row["quote_path"])
            core.REQUIRE(
                c.file_sha(original) == row["quote_file_sha256"]
                and all(
                    c.file_sha(p) == sha for p, sha in row["settlement_sources"].items()
                ),
                "PATTERNS_OFFICIAL_RECEIPT_CHANGED",
            )
            p = model[key]
            if row["forecast"] == "saved_active_decision":
                saved = roi.stable_slots.read_decision(
                    ROOT,
                    original,
                    dt.date.fromisoformat(key[0]),
                    key[1],
                    offset,
                    now=now,
                )
                core.REQUIRE(
                    saved["release_sha"] == release["release_sha"],
                    "PATTERNS_FORECAST_RELEASE_DIFFERS",
                )
                p = roi._proof_field(saved["rows"])
            model_values = {n: v for (_, n), v in p.items()}
            bets = tuple(roi.Ticket(**t) for t in row["tickets"])
            core.REQUIRE(
                all(
                    abs(
                        model_values[t.number][0 if t.market == "win" else 2]
                        - t.probability
                    )
                    < 1e-12
                    for t in bets
                ),
                "PATTERNS_PROBABILITY_CHANGED",
            )
            race = roi.Race(*key, bets, row)
            race_entries[key].append(race)
            out[slot].append((race, {n: v[1:] for n, v in model_values.items()}))
    output = {}
    early = {key: archive.study._morning8(key, model[key]) for key in race_entries}
    for slot, rows in out.items():
        output[slot] = [
            (
                r,
                s,
                archive.study._recent_prices(
                    r, race_entries[r.day, r.race_id], early[r.day, r.race_id]
                )[0],
            )
            for r, s in rows
        ]
    return output, current_t90


def _economics(races, grid, slot, t90):
    n = len(races)
    tickets = np.zeros((len(grid) + 1, n), dtype=np.int16)
    paid = np.zeros(tickets.shape, dtype=np.int32)
    highest = np.zeros(tickets.shape, dtype=np.int32)
    hits = np.zeros(tickets.shape, dtype=np.int8)
    ev = np.zeros(tickets.shape, dtype=np.float64)
    masks = np.zeros(tickets.shape, dtype=np.uint64)
    for col, (race, shape, prior) in enumerate(races):
        current = (
            roi._selection(t90, race.tickets)
            if slot == "t90"
            else roi._baseline(slot, race.tickets)
        )
        for i, chosen in enumerate(
            itertools.chain(_picks(race.tickets, shape, prior), (current,))
        ):
            if not chosen:
                continue
            tickets[i, col] = len(chosen)
            paid[i, col] = sum(t.payout for t in chosen)
            highest[i, col] = max(t.payout for t in chosen)
            hits[i, col] = sum(t.payout > 0 and not t.refunded for t in chosen)
            ev[i, col] = sum(
                t.probability * (t.price_low + 0.25 * (t.price_high - t.price_low))
                for t in chosen
            )
            masks[i, col] = sum(
                1 << ((t.number - 1) + (18 if t.market == "place" else 0))
                for t in chosen
            )
    return tickets, paid, highest, hits, ev, masks


def _metrics(stats, days, subset):
    count, payout, maximum, hosts, ev, _ = stats
    base = archive._summaries((count, payout, maximum, None), days, subset)
    hits = hosts[:, subset].sum(axis=1)
    displayed = ev[:, subset].sum(axis=1)
    for record, hit, total in zip(base, hits, displayed, strict=True):
        record["hit_tickets"] = int(hit)
        record["mean_ev_for_reference"] = (
            float(total / record["tickets"]) if record["tickets"] else None
        )
        record["net_yen_per_race"] = (
            float(record["net_yen"] / record["races"]) if record["races"] else None
        )
    return base


def _raceday_ci(stats, index, days, match):
    count, paid, _, _, _, _ = stats
    delta = (paid[index] - roi.AMOUNT * count[index]) - (
        paid[-1] - roi.AMOUNT * count[-1]
    )
    active_days = np.unique(days[match])
    if len(active_days) < 10:
        return None
    by_day = np.asarray(
        [
            (
                delta[(days == day) & match].sum(),
                np.count_nonzero((days == day) & match),
            )
            for day in active_days
        ]
    )
    bootstrap = np.random.default_rng(20261130).integers(
        len(by_day), size=(4000, len(by_day))
    )
    totals = by_day[bootstrap].sum(axis=1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()


def _matching_rank_results(rows, stats, indices, days, membership):
    if not indices:
        return {}
    counts = stats[0][indices]
    masks = stats[-1][indices]
    results = {}
    for ranking in ("model_rank", "market_rank"):
        paid = np.zeros_like(counts, dtype=np.int32)
        highest = np.zeros_like(paid)
        for col, (race, _, _) in enumerate(rows):
            win, place = _books(race.tickets)
            ordered_win, ordered_place = (
                sorted(book.values(), key=lambda t: (getattr(t, ranking), t.number))
                for book in (win, place)
            )
            for i, mask in enumerate(masks[:, col]):
                if not mask:
                    continue
                number_win = (int(mask) & ((1 << 18) - 1)).bit_count()
                number_place = int(mask >> np.uint64(18)).bit_count()
                chosen = ordered_win[:number_win] + ordered_place[:number_place]
                core.REQUIRE(len(chosen) == counts[i, col], "MATCHED_STAKE_CHANGED")
                paid[i, col] = sum(t.payout for t in chosen)
                highest[i, col] = max(t.payout for t in chosen)
        results[ranking] = {
            year: archive._summaries((counts, paid, highest, None), days, subset)
            for year, subset in membership.items()
        }
    return {
        index: {
            ranking: {year: table[i] for year, table in results[ranking].items()}
            for ranking in results
        }
        for i, index in enumerate(indices)
    }


def _development_winner(board, indices):
    def ok(i):
        return all(
            board[i]["years"][year]["tickets"] >= MIN_DEV_TICKETS
            and board[i]["years"][year]["bet_days"] >= MIN_DEV_DAYS
            for year in DEV
        )

    def key(i):
        samples = [board[i]["years"][year] for year in DEV]
        shrink = [
            ((s["paid_yen"] - s["max_ticket_payout_yen"]) / 100 + 30)
            / (s["tickets"] - 1 + 30)
            for s in samples
        ]
        return (
            min(shrink),
            float(np.mean(shrink)),
            sum(sample["tickets"] for sample in samples),
            board[i]["rule_id"],
        )

    return max((i for i in indices if ok(i)), key=key, default=None)


def _held_viability(item, years):
    return bool(years) and all(
        item["years"][year]["tickets"] >= MIN_HELD_TICKETS
        and item["years"][year]["roi_excluding_top_ticket"] > 1
        for year in years
    )


def _archive_report(rows, grid, slot, t90):
    stats = _economics(rows, grid, slot, t90)
    days = np.asarray([item[0].day for item in rows], dtype="U10")
    membership = {year: np.char.startswith(days, year) for year in YEARS}
    metrics = {
        year: _metrics(stats, days, subset) for year, subset in membership.items()
    }
    baseline = {year: values[-1] for year, values in metrics.items()}
    board = [
        {
            "rule_id": rule["rule_id"],
            "years": {year: v[i] for year, v in metrics.items()},
        }
        for i, rule in enumerate(grid)
    ]
    year_coverage = {year: int(mask.sum()) for year, mask in membership.items()}
    represented = [year for year in HELD if year_coverage[year]]
    chosen = _development_winner(board, range(len(board)))
    family_options = {
        family: _development_winner(
            board, [i for i, item in enumerate(grid) if item["family"] == family]
        )
        for family in FAMILIES
    }
    chosen_index = sorted(
        {i for i in (chosen, *family_options.values()) if i is not None}
    )
    controls = _matching_rank_results(rows, stats, chosen_index, days, membership)
    frozen = {
        grid[i]["rule_id"]: {
            "rule": grid[i],
            **board[i],
            "paired_day_bootstrap95_net_yen_difference": {
                year: _raceday_ci(stats, i, days, membership[year])
                for year in represented
            },
            "same_races_ticket_types_and_counts": controls[i],
        }
        for i in chosen_index
    }
    return {
        "races": len(rows),
        "races_by_year": year_coverage,
        "unique_ticket_sets": len({row.tobytes() for row in stats[-1][:-1]}),
        "patterns_with_bets": sum(
            any(v["tickets"] for v in item["years"].values()) for item in board
        ),
        "baseline": baseline,
        "all_family_finalists": {
            key: grid[i]["rule_id"] if i is not None else None
            for key, i in family_options.items()
        },
        "overall_frozen": grid[chosen]["rule_id"] if chosen is not None else None,
        "frozen": frozen,
        "held_out_years_with_quotes": represented,
        "frozen_finalists_over_100_after_top_payout_in_held_years": [
            k for k, v in frozen.items() if _held_viability(v, represented)
        ],
        "all_patterns_over_100_after_top_payout_in_held_years": sum(
            _held_viability(v, represented) for v in board
        ),
    }, board


def _official_report(rows, grid, slot, t90, finalists):
    stats = _economics(rows, grid, slot, t90)
    days = np.asarray([item[0].day for item in rows], dtype="U10")
    metrics = _metrics(stats, days, np.ones(len(days), dtype=bool))
    board = [
        {"rule_id": rule["rule_id"], "metrics": metric}
        for rule, metric in zip(grid, metrics[:-1], strict=True)
    ]
    return {
        "races": len(rows),
        "days": dict(Counter(days.tolist())),
        "baseline": metrics[-1],
        "unique_ticket_sets": len({row.tobytes() for row in stats[-1][:-1]}),
        "patterns_with_bets": sum(bool(v["metrics"]["tickets"]) for v in board),
        "long_archive_frozen_rules": {
            row["rule_id"]: row["metrics"]
            for row in board
            if row["rule_id"] in finalists
        },
    }, board


def run(output):
    store = ArtifactStore(output.resolve())
    raw = core._sealed(audit.LONG / "report.json", "report_sha")
    release_path = core.serving.refined_release_path(ROOT)
    release = core._sealed(release_path, "release_sha")
    active = core.serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    core.REQUIRE(
        active and active["release_sha"] == release["release_sha"],
        "PATTERNS_ACTIVE_RELEASE_CHANGED",
    )
    for name, expected in release["files"].items():
        core.REQUIRE(
            c.file_sha(release_path.with_name(name)) == expected,
            "PATTERNS_RELEASE_BYTES_CHANGED",
        )
    refs = {
        str(p): c.file_sha(p)
        for p in (
            Path(__file__),
            release_path,
            audit.LONG / "report.json",
            audit.LIVE / "report.json",
        )
    }
    grid = proposals()
    protocol = c.seal(
        {
            "model": release["model"],
            "release_sha": release["release_sha"],
            "families": FAMILIES,
            "bet_markets": MODES,
            "portfolios": TICKETS,
            "rules": len(grid),
            "stake_yen_per_ticket": roi.AMOUNT,
            "probabilities": "Unmodified historical JRDB rank model; no same-race market features or corrections.",
            "decision": "Use ranks, probability profile, price buckets, and market structure. p x current price is reported for reference.",
            "selection": "2023 and 2024 only; risk-adjust each year's result after removing its highest payout; rank by the weaker year",
            "rank_controls": "For each frozen rule, replace bets with as many selections from the top of each ranking on the same races, separately by win/place ticket type.",
            "held": HELD,
            "minimum_development_tickets_per_year": MIN_DEV_TICKETS,
            "minimum_development_bet_dates_per_year": MIN_DEV_DAYS,
            "minimum_held_tickets_for_diagnostic": MIN_HELD_TICKETS,
            "source": "Verified SED/TYB plus HJC archive, separate stored same-slot JRA quote and settlement replay.",
            "future_holdout": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    store.write_json("proposals.json", grid)
    forecasts = audit._probabilities(release_path, release, raw, refs)
    long = _long_inputs(forecasts, raw)
    official, t90 = _official_inputs(release_path, release, refs)
    histories, observed = {}, {}
    for slot in roi.SLOTS:
        histories[slot], board = _archive_report(long[slot], grid, slot, t90)
        store.write_json(f"archive/{slot}.json", board)
        observed[slot], short = _official_report(
            official[slot], grid, slot, t90, histories[slot]["frozen"]
        )
        store.write_json(f"jra/{slot}.json", short)
        print(
            slot,
            f"archive {len(long[slot])} races, JRA {len(official[slot])} races, {len(grid)} patterns each",
            flush=True,
        )
    report = c.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "archive_eligible_model_races": sum(
                x.race_id.nunique() for x in forecasts.values()
            ),
            "archive_unique_scored_races": len(
                {(r.day, r.race_id) for rows in long.values() for r, _, _ in rows}
            ),
            "official_unique_scored_races": len(
                {(r.day, r.race_id) for rows in official.values() for r, _, _ in rows}
            ),
            "archive": histories,
            "saved_jra": observed,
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
