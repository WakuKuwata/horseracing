"""Export decision-time prices separately from verified win/place settlements."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_slot_roi_archive as archive

roi, core, common = archive.roi, archive.core, archive.c
slots = roi.stable_slots
ROOT = archive.ROOT
STAKE = 100
MARKETS = ("win", "place")
EARLIEST = dt.date(2023, 1, 1)
COLUMNS = [
    *core.KEYS, "slot", "source_book", "market", "price_low", "price_high",
    "payout_yen", "refunded",
]


def _field(rows):
    keys = set(rows[core.KEYS[2:]].itertuples(index=False, name=None))
    core.REQUIRE(
        len(keys) == len(rows) == len({number for _, number in keys})
        and len(keys) == len({horse for horse, _ in keys}),
        "V7_ROI_FIELD_DUPLICATED",
    )
    return keys


def _records(key, slot, book, roster, prices, settlements):
    for market in MARKETS:
        if market not in prices or market not in settlements:
            continue
        for horse, number in sorted(roster, key=lambda row: row[1]):
            low, high = prices[market][number]
            paid, refunded = settlements[market][number]
            yield (*key, horse, number, slot, book, market, low, high, paid, refunded)


def _archive_settlement(field, payouts):
    paid = {}
    for market, flags, lines in zip(MARKETS, (field.win, field.top3), payouts[:2], strict=True):
        if market == "place" and (len(field) < 8 or not field.place_training_eligible.all()):
            continue
        values = archive._book(lines, field.loc[flags, "horse_number"])
        if values is not None:
            paid[market] = {int(n): (values.get(n, 0), False) for n in field.horse_number}
    return paid


def _scalar_prices(numbers, wins, places):
    prices = {}
    for market, values in zip(MARKETS, (wins, places), strict=True):
        if market == "place" and len(numbers) < 8:
            continue
        decoded = [slots._price(x) for x in values]
        if all(x is not None for x in decoded):
            prices[market] = {
                int(n): (x, x if market == "win" else None)
                for n, x in zip(numbers, decoded, strict=True)
            }
    return prices


def _tyb(fields, first, last):
    def include(ref):
        day = ref.get("day")
        return (
            ref["kind"] == "TYB" and ref["variant"] in {"archive", "daily"}
            and first.year <= ref["year"] <= last.year
            and (day is None or first.isoformat() <= day <= last.isoformat())
        )

    candidates = defaultdict(list)
    names = ["race_id", "number", "horse_id", "line", *(
        column.name for column in archive.candidate_layout.FIELDS["TYB"]
    )]
    for receipt, members in archive.candidate_sources.archive_members(
        ROOT, {"TYB"}, lambda _: False, include=include
    ):
        for member in members:
            if not first <= member.day <= last:
                continue
            rows, rejected, _, _ = archive.candidate_layout.decode_member("TYB", member.day, member.raw)
            if rejected:
                continue
            groups = defaultdict(list)
            date = member.day.isoformat()
            for row in rows:
                key = date, row[0]
                if key in fields:
                    groups[key].append(dict(zip(names, row, strict=True)))
            for key, records in groups.items():
                roster, post, paid, _, _ = fields[key]
                numbers = [x["number"] for x in records]
                clocks = {x["odds_taken_at"] for x in records}
                posts = {x["post_time"] for x in records}
                if (len(numbers) != len(roster) or set(numbers) != {n for _, n in roster}
                    or len(clocks) != 1 or None in clocks or len(posts) != 1 or None in posts
                    or any(x["cancelled"] not in (False, 0) for x in records)):
                    continue
                observed = archive._minutes(next(iter(clocks)))
                slot = archive._offset_window(post, observed)
                if archive._minutes(next(iter(posts))) != post or slot is None or observed >= post - 1:
                    continue
                prices = _scalar_prices(
                    numbers,
                    (x["tyb_win_odds_snapshot"] for x in records),
                    (x["tyb_place_odds_snapshot"] for x in records),
                )
                if prices.keys() & paid.keys():
                    proof = {"observed_minute": observed, "receipt_sha": receipt,
                             "member": core.morning.reference(member)}
                    candidates[key, slot].append((observed, receipt, prices, proof))
    return candidates


def _proxy(history, start=EARLIEST):
    last = dt.date.fromisoformat(history.race_date.max())
    sed, source = archive.odds_ablation._sed_prices(ROOT, start, last)
    inventory, independent = archive.long_dataset._inventory(ROOT, start, last)
    core.REQUIRE(source == independent, "V7_ROI_ARCHIVE_INVENTORY_CHANGED")
    payouts = archive._payouts(inventory)
    sed_fields = dict(tuple(sed.groupby(core.KEYS[:2], sort=False)))
    exclusions = Counter()
    fields, rows, evidence = {}, [], []
    for key, frame in history.groupby(core.KEYS[:2], sort=False):
        result, settlement = sed_fields.get(key), payouts.get(key)
        if result is None or settlement is None:
            exclusions["missing_sed_or_hjc"] += 1
            continue
        roster = _field(frame)
        if (roster != _field(result) or result.abnormal_code.isin([1, 2]).any()
            or result.post_minutes.nunique() != 1 or result.post_minutes.iloc[0] < 0):
            exclusions["sed_field_or_post_differs"] += 1
            continue
        post = int(result.post_minutes.iloc[0])
        paid = _archive_settlement(frame, settlement)
        sed_sha = inventory[dt.date.fromisoformat(key[0])]["SED"][0]["sha256"]
        fields[key] = roster, post, paid, sed_sha, settlement[2]
        if archive.odds_ablation.MIN_POST_MINUTES <= post <= archive.odds_ablation.MAX_POST_MINUTES:
            prices = _scalar_prices(result.horse_number, result.odds10_win, result.odds10_place)
            output = list(_records(key, "ten_am", "archive_proxy", roster, prices, paid))
            if output:
                rows.extend(output)
                evidence.append({"race_date": key[0], "race_id": key[1], "slot": "ten_am",
                                 "source": "JRDB_SED_ODDS10", "observed_minute": None,
                                 "post_minute": post, "sed_sha": sed_sha, "hjc_sha": settlement[2],
                                 "markets": sorted(prices.keys() & paid.keys())})
    for (key, slot), versions in sorted(_tyb(fields, start, last).items()):
        first, _, raw, proof = min(versions, key=lambda x: (x[0], x[1]))
        prices = {m: values for m, values in raw.items() if all(
            observed != first or m not in other or other[m] == values
            for observed, _, other, _ in versions
        )}
        exclusions["tyb_market_ambiguous_at_same_minute"] += len(raw) - len(prices)
        roster, post, paid, sed_sha, hjc_sha = fields[key]
        output = list(_records(key, slot, "archive_proxy", roster, prices, paid))
        if output:
            rows.extend(output)
            evidence.append({"race_date": key[0], "race_id": key[1], "slot": slot,
                             "source": "JRDB_TYB_ARCHIVE", "post_minute": post,
                             "sed_sha": sed_sha, "hjc_sha": hjc_sha,
                             "markets": sorted(prices.keys() & paid.keys()), **proof})
    return rows, evidence, {"source_inventory": source, "excluded": dict(exclusions),
                            "start": start.isoformat(), "end": last.isoformat()}


def _jra_prices(quote, day, rid, offset, decided):
    core.REQUIRE(
        quote["kind"] == "win_place_odds" and quote["source"] == "jra_official"
        and quote["source_contract_version"] == slots.source.VERSION
        and quote["source_contract_sha"] == slots.source.CONTRACT_SHA
        and quote["race_id"] == rid and quote["race_date"] == day.isoformat(),
        "V7_ROI_QUOTE_IDENTITY_CHANGED",
    )
    official, observed, post = map(slots.instant, (
        quote["official_at"], quote["observed_at"], quote["scheduled_post_at"],
    ))
    nominal = slots.nominal_time(day, post, offset)
    core.REQUIRE(
        official <= observed <= decided < post - dt.timedelta(minutes=1)
        and nominal <= observed
        and all(t.astimezone(roi.JST).date() == day for t in (official, observed, post)),
        "V7_ROI_QUOTE_OUTSIDE_PURCHASE_WINDOW",
    )
    if offset is None:
        lead = (post - nominal).total_seconds() / 60
        valid = (90 <= lead <= 510 and observed < nominal + dt.timedelta(minutes=8)
                 and observed - official <= dt.timedelta(minutes=5)
                 and decided < nominal + dt.timedelta(minutes=30))
    else:
        valid = (quote["schema_version"] == "jra-official-win-place-snapshot-v1"
                 and quote["nominal_offset_minutes"] == offset
                 and decided < post - dt.timedelta(minutes=slots.NEXT_OFFSET[offset]))
    core.REQUIRE(valid, "V7_ROI_QUOTE_SLOT_CHANGED")
    ids, numbers, roster = set(), set(), set()
    market = defaultdict(dict)
    for row in quote["rows"]:
        horse, number, values = row["horse_id"], row["horse_number"], row["values"]
        status = values["entry_status"]
        core.REQUIRE(
            slots.stable.HORSE_ID.fullmatch(horse) and type(number) is int and 1 <= number <= 18
            and horse not in ids and number not in numbers
            and status in {"started", "cancelled", "excluded"},
            "V7_ROI_QUOTE_FIELD_CHANGED",
        )
        ids.add(horse)
        numbers.add(number)
        if status != "started":
            continue
        roster.add((horse, number))
        win, low, high = (slots._price(values[k]) for k in ("win_odds", "place_low", "place_high"))
        if win is not None:
            market["win"][number] = (win, win)
        if low is not None and high is not None and low <= high:
            market["place"][number] = (low, high)
    prices = {k: v for k, v in market.items() if len(v) == len(roster)}
    if len(roster) < 8:
        prices.pop("place", None)
    return roster, prices, (nominal, official, observed, post)


def _official(refs):
    release_path = core.serving.refined_release_path(ROOT)
    release = core._sealed(release_path, "release_sha")
    rows, _, _, bounds, admissions = core.observed_inputs(release_path, refs)
    manifest = core.refine.rank._manifest(core.MORNING, "jrdb-morning-dataset-v1")
    cutoffs = {day: slots.instant(info["cutoff"]) for day, info in manifest["days"].items()}
    now = dt.datetime.now(dt.UTC)
    output, evidence, omitted = [], [], Counter()
    eligible = 0
    for key, frame in rows.groupby(core.KEYS[:2], sort=False):
        date, rid = key
        declared, ready, _, settled_sha = bounds[key]
        if not ready <= cutoffs[date] < declared:
            continue
        eligible += 1
        roster = _field(frame)
        settlement = roi._outcome(date, rid, now)
        if settlement is None:
            omitted["settlement_unavailable"] += 1
            continue
        proof, pins = settlement
        core.REQUIRE(settled_sha in pins.values(), "V7_ROI_OFFICIAL_SETTLEMENT_CHANGED")
        paid = {m: value for m, depth in zip(MARKETS, (1, 3 if len(roster) >= 8 else None), strict=True)
                if (value := roi._market_payout(proof, roster, m, depth)) is not None}
        date_obj = dt.date.fromisoformat(date)
        for slot, offset in core.SLOTS.items():
            options = []
            for quote, decided, path, binding, _ in roi._quote_candidates(date_obj, rid, offset, now, release["release_sha"]):
                try:
                    starters, prices, timing = _jra_prices(quote, date_obj, rid, offset, decided)
                except roi.ERRORS:
                    omitted[f"{slot}_invalid_or_late_quote"] += 1
                    continue
                nominal, official, observed, post = timing
                if starters != roster or post != declared or ready > nominal:
                    omitted[f"{slot}_field_post_or_morning_changed"] += 1
                    continue
                records = list(_records(key, slot, "official", roster, prices, paid))
                if not records:
                    continue
                options.append((observed, str(path), records, {
                    "race_date": date, "race_id": rid, "slot": slot, "source": "JRA_OFFICIAL",
                    "nominal_at": nominal.isoformat(), "official_at": official.isoformat(),
                    "observed_at": observed.isoformat(), "decided_at": decided.isoformat(),
                    "post_at": post.isoformat(), "morning_ready_at": ready.isoformat(),
                    "morning_cutoff_at": cutoffs[date].isoformat(), "binding": binding,
                    "quote_file_sha": common.file_sha(path), "quote_semantic_sha": common.digest(quote),
                    "settlement_sha": settled_sha, "settlement_sources": pins,
                    "markets": sorted(prices.keys() & paid.keys()),
                }))
            if not options:
                omitted[f"{slot}_no_eligible_quote_and_market"] += 1
                continue
            _, _, records, quote_proof = min(options, key=lambda x: x[:2])
            output.extend(records)
            evidence.append(quote_proof)
    core.REQUIRE(eligible == 96, "V7_ROI_SAVED_MORNING_COHORT_CHANGED")
    return output, evidence, {"eligible_races": eligible, "admissions": dict(admissions),
                               "excluded": dict(omitted)}


def run(output):
    store = ArtifactStore(output.resolve())
    features = core.PRIOR / "features.parquet"
    registration = core._sealed(core.PRIOR / "registration.json", "registration_sha")
    refs = {str(p): common.file_sha(p) for p in (Path(__file__), features, core.PRIOR / "registration.json")}
    core.REQUIRE(refs[str(features)] == registration["sources"][str(features)], "V7_ROI_ROSTER_CHANGED")
    history = pd.read_parquet(features, columns=[*core.KEYS, "win", "top3", "place_training_eligible"])
    history = history.loc[history.race_date.ge(EARLIEST.isoformat())]
    official, jra_evidence, saved_counts = _official(refs)
    print(f"JRA official: {len(jra_evidence)} priced race-slots", flush=True)
    proxies, proxy_evidence, proxy_counts = _proxy(history)
    prices = pd.DataFrame.from_records([*proxies, *official], columns=COLUMNS).astype({
        "horse_number": "int64", "payout_yen": "int64", "refunded": "bool",
        "price_low": "float64", "price_high": "float64",
    })
    keys = [*core.KEYS, "source_book", "slot", "market"]
    core.REQUIRE(not prices.duplicated(keys).any() and prices.price_low.notna().all(), "V7_ROI_PRICE_KEYS_CHANGED")
    path = store.write_parquet("prices.parquet", prices.sort_values(keys).reset_index(drop=True))
    proof = store.write_json("price-evidence.json", {"official": jra_evidence, "archive_proxy": proxy_evidence})
    counts = (prices.drop_duplicates(["race_date", "race_id", "source_book", "slot", "market"])
              .groupby(["source_book", "slot", "market"]).size())
    report = store.write_json("report.json", common.seal({
        "kind": "stable-v7-roi-prices-v1", "source_pins": refs,
        "official": saved_counts, "archive_proxy": proxy_counts,
        "races_by_source_slot_market": [{"source_book": book, "slot": slot, "market": market, "races": int(n)}
                                         for (book, slot, market), n in counts.items()],
        "purchase_cutoff": "JRA online PAT: strictly before scheduled post minus one minute",
        "field_policy": "Whole saved roster per race; independent payout and pricing by market. Place scope follows the current product at eight or more priced starters.",
        "archive_limits": "SED10 has no actual capture clock. TYB has recorded odds time but was acquired later and identifies runners by horse number. Archived place has a single price; upper is null. Archived roster changes are excluded.",
        "settlement_policy": "JPY per 100 yen. HJC reconciled against published winners; JRA official result and payout. Official scratched ticket returns 100 yen when supported by the saved roster.",
        "outputs": {p.name: common.file_sha(p) for p in (path, proof)},
    }, "report_sha"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
