"""Replay flat-stake win and place policies with the frozen v7 probabilities."""

from __future__ import annotations

import argparse
import ast
from datetime import UTC, datetime, date
from decimal import Decimal
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving, stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
MARKETS = ("win", "place")
SLOTS = ("ten_am", "t90", "t60", "t30", "t15", "t5")
DEVELOPMENT = ("2023", "2024")
TEST = ("2025", "2026")
PORTABLE_SLOTS = ("ten_am", "t30", "t15")
YEN = 100
PLACE_POLICY_PATH = common.ROOT / "api/src/horseracing_api/purchase_candidates.py"


def _place_policy():
    keys = {
        "T90_PLACE_MINIMUM_PROBABILITY",
        "T90_PLACE_THRESHOLD",
        "T90_PLACE_ODDS_RANGE_WEIGHT",
    }
    return {
        line.targets[0].id: ast.literal_eval(line.value)
        for line in ast.parse(PLACE_POLICY_PATH.read_bytes()).body
        if isinstance(line, ast.Assign)
        and len(line.targets) == 1
        and isinstance(line.targets[0], ast.Name)
        and line.targets[0].id in keys
    }


def _rules(market):
    minimum = (
        (0.06, 0.10, 0.15, 0.22, 0.30)
        if market == "win"
        else (0.15, 0.25, 0.35, 0.45, 0.55)
    )
    limits = (12, 30, None) if market == "win" else (3, 5, None)
    margins = (
        (0.025, 0.05, 0.075, 0.10) if market == "win" else (0.04, 0.08, 0.12, 0.16)
    )
    rows = [
        {
            "family": "minimum_probability",
            "minimum": p,
            "ev": ev,
            "odds_cap": limit,
            "cap": cap,
        }
        for p, ev, limit, cap in product(
            minimum, (1.0, 1.05, 1.10, 1.20, 1.35, 1.50), limits, (1, 2, 3)
        )
    ]
    rows += [
        {"family": "model_rank", "rank": rank, "ev": ev, "odds_cap": limit, "cap": cap}
        for rank, ev, limit, cap in product(
            (1, 2, 3, 5), (0.85, 1.0, 1.10, 1.20, 1.35), limits, (1, 2)
        )
    ]
    rows += [
        {"family": "market_rank_gap", "gap": gap, "rank": rank, "ev": ev, "cap": cap}
        for gap, rank, ev, cap in product(
            (1, 2, 3, 4), (3, 5, 8), (1.0, 1.10, 1.25, 1.40), (1, 2)
        )
    ]
    rows += [
        {"family": "clear_model_favorite", "margin": margin, "ev": ev, "cap": 1}
        for margin, ev in product(margins, (0, 0.95, 1.03, 1.15))
    ]
    rows += [{"family": "model_top", "cap": n} for n in (1, 2, 3)]
    if market == "place":
        rows += [
            {
                "family": "official_place_range",
                "width": width,
                "minimum": p,
                "ev": ev,
                "cap": cap,
            }
            for width, p, ev, cap in product(
                (1.25, 1.50, 2.0), (0.3, 0.45, 0.6), (1.0, 1.10, 1.25, 1.4), (1, 2)
            )
        ]
    return [{**r, "id": common.digest([market, r])} for r in rows]


class Book:
    def __init__(self, frame, market, slot):
        frame = frame.sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        )
        self.market, self.slot = market, slot
        self.keys = frame[["race_date", "race_id"]].drop_duplicates()
        self.days = self.keys.race_date.to_numpy(dtype="U10")
        groups = frame.groupby(["race_date", "race_id"], sort=False)
        lengths = groups.size().to_numpy()
        race = np.repeat(np.arange(len(lengths)), lengths)
        runner = groups.cumcount().to_numpy()
        shape = (len(lengths), 18)
        self.active = np.zeros(shape, dtype=bool)
        self.active[race, runner] = True

        def unpack(name, fill, dtype):
            values = np.full(shape, fill, dtype=dtype)
            values[race, runner] = frame[name].to_numpy(dtype=dtype)
            return values

        self.p = unpack("probability", 0.0, float)
        self.low = unpack("price_low", 0.0, float)
        self.high = unpack("price_high", np.nan, float)
        self.paid = unpack("payout_yen", 0, np.int32)
        self.refunded = unpack("refunded", False, bool)
        self.ev = np.round(self.p * self.low, 12)
        self.width = np.full(shape, np.nan, dtype=float)
        np.divide(self.high, self.low, out=self.width, where=self.low > 0)
        self.p_rank = 1 + (
            (self.p[:, :, None] < self.p[:, None, :]) & self.active[:, None, :]
        ).sum(axis=2)
        self.rank = 1 + (
            (self.low[:, :, None] > self.low[:, None, :]) & self.active[:, None, :]
        ).sum(axis=2)
        self.ev_order = np.argsort(-self.ev, axis=1, kind="stable")
        self.p_order = np.argsort(-self.p, axis=1, kind="stable")
        first = np.take_along_axis(self.p, self.p_order[:, :2], axis=1)
        self.margin = first[:, 0] - first[:, 1]

    def pick(self, rule):
        family = rule["family"]
        valid = self.active.copy()
        if family == "market_top":
            rank = np.argsort(
                np.where(self.active, self.low, np.inf), axis=1, kind="stable"
            )
            return self._cap(valid, rank, 1)
        if family == "current_win":
            policy = stable_slots.TEN_AM_POLICY
            floor = (
                np.where(
                    self.rank >= policy["longshot_rank"],
                    policy["longshot"],
                    policy["regular"],
                )
                if self.slot == "ten_am"
                else policy["regular"]
            )
            levels = np.broadcast_to(floor, self.p.shape)
            valid[valid] = np.fromiter(
                (
                    Decimal(str(p)) * Decimal(str(odds)) > Decimal(str(mark))
                    for p, odds, mark in zip(
                        self.p[valid], self.low[valid], levels[valid], strict=True
                    )
                ),
                dtype=bool,
            )
            return valid
        if family == "current_t90_place":
            rule = _place_policy()
            width = rule["T90_PLACE_ODDS_RANGE_WEIGHT"]
            minimum = rule["T90_PLACE_MINIMUM_PROBABILITY"]
            threshold = rule["T90_PLACE_THRESHOLD"]
            complete = (np.isfinite(self.high) | ~valid).all(axis=1)
            score = np.round(self.p * (self.low + width * (self.high - self.low)), 12)
            order = np.lexsort(
                (
                    np.broadcast_to(np.arange(self.p.shape[1]), self.p.shape),
                    -self.p,
                    -score,
                ),
                axis=1,
            )
            return self._cap(
                valid & complete[:, None] & (self.p >= minimum) & (score > threshold),
                order,
                1,
            )
        if family == "place_ev_control":
            return self._cap(valid & (self.ev > 1.20), self.ev_order, 1)
        if family == "model_top":
            return self._cap(valid, self.p_order, rule["cap"])
        if "minimum" in rule:
            valid &= self.p >= rule["minimum"]
        if "rank" in rule:
            valid &= self.p_rank <= rule["rank"]
        if "gap" in rule:
            valid &= self.rank - self.p_rank >= rule["gap"]
        if "margin" in rule:
            valid &= (self.margin >= rule["margin"])[:, None] & (self.p_rank == 1)
        if "width" in rule:
            valid &= self.width <= rule["width"]
        if rule.get("odds_cap") is not None:
            valid &= self.low <= rule["odds_cap"]
        valid &= self.ev > rule["ev"]
        return self._cap(valid, self.ev_order, rule["cap"])

    @staticmethod
    def _cap(valid, order, cap):
        ranked = np.take_along_axis(valid, order, axis=1)
        eligible = ranked & (np.cumsum(ranked, axis=1) <= cap)
        out = np.empty_like(valid)
        np.put_along_axis(out, order, eligible, axis=1)
        return out

    def stats(self, picked, take, *, detail=False):
        used = picked[take]
        paid = self.paid[take] * used
        refund = self.refunded[take] & used
        count = int(used.sum())
        back = int(paid.sum())
        races = used.any(axis=1)
        dates = self.days[take]
        amount = count * YEN
        highest = int(paid.max(initial=0))
        summary = {
            "eligible_races": int(take.sum()),
            "eligible_days": len(set(dates)),
            "bet_races": int(races.sum()),
            "bet_days": len(set(dates[races])),
            "tickets": count,
            "staked_yen": amount,
            "paid_yen": back,
            "refund_tickets": int(refund.sum()),
            "hits": int(((paid > 0) & ~refund).sum()),
            "net_yen": back - amount,
            "roi": back / amount if amount else None,
            "roi_without_largest": (back - highest) / (amount - YEN)
            if count > 1
            else None,
            "largest_ticket_payout": highest,
            "net_per_eligible_race_yen": (back - amount) / len(used)
            if len(used)
            else None,
        }
        if detail:
            _, idx = np.unique(dates, return_inverse=True)
            daily_stake = np.bincount(idx, weights=used.sum(axis=1) * YEN)
            daily_paid = np.bincount(idx, weights=paid.sum(axis=1))
            cumulative = np.r_[0, (daily_paid - daily_stake).cumsum()]
            summary["max_day_end_drawdown_yen"] = int(
                np.max(np.maximum.accumulate(cumulative) - cumulative, initial=0)
            )
            summary["roi_day95"] = _resample(daily_paid, daily_stake)
        return summary

    def compare(self, picked, reference, take):
        _, idx = np.unique(self.days[take], return_inverse=True)
        gain = (
            (self.paid[take] - YEN)
            * (picked[take].astype(np.int8) - reference[take].astype(np.int8))
        ).sum(axis=1)
        return {
            "net_difference_yen": int(gain.sum()),
            "net_per_race_difference_day95": _resample(
                np.bincount(idx, weights=gain), np.bincount(idx)
            ),
        }


def _resample(numerator, denominator):
    if len(numerator) < 5 or denominator.sum() <= 0:
        return None
    ids = np.random.default_rng(20261202).integers(
        len(numerator), size=(4000, len(numerator))
    )
    sums = denominator[ids].sum(axis=1)
    positive = sums > 0
    return np.quantile(
        numerator[ids[positive]].sum(axis=1) / sums[positive], [0.025, 0.975]
    ).tolist()


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _pinned(folder, report, file):
    path = folder / file
    common.require(
        common.file_sha(path) == report["outputs"][file], "V7_ROI_SOURCE_CHANGED"
    )
    return path


def _join(prices, forecasts):
    prices = prices.copy()
    for frame in (prices, forecasts):
        for col in KEYS[:3]:
            frame[col] = frame[col].astype("string")
        frame["horse_number"] = frame.horse_number.astype("int16")
    market_key = ["source_book", "slot", "market"]
    common.require(
        not prices.duplicated(market_key + KEYS).any()
        and not forecasts.duplicated(KEYS).any(),
        "V7_ROI_DUPLICATE_ROWS",
    )
    sizes = forecasts.groupby(KEYS[:2]).size().rename("forecast_size")
    inputs = forecasts[KEYS + list(serving.PROBABILITIES)]
    out = prices.merge(inputs, how="left", on=KEYS, validate="many_to_one")
    out = out.join(sizes, on=KEYS[:2])
    out["matched"] = out.win_probability.notna()
    groups = out.groupby(market_key + KEYS[:2], sort=False)
    full = groups.matched.transform("all") & groups.matched.transform("size").eq(
        out.forecast_size
    )
    excluded = (
        out.loc[~full, market_key + KEYS[:2]]
        .drop_duplicates()
        .groupby(market_key)
        .size()
        .to_dict()
    )
    out = out.loc[full].copy()
    out["probability"] = np.where(
        out.market.eq("win"), out.win_probability, out.top3_probability
    )
    common.require(
        np.isfinite(out.probability).all()
        and out.probability.between(0, 1).all()
        and np.isfinite(out.price_low).all()
        and out.price_low.ge(1).all()
        and (
            out.price_high.isna()
            | (np.isfinite(out.price_high) & out.price_high.ge(out.price_low))
        ).all()
        and out.payout_yen.ge(0).all()
        and out.loc[out.refunded, "payout_yen"].eq(YEN).all(),
        "V7_ROI_INVALID_INPUTS",
    )
    return out, [
        {**dict(zip(market_key, key, strict=True)), "excluded_races": n}
        for key, n in excluded.items()
    ]


def _develop(book, rules):
    year_masks = {year: np.char.startswith(book.days, year) for year in DEVELOPMENT}
    enough = all(
        mask.sum() >= 60 and len(set(book.days[mask])) >= 12
        for mask in year_masks.values()
    )
    if not enough:
        return {}, 0
    outputs, signatures = {}, set()
    first_years = np.logical_or.reduce(tuple(year_masks.values()))
    for rule in rules:
        if rule["family"] == "official_place_range":
            continue
        selected = book.pick(rule)
        signatures.add(
            hashlib.sha256(
                np.packbits(selected[first_years], axis=None).tobytes()
            ).hexdigest()
        )
        evidence = {y: book.stats(selected, mask) for y, mask in year_masks.items()}
        outputs[rule["id"]] = evidence
    return outputs, len(signatures)


def _choose(tables, rules):
    def score(rule):
        values = [
            stats for table in tables for stats in table.get(rule["id"], {}).values()
        ]
        if len(values) != len(tables) * len(DEVELOPMENT) or any(
            s["tickets"] < 60 or s["bet_days"] < 12 for s in values
        ):
            return None
        stabilized = [
            (s["paid_yen"] - s["largest_ticket_payout"] + 20 * YEN)
            / (s["staked_yen"] - YEN + 20 * YEN)
            for s in values
        ]
        return min(stabilized), sum(s["tickets"] for s in values), rule["id"]

    ranking = [(rank, r) for r in rules if (rank := score(r)) is not None]
    if not ranking:
        return {}
    picks = {"overall": max(ranking, key=lambda x: x[0])[1]["id"]}
    for family in sorted({r["family"] for _, r in ranking}):
        picks[family] = max(
            (x for x in ranking if x[1]["family"] == family), key=lambda x: x[0]
        )[1]["id"]
    return picks


def _reference(book):
    if book.market == "win":
        return {"family": "current_win"}
    if (
        book.pick(
            {
                "family": "official_place_range",
                "width": np.inf,
                "minimum": 0,
                "ev": 0,
                "cap": 1,
            }
        ).any()
        and book.slot == "t90"
    ):
        return {"family": "current_t90_place"}
    return {"family": "place_ev_control"}


def _check(book, nominees, lookup, *, official, years=TEST):
    dates = set(book.days)
    if not dates:
        return None
    masks = (
        {"captured": np.ones(len(book.days), dtype=bool)}
        if official
        else {year: np.char.startswith(book.days, year) for year in years}
    )
    if not official:
        masks["test_pooled"] = np.logical_or.reduce(tuple(masks.values()))
    control = _reference(book)
    fixed = {
        **{i: lookup[i] for i in nominees},
        "reference": control,
        "model_favorite": {"family": "model_top", "cap": 1},
        "market_favorite": {"family": "market_top"},
    }
    reference = book.pick(control)
    result = {}
    for id_, rule in fixed.items():
        mask = book.pick(rule)
        result[id_] = {
            year: {
                **book.stats(mask, take, detail=True),
                "paired_reference": book.compare(mask, reference, take),
            }
            for year, take in masks.items()
        }
    return {
        "opportunities": len(book.days),
        "days": len(dates),
        "reference": control,
        "results": result,
    }


def _stable(sample):
    a, b, pooled = [sample[k] for k in (*TEST, "test_pooled")]
    return (
        all(s["tickets"] >= 60 and s["bet_days"] >= 12 and s["roi"] > 1 for s in (a, b))
        and pooled["roi_without_largest"] > 1
        and pooled["roi_day95"] is not None
        and pooled["roi_day95"][0] > 1
    )


def run(output, forecast_folder, price_folder):
    store = ArtifactStore(output.resolve())
    forecast_report = _sealed(forecast_folder / "report.json", "report_sha")
    price_report = _sealed(price_folder / "report.json", "report_sha")
    now = datetime.now(UTC)
    active = serving.release_for(common.ROOT, date(2026, 12, 5), now=now)
    common.require(
        active["model_version"] == serving.TURF_IDENTITY_MODEL
        and active["release_sha"] == forecast_report["release_sha"],
        "V7_ROI_WRONG_RELEASE",
    )
    rules = {market: _rules(market) for market in MARKETS}
    registry = common.seal(
        {
            "release_sha": active["release_sha"],
            "forecast_sha": forecast_report["report_sha"],
            "price_sha": price_report["report_sha"],
            "code_sha": common.file_sha(__file__),
            "purchase_reference_source_sha": common.file_sha(PLACE_POLICY_PATH),
            "development": DEVELOPMENT,
            "test": TEST,
            "markets": MARKETS,
            "slots": SLOTS,
            "portable_selection_slots": PORTABLE_SLOTS,
            "stake_per_ticket_yen": YEN,
            "minimum_training_tickets_each_year": 60,
            "minimum_training_bet_days_each_year": 12,
            "selection": "Pick within each family by the worst 2023/24 ROI after removing the largest payout and adding 20 virtual break-even tickets. Additional common selections require all three proxy slots to satisfy these limits. Freeze before 2025/26 or official scoring.",
            "screen": "At least 60 tickets and 12 bet days per test year, both ROI above 1, pooled ROI above 1 after largest payout removal and at the lower paired-day bootstrap limit.",
            "risk": "Historical cohorts reused across wider research; payouts are HJC or official settlements. Proxy quotes remain separate from saved JRA quotes. No current-race JRA odds in v7 probability computation.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)
    store.write_json("rules.json", rules)
    price_file = _pinned(price_folder, price_report, "prices.parquet")
    all_prices = pd.read_parquet(price_file)
    models = {
        group: pd.concat(
            [
                pd.read_parquet(
                    _pinned(
                        forecast_folder, forecast_report, f"{year}/forecasts.parquet"
                    )
                )[KEYS + list(serving.PROBABILITIES)]
                for year in years
            ],
            ignore_index=True,
        )
        for group, years in (
            ("archive_proxy", (*DEVELOPMENT, *TEST)),
            ("official", ("morning",)),
        )
    }
    books, alignment = {}, []
    for origin, model in models.items():
        joined, missing = _join(
            all_prices.loc[all_prices.source_book.eq(origin)], model
        )
        alignment.extend(missing)
        books[origin] = {
            (slot, market): Book(sub, market, slot)
            for (slot, market), sub in joined.groupby(["slot", "market"], sort=False)
        }
    development, distinct, selected, portable = {}, {}, {}, {}
    for market in MARKETS:
        selected[market], distinct[market] = {}, {}
        for slot in SLOTS:
            book = books["archive_proxy"].get((slot, market))
            table, fingerprints = _develop(book, rules[market]) if book else ({}, 0)
            development[slot, market] = table
            distinct[market][slot] = fingerprints
            selected[market][slot] = _choose([table], rules[market])
            if table:
                store.write_json(f"development/{market}-{slot}.json", table)
            print("development", market, slot, len(table), fingerprints, flush=True)
        portable[market] = _choose(
            [development[slot, market] for slot in PORTABLE_SLOTS], rules[market]
        )
    picks = common.seal(
        {
            "registration_sha": registry["registration_sha"],
            "per_slot": selected,
            "portable": portable,
        },
        "selection_sha",
    )
    store.write_json("selection.json", picks)
    checks, qualified = {}, {}
    for source, each in books.items():
        checks[source] = {market: {} for market in MARKETS}
        for market in MARKETS:
            lookup = {r["id"]: r for r in rules[market]}
            for slot in SLOTS:
                book = each.get((slot, market))
                if book is None:
                    continue
                ids = sorted(
                    set(selected[market][slot].values())
                    | set(portable[market].values())
                )
                result = _check(book, ids, lookup, official=source == "official")
                checks[source][market][slot] = result
                if source == "archive_proxy":
                    qualified[f"{market}/{slot}"] = [
                        i for i in ids if _stable(result["results"][i])
                    ]
                print(
                    "replay", source, market, slot, len(book.days), len(ids), flush=True
                )
    place_ranges = {}
    for (slot, market), book in books["official"].items():
        if market != "place":
            continue
        take = np.ones(len(book.days), dtype=bool)
        place_ranges[slot] = {
            r["id"]: book.stats(book.pick(r), take)
            for r in rules[market]
            if r["family"] == "official_place_range"
        }
    store.write_json("official-place-range-exploratory.json", place_ranges)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registry["registration_sha"],
                "selection_sha": picks["selection_sha"],
                "rules": {m: len(rs) for m, rs in rules.items()},
                "distinct_development": distinct,
                "per_slot_selection": selected,
                "portable_selection": portable,
                "checks": checks,
                "archive_screen_passes": qualified,
                "unmatched_price_fields": alignment,
                "future_live_holdout": False,
                "outputs": {
                    str(f.relative_to(store.root)): common.file_sha(f)
                    for f in store.root.rglob("*")
                    if f.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output, args.forecast, args.prices), flush=True)
