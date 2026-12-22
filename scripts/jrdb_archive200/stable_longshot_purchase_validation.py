"""Compare three fixed win-candidate policies on dated probabilities and settled races."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_annual_turf_early as early_turf
from . import stable_goal_annual_turf_v16 as turf
from . import stable_goal_annual_dirt_v23_documented_exposure_fit as dirt
from . import stable_goal_annual_dirt_v23_documented_exposure_2022 as early_dirt
from . import stable_slot_roi_archive as archive

c, roi, ROOT = archive.c, archive.roi, archive.ROOT
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
WIN_SLOTS = ("ten_am", "t60", "t30", "t15", "t5")
ARMS = ("current", "minimum_win_5pct", "conservative_ev")
BANDS = (0.05, 0.10, 0.20)
MIN_WIN = 0.05
MIN_CALIBRATION_DAYS, MIN_EXPECTED_WINS = 20, 5
BOOTSTRAPS = 3000
OUT = dirt.gate.OUT.with_name("stable-v24-longshot-purchase-validation-20261205-v1")
PRICE_DIR = OUT.with_name("stable-v7-roi-prices-20261202-v1")
ACTUAL_DAY = date(2026, 12, 5)
TECH = OUT.with_name("stable-goal-annual-campaign-20261205-v1") / "dirt-exposure-specialist-deploy/publisher-preflight.json"
HISTORY = (
    ("train", "dirt", early_dirt.OUT, "corrected.parquet", dirt.CANDIDATE, "2022-01-01", "2023-01-01"),
    ("train", "turf", early_turf.OUT, "2022-v16-analogue-predictions.parquet", f"corrected_{turf.CANDIDATE}", "2022-01-01", "2023-01-01"),
    ("test", "dirt", dirt.gate.OUT, "corrected.parquet", dirt.CANDIDATE, "2025-11-02", "2026-11-02"),
    ("test", "turf", turf.OUT, "historical-paired-predictions.parquet", f"corrected_{turf.CANDIDATE}", "2024-01-01", "2026-01-01"),
)


def _register(store):
    sources = []
    for phase, surface, directory, name, arm, begin, end in HISTORY:
        report = c.sealed(c.read(directory / "report.json"), "report_sha")
        path = directory / name
        expected = report["prediction_tape_sha"] if directory == turf.OUT else report["files"][name]
        c.require(c.file_sha(path) == expected, "LONGSHOT_PURCHASE_TAPE_CHANGED")
        sources.append({"phase": phase, "surface": surface, "path": str(path), "winner_column": f"{arm}_win_probability",
                        "from": begin, "until_exclusive": end, "file_sha": expected, "report_sha": report["report_sha"]})
    quote_tape = PRICE_DIR / "prices.parquet"
    price_report = c.sealed(c.read(PRICE_DIR / "report.json"), "report_sha")
    c.require(c.file_sha(quote_tape) == price_report["outputs"][quote_tape.name], "LONGSHOT_PURCHASE_PRICE_TAPE_CHANGED")
    plan = c.seal({
        "frozen_before_alternative_holdout_policy_results": True,
        "sources": sources,
        "thresholds": stable_slots.TEN_AM_POLICY,
        "late_price_files": {"prices": str(quote_tape), "file_sha": c.file_sha(quote_tape), "report_sha": price_report["report_sha"]},
        "candidate_arms": ARMS,
        "minimum_win_probability": MIN_WIN,
        "probability_band_boundaries": BANDS,
        "conservative_rule": "For each surface, use winners / sum(model probabilities) among 2022 10AM control candidates. Resample racing days, take the 5th percentile, cap multiplier at 1. Use fixed probability band where supported, otherwise the pooled same-surface multiplier. The adjusted figure is only applied to the purchase EV gate. Retain identical operational threshold and fixed 100 yen simulations.",
        "source_support": {"minimum_days": MIN_CALIBRATION_DAYS, "minimum_expected_winners": MIN_EXPECTED_WINS},
        "price_sources": {"main": "JRDB SED 10AM proxy and time-qualified TYB for win slots, with reconciled official HJC payouts. Other slots use the unchanged 10AM calibration; transport is measured on held-out data.",
                          "secondary": "Authenticated stored JRA quote, original published older flat forecast and finalized JRA payout on Dec 5, reported separately."},
        "scope": "Win purchase suggestions at 10AM and 60/30/15/5 minutes. The 90-minute display recommends place instead. Exact v24 dirt and dated current turf recipe analogues are not pooled across mismatched calendars.",
        "model_predictions_modified": False,
        "scoring": "Ticket hit rate, gross payable yen divided by total 100-yen stakes, volume, and paired held-out day bootstrap intervals against the current candidate rule. Registry labels model and quote scope separately.",
        "prior_use": "A descriptive 10AM trouble/longshot audit covered this dirt holdout. No alternative rule outcomes from that calendar informed the fixed 5% and conservative methods.",
        "code_sha": c.file_sha(__file__),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan


def _load_forecasts(source):
    cols = [*KEYS, "win", source["winner_column"]]
    path = source["path"]
    c.require(c.file_sha(path) == source["file_sha"], "LONGSHOT_PURCHASE_TAPE_CHANGED")
    rows = pd.read_parquet(path, columns=cols, filters=[("race_date", ">=", source["from"]),
                                                       ("race_date", "<", source["until_exclusive"])])
    rows = rows.rename(columns={source["winner_column"]: "p"})
    by_field = rows.groupby(KEYS[:2], sort=False)
    c.require(len(rows) > 0 and not rows.duplicated(KEYS).any() and rows.p.between(0, 1).all()
              and by_field.win.sum().eq(1).all() and np.allclose(by_field.p.sum(), 1, atol=1e-10, rtol=0),
              "LONGSHOT_PURCHASE_INCOMPLETE_TAPE")
    return rows


def _make_frame(field, prices, paid, slot, post):
    result = field.assign(price=field.horse_number.map(prices), payout_yen=field.horse_number.map(paid).fillna(0), post_minute=post)
    rank = result.price.rank(method="min")
    rule = stable_slots.TEN_AM_POLICY
    limits = np.where((slot == "ten_am") & rank.ge(rule["longshot_rank"]), rule["longshot"], rule["regular"])
    result["threshold"] = limits
    result["control"] = [float(Decimal(str(p)) * Decimal(str(price))) > limit
                         for p, price, limit in zip(result.p, result.price, limits, strict=True)]
    result["slot"] = slot
    return result


def _late_frames(saved, source):
    c.require(c.file_sha(source["prices"]) == source["file_sha"], "LONGSHOT_PURCHASE_PRICE_TAPE_CHANGED")
    quotes = pd.read_parquet(source["prices"], columns=[*KEYS, "slot", "price_low", "payout_yen", "refunded"],
                             filters=[("source_book", "=", "archive_proxy"), ("market", "=", "win"),
                                      ("slot", "in", list(WIN_SLOTS[1:]))])
    frames, excluded = [], Counter()
    for (day, rid, slot), price in quotes.groupby([*KEYS[:2], "slot"], sort=False):
        if (day, rid) not in saved:
            continue
        field, paid, post = saved[day, rid]
        field_keys = set(field[KEYS[2:]].itertuples(index=False, name=None))
        price_keys = set(price[KEYS[2:]].itertuples(index=False, name=None))
        if (len(price_keys) != len(price) or field_keys != price_keys or price.refunded.any()
                or not price.payout_yen.eq(price.horse_number.map(paid).fillna(0)).all()
                or not np.isfinite(price.price_low).all() or price.price_low.lt(1).any()):
            excluded[slot] += 1
            continue
        frames.append(_make_frame(field, dict(zip(price.horse_number, price.price_low, strict=True)), paid, slot, post))
    return frames, dict(excluded)


def _calendar(sources, *, late_source=None):
    begin = date.fromisoformat(min(s["from"] for s in sources))
    stop = date.fromisoformat(max(s["until_exclusive"] for s in sources)) - timedelta(days=1)
    sed, proof = archive.odds_ablation._sed_prices(ROOT, begin, stop)
    members, independent = archive.long_dataset._inventory(ROOT, begin, stop)
    c.require(independent == proof, "LONGSHOT_PURCHASE_SED_HJC_ORIGINALS_DIFFER")
    payouts = archive._payouts(members)
    sed = dict(tuple(sed.groupby(KEYS[:2], sort=False)))
    frames, census, saved = [], {}, {}
    for source in sources:
        surface = source["surface"]
        targets = _load_forecasts(source)
        rejected = Counter()
        for key, field in targets.groupby(KEYS[:2], sort=False):
            results, paid = sed.get(key), payouts.get(key)
            if results is None or paid is None:
                rejected["missing_sed_or_hjc"] += 1
                continue
            if (set(field[KEYS[2:]].itertuples(index=False, name=None)) != set(results[KEYS[2:]].itertuples(index=False, name=None))
                    or results.abnormal_code.isin((1, 2)).any() or results.post_minutes.nunique() != 1):
                rejected["different_roster_or_time"] += 1
                continue
            book = archive._book(paid[0], field.loc[field.win, "horse_number"])
            post = int(results.post_minutes.iat[0])
            if book is None or post < 0:
                rejected["unreconciled_winners_or_post"] += 1
                continue
            field = field.assign(surface=surface)
            if late_source:
                c.require(key not in saved, "LONGSHOT_PURCHASE_DUPLICATE_SURFACE_RACE")
                saved[key] = (field, book, post)
            if not archive.odds_ablation.MIN_POST_MINUTES <= post <= archive.odds_ablation.MAX_POST_MINUTES:
                rejected["outside_10am_scope"] += 1
                continue
            if not np.isfinite(results.odds10_win).all() or results.odds10_win.lt(1).any():
                rejected["incomplete_sed10"] += 1
                continue
            prices = dict(zip(results.horse_number, results.odds10_win, strict=True))
            frames.append(_make_frame(field, prices, book, "ten_am", post))
        census[surface] = {"input_races": int(targets.race_id.nunique()), "excluded_from_10am": dict(rejected)}
    excluded = {}
    if late_source:
        late_frames, excluded = _late_frames(saved, late_source)
        frames.extend(late_frames)
    return pd.concat(frames, ignore_index=True), {"by_surface": census, "inventory": proof, "excluded_late_quotes": excluded}


def _draws(size):
    return np.random.default_rng(20261205).integers(size, size=(BOOTSTRAPS, size))


def _factor(rows):
    daily = rows.groupby("race_date").agg(wins=("win", "sum"), expected=("p", "sum"))
    e, h, days = float(daily.expected.sum()), int(daily.wins.sum()), len(daily)
    answer = {"candidates": len(rows), "days": days, "hits": h, "expected_hits": e, "multiplier": None}
    if days >= MIN_CALIBRATION_DAYS and e >= MIN_EXPECTED_WINS:
        draws = _draws(days)
        ratio = daily.wins.to_numpy()[draws].sum(axis=1) / daily.expected.to_numpy()[draws].sum(axis=1)
        answer["multiplier"] = float(min(1, np.quantile(ratio, 0.05)))
    return answer


def _learn(rows):
    c.require(rows.race_date.str.startswith("2022").all(), "LONGSHOT_PURCHASE_CALIBRATION_DATE")
    curves = {}
    for surface, panel in rows.loc[rows.control].groupby("surface"):
        pooled = _factor(panel)
        c.require(pooled["multiplier"] is not None, "LONGSHOT_PURCHASE_POOLED_CALIBRATION_EMPTY")
        bands = np.searchsorted(BANDS, panel.p.to_numpy(), side="right")
        estimates = [_factor(panel.loc[bands == k]) for k in range(len(BANDS) + 1)]
        curves[surface] = {"pooled": pooled, "bands": estimates,
                           "multipliers": [value["multiplier"] if value["multiplier"] is not None else pooled["multiplier"]
                                           for value in estimates]}
    return curves


def _select(rows, curves):
    mult = np.asarray(curves["multipliers"])[np.searchsorted(BANDS, rows.p.to_numpy(), side="right")]
    score = (rows.p * rows.price).to_numpy() * mult
    # The lower bound is conservative by construction; always preserve the current gate.
    return rows.assign(current=rows.control, minimum_win_5pct=rows.control & rows.p.ge(MIN_WIN),
                       conservative_ev=rows.control & (score > rows.threshold))


def _metrics(rows, curves):
    panel = _select(rows, curves)
    dates = np.sort(panel.race_date.unique())
    picks, draws = {}, _draws(len(dates))
    for arm in ARMS:
        chosen = panel.loc[panel[arm]].sort_values(["race_date", "post_minute", "race_id", "horse_number"])
        counts = chosen.groupby("race_date").agg(tickets=("win", "size"), hits=("win", "sum"), paid=("payout_yen", "sum"))
        daily = counts.reindex(dates, fill_value=0).to_numpy(dtype=float)
        tickets, hits, paid = daily.sum(axis=0)
        streak = chosen.win.cumsum().loc[~chosen.win].value_counts()
        picks[arm] = {"tickets": int(tickets), "hits": int(hits), "days_with_tickets": len(counts),
                      "races_with_tickets": int(chosen.race_id.nunique()), "paid_yen": int(paid),
                      "hit_rate": float(hits / tickets) if tickets else None,
                      "gross_return": float(paid / tickets / 100) if tickets else None,
                      "longest_losing_run": int(streak.max()) if len(streak) else 0,
                      "tickets_30x_plus": int(chosen.price.ge(30).sum())}
        if len(dates) >= 20:
            n, y, yen = daily[draws].sum(axis=1).T
            multiple = np.divide(np.column_stack((y, yen / 100)), n[:, None],
                                 out=np.full((len(draws), 2), np.nan), where=n[:, None] > 0)
            if arm == "current":
                base = multiple
            delta = multiple - base
            if arm != "current" and hits and picks["current"]["hits"] and np.isfinite(delta).all(axis=1).sum() >= 0.95 * BOOTSTRAPS:
                picks[arm]["paired_95_percentile_interval_vs_current"] = {
                    k: [float(x) for x in np.nanquantile(delta[:, i], [0.025, 0.975])]
                    for i, k in enumerate(("hit_rate", "gross_return"))}
    return {"races": int(panel.race_id.nunique()), "days": len(dates), "arms": picks}


def _actual():
    preflight = c.sealed(c.read(TECH), "preflight_sha")
    c.require(preflight["operating_entry_day"] == ACTUAL_DAY.isoformat(), "LONGSHOT_PURCHASE_ACTUAL_CARD_DATE")
    surfaces = {race: surface for surface, fields in preflight["race_ids_by_surface"].items() for race in fields}
    now = datetime.now(UTC)
    seen, settled, frames, reasons, pins = set(), {}, [], Counter(), {}
    for path in sorted((roi.SERVICE / ACTUAL_DAY.isoformat()).rglob(stable_slots.DECISION)):
        record = stable_slots.read_sealed(path, "decision_sha")
        slot, rid = record["slot"], record["race_id"]
        if slot not in WIN_SLOTS or rid not in surfaces:
            continue
        c.require((rid, slot) not in seen, "LONGSHOT_PURCHASE_MULTIPLE_ACTUAL_DECISIONS")
        seen.add((rid, slot))
        offset = None if slot == "ten_am" else int(slot[1:])
        record = stable_slots.read_decision(ROOT, path, ACTUAL_DAY, rid, offset, now=now)
        if rid not in settled:
            settled[rid] = roi._outcome(ACTUAL_DAY.isoformat(), rid, now)
        item = settled[rid]
        if item is None:
            reasons[f"{slot}:unsettled"] += 1
            continue
        proof, refs = item
        field_keys = {(row["horse_id"], row["horse_number"]) for row in record["rows"]}
        paid = roi._market_payout(proof, field_keys, "win", 1)
        if not paid or any(refunded for _, refunded in paid.values()):
            reasons[f"{slot}:payout_or_changed_roster"] += 1
            continue
        pins.update(refs)
        pins[str(path)] = c.file_sha(path)
        paid = {number: amount for number, (amount, _) in paid.items()}
        rows = pd.DataFrame(record["rows"]).rename(columns={"win_probability": "p", "official_win_odds": "price"})
        post = stable_slots.instant(record["post_at"]).astimezone(roi.JST)
        frame = _make_frame(rows[["horse_id", "horse_number", "p"]].assign(
            race_date=ACTUAL_DAY.isoformat(), race_id=rid, surface=surfaces[rid], model=record["model_version"],
            win=rows.horse_number.map(paid).gt(0)),
            dict(zip(rows.horse_number, rows.price, strict=True)), paid, slot, post.hour * 60 + post.minute)
        c.require(frame.control.equals(rows.selected) and frame.threshold.equals(rows.threshold), "LONGSHOT_PURCHASE_ACTUAL_GATE_DIFFERS")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), {"omissions": dict(reasons), "sources": pins}


def _summarize(rows, curves):
    result = {}
    for surface in curves:
        frame = rows.loc[rows.surface.eq(surface)] if len(rows) else rows
        groups = {}
        for slot in WIN_SLOTS:
            part = frame.loc[frame.slot.eq(slot)] if len(frame) else frame
            groups[slot] = _metrics(part, curves[surface]) if len(part) else {"races": 0}
        result[surface] = groups
    return result


def run(output):
    store = ArtifactStore(output.resolve())
    plan = _register(store)
    train, train_sources = _calendar([s for s in plan["sources"] if s["phase"] == "train"])
    curves = _learn(train)
    learned = c.seal({"registration_sha": plan["registration_sha"], "fit_scope": train_sources, "curves": curves}, "fit_sha")
    store.write_json("frozen-rules.json", learned)
    test, test_sources = _calendar([s for s in plan["sources"] if s["phase"] == "test"], late_source=plan["late_price_files"])
    c.require(train.race_date.max() < test.race_date.min(), "LONGSHOT_PURCHASE_TRAIN_TEST_OVERLAP")
    c.require(not test.duplicated([*KEYS, "slot"]).any(), "LONGSHOT_PURCHASE_TEST_KEYS_DUPLICATED")
    actual, actual_sources = _actual()
    report = c.seal({
        "registration_sha": plan["registration_sha"], "frozen_rule_sha": learned["fit_sha"],
        "development_10am": _summarize(train, curves), "heldout_archive_win": _summarize(test, curves),
        "heldout_archive_years": {year: _summarize(part, curves) for year, part in test.groupby(test.race_date.str[:4])},
        "heldout_sources": test_sources,
        "separate_saved_jra_day": {"date": ACTUAL_DAY.isoformat(), "models": sorted(actual.model.unique()) if len(actual) else [],
                                   "results": _summarize(actual, curves), **actual_sources},
        "stored_prediction_probability_changes": False,
    }, "report_sha")
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
