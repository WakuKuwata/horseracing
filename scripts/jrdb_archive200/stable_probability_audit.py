"""Audit the calibration of saved JRDB probabilities without refitting a model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_slot_roi_archive as archive

roi, core = archive.roi, archive.core
ROOT = archive.ROOT
LONG = ROOT / "artifacts/jrdb-morning-dataset/stable-slots-roi-archive-2023-2026-v3"
LIVE = archive.STUDY
KEYS = core.KEYS
HEADS = ("win", "top2", "place")
PROB_BINS = {
    "win": (0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00001),
    "top2": (0, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 1.00001),
    "place": (0, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 1.00001),
}
ODDS_BINS = (1, 5, 10, 30, 50, 100, np.inf)
BOOT_SAMPLES = 4000


def _json(path, sha):
    core.REQUIRE(c.file_sha(path) == sha, "PROB_AUDIT_SOURCE_BYTES_CHANGED")
    return json.loads(path.read_bytes())


def _probabilities(release_path, release, raw_report, refs):
    frames = {}
    names = list(core.serving.PROBABILITIES)
    columns = [
        *KEYS,
        "finish_order",
        "win",
        "top2",
        "top3",
        "place",
        "place_training_eligible",
    ]
    for year, batch in core.historic_batches(release_path, release, refs):
        frames[year] = batch.rows[columns].assign(
            **dict(zip(names, batch.base.T, strict=True))
        )
    fit_dir = LONG / "model-refit/2023"
    fit_record = _json(
        fit_dir / "result.json", raw_report["outputs"]["model-refit/2023/result.json"]
    )
    output = fit_dir / "predictions.parquet"
    core.REQUIRE(
        c.file_sha(output) == fit_record["files"][output.name]
        and fit_record["id"] == release["recipe"]
        and fit_record["calibration_year"] == 2022
        and fit_record["training_last_day"][:4] == "2021",
        "PROB_AUDIT_HISTORICAL_FIT_CHANGED",
    )
    predicted = pd.read_parquet(output)
    values = predicted[core.refine.rank.PREDICTIONS].to_numpy()
    core.REQUIRE(
        core._hash(values) == fit_record["prediction_values_sha256"],
        "PROB_AUDIT_SAVED_PROBABILITIES_CHANGED",
    )
    labels = pd.read_parquet(core.PRIOR / "features.parquet", columns=columns)
    labels = labels.loc[labels.race_date.str.startswith("2023")].reset_index(drop=True)
    core.REQUIRE(labels[KEYS].equals(predicted[KEYS]), "PROB_AUDIT_REFIT_FIELD_CHANGED")
    frames[2023] = labels.assign(**dict(zip(names, values.T, strict=True)))
    core.REQUIRE(
        {str(y): int(rows.race_id.nunique()) for y, rows in frames.items()}
        == raw_report["forecasts_by_year"],
        "PROB_AUDIT_MODEL_COHORT_CHANGED",
    )
    refs[str(output)] = fit_record["files"][output.name]
    return frames


def _cohort_frame(frame):
    """Use the verified historical HJC hit depth, including the two-place cohort."""
    result = frame[KEYS].copy()
    result["win_p"], result["win_y"] = frame.win_probability, frame.win.astype(int)
    result["top2_p"], result["top2_y"] = frame.top2_probability, frame.top2.astype(int)
    ok = frame.place_training_eligible.to_numpy(bool)
    hit = frame.place.to_numpy(dtype=bool, na_value=False)
    depth = (
        pd.Series(ok & hit, index=frame.index).groupby(frame.race_id).transform("sum")
    )
    core.REQUIRE(depth.loc[ok].isin([2, 3]).all(), "PROB_AUDIT_HJC_DEPTH_AMBIGUOUS")
    result["place_p"] = np.where(
        ok,
        np.where(depth.eq(2), frame.top2_probability, frame.top3_probability),
        np.nan,
    )
    result["place_y"] = np.where(ok, hit, np.nan)
    return result


def _official_rows(release_path, release, refs):
    report = core._sealed(LIVE / "report.json", "report_sha")
    rule = report["slots"]["t90"]["current_rule"]
    core.REQUIRE(
        rule["rule_id"] == archive.study.T90_CURRENT
        and rule["rule_id"] == c.digest({k: v for k, v in rule.items() if k != "rule_id"}),
        "PROB_AUDIT_CURRENT_T90_CHANGED",
    )
    now = dt.datetime.now(dt.UTC)
    replay, _, _ = roi._saved_morning(release_path, refs)
    slots = {}
    for slot, offset in roi.SLOTS.items():
        path = f"slots/{slot}-evidence.json"
        evidence = _json(LIVE / path, report["outputs"][path])
        rows, cohorts = [], []
        for record in evidence:
            day, rid = record["day"], record["race_id"]
            cert = Path(record["quote_path"])
            core.REQUIRE(
                c.file_sha(cert) == record["quote_file_sha256"],
                "PROB_AUDIT_JRA_QUOTE_CHANGED",
            )
            probabilities = replay[day, rid]
            if record["forecast"] == "saved_active_decision":
                verified = roi.stable_slots.read_decision(
                    ROOT, cert, dt.date.fromisoformat(day), rid, offset, now=now
                )
                core.REQUIRE(
                    verified["release_sha"] == release["release_sha"],
                    "PROB_AUDIT_OFFICIAL_MODEL_DIFFERS",
                )
                probabilities = roi._proof_field(verified["rows"])
            keys = {n: (horse, n) for horse, n in probabilities}
            settlement_refs = record["settlement_sources"]
            marker = next(
                Path(p)
                for p in settlement_refs
                if p.endswith("settlement-receipt.committed.json")
            )
            consumed = {}
            settled = roi._settlement(
                day,
                rid,
                marker.parent,
                marker.with_name("settlement-source.json"),
                marker,
                now,
                consumed,
            )
            core.REQUIRE(
                consumed == settlement_refs, "PROB_AUDIT_JRA_SETTLEMENT_CHANGED"
            )
            labels = {(t["horse_id"], t["horse_number"]): t for t in settled["labels"]}
            tickets = [roi.Ticket(**v) for v in record["tickets"]]
            win = {t.number: t for t in tickets if t.market == "win"}
            place = {t.number: t for t in tickets if t.market == "place"}
            core.REQUIRE(keys.keys() == win.keys(), "PROB_AUDIT_JRA_ROSTER_CHANGED")
            chosen = (
                roi._selection(rule, tickets)
                if offset == 90
                else roi._baseline(slot, tickets)
            )
            selection = {t.number: t for t in chosen}
            q = {n: 1 / t.price_low for n, t in win.items()}
            market_sum = sum(q.values())
            for n, key in keys.items():
                w, w2, w3 = probabilities[key]
                core.REQUIRE(
                    np.isclose(w, win[n].probability, rtol=0, atol=1e-12)
                    and (
                        n not in place
                        or np.isclose(w3, place[n].probability, rtol=0, atol=1e-12)
                    ),
                    "PROB_AUDIT_JRA_PROBABILITY_DIFFERS",
                )
                if win[n].refunded:
                    continue
                rank = labels[key]["finish_order"]
                pick = selection.get(n)
                rows.append(
                    {
                        "race_date": day,
                        "race_id": rid,
                        "horse_id": key[0],
                        "horse_number": n,
                        "win_p": w,
                        "win_y": win[n].payout > 0,
                        "top2_p": w2,
                        "top2_y": rank is not None and 1 <= rank <= 2,
                        "place_p": w3 if n in place else np.nan,
                        "place_y": (place[n].payout > 0) if n in place else np.nan,
                        "win_price": win[n].price_low,
                        "market_win_p": q[n] / market_sum,
                        "is_intact": not any(wt.refunded for wt in win.values()),
                        "selected": pick is not None,
                        "selection_price": (
                            roi._score(pick, "place_range_weighted") / pick.probability
                            if pick is not None and slot == "t90"
                            else pick.price_low
                            if pick is not None
                            else np.nan
                        ),
                    }
                )
            cohorts.append((day, rid))
        slots[slot] = pd.DataFrame(rows)
        core.REQUIRE(
            len(cohorts) == report["slots"][slot]["races"],
            "PROB_AUDIT_JRA_RACES_CHANGED",
        )
    refs[str(LIVE / "report.json")] = c.file_sha(LIVE / "report.json")
    return slots


def _archived_rows(raw_report, forecasts):
    protocol = core._sealed(LONG / "registration.json", "registration_sha")
    day_min, day_max = (dt.date.fromisoformat(protocol[k]) for k in ("start", "end"))
    refs_by_day, inventory = archive.long_dataset._inventory(ROOT, day_min, day_max)
    prices, price_inventory = archive.odds_ablation._sed_prices(ROOT, day_min, day_max)
    core.REQUIRE(
        inventory == price_inventory == raw_report["source_inventory"],
        "PROB_AUDIT_INVENTORY_CHANGED",
    )
    fields, morning, _ = archive._price_inputs(
        forecasts, prices, archive._payouts(refs_by_day)
    )
    eligible = {
        key: (set(value[0].horse_number), value[3]) for key, value in fields.items()
    }
    tyb, _ = archive._archived_quotes(eligible, day_min, day_max)
    slots = defaultdict(list)
    for original in _json(
        LONG / "coverage-evidence.json", raw_report["outputs"]["coverage-evidence.json"]
    ):
        key = original["day"], original["race_id"]
        slot = original["slot"]
        day = key[0]
        field, win, place, _, payout_sha = fields[key]
        core.REQUIRE(
            payout_sha == original["hjc_sha256"], "PROB_AUDIT_ARCHIVE_PAYOUT_CHANGED"
        )
        if slot == "ten_am":
            quote = morning[key]
        else:
            quote, proof = tyb[key, slot]
            core.REQUIRE(
                all(original[k] == v for k, v in proof.items()),
                "PROB_AUDIT_TYB_QUOTE_CHANGED",
            )
        tickets = tuple(archive._tickets(field, quote, win, place))
        q = {n: 1 / win_price for n, (win_price, _) in quote.items()}
        market_sum = sum(q.values())
        # The operational T90 rule depends on a price range; the archive has no T90 samples.
        selected = {t.number: t for t in roi._baseline(slot, tickets)}
        for row in field.itertuples(index=False):
            pick = selected.get(row.horse_number)
            slots[slot].append(
                {
                    "race_date": day,
                    "race_id": key[1],
                    "horse_id": row.horse_id,
                    "horse_number": row.horse_number,
                    "win_p": row.win_probability,
                    "win_y": row.win,
                    "top2_p": row.top2_probability,
                    "top2_y": row.top2,
                    "place_p": row.top3_probability if place is not None else np.nan,
                    "place_y": row.horse_number in place
                    if place is not None
                    else np.nan,
                    "win_price": quote[row.horse_number][0],
                    "market_win_p": q[row.horse_number] / market_sum,
                    "is_intact": True,
                    "selected": pick is not None,
                    "selection_price": pick.price_low if pick is not None else np.nan,
                }
            )
    cohorts = {slot: pd.DataFrame(rows) for slot, rows in slots.items()}
    core.REQUIRE(
        all(
            len({(row["race_date"], row["race_id"]) for row in rows})
            == raw_report["slots"][slot]["races"]
            for slot, rows in slots.items()
        ),
        "PROB_AUDIT_ARCHIVE_RACES_CHANGED",
    )
    return cohorts


def _calibration(frame, head, *, interval=True):
    p, y = frame[f"{head}_p"], frame[f"{head}_y"]
    if frame.empty:
        return None
    use = p.notna() & y.notna()
    if not use.any():
        return None
    p = p[use].to_numpy(float)
    y = y[use].to_numpy(float)
    day = frame.loc[use, "race_date"]
    error = y - p
    daily = (
        pd.DataFrame({"day": day.to_numpy(), "error": error})
        .groupby("day")
        .error.agg(["sum", "count"])
    )
    ci = None
    if interval and len(daily) >= 10:
        draw = np.random.default_rng(20261130).integers(
            len(daily), size=(BOOT_SAMPLES, len(daily))
        )
        delta = daily["sum"].to_numpy()[draw].sum(axis=1) / daily["count"].to_numpy()[
            draw
        ].sum(axis=1)
        ci = np.quantile(delta, [0.025, 0.975]).tolist()
    safe = np.clip(p, 1e-15, 1 - 1e-15)
    results = {
        "horses": int(use.sum()),
        "races": int(frame.loc[use, "race_id"].nunique()),
        "days": len(daily),
        "expected_hits": float(p.sum()),
        "actual_hits": int(y.sum()),
        "mean_probability": float(p.mean()),
        "hit_rate": float(y.mean()),
        "actual_minus_predicted": float(error.mean()),
        "day_bootstrap95_gap": ci,
        "brier": float(np.square(error).mean()),
        "binary_logloss": float(-np.mean(y * np.log(safe) + (1 - y) * np.log1p(-safe))),
    }
    if head == "win" and "market_win_p" in frame:
        benchmark = frame.loc[use, "market_win_p"].to_numpy(float)
        results["market_benchmark_expected_hits"] = float(benchmark.sum())
        results["market_benchmark_brier"] = float(np.square(y - benchmark).mean())
    return results


def _with_bins(frame, head, variable, boundaries):
    output = []
    if frame.empty:
        return output
    for low, high in zip(boundaries[:-1], boundaries[1:], strict=True):
        subset = frame.loc[frame[variable].ge(low) & frame[variable].lt(high)]
        value = _calibration(subset, head)
        if value is not None:
            output.append(
                {"from": low, "below": high if np.isfinite(high) else None, **value}
            )
    return output


def _market_check(frame):
    winners = frame.loc[frame.is_intact & frame.win_y.eq(1)]
    winners = winners.loc[~winners.duplicated("race_id", keep=False)]
    return {
        "races": len(winners),
        "jrdb_winner_nll": float(-np.log(winners.win_p).mean())
        if len(winners)
        else None,
        "market_winner_nll": float(-np.log(winners.market_win_p).mean())
        if len(winners)
        else None,
    }


def _summary(frame, *, selected=False, slot=None):
    if frame.empty:
        return None
    data = frame.loc[frame.selected] if selected else frame
    if data.empty:
        return None
    result = {}
    for head in HEADS:
        if (value := _calibration(data, head)) is not None:
            result[head] = {
                "overall": value,
                "by_probability": _with_bins(data, head, f"{head}_p", PROB_BINS[head]),
                "by_win_odds": _with_bins(data, head, "win_price", ODDS_BINS)
                if "win_price" in data
                else None,
            }
    if "market_win_p" in data and not selected:
        result["market_win_baseline"] = _market_check(data)
    if selected and slot is not None:
        result["purchase_target"] = "place" if slot == "t90" else "win"
    return result


def _slot_report(slots, *, annual=False):
    result = {}
    for slot in roi.SLOTS:
        data = slots.get(slot)
        if data is None or data.empty:
            result[slot] = None
            continue
        first = {
            "all": _summary(data),
            "selected": _summary(data, selected=True, slot=slot),
        }
        if annual:
            first["years"] = {
                str(year): {
                    "all": _summary(frame),
                    "selected": _summary(frame, selected=True, slot=slot),
                }
                for year, frame in data.groupby(data.race_date.str[:4])
            }
        result[slot] = first
    return result


def run(output):
    store = ArtifactStore(output.resolve())
    historical = core._sealed(LONG / "report.json", "report_sha")
    path = core.serving.refined_release_path(ROOT)
    release = core._sealed(path, "release_sha")
    active = core.serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    core.REQUIRE(
        active and active["release_sha"] == release["release_sha"],
        "PROB_AUDIT_ACTIVE_MODEL_CHANGED",
    )
    for name, expected in release["files"].items():
        core.REQUIRE(
            c.file_sha(path.with_name(name)) == expected,
            "PROB_AUDIT_MODEL_BYTES_CHANGED",
        )
    refs = {str(p): c.file_sha(p) for p in (path, LONG / "report.json", Path(__file__))}
    annual = _probabilities(path, release, historical, refs)
    print(
        "verified annual probabilities",
        sum(v.race_id.nunique() for v in annual.values()),
        flush=True,
    )
    archived = _archived_rows(historical, annual)
    official = _official_rows(path, release, refs)
    print(
        "verified priced samples",
        {slot: int(rows.race_id.nunique()) for slot, rows in archived.items()},
        flush=True,
    )
    results = c.seal(
        {
            "model": release["model"],
            "release_sha": release["release_sha"],
            "inputs": refs,
            "probability_only": True,
            "training_fits_started": 0,
            "methods": {
                "gap": "observed frequency minus mean probability",
                "interval": "Descriptive 95% bootstrap over racing days, at least 10 days, not adjusted for multiple comparisons.",
                "place": "HJC-confirmed two/three-place depth in full historical model cohort; archived slot and JRA analysis use supported place payout data.",
                "current_selection": "90m deployed place rule on JRA, win policy in every other slot. Historical prices are JRDB archival, with the existing buy rule replayed against them.",
                "market_benchmark": "Diagnostic normalized reciprocal win odds within complete fields, not an input.",
                "is_new_prospective_holdout": False,
            },
            "all_years_all_runners": {
                str(year): _summary(_cohort_frame(frame))
                for year, frame in sorted(annual.items())
            },
            "jrdb_archive_slots": _slot_report(archived, annual=True),
            "saved_jra_slots": _slot_report(official),
        },
        "audit_sha",
    )
    print(store.write_json("report.json", results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
