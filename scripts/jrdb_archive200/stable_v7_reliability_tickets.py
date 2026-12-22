"""Measure selection-conditioned errors with candidates and historical decision prices fixed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_probability_reliability as trial
from . import stable_v7_roi_prices as pricing

common, roi, probe = trial.common, trial.roi, trial.probe
KEYS, HEADS = probe.KEYS, probe.HEADS
FAMILIES = {"turf": "combined", "dirt": "form_support"}
PERIODS = ("2022", "2025", "2026")


def _stored(root, report, path):
    return json.loads(roi._pinned(root, report, path).read_bytes())


def _value(rows, name, probabilities, outcome):
    n = int(rows.sum())
    p, y = probabilities[rows], outcome[rows]
    return {
        "label": name, "tickets": n, "hits": int(y.sum()), "expected_hits": float(p.sum()),
        "brier": float(np.square(p - y).mean()) if n else None,
    }


def _score(prices, panel, values, buy_rule):
    b, b_missing = roi._join(prices, panel.rows.copy())
    row_ids = panel.rows[KEYS].assign(_ix=np.arange(len(panel.p)))
    common.require(not b_missing and not b.empty, "V7_TICKET_HISTORICAL_PRICE_ALIGNMENT")
    b = b.sort_values(KEYS[:2] + ["horse_number"], kind="stable")
    book = roi.Book(b, "win", "ten_am")
    mapping = b[KEYS].merge(row_ids, on=KEYS, how="left", validate="one_to_one")._ix.to_numpy(int)
    active = book.active
    quote = book.low[active]
    v7 = book.p[active]
    y = (book.paid[active] > 0) & ~book.refunded[active]
    actual = values[mapping, 0]
    splits = {}
    for name, rule in (("existing_win", {"family": "current_win"}), ("research_win", buy_rule)):
        selected = book.pick(rule)[active] & (10 <= quote) & (quote < 20)
        comparable = (0.09 <= v7) & (v7 < 0.11)
        masks = {
            "fixed_10_to_20_purchase": selected,
            "fixed_10_to_20_purchase_v7_p_9_to_11_pct": comparable & selected,
            "other_same_v7_probability": comparable & ~selected,
        }
        splits[name] = {
            key: [_value(side, "v7", v7, y), _value(side, "candidate", actual, y)]
            for key, side in masks.items()
        }
    return {"priced_races": len(book.days), "comparison": splits}


def run(study, vintage, output):
    store = ArtifactStore(output.resolve())
    report = roi._sealed(study / "report.json", "report_sha")
    old_report = roi._sealed(vintage / "report.json", "report_sha")
    selection = _stored(study, report, "selection.json")
    common.require(old_report["candidate_selection_sha"] == selection["selection_sha"], "V7_TICKET_2022_SWITCHED")
    tickets = roi._sealed(probe.TICKETS / "report.json", "report_sha")
    buy_id = tickets["per_slot_selection"]["win"]["ten_am"]["overall"]
    rule = next(r for r in _stored(probe.TICKETS, tickets, "rules.json")["win"] if r["id"] == buy_id)
    archive = roi._sealed(probe.PRICE / "report.json", "report_sha")
    quotes = pd.read_parquet(roi._pinned(probe.PRICE, archive, "prices.parquet"))
    vintage_rows = {
        surface: pd.read_parquet(roi._pinned(vintage, old_report, f"{surface}/forecasts.parquet"))
        for surface in FAMILIES
    }
    ancient = pd.concat(vintage_rows.values(), ignore_index=True)
    records, price_sources, info = pricing._proxy(ancient, pricing.dt.date(2022, 1, 1))
    supplemental = pd.DataFrame.from_records(records, columns=pricing.COLUMNS)
    supplemental = supplemental.loc[supplemental.slot.eq("ten_am") & supplemental.market.eq("win")]
    rows = [r for r in price_sources if r["slot"] == "ten_am" and "win" in r["markets"]]
    price_file = store.write_json("2022-price-evidence.json", rows)
    compare = {}
    panel = dict(probe._prepared())
    historical = trial._source()[0][0]
    previous_input, _ = trial.residual._feature_inputs()
    earlier, _, _ = trial.older._older_panels()
    previous_rule, previous_slopes, _ = trial.previous._frozen_rules()
    for surface, family in FAMILIES.items():
        selected = next(r for r in selection["rules"][surface] if r["family"] == family)
        stored = _stored(study, report, f"{surface}/coefficients.json")
        locked = np.asarray(next(c["coefficients"] for c in stored if all(c[k] == selected[k] for k in ("family", "focus", "penalty"))))
        train = earlier[surface, "2021"]
        x, weights = trial._features(train, historical)
        old_fit = trial._fit(train, x[family], weights[selected["focus"]], selected["penalty"])
        prior = previous_rule[surface]
        prior_design = trial.residual._design(train, previous_input["historical"])[prior["family"]]
        old_prior = trial.residual._fit(train, prior_design, prior["penalty"])
        compare[surface] = {}
        for period in PERIODS:
            is_early = period == "2022"
            data = probe.Panel(vintage_rows[surface]) if is_early else panel[surface, period]
            coef = old_fit if is_early else locked
            prior_coef = old_prior if is_early else previous_slopes[surface]
            features = trial._features(data, historical)[0]
            design = trial.residual._design(data, previous_input["historical"])[prior["family"]]
            before = trial.previous._probabilities(data, design, prior, prior_coef)
            anchor = trial._anchor(data, before) if selected["anchor"] == "previous_candidate" else data
            out = anchor.p + selected["share"] * (anchor._balanced(features[family] @ coef) - anchor.p)
            saved = old_report["results"][surface] if is_early else report["surfaces"][surface]["periods"][period]
            original = next(z for z in saved["finalists"] if z["id"] == selected["id"])
            common.require(
                probe._score_values(data, selected, out)["prediction_sha"] == original["prediction_sha"],
                "V7_TICKET_PREDICTION_DIGEST_CHANGED",
            )
            source = supplemental if is_early else quotes
            pr = source.loc[
                source.slot.eq("ten_am") & source.market.eq("win")
                & source.source_book.eq("archive_proxy") & source.race_id.isin(data.rows.race_id)
            ]
            compare[surface][period] = _score(pr, data, out, rule)
    return store.write_json("report.json", common.seal({
        "method": "Fixed v7 tickets and v7 p buckets, original archived 10am JRDB prices, candidate probabilities only for remeasurement.",
        "study_sha": report["report_sha"], "vintage_sha": old_report["report_sha"],
        "archive_price_sha": archive["report_sha"], "2022_price_inventory": info,
        "priced_fit_used": False, "results": compare,
        "outputs": {price_file.name: common.file_sha(price_file)},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "vintage", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.study, args.vintage, args.output))
