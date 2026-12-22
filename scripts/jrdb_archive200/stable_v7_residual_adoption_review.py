"""Evaluate the two fixed feature residuals before a production decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_feature_residual as residual
from . import stable_v7_probability_candidates_older as older
from . import stable_v7_probability_probe as probe

common, roi, KEYS, HEADS = probe.common, probe.roi, probe.KEYS, probe.HEADS
RULE_IDS = {
    "turf": "bb5f4716790db9f69f0db317b5d30e0e39b08e189b3fb0586fba746c8950c901",
    "dirt": "52587f2635851cc0acb746443397ebb5b311a35100902f5a0279e5ca4850edd6",
}
FINAL = ("2026", "morning")


def _frozen_rules():
    report = roi._sealed(older.STUDY / "report.json", "report_sha")
    selected = roi._sealed(roi._pinned(older.STUDY, report, "selection.json"), "selection_sha")
    lookup = {r["id"]: r for r in json.loads(roi._pinned(older.STUDY, report, "rules.json").read_bytes())}
    rules, slopes = {}, {}
    for surface, rule_id in RULE_IDS.items():
        rules[surface] = rule = lookup[rule_id]
        common.require(
            selected["selected"][surface][rule["family"]] == rule_id,
            "V7_ADOPTION_FIXED_RULE_CHANGED",
        )
        stored = json.loads(roi._pinned(older.STUDY, report, f"{surface}/coefficients.json").read_bytes())
        slopes[surface] = np.asarray(next(
            row["coefficients"] for row in stored
            if row["family"] == rule["family"] and row["penalty"] == rule["penalty"]
        ))
    return rules, slopes, report


def _probabilities(panel, x, rule, coefficients):
    values = panel.p + rule["share"] * (panel._balanced(x @ coefficients) - panel.p)
    panel.check(values)
    return values


def _quality(panel, rule, values):
    result = probe._score_values(panel, rule, values, detail=True)
    observed = probe.accuracy._events(panel.rows, values, panel.labels)
    passing = 0
    for omit in np.unique(panel.days):
        rows = panel.days != omit
        if all(
            np.sum(observed[metric][0][rows] - panel.base[metric][0][rows]) < 0
            for metric in probe.METRICS
        ):
            passing += 1
    result["leave_one_day_all_three_lower"] = passing
    return result


def _book_comparison(quote, panel, values, candidate_registry, market_rules):
    # Policy conditions are evaluated again for each model on exactly the same priced runners.
    base_rows, missing = roi._join(quote, panel.rows.copy())
    candidate = panel.rows[KEYS].assign(**dict(zip(HEADS, values.T, strict=True)))
    tested_rows, tested_missing = roi._join(quote, candidate)
    common.require(not missing and not tested_missing, "V7_ADOPTION_PRICE_KEYS_DIFFER")
    comparison = {}
    for (slot, market), a in base_rows.groupby(["slot", "market"], sort=False):
        b = tested_rows.loc[tested_rows.slot.eq(slot) & tested_rows.market.eq(market)]
        first, second = roi.Book(a, market, slot), roi.Book(b, market, slot)
        common.require(
            first.keys.equals(second.keys) and np.array_equal(first.paid, second.paid)
            and np.array_equal(first.low, second.low) and np.array_equal(first.refunded, second.refunded),
            "V7_ADOPTION_DIFFERENT_PRICE_OPPORTUNITIES",
        )
        best = (
            candidate_registry["per_slot_selection"][market][slot].get("overall")
            if (market, slot) in {("win", "ten_am"), ("place", "t30")}
            else candidate_registry["portable_selection"][market]["overall"]
        )
        take = np.ones(len(first.days), dtype=bool)
        groups = {}
        for name, policy in (("existing", roi._reference(first)), ("fixed_research_rule", market_rules[market][best])):
            old_mask = first.pick(policy)
            new_mask = second.pick(policy)
            old = first.stats(old_mask, take, detail=True)
            new = second.stats(new_mask, take, detail=True)
            groups[name] = {
                "policy": policy, "v7": old, "candidate": new,
                "added": int((new_mask & ~old_mask).sum()),
                "dropped": int((old_mask & ~new_mask).sum()),
                **first.compare(new_mask, old_mask, take),
            }
        comparison[f"{slot}/{market}"] = groups
    return comparison


def run(output):
    store = ArtifactStore(output.resolve())
    rules, slopes, source = _frozen_rules()
    matrices, pins = residual._feature_inputs()
    catalog = roi._sealed(probe.PRICE / "report.json", "report_sha")
    registry = roi._sealed(probe.TICKETS / "report.json", "report_sha")
    reference = roi._sealed(probe.INPUT / "report.json", "report_sha")
    original = roi._sealed(
        probe.ROOT / "stable-v7-probability-candidates-older-20261202-v1/report.json", "report_sha"
    )
    registration = common.seal({
        "candidate_ids": RULE_IDS,
        "source_study_sha": source["report_sha"],
        "forecast_sha": reference["report_sha"], "schedule_release_sha": reference["release_sha"],
        "older_replay_sha": original["report_sha"], "input_pins": pins,
        "price_sha": catalog["report_sha"], "ticket_registry_sha": registry["selection_sha"],
        "design": {
            "quality": "Official paid-place depth, incumbent vs byte-pinned original slopes, all eligible runners.",
            "temporal_sensitivity": "Frozen group/penalty/share. Re-estimate coefficients independently in 2024 or 2025 then test 2026 and original November mornings.",
            "availability_sensitivity": "For turf, mask the workout block or the pedigree and people blocks separately using the ordinary missing-value behavior.",
            "purchase": "Replay existing and previously frozen buy rules with both forecasts, identical quotes/refunds/settlements, separate source books and slots.",
            "interpretation": "Purchase is a secondary diagnostic. Retrospective cohorts cannot establish future profit. Investigate material divergence before production adoption.",
        },
        "code_sha": {Path(p).name: common.file_sha(Path(p)) for p in (__file__, residual.__file__, probe.__file__, roi.__file__)},
    }, "registration_sha")
    store.write_json("registration.json", registration)
    market_rules = {
        market: {rule["id"]: rule for rule in items}
        for market, items in common.read(roi._pinned(probe.TICKETS, registry, "rules.json")).items()
    }
    quotes = pd.read_parquet(roi._pinned(probe.PRICE, catalog, "prices.parquet"))
    panels = dict(probe._prepared())
    probe._attach_tickets(panels)
    board = {}
    for surface, rule in rules.items():
        saved = source["surfaces"][surface]["periods"]
        cohorts = {period: panels[surface, period] for period in probe.SPLITS}
        feature = {period: matrices["morning" if period == "morning" else "historical"] for period in cohorts}
        design = {period: residual._design(pan, feature[period])[rule["family"]] for period, pan in cohorts.items()}
        fitted = {
            period: residual._fit(cohorts[period], design[period], rule["penalty"])
            for period in ("2023", "2024", "2025")
        }
        coefficients = slopes[surface]
        common.require(
            np.allclose(fitted["2023"], coefficients, atol=1e-8, rtol=1e-7),
            "V7_ADOPTION_RECORD_NOT_REPRODUCIBLE",
        )
        runs = {}
        for period in ("2025", *FINAL):
            panel = cohorts[period]
            frozen = _probabilities(panel, design[period], rule, coefficients)
            quality = _quality(panel, rule, frozen)
            prev = next(row for row in saved[period]["finalists"] if row["id"] == rule["id"])
            common.require(
                quality["prediction_sha"] == prev["prediction_sha"], "V7_ADOPTION_FORECAST_HASH_CHANGED"
            )
            origin = "official" if period == "morning" else "archive_proxy"
            book = quotes.loc[quotes.source_book.eq(origin) & quotes.race_id.isin(panel.rows.race_id)]
            runs[period] = {
                "races": len(panel.sizes), "days": len(set(panel.days)),
                "baseline": probe.accuracy._summarize(panel.base),
                "fixed": quality, "ticket_baseline": panel.readouts(panel.p),
                "repriced_purchase": _book_comparison(book, panel, frozen, registry, market_rules),
            }
            if period in FINAL:
                runs[period]["refit_sensitivity"] = {
                    f"fit_{year}": _quality(panel, rule, _probabilities(panel, design[period], rule, fit))
                    for year, fit in fitted.items() if year != "2023"
                }
            if surface == "turf" and period in FINAL:
                tests = {"without_workout": residual.GROUPS["workout"],
                         "without_person_and_pedigree": residual.GROUPS["people"] + residual.GROUPS["pedigree"]}
                runs[period]["availability_sensitivity"] = {}
                for label, masked in tests.items():
                    test = design[period].copy()
                    test[:, [residual.GROUPS["all"].index(col) for col in masked]] = 0.0
                    runs[period]["availability_sensitivity"][label] = _quality(
                        panel, rule, _probabilities(panel, test, rule, coefficients)
                    )
        board[surface] = {
            "rule": rule, "periods": runs,
            "2021_era_repeat": original["feature_results"][surface],
        }
        print(surface, "frozen probability, sensitivity and purchase comparisons complete", flush=True)
    return store.write_json("report.json", common.seal({
        "registration_sha": registration["registration_sha"],
        "historical_research_only": True, "results": board,
        "outputs": {"registration.json": common.file_sha(store.root / "registration.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
