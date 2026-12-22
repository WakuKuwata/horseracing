"""Screen bounded finishing-mass changes directly against the best frozen candidates."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_dirt_transfer_gate as dirt_gate
from . import stable_v7_dirt_transfer_search as dirt
from . import stable_v7_ordinal_seasons as ordinal

prev, probe, roi, common = ordinal.prev, ordinal.probe, ordinal.roi, ordinal.common
METRICS = probe.METRICS
LEADS = {
    "turf": "641687d23b1634b9980397d669901221b9186785fc27fb07de0b5688e6e8a947",
    "dirt": ordinal.dirt.RULE,
}
SPLITS = ("2024", "2025", "2022", "2026", "morning")
PROFILES = {"win": (1.0, -0.4, -0.3, 0.0), "place": (0.0, 0.65, 0.80, -0.6)}
SIGNALS = ("strength", "win_place_conflict", "lead_change", "recent_form")
GATES = ("all", "small", "large", "close", "clear")


def _load(folder, report, name):
    return json.loads(roi._pinned(folder, report, name).read_bytes())


def _previous(panels, raw, vintage):
    rules, coefficients, fixture = prev.previous._frozen_rules()
    features, _ = prev.residual._feature_inputs()
    bases = {}
    earlier = prev.older._older_panels()[0]["turf", "2021"]
    panels["turf", "2021"] = earlier
    rule = rules["turf"]
    for epoch in SPLITS:
        panel = panels["turf", epoch]
        source = features["morning" if epoch == "morning" else "historical"]
        x = prev.residual._design(panel, source)[rule["family"]]
        beta = coefficients["turf"]
        if epoch == "2022":
            fitting = prev.residual._design(earlier, features["historical"])[rule["family"]]
            beta = prev.residual._fit(earlier, fitting, rule["penalty"])
        bases["turf", epoch] = prev.previous._probabilities(panel, x, rule, beta)
    leads, pins = ordinal._strong_anchors(panels, raw, bases, fixture, vintage)
    folder = ordinal.PREVIOUS
    turf = roi._sealed(folder / "report.json", "report_sha")
    target = next(x for x in _load(folder, turf, "selection.json")["rules"]["turf"] if x["id"] == LEADS["turf"])
    slopes = next(
        np.asarray(x["coefficients"]) for x in _load(folder, turf, "turf/coefficients.json")
        if all(x[k] == target[k] for k in ("family", "focus", "penalty"))
    )
    for epoch in ("2024", "2025"):
        p = panels["turf", epoch]
        design = prev._features(p, raw[0])[0][target["family"]]
        anchor = prev._anchor(p, bases["turf", epoch])
        chosen = anchor.p + target["share"] * (anchor._balanced(design @ slopes) - anchor.p)
        summary = _load(folder, turf, "turf/2024-board.json") if epoch == "2024" else turf["surfaces"]["turf"]["validation"]
        record = next(row for row in summary if row["id"] == target["id"])
        common.require(probe._score_values(p, target, chosen)["prediction_sha"] == record["prediction_sha"],
                       "V7_LEAD_TURF_DEVELOPMENT_DIFFERS")
        leads["turf", epoch] = chosen
    folder = ordinal.DIRT_ORIGINAL
    stable = roi._sealed(folder / "report.json", "report_sha")
    target = next(x for x in _load(folder, stable, "selection.json")["rules"] if x["id"] == LEADS["dirt"])
    slopes = next(
        np.asarray(x["coefficients"]) for x in _load(folder, stable, "coefficients.json")
        if all(x[k] == target[k] for k in ("anchor", "family", "penalty"))
    )
    form, _, card, _, form_pins = dirt._raw_features()
    views = {year: panels["dirt", year] for year in ("2024", "2025")}
    draw, _ = dirt._draw_baseline(views)
    needed = set().union(*(set(p.rows.horse_id) for p in views.values()))
    facts = {
        side: dirt._facts(side, form.loc[form.seen_on.lt(pd.Timestamp("2026-01-01"))], needed)
        for side in (1, 2)
    }
    for epoch, panel in views.items():
        features, _, _ = dirt._design(panel, card, facts)
        values = dirt_gate._arrays(panel, draw[epoch], features, target, slopes)["form"]
        reference = _load(folder, stable, f"{epoch}/results.json")
        expected = next(row for row in reference["rules"] if row["id"] == target["id"])
        common.require(dirt.core._hash(values) == expected["prediction_sha"],
                       "V7_LEAD_DIRT_DEVELOPMENT_DIFFERS")
        leads["dirt", epoch] = values
    return leads, {**pins, "form_input_files": form_pins}


def _rules():
    rows = [
        dict(family=f, profile=p, magnitude=m, gate=g)
        for f, p, m, g in product(SIGNALS, PROFILES, (-0.08, -0.03, 0.03, 0.08), GATES)
    ]
    return [{**r, "id": common.digest(r)} for r in rows]


def _score(panel, basis, raw, cases, detail=False):
    leader = prev._anchor(panel, basis)
    v7 = panel.base
    baseline = probe.accuracy._events(panel.rows, basis, panel.labels)
    main = probe.accuracy._summarize(baseline)
    v7_metrics = probe.accuracy._summarize(v7)
    ordered = prev._positions(panel, basis[:, 0])
    length = panel.sizes[panel.races]
    rank_gap = prev._positions(panel, basis[:, 2]) - ordered
    form = prev._features(panel, raw)[0]["form_support"][:, 0]
    terms = {
        "strength": 1.0 - 2.0 * (ordered - 1) / (length - 1),
        "win_place_conflict": rank_gap / (length - 1),
        "lead_change": np.clip((basis[:, 0] - panel.p[:, 0]) * length, -1, 1),
        "recent_form": np.clip(form, -2, 2) / 2,
    }
    position = np.lexsort((panel.rows.horse_number, -basis[:, 0], panel.races))
    gap = basis[position[panel.starts], 0] - basis[position[panel.starts + 1], 0]
    gates = {**panel.gates, "close": gap <= 0.035, "clear": gap >= 0.10}
    amount, out = {}, []
    for rule in cases:
        k = rule["family"], rule["profile"], rule["magnitude"]
        if k not in amount:
            amount[k] = leader._balanced(
                rule["magnitude"] * terms[rule["family"]][:, None] * np.asarray(PROFILES[rule["profile"]])[None, :]
            )
        gate = gates[rule["gate"]][panel.races]
        values = np.where(gate[:, None], amount[k], basis)
        panel.check(values)
        row = probe._score_values(panel, rule, values, detail=detail)
        changed = np.add.reduceat(np.any(np.abs(values - basis) > 1e-12, axis=1), panel.starts).astype(bool)
        row["affected_races_vs_v7"] = row["affected_races"]
        row["affected_races"] = int(changed.sum())
        row["affected_days_vs_lead"] = len(set(panel.days[changed]))
        row["delta_vs_lead"] = {m: row["metrics"][m] - main[m] for m in METRICS}
        if detail:
            events = probe.accuracy._events(panel.rows, values, panel.labels)
            row["day95_vs_lead"] = {
                key: bound for key, bound in probe.accuracy._day_bounds(events, baseline, panel.days).items()
                if key in METRICS
            }
            row["days_leave_one_out_all_three_better_than_lead"] = sum(
                all((events[m][0] - baseline[m][0])[panel.days != day].sum() < 0 for m in METRICS)
                for day in np.unique(panel.days)
            )
            row["delta_vs_v7"] = {m: row["metrics"][m] - v7_metrics[m] for m in METRICS}
        out.append(row)
    return {"races": len(panel.sizes), "lead": main, "lead_tickets": panel.readouts(basis), "cases": out}


def _order(item):
    shifts = [item["delta_vs_lead"][m] / item["metrics"][m] for m in METRICS]
    return max(shifts), sum(shifts), item["id"]


def run(output):
    store = ArtifactStore(output.resolve())
    source, pins, report = prev._source()
    cohorts = dict(probe._prepared())
    vintage = roi._sealed(ordinal.VINTAGE / "report.json", "report_sha")
    for surface in LEADS:
        rows = pd.read_parquet(roi._pinned(ordinal.VINTAGE, vintage, f"{surface}/forecasts.parquet"))
        cohorts[surface, "2022"] = probe.Panel(rows)
    basis, refs = _previous(cohorts, source, vintage)
    grid = _rules()
    registration = common.seal({
        "leads": LEADS, "forecast_sha": report["report_sha"], "2022_vintage_sha": vintage["report_sha"],
        "input_pins": pins, "lead_sources": refs,
        "selection": "Use 2024 to nominate the two best distinct outcomes per signal. Use 2025 to choose one per signal by maximum relative loss versus the frozen lead. No fit against the 2022 or final 2026/November cohorts.",
        "treatment": "Each change acts on the lead probability masses. No current-race actual win/place prices enter any rule or selection. Retrospective only; both lead designs are already known.",
        "code_sha": {Path(p).name: common.file_sha(Path(p)) for p in (__file__, ordinal.__file__, dirt.__file__, dirt_gate.__file__)},
    }, "registration_sha")
    store.write_json("registration.json", registration)
    store.write_json("rules.json", grid)
    by_id = {r["id"]: r for r in grid}
    frozen, results = {}, {}
    for surface in LEADS:
        screen = _score(cohorts[surface, "2024"], basis[surface, "2024"], source[0], grid)
        store.write_json(f"{surface}/2024-results.json", screen)
        shortlist = []
        for family in SIGNALS:
            distinct = {}
            for r in sorted((r for r in screen["cases"] if r["family"] == family), key=_order):
                distinct.setdefault(r["prediction_sha"], r)
            shortlist.extend(by_id[r["id"]] for r in list(distinct.values())[:2])
        check = _score(cohorts[surface, "2025"], basis[surface, "2025"], source[0], shortlist)
        frozen[surface] = [
            by_id[min((r for r in check["cases"] if r["family"] == family), key=_order)["id"]]
            for family in SIGNALS
        ]
        results[surface] = {"2025": check, "unique_development_predictions": len({r["prediction_sha"] for r in screen["cases"]})}
    selected = common.seal({
        "registration_sha": registration["registration_sha"], "rules": frozen,
    }, "selection_sha")
    store.write_json("selection.json", selected)
    quote_pins = probe._attach_tickets({k: p for k, p in cohorts.items() if k[1] in ("2026", "morning")})
    for surface, finalists in frozen.items():
        for epoch in ("2022", "2026", "morning"):
            results[surface][epoch] = _score(cohorts[surface, epoch], basis[surface, epoch], source[epoch == "morning"], finalists, True)
        results[surface]["passes_all_tests_against_lead"] = sorted(set.intersection(*(
            {row["id"] for row in results[surface][epoch]["cases"] if max(row["delta_vs_lead"].values()) < 0}
            for epoch in ("2025", "2022", "2026", "morning")
        )))
        print(surface, "leader comparison complete", flush=True)
    return store.write_json("report.json", common.seal({
        "registration_sha": registration["registration_sha"], "selection_sha": selected["selection_sha"],
        "settings_per_surface": len(grid), "odds_only_for_fixed_ticket_evaluation": quote_pins,
        "results": results, "fresh_future_holdout": False,
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
