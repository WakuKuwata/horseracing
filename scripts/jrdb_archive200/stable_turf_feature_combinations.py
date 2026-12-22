"""Evaluate all pairs of supported JRDB input families against vintage v7 turf."""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v7_feature_residual as residual

probe = residual.probe
common, KEYS, METRICS = probe.common, probe.KEYS, probe.METRICS
FAMILIES = {name: columns for name, columns in residual.GROUPS.items()
            if name not in ("speed_and_form", "all")}
SCOPES = ("all", "through_1400m", "1401_to_2000m", "over_2000m")
SHARE, PENALTY = .40, .06
SPLITS = ("2023", "2024", "2025", "2026", "morning")


def book():
    tests = {
        name: {"groups": [name], "interaction": False}
        for name in FAMILIES
    }
    for left, right in combinations(FAMILIES, 2):
        for interaction in (False, True):
            key = f"{left}+{right}" + ("+interactions" if interaction else "")
            tests[key] = {"groups": [left, right], "interaction": interaction}
    tests["all_inputs"] = {"groups": list(FAMILIES), "interaction": False}
    return tests


def design(panel, source, cards):
    base = residual._design(panel, source)
    left = panel.rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one")
    distance = left.distance.to_numpy(dtype=float, na_value=np.nan)
    common.require(np.isfinite(distance).all() and (distance > 0).all(), "TURF_COMBINATIONS_DISTANCE")
    group = np.digitize(distance, [1400, 2000], right=True)
    common.require(np.array_equal(group, np.repeat(group[panel.starts], panel.sizes)),
                   "TURF_COMBINATIONS_FIELD_BAND")
    known = panel.rows[KEYS].merge(source, on=KEYS, how="left", validate="one_to_one")
    coverage = {key: {col: int(np.isfinite(known[col].to_numpy(float, na_value=np.nan)).sum())
                      for col in names} for key, names in FAMILIES.items()}
    return base, group[panel.starts], coverage


def design_matrix(panel, feature_groups, rule):
    blocks = [feature_groups[name] for name in rule["groups"]]
    if rule["interaction"]:
        left, right = (values[:, :3] for values in blocks)
        crossed = (left[:, :, None] * right[:, None, :]).reshape(len(panel.p), -1)
        center = np.add.reduceat(crossed, panel.starts, axis=0) / panel.sizes[:, None]
        blocks.append((crossed - center[panel.races]).clip(-5, 5))
    return np.column_stack(blocks)


def subset(events, mask):
    return {key: (v[mask], n[mask]) for key, (v, n) in events.items()}


def losses(events, mask):
    return summarize(subset(events, mask))


def summarize(events):
    return probe.accuracy._summarize({m: events[m] for m in METRICS})


def evaluate(panel, structured, params, key, rules):
    adjustment = design_matrix(panel, structured, rules[key]) @ params[key]
    result = (1 - SHARE) * panel.p + SHARE * panel._balanced(adjustment)
    panel.check(result)
    return probe.accuracy._events(panel.rows, result, panel.labels), result


def masks(bands):
    return (np.ones(len(bands), bool), *(bands == i for i in range(3)))


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    inputs, pins = residual._feature_inputs()
    parent = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    registration = probe.roi._sealed(probe.INPUT / "registration.json", "registration_sha")
    common.require(parent["registration_sha"] == registration["registration_sha"]
                   and registration["market_prices_at_target_used"] is False, "TURF_COMBINATIONS_SOURCE")
    for name in ("report.json", "registration.json"):
        pins[str(probe.INPUT / name)] = common.file_sha(probe.INPUT / name)
    for stamp in SPLITS:
        name = f"{stamp}/forecasts.parquet"
        path = probe.roi._pinned(probe.INPUT, parent, name)
        pins[str(path)] = common.file_sha(path)
    for path in (__file__, residual.__file__, probe.__file__):
        pins[str(Path(path))] = common.file_sha(Path(path))
    path_hist = probe.forecast.dirt.t.HISTORY
    path_morning = probe.forecast.c.REPLAY.with_name("morning-features.parquet")
    cards = {key: pd.read_parquet(p, columns=KEYS + ["distance"])
             for key, p in (("historical", path_hist), ("morning", path_morning))}
    rules = book()
    spec = common.seal({
        "release_sha": parent["release_sha"], "model_version": parent["model_version"], "source_pins": pins,
        "family_input_columns": FAMILIES, "rules": rules, "share": SHARE, "penalty": PENALTY,
        "fit": "One global turf fit per rule on 2023 chronological vintage predictions.",
        "selection": "2024 selects the minimum worst relative change across the three losses, then sum. Freeze one leader and one singleton for each distance scope.",
        "replay": "2025 and 2026 chronological archive reconstruction; original pre-race November morning scored with official outcomes. These periods have been used by earlier turf research and are not a fresh external holdout.",
        "target_win_or_place_odds_in_predictors": False, "distance_scopes": SCOPES,
    }, "registration_sha")
    store.write_json("registration.json", spec)
    panels = {stamp: panel for (surface, stamp), panel in probe._prepared() if surface == "turf"}
    designs, bands, coverage = {}, {}, {}
    for stamp, panel in panels.items():
        source = "morning" if stamp == "morning" else "historical"
        designs[stamp], bands[stamp], coverage[stamp] = design(panel, inputs[source], cards[source])
    params = {key: residual._fit(panels["2023"], design_matrix(panels["2023"], designs["2023"], rule), PENALTY)
              for key, rule in rules.items()}
    dev = panels["2024"]
    dev_masks = dict(zip(SCOPES, masks(bands["2024"]), strict=True))
    baseline = {scope: losses(dev.base, mask) for scope, mask in dev_masks.items()}
    board, distinct = {}, set()
    for key in rules:
        events, p = evaluate(dev, designs["2024"], params, key, rules)
        board[key] = {scope: losses(events, mask) for scope, mask in dev_masks.items()}
        distinct.add(hashlib.sha256(p.round(12).tobytes()).hexdigest())

    def order(key, scope):
        relative = [board[key][scope][m] / baseline[scope][m] - 1 for m in METRICS]
        return max(relative), sum(relative), key

    selected = {scope: {
        "best": min(rules, key=lambda key: order(key, scope)),
        "best_single": min(FAMILIES, key=lambda key: order(key, scope)),
        "best_pair": min((key for key, rule in rules.items() if len(rule["groups"]) == 2),
                         key=lambda key: order(key, scope)),
    } for scope in SCOPES}
    selection = common.seal({
        "registration_sha": spec["registration_sha"], "selected": selected,
        "baseline_2024": baseline, "development_losses": board,
    }, "selection_sha")
    store.write_json("selection.json", selection)
    checks = {scope: sorted({*values.values(), *(part for key in values.values() for part in rules[key]["groups"])})
              for scope, values in selected.items()}
    reports = {}
    for stamp in ("2025", "2026", "morning"):
        panel = panels[stamp]
        all_events = {key: evaluate(panel, designs[stamp], params, key, rules)[0]
                      for key in sorted(set().union(*checks.values()))}
        period = {}
        for scope, mask in zip(SCOPES, masks(bands[stamp]), strict=True):
            count = int(mask.sum())
            if not count:
                period[scope] = {"races": 0}
                continue
            base_events = subset(panel.base, mask)
            base_loss = summarize(base_events)
            days = panel.days[mask]
            results = {}
            for key in checks[scope]:
                trial = subset(all_events[key], mask)
                score = summarize(trial)
                bounds = probe.accuracy._day_bounds(trial, base_events, days) if len(np.unique(days)) >= 5 else None
                results[key] = {
                    "losses": score, "delta_vs_v7": {m: score[m] - base_loss[m] for m in METRICS},
                    "paired_day95": {m: bounds[m] for m in METRICS} if bounds is not None else None,
                }
            additions = {}
            for key in {selected[scope]["best"], selected[scope]["best_pair"]}:
                if len(rules[key]["groups"]) < 2:
                    continue
                additions[key] = {group: {m: results[key]["losses"][m] - results[group]["losses"][m]
                                           for m in METRICS} for group in rules[key]["groups"]}
            period[scope] = {
                "races": count, "days": len(np.unique(days)), "baseline": base_loss,
                "candidate_results": results, "delta_vs_each_constituent_single": additions,
            }
        reports[stamp] = period
    weights = store.write_json("coefficients.json", {k: v.tolist() for k, v in params.items()})
    return store.write_json("report.json", common.seal({
        "registration_sha": spec["registration_sha"], "selection_sha": selection["selection_sha"],
        "coefficient_sha": common.file_sha(weights), "settings": len(rules), "distinct_2024": len(distinct),
        "column_coverage_rows": coverage,
        "period_field_counts": {stamp: {"runners": len(panels[stamp].p), "races": len(panels[stamp].starts)}
                                for stamp in SPLITS},
        "reports": reports,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
