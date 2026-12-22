"""Isolate the incremental effect of incident and path evidence on v12/v4."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_trip_incident_research as parent

p, c, scores = parent.p, parent.c, parent.scores
PENALTIES = (0.06, 0.24)
SHARES = (0.35, 0.70, 1.0)
FAMILIES = (
    "latest_incident",
    "segment_history",
    "isolated_or_repeated",
    "surface_transfer",
    "combined_incidents",
)
CONTROLLED = "control_difference"
DIRECT = "new_inputs_only"


def _control(family):
    if family == "observed_path_and_geometry":
        return "geometry_only_control"
    return "rank_and_coverage_control"


def _matrix(panel, raw, course):
    matrix, gates = parent._design(panel, raw, course)
    if course is not None:
        span = matrix["geometry_only_control"].shape[1]
        path = matrix["observed_path_and_geometry"][:, span:]
        gates["path_observed"] = gates["geometry"] & np.logical_or.reduceat(
            np.any(np.abs(path) > 1e-12, axis=1), panel.starts
        )
    return matrix, gates


def _fit(panel, matrix, families):
    fits = {}
    for family, penalty in product(families, PENALTIES):
        control = _control(family)
        vector = matrix[family]
        existing = matrix[control]
        split = existing.shape[1]
        direct_key = family, penalty, DIRECT
        controlled_key = family, penalty, CONTROLLED
        fits[direct_key] = scores._fit(
            panel, vector[:, split:], "runner_calibrated", penalty
        )
        if (control, penalty) not in fits:
            fits[control, penalty] = scores._fit(
                panel, existing, "runner_calibrated", penalty
            )
        full = scores._fit(panel, vector, "runner_calibrated", penalty)
        full[:split] -= fits[control, penalty]
        fits[controlled_key] = full
    return fits


def _predict(panel, matrix, gates, rules, fits):
    projections = {}
    for key, rule in rules.items():
        family, penalty, mode = (rule[k] for k in ("family", "penalty", "mode"))
        tokens = family, penalty, mode
        if tokens not in projections:
            vector = matrix[family]
            if mode == DIRECT:
                vector = vector[:, matrix[_control(family)].shape[1] :]
            projections[tokens] = panel._balanced(vector @ fits[tokens]) - panel.p
        mask = gates[rule["gate"]]
        prob = panel.p + rule["share"] * mask[panel.races, None] * projections[tokens]
        panel.check(prob)
        yield key, prob, mask


def _rules(surface):
    families = FAMILIES
    if surface == "turf":
        families += ("observed_path_and_geometry",)
    rules = {}
    for family, mode, share, penalty in product(
        families, (DIRECT, CONTROLLED), SHARES, PENALTIES
    ):
        gate = "path_observed" if family == "observed_path_and_geometry" else "affected"
        rule = dict(family=family, penalty=penalty, mode=mode, share=share, gate=gate)
        rules[c.digest(rule)] = rule
    return families, rules


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): c.file_sha(Path(path)) for path in (__file__, parent.__file__)
    }
    flat, obstacle, panels, additional, matched = parent.comparison._data(pins)
    first_path = p.ROOT / "stable-trip-incident-research-20261202-v1" / "report.json"
    first = parent.source.audit._sealed(first_path, "report_sha", pins)
    c.require(
        first["flat_release_sha"] == flat["release_sha"]
        and first["obstacle_release_sha"] == obstacle["release_sha"]
        and first["same_day_odds_used"] is False,
        "TRIP_INCREMENT_BASELINE_RELEASE",
    )
    archive, archived_course, raw_refs, release = parent._archived(pins)
    led = parent._ledger(archive)
    saved, morning_course, morning_refs = parent._saved_sources(
        panels, archive, release, pins
    )
    reg = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "first_screen_report_sha": first["report_sha"],
            "source_sha": pins,
            "raw_formal_sed": raw_refs,
            "morning_receipts": morning_refs,
            "same_day_odds_used": False,
            "independence": "The idea was motivated by the first screen; the same held-out periods are retrospective diagnostics for this follow-up.",
            "method": "Fit on 2024 H1 and freeze one setting per mechanism on 2024 H2. Apply only the new feature log shifts, or subtract the complete fitted rank/history control log shifts before probability balancing.",
            "rules": {surface: _rules(surface)[1] for surface in parent.SURFACES},
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    outcome = {}
    for surface, track in parent.SURFACES.items():
        current = panels[surface]["2024"]
        training = current.days < parent.SPLIT
        fit, dev = scores._subset(current, training), scores._subset(current, ~training)
        archive_geometry = archived_course if surface == "turf" else None
        matrix, _ = _matrix(
            fit, parent._project(fit.rows, led, track), archive_geometry
        )
        families, rules = _rules(surface)
        fits = _fit(fit, matrix, families)
        matrix, gates = _matrix(
            dev, parent._project(dev.rows, led, track), archive_geometry
        )
        full = np.ones(len(dev.sizes), dtype=bool)
        board = {
            key: scores._score(dev, values, full)
            for key, values, _ in _predict(dev, matrix, gates, rules, fits)
        }
        locked = {}
        for family, mode in product(families, (DIRECT, CONTROLLED)):
            key = min(
                (
                    k
                    for k, r in rules.items()
                    if r["family"] == family and r["mode"] == mode
                ),
                key=lambda name: (board[name]["worst_relative"], name),
            )
            locked[key] = rules[key]
        select = c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "fixed": locked,
                "development": board,
                "selected_on_2024_h2_only": True,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", select)
        results, vectors = {}, []
        for period in ("2025", "2026", "morning"):
            panel = panels[surface][period]
            features = parent._project(panel.rows, led, track)
            if period == "morning":
                for (branch, _), (indices, revised) in saved.items():
                    if branch == surface and revised is not None:
                        features[indices] = revised
            geometry = (
                morning_course
                if surface == "turf" and period == "morning"
                else archive_geometry
            )
            matrix, gates = _matrix(panel, features, geometry)
            split = {period: np.ones(len(panel.sizes), dtype=bool)}
            if period == "morning" and surface in additional:
                split.update(
                    morning_original=~additional[surface],
                    morning_additional=additional[surface],
                )
            if (surface, period) in matched:
                split[f"{period}_matched"] = (
                    panel.rows.race_id.iloc[panel.starts]
                    .isin(matched[surface, period])
                    .to_numpy(bool)
                )
            for key, values, mask in _predict(panel, matrix, gates, locked, fits):
                races_adjusted = np.logical_or.reduceat(
                    np.any(np.abs(values - panel.p) > 1e-12, axis=1), panel.starts
                )
                for label, levels in split.items():
                    results.setdefault(label, {})[key] = scores._score(
                        panel, values, levels, detail=True
                    ) | {
                        "adjusted_races": int(np.sum(races_adjusted & levels)),
                        "scope_races": int(np.sum(mask & levels)),
                    }
                if period == "morning":
                    dataframe = panel.rows[parent.KEYS].assign(
                        rule=key, applied=mask[panel.races]
                    )
                    for group, prob in (("base", panel.p), ("candidate", values)):
                        for index, head in enumerate(parent.HEADS):
                            dataframe[f"{group}_{head}"] = prob[:, index]
                    vectors.append(dataframe)
        selected = [
            key
            for key in locked
            if all(
                max(period[key]["delta"].values()) < 0
                and period[key]["runner_win_brier_delta"] < 0
                for period in results.values()
            )
        ]
        vector_path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors)
        )
        outcome[surface] = {
            "screened": len(rules),
            "selection_sha": select["selection_sha"],
            "fixed": locked,
            "periods": results,
            "all_four_all_sets": selected,
            "morning_vectors_sha": c.file_sha(vector_path),
        }
    report = c.seal(
        {
            "registration_sha": reg["registration_sha"],
            "first_screen_report_sha": first["report_sha"],
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "same_day_odds_used": False,
            "results": outcome,
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
