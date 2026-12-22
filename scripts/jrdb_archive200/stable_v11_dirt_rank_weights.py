"""Replay the registered v11 and test separately weighting exact-rank contributions."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_opponent_release as v11
from . import stable_obstacle_form_release as v4
from . import stable_v10_turf_weight_study as v10

ROOT, common, serving, p, audit = v10.ROOT, v10.common, v10.serving, v10.probe, v10.audit
DEPLOYMENT = serving.artifact_root(ROOT) / "deployment/dirt-opponent-20261202-v1"
REFERENCE = p.ROOT / "stable-v10-v4-continuation-20261202-v1/turf-weight-report.json"
HOLDOUTS = ("2025", "2026", "morning")
STAGES = {"first": (0,), "second": (1,), "third": (2,), "second_third": (1, 2), "every_rank": (0, 1, 2, 3)}
WEIGHTS = (.35, .50, .80, .95)
SCOPES = ("all_dirt", "short", "middle", "long", "many_runners")


def _probability(rows, prefix):
    return rows[[f"{prefix}_{head}" for head in p.HEADS]].to_numpy(float)


def _rank_mass(probabilities):
    return np.diff(np.column_stack((np.zeros(len(probabilities)), probabilities, np.ones(len(probabilities)))), axis=1)


def _baseline(pins):
    deployment = audit._sealed(DEPLOYMENT / "receipt.json", "receipt_sha", pins)
    flight = audit._sealed(DEPLOYMENT / "preflight.json", "preflight_sha", pins)
    current, effective = datetime.now(UTC), date.fromisoformat(deployment["effective_date"])
    flat = serving.release_for(ROOT, effective, now=current)
    hurdle = serving.obstacle_release_for(ROOT, effective, now=current)
    common.require(flat == deployment["flat"] and hurdle == deployment["obstacle"]
                   and flight["release_sha"] == flat["release_sha"] and flight["turf_exact_v10"] is True,
                   "V11_RANK_ACTIVE_BASELINE")
    path = v11.release_path(ROOT)
    manifest = audit._sealed(path, "release_sha", pins)
    sealed_10 = audit._sealed(REFERENCE, "report_sha", pins)
    common.require(manifest["release_sha"] == flat["release_sha"]
                   and manifest["parent_release_sha"] == sealed_10["flat_release_sha"]
                   and hurdle["release_sha"] == sealed_10["obstacle_release_sha"], "V11_RANK_OTHER_ROUTES")
    slope, _, ledger, _ = v11.verify_release(ROOT, manifest)
    study, _, _, _ = v11._study()
    path_4 = v4.release_path(ROOT)
    manifest_4 = audit._sealed(path_4, "release_sha", pins)
    v4.verify_release(ROOT, manifest_4)
    common.require(manifest_4["release_sha"] == hurdle["release_sha"], "V11_RANK_HURDLE_RELEASE")
    audit._sealed(p.ROOT / v11.STUDY / "report.json", "report_sha", pins)
    source = p.forecast.dirt.t.HISTORY
    parity = audit._sealed(audit.DIRT_PARITY / "historical-report.json", "report_sha", pins)
    common.require(common.file_sha(source) == parity["research_feature_parquet_sha"], "V11_RANK_ARCHIVE_CARD")
    pins[str(source)] = parity["research_feature_parquet_sha"]
    cards = pd.read_parquet(source, columns=[*p.KEYS, *v11.research.CARD], filters=[("track_code", "==", 2)])
    old_v9 = serving.dirt_pace_activation(ROOT, now=current)
    old_v8 = serving.dirt_draw_activation(ROOT, now=current)
    old_v7 = serving.turf_identity_activation(ROOT, now=current)
    coefficients = (v11.research.draw.load(ROOT, old_v8, old_v7), v11.research.pace.load(ROOT, old_v9, old_v8))
    saved_path = path.with_name("morning-predictions.parquet")
    saved = audit._table(saved_path, manifest["files"][saved_path.name], pins)
    pins[str(ledger)] = manifest["files"][ledger.name]
    previous = pd.read_parquet(ledger)
    panels = {}
    for (surface, split), panel in p._prepared():
        if surface != "dirt" or split not in {"2024", *HOLDOUTS}:
            continue
        if split == "morning":
            np.testing.assert_array_equal(panel.rows[p.KEYS].to_numpy(object), saved[p.KEYS].to_numpy(object))
            ancestor, deployed = (_probability(saved, version) for version in ("baseline", "candidate"))
            old = v10.prior._panel(panel.rows, ancestor)
            frozen = audit._sealed(audit.DIRT_PARITY / "report.json", "report_sha", pins)
            signed = audit._table(audit.DIRT_PARITY / "morning-vectors.parquet", frozen["morning_vectors_parquet_sha"], pins)
            np.testing.assert_allclose(ancestor, _probability(signed, "v9"), rtol=0, atol=1e-12)
            distance = signed.distance.to_numpy(float)[old.starts]
        else:
            fields = panel.rows[p.KEYS].merge(cards, on=p.KEYS, validate="one_to_one", how="left")
            failed = {}
            before = v11.research.draw.apply(fields, panel.sizes, panel.p, coefficients[0], on_fallback=failed.update)
            ancestor = v11.research.pace.apply(fields, panel.sizes, before, coefficients[1], on_fallback=failed.update)
            common.require(not failed, "V11_RANK_HISTORICAL_PARENT_FALLBACK")
            old = v10.prior._panel(panel.rows, ancestor)
            terms, _, _ = v11.research._design(old, fields, v11.research._project(fields, previous))
            deployed = ancestor + v11.RECIPE["share"] * (old._balanced(terms[v11.RECIPE["family"]] @ slope)-ancestor)
            distance = fields.distance.to_numpy(float)[old.starts]
        current_panel = v10.prior._panel(panel.rows, deployed)
        if split in HOLDOUTS:
            wanted = study["frozen_checks"][split][v11.RULE]
            common.require(len(panel.sizes) == wanted["races_adjusted"] and all(
                           abs(audit._metrics(current_panel)[m]-audit._metrics(old)[m]
                               -wanted["results"]["all_dirt"][m]["delta"]) < 1e-12 for m in p.METRICS),
                           "V11_RANK_PUBLISHED_METRICS")
        masks = dict(zip(SCOPES, (np.ones(len(distance), bool), distance <= 1400,
                                 (distance > 1400) & (distance <= 1800), distance > 1800,
                                 panel.sizes >= 14), strict=True))
        panels[split] = current_panel, ancestor, masks
    other = {"turf": sealed_10["coverage"], "obstacle": sealed_10["other_surfaces"]["obstacle"]}
    return flat, hurdle, panels, other


def _score(data, lattice):
    panel, ancestor, masks = data
    mass_10 = _rank_mass(ancestor)
    direction = (panel.mass-mass_10) / v11.RECIPE["share"]
    candidates, board = {}, {}
    for key, recipe in lattice.items():
        name, alpha, gate = recipe["stage"], recipe["weight"], masks[recipe["scope"]]
        if not gate.any():
            continue
        if (name, alpha) not in candidates:
            shares = np.full(4, v11.RECIPE["share"])
            shares[list(STAGES[name])] = alpha
            tilted = mass_10 + direction * shares
            shift = np.log(np.maximum(tilted, 1e-14)) - np.log(np.maximum(panel.mass, 1e-14))
            candidates[name, alpha] = panel._balanced(shift)
        new = np.where(gate[panel.races, None], candidates[name, alpha], panel.p)
        panel.check(new)
        measured = p.accuracy._events(panel.rows, new, panel.labels)
        old, new = ({m: (ev[m][0][gate], ev[m][1][gate]) for m in p.accuracy.METRICS}
                    for ev in (panel.base, measured))
        old_score, new_score = map(p.accuracy._summarize, (old, new))
        denom = {m: old_score[m] for m in p.METRICS}
        day = panel.days[gate]
        delta = {m: new_score[m]-old_score[m] for m in p.METRICS}
        by_day = {m: {str(d): {"loss_delta_sum": float((new[m][0]-old[m][0])[day == d].sum()),
                               "denominator": int(old[m][1][day == d].sum())} for d in np.unique(day)} for m in p.METRICS}
        board[key] = {"races": int(gate.sum()), "delta": delta, "old": denom, "paired_by_day": by_day}
    return board


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    flat, obstacle, panels, other = _baseline(pins)
    lattice = {common.digest([stage, weight, scope]): {"stage": stage, "weight": weight, "scope": scope}
               for stage, weight, scope in product(STAGES, WEIGHTS, SCOPES)}
    registration = common.seal({"rules": lattice, "release_sha": flat["release_sha"], "source_sha": pins,
                                "fit_and_selection": "no fitting; select on 2024 only", "same_day_odds_used": False}, "registration_sha")
    store.write_json("rank-weight-registration.json", registration)
    development = _score(panels["2024"], lattice)
    def rank(k):
        row = development[k]
        return max(row["delta"][m]/row["old"][m] for m in p.METRICS), k

    selectable = {key for tag, members in (("stage", STAGES), ("scope", SCOPES)) for group in members
                  for key in [min((i for i, row in lattice.items() if row[tag] == group and i in development), key=rank)]}
    fixed = {k: lattice[k] for k in sorted(selectable)}
    store.write_json("rank-weight-selection.json", common.seal({"registration_sha": registration["registration_sha"],
                      "shortlist": fixed, "development": development}, "selection_sha"))
    tested = {period: _score(panels[period], fixed) for period in HOLDOUTS}
    passed = [k for k in fixed if all(k in rows and max(rows[k]["delta"].values()) < 0 for rows in tested.values())]
    return store.write_json("rank-weight-report.json", common.seal({
        "flat_release_sha": flat["release_sha"], "obstacle_release_sha": obstacle["release_sha"],
        "source_sha": pins, "registered": len(lattice), "frozen": fixed, "scores": tested,
        "passes": passed, "same_day_odds_used": False, "turf_and_obstacle_coverage": other,
        "dirt_coverage": {period: audit._coverage(data[0]) | {"scores": audit._metrics(data[0])} for period, data in panels.items()},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
