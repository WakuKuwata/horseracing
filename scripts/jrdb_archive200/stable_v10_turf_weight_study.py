"""Audit the deployed v10 baseline and test conditional turf clock blending."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_form_release as obstacle
from . import stable_turf_clock_release as clock
from . import stable_v9_v4_baseline_audit as prior

ROOT, common, serving, probe, audit = prior.ROOT, prior.common, prior.serving, prior.probe, prior.audit
PAYLOAD = ROOT / "artifacts/source-exclusive180/stable-forecast/deployment/turf-clock-20261202-v1"
PRIOR_BASELINE = probe.ROOT / "stable-v9-v4-continuation-20261202-v1/baseline-audit.json"
SCOPES = ("all", "short", "middle", "long", "clock_supported", "clock_sparse", "same_leader", "changed_leader", "large_shift")
WEIGHTS = (.25, .45, .60, .85, .925, 1.)
SPLITS = ("2024", "2025", "2026", "morning")


def _project(fields, original, archives, slopes):
    design, masks, _ = clock.research._design(original, fields, archives)
    p10 = original.p + clock.RECIPE["share"] * (original._balanced(design[clock.RECIPE["family"]] @ slopes) - original.p)
    original.check(p10)
    return p10, masks


def _events(panel, p):
    return probe.accuracy._events(panel.rows, p, panel.labels)


def _score(panel, values, scopes, weights):
    old = panel.base
    scores = {}
    for key, rule in weights.items():
        gate = scopes[rule["scope"]]
        if not gate.any():
            scores[key] = {"races": 0, "delta": None}
            continue
        candidate = values[1].copy()
        runners = gate[panel.races]
        candidate[runners] = values[0][runners] + (rule["weight"] / clock.RECIPE["share"]) * (
            values[1][runners] - values[0][runners]
        )
        panel.check(candidate)
        revised = _events(panel, candidate)
        diff, scale, days = {}, {}, {}
        for name in probe.METRICS:
            y, den = revised[name]
            delta = y[gate] - old[name][0][gate]
            diff[name] = float(delta.sum()/den[gate].sum())
            scale[name] = float(old[name][0][gate].sum()/den[gate].sum())
            days[name] = {str(day): {"loss_delta_sum": float(delta[panel.days[gate] == day].sum()),
                                     "denominator": int(den[gate][panel.days[gate] == day].sum())}
                          for day in np.unique(panel.days[gate])}
        scores[key] = {"races": int(gate.sum()), "days": len(set(panel.days[gate])), "delta": diff,
                       "baseline": scale, "paired_by_day": days}
    return scores


def _gates(panel, masks, p9, p10):
    # Identify the leader within each field from probabilities only, breaking ties by horse number.
    top = [np.lexsort((panel.rows.horse_number.to_numpy(), -p[:, 0], panel.races))[panel.starts]
           for p in (p9, p10)]
    same = top[0] == top[1]
    change = np.maximum.reduceat(np.abs(p10[:, 0]-p9[:, 0]), panel.starts)
    return masks | {"clock_sparse": ~masks["clock_supported"], "same_leader": same,
                    "changed_leader": ~same, "large_shift": change >= .025}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    receipt = audit._sealed(PAYLOAD / "receipt.json", "receipt_sha", pins)
    flight = audit._sealed(PAYLOAD / "preflight.json", "preflight_sha", pins)
    now, effective = datetime.now(UTC), date.fromisoformat(receipt["effective_date"])
    common.require(serving.release_for(ROOT, effective, now=now) == receipt["flat"]
                   and serving.obstacle_release_for(ROOT, effective, now=now) == receipt["obstacle"]
                   and flight["dirt_exact_v9"] and flight["same_day_odds_invariant"], "V10_STUDY_ROUTES")
    v9 = serving.dirt_pace_activation(ROOT, now=now)
    release = audit._sealed(clock.release_path(ROOT), "release_sha", pins)
    evaluation = audit._sealed(clock.release_path(ROOT).with_name("evaluation.json"), "evaluation_sha", pins)
    common.require(release["release_sha"] == receipt["flat"]["release_sha"] == flight["release_sha"]
                   and release["parent_release_sha"] == v9["release_sha"], "V10_STUDY_RELEASE")
    slopes, metadata, history = clock.verify_release(ROOT, release)
    h = serving.artifact_root(ROOT) / "release/form.parquet"
    common.require(common.file_sha(h) == history["files"][h.name], "V10_STUDY_FORM_ARCHIVE")
    pins[str(h)] = history["files"][h.name]
    raw = pd.read_parquet(h, columns=[*probe.KEYS, *clock.research.RAW], filters=[("track_code", "==", 1)])
    archived = clock.research._clock_facts(raw, metadata)
    registration = audit._sealed(probe.ROOT / clock.STUDY / "registration.json", "registration_sha", pins)
    archive_cards = probe.forecast.dirt.t.HISTORY
    morning_cards = probe.forecast.c.REPLAY.with_name("morning-features.parquet")
    for f in (archive_cards, morning_cards):
        common.require(common.file_sha(f) == registration["code_and_input_sha"][str(f)], "V10_STUDY_CARD_PIN")
        pins[str(f)] = registration["code_and_input_sha"][str(f)]
    columns = [*probe.KEYS, *clock.research.CARD]
    cards, saved_cards = (pd.read_parquet(f, columns=columns, filters=[("track_code", "==", 1)])
                          for f in (archive_cards, morning_cards))
    saved = audit._table(clock.release_path(ROOT).with_name("morning-predictions.parquet"),
                         release["files"]["morning-predictions.parquet"], pins)
    _, saved_history, _ = clock.research._history(pins, saved.race_date, cards)
    library = {common.digest([s, w]): {"scope": s, "weight": w} for s, w in product(SCOPES, WEIGHTS)}
    registered = common.seal({"rules": library, "fit_and_selection": "no new fit; select on 2024 only",
                              "production_release_sha": release["release_sha"], "source_sha": pins,
                              "same_day_odds_used": False}, "registration_sha")
    store.write_json("turf-weight-registration.json", registered)
    coverage, outputs, selected = {}, {}, {}
    for (surface, period), original in probe._prepared():
        if surface != "turf" or period not in SPLITS:
            continue
        fields = original.rows[probe.KEYS].merge(saved_cards if period == "morning" else cards, on=probe.KEYS,
                                                validate="one_to_one", how="left")
        common.require(fields.track_code.eq(1).all(), "V10_STUDY_TURF_CARD_KEYS")
        p9 = original.p
        p10, masks = _project(fields, original, saved_history if period == "morning" else archived, slopes)
        if period == "morning":
            np.testing.assert_array_equal(original.rows[probe.KEYS].to_numpy(object), saved[probe.KEYS].to_numpy(object))
            old, deployed = (saved[[f"{tag}_{h}" for h in probe.HEADS]].to_numpy(float) for tag in ("baseline", "candidate"))
            np.testing.assert_allclose(old, p9, rtol=0, atol=1e-12)
            np.testing.assert_allclose(deployed, p10, rtol=0, atol=1e-12)
            p9, p10 = old, deployed
        base = prior._panel(original.rows, p10)
        if period != "2024":
            expected = evaluation["holdouts"][period]
            common.require(len(base.sizes) == expected["races"]
                           and all(abs(audit._metrics(base)[m] - expected["candidate"][m]) < 1e-12 for m in probe.METRICS),
                           "V10_STUDY_ARCHIVE_PARITY")
        masks = _gates(base, masks, p9, p10)
        coverage[period] = audit._coverage(base) | {"scores": audit._metrics(base)}
        if period == "2024":
            board = _score(base, (p9, p10), masks, library)
            for scope in SCOPES:
                keys = [k for k, rule in library.items() if rule["scope"] == scope and board[k]["races"] > 0]
                if keys:
                    selected[scope] = min(keys, key=lambda k: max(board[k]["delta"][m]/board[k]["baseline"][m] for m in probe.METRICS))
            store.write_json("turf-weight-selection.json", common.seal({"selected": selected,
                             "registration_sha": registered["registration_sha"], "development": board}, "selection_sha"))
        else:
            outputs[period] = _score(base, (p9, p10), masks, {k: library[k] for k in selected.values()})
    qualified = [k for k in selected.values() if all(b[k]["delta"] and max(b[k]["delta"].values()) < 0 for b in outputs.values())]
    prior_baseline = audit._sealed(PRIOR_BASELINE, "audit_sha", pins)
    hurdle_release = audit._sealed(obstacle.release_path(ROOT), "release_sha", pins)
    common.require(prior_baseline["flat_release_sha"] == v9["release_sha"] and prior_baseline["obstacle_release_sha"]
                   == hurdle_release["release_sha"] == receipt["obstacle"]["release_sha"], "V10_STUDY_OTHER_SURFACES_BINDING")
    return store.write_json("turf-weight-report.json", common.seal({
        "flat_release_sha": release["release_sha"], "dirt_numeric_parent_sha": v9["release_sha"],
        "obstacle_release_sha": hurdle_release["release_sha"], "coverage": coverage, "source_sha": pins,
        "other_surfaces": {s: prior_baseline["surfaces"][s] for s in ("dirt", "obstacle")},
        "registered": len(library), "selected": {k: library[k] for k in selected.values()},
        "scores": outputs, "passed_all_splits": qualified, "same_day_odds_used": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
