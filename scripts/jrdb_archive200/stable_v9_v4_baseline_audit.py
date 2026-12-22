"""Verify the current flat and obstacle inputs for the next study round."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_obstacle_form_release as form
from . import stable_pace_clock_baseline_audit as audit

ROOT, common, serving, probe = audit.ROOT, audit.common, audit.serving, audit.probe
DEPLOYMENT = ROOT / "artifacts/source-exclusive180/stable-forecast/deployment/obstacle-form-20261202-v1"
FLAT_AUDIT = probe.ROOT / "stable-v9-v3-followup-20261202-v1/baseline-audit.json"


def _panel(frame, p):
    return probe.Panel(frame.assign(**dict(zip(probe.HEADS, p.T, strict=True))))


def _report_obstacle(release, evaluation, pins):
    folder = probe.ROOT / form.STUDY
    study = audit._sealed(folder / "report.json", "report_sha", pins)
    common.require(study["report_sha"] == evaluation["research_sha"] == form.RESEARCH_SHA
                   and study["best_2023"] == release["recipe"] == form.RULE
                   and study["same_day_win_or_place_odds_used"] is False, "V4_AUDIT_HURDLE_RESEARCH")
    saved = audit._table(form.release_path(ROOT).with_name("morning-predictions.parquet"),
                         release["files"]["morning-predictions.parquet"], pins)
    source = audit._sealed(audit.hurdle_labels.frozen.DATA / "manifest.json", "manifest_sha", pins)
    labels, _ = audit.hurdle_labels._outcomes(source, pins)
    results = {}
    race_ids = {}
    for period in ("morning", "recent_pooled", "older_pooled"):
        frame = audit._table(folder / f"{period}-predictions.parquet", study["prediction_files"][period], pins)
        v4 = frame[[f"{form.RULE[:12]}_{k}" for k in probe.HEADS]].to_numpy(float)
        if period == "morning":
            pd.testing.assert_frame_equal(frame[probe.KEYS], saved[probe.KEYS], check_exact=True)
            v4_raw = saved[[f"candidate_{m}" for m in probe.HEADS]].to_numpy(float)
            np.testing.assert_allclose(v4, v4_raw, rtol=0, atol=1e-12)
            v4 = v4_raw
            truth = frame[probe.KEYS].merge(labels, on=probe.KEYS, validate="one_to_one", sort=False)
            common.require(len(frame) == len(truth) == len(labels), "V4_AUDIT_MORNING_LABEL_SCOPE")
            for name in ("win", "top2", "top3", "place", "place_training_eligible"):
                np.testing.assert_array_equal(frame[name].to_numpy(), truth[name].to_numpy())
        guarded = frame.v3_fallback.ne("").to_numpy(bool)
        v3 = frame[[f"v3_{m}" for m in probe.HEADS]].to_numpy(float)
        np.testing.assert_array_equal(v4[guarded], v3[guarded])
        panel = _panel(frame, v4)
        score = audit._metrics(panel)
        prior = evaluation["holdouts"][period]
        common.require(prior["races"] == len(panel.sizes) and prior["runners"] == len(panel.rows)
                       and all(abs(score[m] - prior["metrics"]["candidate"][m]) < 1e-12 for m in probe.METRICS),
                       "V4_AUDIT_HURDLE_SCORES")
        results[period] = audit._coverage(panel) | {"scores": score, "fallback_races": frame.loc[guarded].race_id.nunique()}
        race_ids[period] = set(panel.rows.race_id)
    common.require(not race_ids["morning"].intersection(race_ids["recent_pooled"] | race_ids["older_pooled"])
                   and results["recent_pooled"]["last_day"] < results["morning"]["first_day"],
                   "V4_AUDIT_HURDLE_SPLIT_OVERLAP")
    return results


def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    active = audit._sealed(DEPLOYMENT / "receipt.json", "receipt_sha", pins)
    flight = audit._sealed(DEPLOYMENT / "preflight.json", "preflight_sha", pins)
    now, effective = datetime.now(UTC), date.fromisoformat(active["effective_date"])
    flat, hurdle = serving.release_for(ROOT, effective, now=now), serving.obstacle_release_for(ROOT, effective, now=now)
    prior = audit._sealed(FLAT_AUDIT, "audit_sha", pins)
    common.require(flat == active["flat"] and flat["release_sha"] == prior["flat_release_sha"]
                   and hurdle == active["obstacle"] and hurdle["release_sha"] == flight["release_sha"], "V4_AUDIT_ACTIVE")
    audit.pace.load(ROOT, flat, serving.dirt_draw_activation(ROOT, now=now))
    path = form.release_path(ROOT)
    release = audit._sealed(path, "release_sha", pins)
    evaluation = audit._sealed(path.with_name("evaluation.json"), "evaluation_sha", pins)
    form.verify_release(ROOT, release)
    common.require(release["release_sha"] == hurdle["release_sha"] and flight["source_evaluation_sha"] == evaluation["evaluation_sha"]
                   and release["target_market_prices_used"] is False and flight["same_day_odds_invariant"] is True,
                   "V4_AUDIT_RELEASE")
    obstacle = _report_obstacle(release, evaluation, pins)
    return ArtifactStore(output.resolve()).write_json("baseline-audit.json", common.seal({
        "flat_release_sha": flat["release_sha"], "obstacle_release_sha": hurdle["release_sha"],
        "effective_date": effective.isoformat(), "source_sha": pins,
        "surfaces": {"turf": prior["surfaces"]["turf"], "dirt": prior["surfaces"]["dirt"], "obstacle": obstacle},
        "study_limitations": ["Saved morning dates are reused from prior studies. Flat historical features are reconstructed; archived historical rosters are disjoint from saved morning.",
                              "The obstacle older period uses year-vintage refits of the same recipes."],
    }, "audit_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
