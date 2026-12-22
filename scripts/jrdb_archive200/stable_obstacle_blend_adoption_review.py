"""Replay the fixed obstacle blend recipe in an older chronological holdout."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_joint_experts_replay as study

v1, replay, common = study.v1, study.replay, study.common
reference, form, finish = replay.frozen, study.form, study.finish
FIT_YEARS = (2009, 2010, 2011, 2012, 2013)
HOLDOUT = (2015, 2016, 2017)
BLEND = "4f37e8e8"


def fit_base(archive, recipe, year):
    rows = archive.loc[archive.race_date.str[:4].eq(str(year))].reset_index(drop=True)
    cutoff = date.fromisoformat(rows.race_date.min())
    train, tune = v1._training(archive, year, cutoff, recipe["window"])
    common.require(train.race_date.max() < tune.race_date.min() <= tune.race_date.max() < cutoff.isoformat(),
                   "OBSTACLE_BLEND_OLD_VINTAGE_CHRONOLOGY")
    model, spec = v1._model(train, tune, recipe, v1.inputs.FEATURES)
    return rows, cutoff, model, spec


def older_offsets(archive, recipe, anchor, form_rule):
    periods = []
    for year in FIT_YEARS:
        rows, _, model, spec = fit_base(archive, recipe, year)
        periods.append((rows, v1._probabilities(model, rows, spec)))
    frame = pd.concat([data[0] for data in periods], ignore_index=True)
    base = np.concatenate([data[1] for data in periods])
    common.require(frame.race_date.max() < f"{min(HOLDOUT) - 1}-01-01", "OBSTACLE_BLEND_OLD_OFFSET_CHRONOLOGY")
    panel = reference._panel(frame, base)
    design = reference._design(panel)[anchor["family"]]
    weights = 1 / panel.sizes[panel.races] if anchor["focus"] == "field" else np.ones(len(frame))
    anchor_coef = reference.adjustment._fit(panel, design, weights, anchor["penalty"])
    key = tuple(form_rule["spec"])
    family, prior, half_life, offset, penalty = key
    sizes, _, _ = form._geometry(frame)
    values = form._design(frame, family, prior, half_life, sizes)
    form_coef = form._fit(values, np.log(np.maximum(base[:, 0], 1e-15)) if offset else 0.,
                          v1.ranking._stage_layout(frame), penalty)
    return anchor_coef, {key: form_coef}, frame.race_id.nunique()


def forecast(archive, recipe, year, anchor, anchor_coef, form_rule, form_coef, finish_rule, share):
    rows, cutoff, model, spec = fit_base(archive, recipe, year)
    (_, finish_p, base, _), = finish._predictions(archive, rows, model, spec, year, cutoff,
                                                [finish_rule], anchor, anchor_coef)
    form_p = form._predict(rows, base["v1"], base["experience"], form_coef, [form_rule])[form_rule["id"]]
    return rows, share * form_p + (1 - share) * finish_p, {"v1": base["v1"], "c7_recipe": base["experience"]}


def delta(result, baseline):
    scores = result["metrics"]
    return {m: scores["candidate"][m] - scores[baseline][m] for m in v1.METRICS}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, _, _, dataset = reference._paths(pins)
    v1._verified_release(v1.ROOT, release)
    _, anchor, anchor_final = replay._recipe(pins)
    form_selection, _ = study.specialist("shrunk-form", form, pins)
    finish_selection, _ = study.specialist("finish-mixture", finish, pins)
    prior_path = study.ROOT / "stable-obstacle-joint-experts-20261202-v1"
    prior = reference._read_input(prior_path / "report.json", "report_sha", pins)
    choice = reference._read_input(prior_path / "selection.json", "selection_sha", pins)
    common.require(prior["selection_sha"] == choice["selection_sha"], "OBSTACLE_BLEND_OLD_SELECTION_SHA")
    (identifier,) = (key for key in choice["rules"] if key.startswith(BLEND))
    blend = choice["rules"][identifier]
    common.require(common.digest(blend) == identifier, "OBSTACLE_BLEND_OLD_RULE_SHA")
    (form_rule,) = (rule for rule in form_selection["choices"] if rule["id"] == blend["form"])
    (finish_rule,) = (rule for rule in finish_selection["chosen"] if rule["id"] == blend["finish"])
    recipe = release["recipe"]
    registry = common.seal({
        "fit_years": list(FIT_YEARS), "holdout_years": list(HOLDOUT), "gap_year": 2014,
        "previous_replay_sha": prior["report_sha"], "release_sha": release["release_sha"],
        "candidate": identifier, "anchor": anchor, "form": form_rule, "finish": finish_rule,
        "form_share": blend["form_share"], "source_sha": pins, "same_day_odds_used": False,
        "scope": "The method and all weights/penalties are fixed. Nuisance coefficients are re-estimated only from pre-2014 out-of-year data to avoid future outcomes in the older check. Historical features are reconstructed. Not a check of the exact 2026 fitted bytes.",
    }, "registration_sha")
    store.write_json("registration.json", registry)
    archive, _ = v1._dataset_rows(reference.DATA, dataset)

    # Check that the reusable forecast path reproduces the primary recent observation.
    final_coeff = {tuple(form_rule["spec"]): np.asarray(form_selection["coefficients"][form_rule["id"]])}
    rows, p, bases = forecast(archive, recipe, 2024, anchor, anchor_final, form_rule, final_coeff,
                             finish_rule, blend["form_share"])
    recent = v1._quality(rows, p, bases)
    common.require(all(abs(prior["delta_vs_c7"][identifier]["2024"][m] - x) < 1e-12
                       for m, x in delta(recent, "c7_recipe").items()), "OBSTACLE_BLEND_2024_REPLAY_DRIFT")

    anchor_coef, form_coef, fit_races = older_offsets(archive, recipe, anchor, form_rule)
    panels, scores = [], {}
    for year in HOLDOUT:
        field = forecast(archive, recipe, year, anchor, anchor_coef, form_rule, form_coef,
                         finish_rule, blend["form_share"])
        panels.append(field)
        scores[str(year)] = v1._quality(*field)
    scores["pooled"] = v1._quality(
        pd.concat([rows for rows, _, _ in panels], ignore_index=True),
        np.concatenate([p for _, p, _ in panels]),
        {key: np.concatenate([control[key] for _, _, control in panels]) for key in ("v1", "c7_recipe")},
    )
    return store.write_json("report.json", common.seal({
        "registration_sha": registry["registration_sha"], "older_offset_fit_races": int(fit_races),
        "recent_2024_reproduced": delta(recent, "c7_recipe"), "older_comparisons": {
            period: {base: delta(row, base) for base in ("v1", "c7_recipe")} for period, row in scores.items()},
        "older_scores": scores,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
