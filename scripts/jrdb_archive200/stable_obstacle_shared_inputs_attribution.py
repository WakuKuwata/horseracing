"""Attribute the exploratory shared-input result and replay the same recipes in an older era."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_shared_inputs as shared

ref, v1, common, replay = shared.ref, shared.v1, shared.common, shared.replay
OLDER_FIT = tuple(range(2009, 2014))
OLDER_TEST = tuple(range(2015, 2018))
FAMILIES = ("idm", "idm_by_exposure", "pedigree_by_exposure", "idm_pedigree_by_exposure")
PRIOR = ref.ROOT / "stable-obstacle-shared-inputs-20261202-v1"


def matrix(panel, attrs, family):
    if family in shared.FAMILIES:
        return shared.design(panel, attrs, family)
    x = shared.design(panel, attrs, "idm_pedigree_by_exposure")
    selection = [0, 1, 2, 11, 12, 13] if family == "idm_by_exposure" else [*range(3, 11), *range(14, 22)]
    return x[:, selection]


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = ref._paths(pins)
    v1._verified_release(v1.ROOT, release)
    _, rule, slopes = replay._recipe(pins)
    origin = ref._read_input(PRIOR / "registration.json", "registration_sha", pins)
    selection = ref._read_input(PRIOR / "selection.json", "selection_sha", pins)
    previous = ref._read_input(PRIOR / "report.json", "report_sha", pins)
    common.require(previous["selection_sha"] == selection["selection_sha"] and
                   selection["registration_sha"] == origin["registration_sha"], "OBSTACLE_SHARED_ATTRIBUTION_SCOPE")
    replay._hashed(Path(shared.__file__), origin["source_pins"][str(Path(shared.__file__))], pins)
    cards, am_cards = shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = shared.attach(rows, cards)
    am = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    am = shared.attach(am.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True), am_cards)
    register = common.seal({"source_pins": pins, "families": FAMILIES, "older_fit": OLDER_FIT, "older_test": OLDER_TEST,
                            "use_current_market_prices": False,
                            "scope": "Post-screen attribution, not new independent evidence. Compare identical source and annual anchors. Older era has separately fitted head calibrations and c7 slopes. Groups use fixed full allocation and no further selection."}, "registration_sha")
    store.write_json("registration.json", register)
    attrs, am_attrs = shared.pedigrees(rows, rows), shared.pedigrees(rows, am)

    def annual(year):
        field, p, _ = ref._historical(rows, release, evidence, year)
        use = rows.race_date.str[:4].eq(str(year)).to_numpy(bool)
        common.require(field[v1.KEYS].equals(rows.loc[use, v1.KEYS].reset_index(drop=True)), "OBSTACLE_SHARED_ATTRIBUTION_KEYS")
        return field, p, attrs[use]

    def fit(years):
        panels = [annual(year) for year in years]
        field = pd.concat([p[0] for p in panels], ignore_index=True)
        base = np.concatenate([p[1] for p in panels])
        ped = np.concatenate([p[2] for p in panels])
        panel = ref._panel(field, base)
        weight = 1 / panel.sizes[panel.races]
        coef = {f: ref.adjustment._fit(panel, matrix(panel, ped, f), weight, .025) for f in FAMILIES}
        anchor = ref.adjustment._fit(panel, ref._design(panel)[rule["family"]], weight, rule["penalty"])
        return coef, anchor

    def predictions(item, coef, anchor):
        field, p, ped = item
        panel = ref._panel(field, p)
        c7 = replay.apply_frozen_overlay(field, p, anchor, rule["share"], rule["family"])
        tuned = ref.adjustment._anchor(panel, c7)
        forecasts = {f: tuned._balanced(matrix(panel, ped, f) @ coef[f]) for f in FAMILIES}
        return field, {"v1": p, "c7": c7}, forecasts

    def evaluate(item):
        return {f: v1._quality(item[0], p, item[1]) for f, p in item[2].items()}

    def pooled(items):
        return evaluate((pd.concat([z[0] for z in items], ignore_index=True),
                         {name: np.concatenate([z[1][name] for z in items]) for name in ("v1", "c7")},
                         {name: np.concatenate([z[2][name] for z in items]) for name in FAMILIES}))

    coeff, _ = fit(ref.FIT_YEARS)
    recent = [predictions(annual(y), coeff, slopes) for y in ref.HOLDOUT_YEARS]
    earlier_coeff, earlier_anchor = fit(OLDER_FIT)
    older = [predictions(annual(y), earlier_coeff, earlier_anchor) for y in OLDER_TEST]
    reports = {str(y): evaluate(item) for y, item in zip((*ref.HOLDOUT_YEARS, *OLDER_TEST), (*recent, *older), strict=True)}
    reports["recent_pooled"] = pooled(recent)
    reports["older_pooled"] = pooled(older)
    booster = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    base = v1._probabilities(booster, am, spec)
    common.require(hashlib.sha256(base.tobytes()).hexdigest() == evidence["morning"]["original_morning"]["output_sha256"],
                   "OBSTACLE_SHARED_ATTRIBUTION_AM_PREDICTION")
    results, am_source = replay._outcomes(dataset, pins)
    am_labeled = am.merge(results, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(am_labeled.training_eligible.all() and len(am_labeled) == 65, "OBSTACLE_SHARED_ATTRIBUTION_AM_LABELS")
    reports["morning"] = evaluate(predictions((am_labeled, base, am_attrs), coeff, slopes))
    best = common.digest({"family": "idm_pedigree_by_exposure", "share": 1.0})
    for scope, report in reports.items():
        if scope in previous["reports"]:
            actual = report["idm_pedigree_by_exposure"]["metrics"]
            expected = previous["reports"][scope][best]["metrics"]
            common.require(all(abs(actual[group][head] - expected[group][head]) < 1e-12
                               for group in ("v1", "c7", "candidate") for head in v1.METRICS),
                           "OBSTACLE_SHARED_ATTRIBUTION_PRIMARY_DRIFT")
    differences = {period: {key: {head: detail["metrics"]["candidate"][head] - detail["metrics"]["c7"][head]
                                  for head in v1.METRICS} for key, detail in scores.items()}
                   for period, scores in reports.items()}
    return store.write_json("report.json", common.seal({"registration_sha": register["registration_sha"],
                                                        "settlement_sha": am_source["manifest_sha"],
                                                        "level": "post_screen_attribution", "reports": reports,
                                                        "delta_c7": differences}, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
