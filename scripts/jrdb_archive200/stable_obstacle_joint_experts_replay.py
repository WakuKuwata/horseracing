"""Explore blends of the frozen form and conditional completion specialists."""

from __future__ import annotations

import argparse
from datetime import date
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_finish_mixture as finish
from . import stable_obstacle_shrunk_form as form

v1, replay, common = finish.v1, finish.replay, finish.common
ROOT = replay.frozen.ROOT
TEST_YEARS = (2024, 2025, 2026)


def specialist(kind, module, source_pins):
    root = ROOT / f"stable-obstacle-{kind}-20261202-v1"
    report = replay.frozen._read_input(root / "report.json", "report_sha", source_pins)
    reg = replay.frozen._read_input(root / "registration.json", "registration_sha", source_pins)
    selected = replay.frozen._read_input(root / "selection.json", "selection_sha", source_pins)
    path = str(Path(module.__file__))
    expect = reg["code_sha"] if "code_sha" in reg else reg["source_pins"][path]
    replay._hashed(Path(path), expect, source_pins)
    common.require(selected["selection_sha"] == report["selection_sha"] and
                   reg["registration_sha"] == selected["registration_sha"], "OBSTACLE_EXPERTS_SOURCE_SELECTION")
    return selected, report


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = replay.frozen._paths(pins)
    v1._verified_release(v1.ROOT, release)
    _, anchor_rule, slopes = replay._recipe(pins)
    fs, form_report = specialist("shrunk-form", form, pins)
    hs, finish_report = specialist("finish-mixture", finish, pins)
    rules = [{"form": f["id"], "finish": h["id"], "form_share": w}
             for f, h, w in product(fs["choices"], hs["chosen"], (.125, .25, .5, .75, .875))]
    trials = {common.digest(rule): rule for rule in rules}
    registration = common.seal({
        "odds_features": [], "source_pins": pins, "anchor": anchor_rule["id"], "trials": trials,
        "scope": "Exploratory after the earlier results on these same historical and morning panels were known; 2023 alone picks the blend share per specialist pair. The historical and morning panels are reused and cannot independently confirm a new improvement.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    archive, _ = v1._dataset_rows(replay.frozen.DATA, dataset)
    coeff = {tuple(f["spec"]): np.asarray(fs["coefficients"][f["id"]]) for f in fs["choices"]}

    @threadpool_limits.wrap(limits=1)
    def forecasts(year, test=None):
        if test is None:
            test = archive.loc[archive.race_date.str[:4].eq(str(year))].reset_index(drop=True)
            cutoff = date.fromisoformat(test.race_date.min())
            train, tune = v1._training(archive, year, cutoff, release["recipe"]["window"])
            model, spec = v1._model(train, tune, release["recipe"], v1.inputs.FEATURES)
        else:
            cutoff = date.fromisoformat(evidence["deployment_requested_date"])
            model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
            spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
        emitted = list(finish._predictions(archive, test, model, spec, year, cutoff, hs["chosen"], anchor_rule, slopes))
        controls = {"v1": emitted[0][2]["v1"], "c7": emitted[0][2]["experience"]}
        finishers = {rule["id"]: p for rule, p, _, _ in emitted}
        forms = form._predict(test, controls["v1"], controls["c7"], coeff, fs["choices"])
        return test, controls, forms, finishers

    def mix(case, forms, finishers):
        w = case["form_share"]
        return w * forms[case["form"]] + (1 - w) * finishers[case["finish"]]

    frame, controls, forms, finishers = forecasts(2023)
    layout = v1.labels._fast_layout(frame)
    dev_baseline = v1.labels._scores(controls["c7"], layout)
    dev = {key: v1.labels._scores(mix(rule, forms, finishers), layout) for key, rule in trials.items()}

    def order(key):
        relative = [dev[key][m] / dev_baseline[m] - 1 for m in v1.METRICS]
        return max(relative), sum(relative), key

    selected = {}
    for f, h in product(forms, finishers):
        key = min((k for k, r in trials.items() if r["form"] == f and r["finish"] == h), key=order)
        selected[key] = trials[key]
    selection = common.seal({"registration_sha": registration["registration_sha"], "rules": selected,
                             "dev_baseline": dev_baseline, "dev_losses": dev}, "selection_sha")
    store.write_json("selection.json", selection)

    def checked(panel, label_scope, form_scope):
        test, ctr, fp, hp = panel
        target = v1.labels._fast_layout(test)
        for values, report, name in ((fp, form_report["scored"][form_scope], "form"),
                                     (hp, finish_report["results"][label_scope], "finish")):
            for key, p in values.items():
                losses = v1.labels._scores(p, target)
                expected = report[key]["metrics"]["candidate"]
                common.require(all(abs(losses[m] - expected[m]) < 1e-12 for m in v1.METRICS),
                               f"OBSTACLE_EXPERTS_{name.upper()}_REPLAY_DRIFT")
        predictions = {k: mix(rule, fp, hp) for k, rule in selected.items()}
        return test, ctr, predictions

    def quality(panel):
        test, controls, predicts = panel
        return {key: v1._quality(test, p, controls) for key, p in predicts.items()}

    panels, reports = [], {}
    for year in TEST_YEARS:
        print(f"frozen blend {year}", flush=True)
        panels.append(checked(forecasts(year), str(year), str(year)))
        reports[str(year)] = quality(panels[-1])
    reports["pooled"] = quality((
        pd.concat([x[0] for x in panels], ignore_index=True),
        {key: np.concatenate([x[1][key] for x in panels]) for key in ("v1", "c7")},
        {key: np.concatenate([x[2][key] for x in panels]) for key in selected},
    ))
    original, _ = form._morning_inputs(folder, release, evidence, dataset)
    target_year = date.fromisoformat(evidence["deployment_requested_date"]).year + 1
    panel = forecasts(target_year, original)
    settlement, manifest = replay._outcomes(dataset, pins)
    scored = original.merge(settlement, on=v1.KEYS, how="left", validate="one_to_one")
    reports["morning"] = quality(checked((scored, *panel[1:]), "original_morning", "morning"))
    changes = {key: {period: {metric: report[key]["metrics"]["candidate"][metric] - report[key]["metrics"]["c7"][metric]
                             for metric in v1.METRICS} for period, report in reports.items()} for key in selected}
    return store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "settlement_sha": manifest["manifest_sha"],
        "exploratory_reused_checks": True, "trials": len(trials), "reports": reports, "delta_vs_c7": changes,
        "all_cohorts_improve": [key for key, periods in changes.items() if all(max(v.values()) < 0 for v in periods.values())],
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
