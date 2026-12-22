"""Check complementary JRDB connection signals on the existing replay cohorts."""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_connection_residuals as trial

v1, common, reference, replay = trial.v1, trial.common, trial.reference, trial.replay


def _blend(values, spec):
    a, b, w = spec["first"], spec["second"], spec["first_weight"]
    return w * values[a] + (1 - w) * values[b]


def _run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, source = reference._paths(pins)
    _, anchor, frozen_coef = replay._recipe(pins)
    base_root = reference.ROOT / "stable-obstacle-connection-residuals-20261202-v1"
    base_reg = v1._read(base_root / "registration.json", "registration_sha")
    base_sel = v1._read(base_root / "selection.json", "selection_sha")
    base_report = v1._read(base_root / "report.json", "report_sha")
    input_code = str(Path(trial.__file__))
    common.require(base_sel["registration_sha"] == base_reg["registration_sha"] and
                   base_sel["selection_sha"] == base_report["selection_sha"] and
                   base_reg["seen_source"][input_code] == common.file_sha(Path(input_code)),
                   "OBSTACLE_CONNECTION_BLEND_SOURCE_CHANGED")
    rules = base_sel["rules"]
    pairs = list(combinations(sorted(common.digest(rule) for rule in rules), 2))
    variants = [{"first": a, "second": b, "first_weight": weight}
                for (a, b), weight in product(pairs, (.25, .50, .75))]
    store = ArtifactStore(output.resolve())
    reg = common.seal({
        "connection_study": base_report["report_sha"], "pins": pins,
        "target_market_prices_used": False, "variants": variants,
        "selection": "Choose 2023-only minimax percentage loss within each fixed pair. All cohorts reused from first study, exploratory only.",
    }, "registration_sha")
    store.write_json("registration.json", reg)
    archive, _ = v1._dataset_rows(reference.DATA, source)
    cards = trial.cards_source._historical_cards(source)
    columns = v1.KEYS + ["jockey_id", "trainer_id"]
    official = pd.read_parquet(v1._manifest_file(reference.DATA, source, "history.parquet"), columns=columns + ["track_code"])
    official = official.loc[official.track_code.eq(3), columns]
    vintages, ledgers = {}, []

    def add_year(year):
        frame, base, _ = reference._historical(archive, release, evidence, year)
        roster = trial._targets(frame, cards)
        vintages[year] = frame, base, roster
        ledgers.append(trial._events(frame, base, roster, official))

    def panels(frame, v1_p, targets, book, coefficient):
        c7 = replay.apply_frozen_overlay(frame, v1_p, coefficient, anchor["share"], anchor["family"])
        options = trial._predict(book, targets, frame, c7, rules)
        return {"v1": v1_p, "c7": c7}, options

    for year in range(2009, 2024):
        add_year(year)
    dev = vintages[2023]
    base, options = panels(*dev, pd.concat(ledgers, ignore_index=True), frozen_coef)
    layout = v1.labels._fast_layout(dev[0])
    anchor_loss = v1.labels._scores(base["c7"], layout)
    development = {common.digest(rule): v1.labels._scores(_blend(options, rule), layout) for rule in variants}

    def score(rule):
        key = common.digest(rule)
        relative = [development[key][metric] / anchor_loss[metric] - 1 for metric in v1.METRICS]
        return max(relative), sum(relative), key

    chosen = [min((v for v in variants if (v["first"], v["second"]) == pair), key=score) for pair in pairs]
    keys = [common.digest(rule) for rule in chosen]
    selection = common.seal({"registration_sha": reg["registration_sha"], "rules": chosen,
                             "development": development, "anchor": anchor_loss}, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"{len(variants)} variants, {len(chosen)} frozen; existing cohorts reused", flush=True)
    for year in reference.HOLDOUT_YEARS:
        add_year(year)
    book = pd.concat(ledgers, ignore_index=True)
    old_coef = trial._older_coefficients(vintages, anchor)
    reports, later, earlier = {}, [], []

    def check(frame, base, options):
        return {key: trial._summary(frame, values, base) for key, values in options.items()}

    for year in (*reference.HOLDOUT_YEARS, *trial.OLDER):
        vintage = vintages[year]
        base, options = panels(*vintage, book, old_coef if year in trial.OLDER else frozen_coef)
        mixed = {key: _blend(options, rule) for key, rule in zip(keys, chosen, strict=True)}
        reports[str(year)] = check(vintage[0], base, mixed)
        (earlier if year in trial.OLDER else later).append((vintage[0], base, mixed))

    def pooled(items):
        return check(pd.concat([i[0] for i in items], ignore_index=True),
                     {key: np.concatenate([i[1][key] for i in items]) for key in ("v1", "c7")},
                     {key: np.concatenate([i[2][key] for i in items]) for key in keys})

    reports["recent_pooled"], reports["older_pooled"] = pooled(later), pooled(earlier)
    morning, base = trial.form._morning_inputs(folder, release, evidence, source)
    saved = v1._read(v1.inputs.MORNING / "manifest.json", "manifest_sha")
    fields = v1.inputs._read(v1.inputs.MORNING, saved["files"]["features.parquet"])
    fields = fields.loc[fields.track_code.eq(3) & fields.entry_status.eq("started"), v1.KEYS + list(trial.FIELDS)]
    labels, settlement = replay._outcomes(source, pins)
    morning = morning.merge(labels, on=v1.KEYS, validate="one_to_one")
    common.require(morning.training_eligible.all() and morning.race_id.nunique() == 6, "OBSTACLE_CONNECTION_BLEND_MORNING")
    base, options = panels(morning, base, trial._targets(morning, fields), book, frozen_coef)
    reports["morning"] = check(morning, base, {key: _blend(options, spec) for key, spec in zip(keys, chosen, strict=True)})
    return store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "morning_settlement_sha": settlement["manifest_sha"],
        "exploratory": True, "reports": reports,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        print(_run(cli.parse_args().output), flush=True)
