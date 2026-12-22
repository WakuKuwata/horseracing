"""Replay the fixed connection blend under delayed JRDB history availability."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_obstacle_connection_blends as blend
from . import stable_obstacle_connection_residuals as trial
from .stable_v7_residual_morning_parity import _morning_raw

v1, replay, common, reference = trial.v1, trial.replay, trial.common, trial.reference
CASE = "dd265b0b"
LAGS = (0, 7, 14, 28)


def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = reference._paths(pins)
    _, anchor, coefficient = replay._recipe(pins)
    v1._verified_release(v1.ROOT, release)
    parents = reference.ROOT / "stable-obstacle-connection-blends-20261202-v1"
    selection = reference._read_input(parents / "selection.json", "selection_sha", pins)
    report = reference._read_input(parents / "report.json", "report_sha", pins)
    common.require(selection["selection_sha"] == report["selection_sha"], "OBSTACLE_CONNECTION_STRESS_SELECTION")
    (rule,) = (r for r in selection["rules"] if common.digest(r).startswith(CASE))
    key = common.digest(rule)
    initial = reference.ROOT / "stable-obstacle-connection-residuals-20261202-v1"
    children = reference._read_input(initial / "selection.json", "selection_sha", pins)
    used = {common.digest(r): r for r in children["rules"] if common.digest(r) in (rule["first"], rule["second"])}
    common.require(len(used) == 2, "OBSTACLE_CONNECTION_STRESS_CHILDREN")

    archive, _ = v1._dataset_rows(reference.DATA, dataset)
    cards = trial.cards_source._historical_cards(dataset)
    history = pd.read_parquet(v1._manifest_file(reference.DATA, dataset, "history.parquet"))
    official = history.loc[history.track_code.eq(3), v1.KEYS + ["jockey_id", "trainer_id"]]
    ledgers = []
    for year in range(2009, 2027):
        frame, baseline, _ = reference._historical(archive, release, evidence, year)
        ledgers.append(trial._events(frame, baseline, trial._targets(frame, cards), official))
    book = pd.concat(ledgers, ignore_index=True)
    original, saved_v1 = trial.form._morning_inputs(folder, release, evidence, dataset)
    manifest_ref = dataset["original_morning_manifest"]
    manifest_path = replay._hashed(Path(manifest_ref["path"]), manifest_ref["sha256"], pins)
    manifest = publisher.rank._manifest(manifest_path, "jrdb-morning-dataset-v1")
    days = sorted(original.race_date.unique())
    members = _morning_raw(manifest, days)
    projections, connection_counts, dropped = {lag: [] for lag in LAGS}, {lag: [] for lag in LAGS}, {lag: [] for lag in LAGS}
    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        shown = publisher.morning.build_features(day, members[stamp], cutoff)
        rows = shown.loc[shown.track_code.eq(3) & shown.entry_status.eq("started")].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
        actual, receipts = v1.inputs.production_history(
            v1.ROOT, day, cutoff, history, archive_ready_at=datetime.fromisoformat(dataset["archive_ready_at"]))
        common.require(receipts == dataset["morning_form"][stamp]["formal_sed"], "OBSTACLE_CONNECTION_STRESS_RECEIPT")
        for lag in LAGS:
            latest = (day - timedelta(days=v1.inputs.LAG_DAYS + lag)).isoformat()
            available = actual.loc[actual.race_date.le(latest)]
            projected = v1.inputs.project(rows, available)
            targets = trial._targets(projected, rows[v1.KEYS + list(trial.FIELDS)])
            ledger = book.loc[book.race_date.le(latest)]
            effects = trial.Book(ledger, targets)
            projections[lag].append(projected)
            connection_counts[lag].append({k: r["strength"] * trial._adjustments(effects, r["half_life_days"], r["prior_count"])[r["family"]]
                                           for k, r in used.items()})
            dropped[lag].append(len(actual) - len(available))

    panels = {lag: pd.concat(data, ignore_index=True) for lag, data in projections.items()}
    pd.testing.assert_frame_equal(panels[0], original, check_exact=True)
    model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    promises = {}
    for lag, frame in panels.items():
        base = v1._probabilities(model, frame, spec)
        if lag == 0:
            np.testing.assert_array_equal(base, saved_v1)
        c7 = replay.apply_frozen_overlay(frame, base, coefficient, anchor["share"], anchor["family"])
        sizes = v1.ranking.race.sizes_from_ids(frame.race_id.to_numpy())
        starts = np.r_[0, sizes.cumsum()[:-1]]
        geometry = SimpleNamespace(p=c7, starts=starts,
                                   mass=np.diff(np.column_stack([np.zeros(len(c7)), c7, np.ones(len(c7))]), axis=1),
                                   rows_by_size={n: starts[sizes == n, None] + np.arange(n) for n in np.unique(sizes)})
        predicts = {k: replay.probe.Panel._balanced(geometry, np.concatenate([part[k] for part in connection_counts[lag]]))
                    for k in used}
        p = blend._blend(predicts, rule)
        replay.probe.Panel.check(geometry, p)
        promises[lag] = p, {"v1": base, "c7": c7}

    actual, settlement = replay._outcomes(dataset, pins)
    output_rows = {}
    expected = report["reports"]["morning"][key]["metrics"]
    for lag, (values, controls) in promises.items():
        target = panels[lag].merge(actual, on=v1.KEYS, validate="one_to_one")
        common.require(target.training_eligible.all() and len(target) == 65 and target.race_id.nunique() == 6,
                       "OBSTACLE_CONNECTION_STRESS_OFFICIAL")
        outcome = trial._summary(target, values, controls)
        if lag == 0:
            for base, metrics in expected.items():
                for metric, value in metrics.items():
                    np.testing.assert_allclose(outcome["metrics"][base][metric], value, atol=1e-12, rtol=0)
        output_rows[str(lag)] = {
            "history_rows_withheld_over_days": sum(dropped[lag]),
            "changed_jump_starts": int(panels[lag].jump_starts.ne(original.jump_starts).sum()),
            "outcome": outcome,
        }
    store = ArtifactStore(output.resolve())
    return store.write_json("report.json", common.seal({
        "original_mornings": days, "reference": report["report_sha"], "rule_id": key, "rule": rule,
        "current_odds_used": False, "additional_lag_days": output_rows, "source_pins": pins,
        "settlement_sha": settlement["manifest_sha"], "scenario": "Same six observed races, never new prospective evidence.",
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        print(run(cli.parse_args().output), flush=True)
