"""Confirm fixed round-2 dirt objectives in the separate dated 2021 replay."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_exposure_2021 as analogue
from . import stable_goal_batch100_dirt_round2 as batch


c, flat, peer, replay = batch.c, batch.flat, batch.peer, batch.replay
KEYS, LABELS, HEADS, CONTROL = batch.KEYS, batch.LABELS, batch.HEADS, batch.CONTROL
OUT = batch.OUT.with_name("dirt-confirm-2021")


def _sources(store, screen):
    with TemporaryDirectory(prefix="round2-confirm-dirt-") as temp:
        info, context, _, roots = analogue._register(ArtifactStore(Path(temp)))
    _, learning, target, people, clocks, directions, graph, config, schema, pins = context
    archive = flat.production._doc(analogue.OUT / "report.json", "report_sha", pins)
    reference = {
        stage: flat.production._table(analogue.OUT / f"{stage}.parquet",
                                     archive["files"][f"{stage}.parquet"], pins)
        for stage in ("raw", "corrected")
    }
    chosen = screen["screen_pass"]
    plan = c.seal({
        "primary_rounds_report": screen["report_sha"], "chosen_before_2021_outcomes": chosen,
        "recipes": {arm: batch.TRIALS[arm] for arm in chosen},
        "reference": archive["report_sha"], "deployed_v24_recipe": info["v24_public_release_recipe_only"],
        "roster": info["frozen_official_roster"], "dates": ["2021-01-01", "2022-01-01"],
        "windows": info["windows"], "scope": "2021 was used for unrelated historic trials; no 2021 candidate results are used for selection of these round-2 training objectives.",
        "odds": "The official JRA target odds remain prediction-independent; only historical labels enter fitted objectives.",
        "code_sha": c.file_sha(__file__),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    learn, held = (analogue.frozen._project(frame, people, clocks, directions) for frame in (learning, target))
    cert = batch._label_source(pins)
    specialists = {}
    for period in plan["windows"]:
        anchor = period["anchor"]
        recorded = flat.production._doc(analogue.OUT / "fits" / anchor / "receipt.json", "fit_sha", pins)
        c.require(recorded["fit_sha"] == archive["fit_receipts"][anchor], "DIRT_OBJECTIVE_CONFIRM_FIXED_NOVICE")
        novices = {}
        for role in peer.parent.adopted.COMPONENTS:
            prefix = f"fits/{anchor}/{analogue.CANDIDATE}/{role}"
            path, contract = (
                flat._checked_file(analogue.OUT / f"{prefix}/{name}", recorded["weights"][f"{prefix}/{name}"], pins)
                for name in ("stage-1.txt", "model-inputs.json")
            )
            novices[role] = path, c.read(contract)
        models = (
            roots[anchor][analogue.frozen.CONTROL],
            roots[anchor][analogue.frozen.CANDIDATE],
            novices,
        )
        specialists[anchor] = tuple(analogue.latest_check.latest._models(layout) for layout in models)
    return plan, learn, held, graph, config, schema, pins, reference, specialists, cert


@threadpool_limits.wrap(limits=1)
def run(output, initial_path):
    store = ArtifactStore(output.resolve())
    initial = c.sealed(c.read(initial_path), "report_sha")
    if not initial["screen_pass"]:
        return None
    plan, learning, hold, graph, config, spec, pins, expected, arms_by_window, cert = _sources(store, initial)
    chosen = plan["chosen_before_2021_outcomes"]
    arms = (CONTROL, *chosen)
    pieces, fits, support = [], {}, {}
    for period in plan["windows"]:
        stamp = period["anchor"]
        learn, tune = analogue.frozen.parent.train._split(learning, "flat", period, config, learning.race_date.max())
        fitted = batch.FitInput(learn, tune, spec, cert, pins, date.fromisoformat(stamp))
        exact, direction, novice = arms_by_window[stamp]
        verify = {role: fitted.fit("exact_ordinary_aa", role) for role in exact}
        for role, (model, layout) in verify.items():
            stored, known = exact[role]
            c.require(model.model_to_string() == stored.model_to_string()
                      and layout["temperatures"] == known["temperatures"], "DIRT_OBJECTIVE_CONFIRM_STOCK_TREES_AA")
        support[stamp] = {"dirt_training_fields": int(fitted.dirt.sum()),
                          "certified_paid2": int(np.count_nonzero(fitted.paid_depth == 2)),
                          "certified_paid3": int(np.count_nonzero(fitted.paid_depth == 3))}
        models = {CONTROL: exact}
        target = analogue.fitting._rows_for_fold(hold, period)
        for arm in chosen:
            branch = {role: fitted.fit(arm, role) for role in exact}
            models[arm] = branch
            files = peer.parent._weights_files(
                store, stamp, arm, {role: ([tree], layout) for role, (tree, layout) in branch.items()}
            )
            fits[f"{arm}/{stamp}"] = files
            print("2021", stamp, arm, "two genuine component refits", flush=True)
        joined = replay._score(target, models, [direction, novice])
        pd.testing.assert_frame_equal(
            joined, replay._score(target.assign(**peer.parent.ODDS_PROBES), models, [direction, novice]), check_exact=True
        )
        pieces.append(joined)
    raw = flat._order(pd.concat(pieces, ignore_index=True))
    with patch.multiple(analogue.frozen, ARMS=arms, CONTROL=CONTROL):
        fixed = analogue.frozen._correct(raw, {"fixed_2021_gated_fields": sorted(raw.race_id.unique())}, graph)
    readouts, files = {}, {}
    keys = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    for stage, tape in (("raw", raw), ("corrected", fixed)):
        reference = expected[stage].rename(columns={
            f"{analogue.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS
        })
        pd.testing.assert_frame_equal(tape[keys], reference[keys], check_dtype=False, check_exact=True)
        readouts[stage] = analogue.fitting.measure(tape, reference=CONTROL, arms=arms)
        path = store.write_parquet(f"{stage}.parquet", tape)
        files[path.name] = c.file_sha(path)
    passed = [
        candidate for candidate in chosen
        if all(max(metrics["arms"][candidate]["delta"].values()) < 0 for metrics in readouts.values())
    ]
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "scheduled_from": initial["report_sha"],
        "confirmation_pass": passed, "actual_confirmation_fits": 2 * len(fits),
        "actual_a_a_refits": 2 * len(plan["windows"]), "races": raw.race_id.nunique(), "runners": len(raw),
        "fits": fits, "training_certification": support, "scores": readouts,
        "exact_current_raw_and_corrected": True, "odds_independence_compared": True,
        "files": files, "source_pins": pins, "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=batch.OUT / "report.json")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, args.screen), flush=True)
