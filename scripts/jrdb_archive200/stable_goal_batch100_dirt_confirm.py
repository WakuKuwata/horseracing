"""Confirm qualifying dirt candidates on a separate fixed 2021 v24 analogue."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_exposure_2021 as analogue
from . import stable_goal_batch100_dirt as batch


c, flat, peer, replay = batch.c, batch.flat, batch.peer, batch.replay
KEYS, LABELS, HEADS, CONTROL = replay.KEYS, replay.LABELS, replay.HEADS, replay.CONTROL
OUT = batch.OUT.with_name("dirt-confirm-2021")


def _features(train, held, features, pins):
    cols = [*KEYS, *batch.CARD_COLUMNS]
    in_scope = pd.concat([train.loc[train.track_code.eq(2), cols], held[cols]], ignore_index=True)
    checks = in_scope.groupby(KEYS)[list(batch.CARD_COLUMNS)].nunique(dropna=False)
    c.require(checks.le(1).all().all(), "DIRT_BATCH100_CONFIRM_FEATURE_INPUT_IDENTITY")
    in_scope = flat._order(in_scope.drop_duplicates(KEYS))
    available = batch._card(in_scope)
    not_card = set(features) - set(available)
    if not_card:
        folder = flat.refinement.RELEASE
        release = flat.production._doc(folder / "manifest.json", "release_sha", pins)
        path = flat._checked_file(folder / "form.parquet", release["files"]["form.parquet"], pins)
        cap = (date.fromisoformat(held.race_date.max()) - timedelta(days=batch.ability.LAG)).isoformat()
        historic = pd.read_parquet(
            path, columns=[*KEYS, "track_code", "finish_order", "first_3f", "last_3f",
                           "corner_1", "corner_2", "corner_4"], filters=[("race_date", "<=", cap)]
        )
        c.require(not historic.duplicated(["race_date", "horse_id"]).any(),
                  "DIRT_BATCH100_CONFIRM_FORM_IDENTITY")
        available = flat._join(
            available, batch._form_project(in_scope, batch._form_book(historic)), sorted(not_card)
        )
    available = available[[*KEYS, *features]]
    return flat._order(train.merge(available, on=KEYS, how="left", validate="one_to_one")), flat._join(
        held, available, features
    )


def _sources(store, screen):
    with TemporaryDirectory(prefix="dirt-batch100-confirm-") as temp:
        plan, ctx, _, roots = analogue._register(ArtifactStore(Path(temp)))
    _, training, target, people, clocks, directions, graph, config, base_spec, pins = ctx
    report = flat.production._doc(analogue.OUT / "report.json", "report_sha", pins)
    reference = {
        stage: flat.production._table(analogue.OUT / f"{stage}.parquet", report["files"][f"{stage}.parquet"], pins)
        for stage in ("raw", "corrected")
    }
    release = plan["v24_public_release_recipe_only"]
    scored = list(screen["screen_pass"])
    c.require(scored and release == replay.prior.V24_RELEASE, "DIRT_BATCH100_CONFIRM_REFERENCE")
    recipe = c.seal({
        "screen": screen["report_sha"], "fixed_candidates": scored, "historical_reference": report["report_sha"],
        "deployed_v24_recipe": release, "heldout": ["2021-01-01", "2022-01-01"],
        "heldout_scope": plan["frozen_official_roster"], "windows": plan["windows"],
        "frozen_candidate_features": {arm: batch.HYPOTHESES[arm] for arm in scored},
        "selection_calendar": "2025-11-02 through 2026-11-01. 2021 dates did not enter this candidate ranking.",
        "limitations": "2021 was used by unrelated hypotheses. Only unchanged features selected in the late period enter this earlier chronological replay. Historical reconstruction cannot replace native deployment parity.",
        "same_day_jra_inputs": False,
        "qualifying_rule": "All losses lower in both raw and corrected compared with the signed historical v24 analogue.",
    }, "registration_sha")
    store.write_json("registration.json", recipe)
    projected_train, projected_hold = (
        analogue.frozen._project(frame, people, clocks, directions) for frame in (training, target)
    )
    chosen_features = [f for arm in scored for f in batch.HYPOTHESES[arm]["features"]]
    learning, hold = _features(projected_train, projected_hold, chosen_features, pins)
    experts = {}
    for period in plan["windows"]:
        anchor = period["anchor"]
        receipt = flat.production._doc(analogue.OUT / "fits" / anchor / "receipt.json", "fit_sha", pins)
        c.require(receipt["fit_sha"] == report["fit_receipts"][anchor], "DIRT_BATCH100_CONFIRM_EXPOSURE_SOURCE")
        exposure = {}
        for role in peer.parent.adopted.COMPONENTS:
            path = f"fits/{anchor}/{analogue.CANDIDATE}/{role}"
            weights = flat._checked_file(
                analogue.OUT / f"{path}/stage-1.txt", receipt["weights"][f"{path}/stage-1.txt"], pins
            )
            data = flat._checked_file(
                analogue.OUT / f"{path}/model-inputs.json", receipt["weights"][f"{path}/model-inputs.json"], pins
            )
            exposure[role] = weights, c.read(data)
        experts[anchor] = (
            analogue.latest_check.latest._models(roots[anchor][analogue.frozen.CONTROL]),
            analogue.latest_check.latest._models(roots[anchor][analogue.frozen.CANDIDATE]),
            analogue.latest_check.latest._models(exposure),
        )
    return recipe, learning, hold, graph, config, base_spec, pins, reference, experts


@threadpool_limits.wrap(limits=1)
def run(output, screen_path):
    store = ArtifactStore(output.resolve())
    screen = c.sealed(c.read(screen_path), "report_sha")
    if not screen["screen_pass"]:
        return None
    plan, train, held, graph, config, schema, pins, reference, experts = _sources(store, screen)
    raw_blocks, fits = [], {}
    chosen = plan["fixed_candidates"]
    arms = (CONTROL, *chosen)
    for period in plan["windows"]:
        anchor = period["anchor"]
        fit, tune = analogue.frozen.parent.train._split(train, "flat", period, config, train.race_date.max())
        before, turn, exposure = experts[anchor]
        models = {CONTROL: before}
        for arm in chosen:
            numeric = [*schema["numeric"], *batch.HYPOTHESES[arm]["features"]]
            models[arm] = peer._fit_components(fit, tune, {**schema, "numeric": numeric}, date.fromisoformat(anchor), pins)
            fits[f"{arm}/{anchor}"] = peer.parent._weights_files(
                store, anchor, arm, {role: ([learner], spec) for role, (learner, spec) in models[arm].items()}
            )
        rows = analogue.fitting._rows_for_fold(held, period)
        paired = replay._score(rows, models, [turn, exposure])
        pd.testing.assert_frame_equal(
            paired, replay._score(rows.assign(**peer.parent.ODDS_PROBES), models, [turn, exposure]), check_exact=True
        )
        raw_blocks.append(paired)
        print(anchor, len(chosen) * 2, "actual fixed-recipe 2021 component refits", flush=True)
    raw = flat._order(pd.concat(raw_blocks, ignore_index=True))
    with patch.multiple(analogue.frozen, ARMS=arms, CONTROL=CONTROL):
        fixed = analogue.frozen._correct(raw, {"fixed_2021_gated_fields": sorted(raw.race_id.unique())}, graph)
    docs, paths = {}, {}
    for stage, frame in (("raw", raw), ("corrected", fixed)):
        expected = reference[stage].rename(columns={
            f"{analogue.CANDIDATE}_{name}": f"{CONTROL}_{name}" for name in HEADS
        })
        fields = [*KEYS, *LABELS, *(f"{CONTROL}_{name}" for name in HEADS)]
        pd.testing.assert_frame_equal(frame[fields], expected[fields], check_dtype=False, check_exact=True)
        docs[stage] = analogue.fitting.measure(frame, reference=CONTROL, arms=arms)
        p = store.write_parquet(f"{stage}.parquet", frame)
        paths[p.name] = c.file_sha(p)
    passing = [
        arm for arm in chosen
        if all(max(result["arms"][arm]["delta"].values()) < 0 for result in docs.values())
    ]
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "screen_sha": screen["report_sha"],
        "fits": fits, "score": docs, "historical_confirmation_pass": passing,
        "before_and_after_current_v24_analogue_exact": True, "odds_probes_invariant": True,
        "files": paths, "source_pins": pins, "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--screen", type=Path, default=batch.OUT / "report.json")
    a = cli.parse_args()
    print(run(a.output, a.screen), flush=True)
