"""Run the signed v16 publisher offline with alternate foundation probabilities."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_features as context
from . import stable_flat_base_improvement as trees
from . import stable_flat_direct_heads_blend as blend
from . import stable_flat_direct_heads_walkforward as direct
from . import stable_flat_walkforward_retrain as flat
from . import stable_recent_teacher_deploy as replay
from . import stable_turf_clock_profile_deploy as deployed

c, p = flat.c, flat.p
KEYS, HEADS = list(flat.KEYS), list(flat.HEADS)
publisher, serving = replay.publisher, replay.serving
OUT = flat.production.ROOT / "stable-flat-foundation-serving-replay-20261203-v2"
ANCHOR = "2026-07-01"
ARMS = ("small_leaves", "ordinal_cal_25")


def _experiments(pins):
    doc = flat.production._doc
    table = flat.production._table
    tuning = doc(trees.OUT / "report.json", "report_sha", pins)
    ordinal = doc(direct.OUT / "report.json", "report_sha", pins)
    selected = doc(blend.OUT / "report.json", "report_sha", pins)
    c.require(
        selected["direct_report_sha"] == ordinal["report_sha"]
        and selected["confirmed"] == ["ordinal_cal_25"]
        and tuning["same_day_odds_mutation_invariance"]
        and ordinal["same_day_jra_odds_in_input"] is False,
        "BASE_SERVING_REPLAY_STUDY_BINDING",
    )
    small_desc = tuning["fits"][ANCHOR]["small_leaves"]["files"]
    for name, sha in small_desc.items():
        flat._checked_file(trees.OUT / name, sha, pins)
    fits = next(fit for fit in ordinal["folds"] if fit["anchor"] == ANCHOR)
    for name in (
        "halfyear-pl.txt",
        "halfyear-pl.json",
        "ordinal-0.txt",
        "direct-inputs.json",
    ):
        path = f"{ANCHOR}/{name}"
        flat._checked_file(direct.OUT / path, fits["hashes"][path], pins)
    sm_path = trees.OUT / "models" / ANCHOR / "small_leaves"
    or_path = direct.OUT / ANCHOR

    def model(path):
        return lgb.Booster(model_file=str(path))

    models = {
        "small": (model(sm_path / "model.txt"), c.read(sm_path / "model-inputs.json")),
        "pl": (
            model(or_path / "halfyear-pl.txt"),
            c.read(or_path / "halfyear-pl.json"),
        ),
        "ordinal": (
            model(or_path / "ordinal-0.txt"),
            c.read(or_path / "direct-inputs.json"),
        ),
    }
    small = table(
        trees.OUT / "predictions/small_leaves-morning.parquet",
        tuning["prediction_sha"]["predictions/small_leaves-morning.parquet"],
        pins,
    )
    tape = table(direct.OUT / "predictions.parquet", ordinal["prediction_sha"], pins)
    tape = tape.loc[tape.group.eq("morning")]
    base = tape[[f"halfyear_pl_{name}" for name in HEADS]].to_numpy()
    extra = tape[[f"ordinal_cal_{name}" for name in HEADS]].to_numpy()
    expected = {
        "small_leaves": small,
        "ordinal_cal_25": tape[KEYS].assign(
            **dict(zip(HEADS, (0.75 * base + 0.25 * extra).T, strict=True))
        ),
    }
    return models, expected


def _clock_rows(rows, sizes, form, day):
    clock = flat.clock
    horizon = (day - timedelta(days=clock.LOOKBACK)).isoformat()
    ledger = clock._facts(form.loc[form.race_date.ge(horizon), [*KEYS, *clock.FIELDS]])
    graph = SimpleNamespace(
        sizes=sizes,
        starts=np.r_[0, sizes.cumsum()[:-1]],
        races=np.repeat(np.arange(len(sizes)), sizes),
    )
    projected = clock._features(graph, rows, ledger)[300][
        "clock_quality_conditional_on_rank"
    ]
    return context._field_context(rows).assign(
        **dict(zip(flat.CLOCK, projected.T, strict=True))
    )


def _replay_one(
    mode,
    sandbox,
    bundle,
    day,
    wanted,
    cutoff,
    now,
    active,
    parent,
    models,
    expect,
    *,
    mutate=False,
):
    original_history, original_predict = (
        publisher._history_with_form,
        publisher._predict,
    )
    available_form = None

    def history(*args, **kwargs):
        nonlocal available_form
        rows, evidence, previous, available_form = original_history(*args, **kwargs)
        return rows, evidence, previous, available_form

    def predict(rows, spec, model, sizes):
        if mode == "v16":
            return original_predict(rows, spec, model, sizes)
        c.require(available_form is not None, "BASE_SERVING_REPLAY_HISTORY_MISSING")
        inputs = _clock_rows(rows, sizes, available_form, day)
        if mode == "small_leaves":
            model, spec = models["small"]
            probabilities = flat._predict(model, inputs, spec)[HEADS].to_numpy(float)
        else:
            model, spec = models["pl"]
            pl = flat._predict(model, inputs, spec)[HEADS].to_numpy(float)
            ordinal, config = models["ordinal"]
            direct_p = direct._project(
                direct._raw([ordinal], design_matrix(inputs, config), "ordinal"),
                sizes,
                config["scales"]["ordinal"],
            )
            probabilities = 0.75 * pl + 0.25 * direct_p
        raw_targets = flat._join(rows[KEYS], expect[mode], HEADS)[HEADS].to_numpy(float)
        np.testing.assert_allclose(probabilities, raw_targets, atol=2e-12, rtol=0)
        return probabilities

    with (
        patch.object(publisher, "_history_with_form", side_effect=history),
        patch.object(publisher, "_predict", side_effect=predict),
    ):
        output, _ = replay._replay_day(
            "flat",
            sandbox,
            bundle,
            day,
            wanted,
            cutoff,
            now,
            active,
            parent,
            mutate=mutate,
        )
    for race_id in wanted.race_id.unique():
        deployed._verify_proof(sandbox, day, race_id, active, parent, cutoff)
    return output


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    active, controls = flat.production.load(pins)
    models, expected = _experiments(pins)
    source = flat.MORNING
    pins[str(source)] = c.file_sha(source)
    manifest = publisher.rank._manifest(source, "jrdb-morning-dataset-v1")
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        parent["release_sha"] == active["turf_connection_release_sha"],
        "BASE_SERVING_REPLAY_PARENT",
    )
    base = pd.concat([morning for _, morning in controls.values()])
    days = sorted(base.race_date.unique())
    originals = replay._morning_raw(manifest, days)
    for module in (trees, blend, direct, flat, replay, deployed, serving, publisher):
        source_file = Path(module.__file__).resolve()
        pins[str(source_file)] = c.file_sha(source_file)
    registered = c.seal(
        {
            "source_sha": pins,
            "arms": ARMS,
            "released_control": active,
            "historical_feature_cutoff": ANCHOR,
            "method": "Original publisher with local snapshots. Replace foundation predictions only. All frozen overlays, source cutoffs and rosters retained.",
            "same_day_jra_odds_prediction_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    vectors = {mode: [] for mode in ("v16", *ARMS)}
    with TemporaryDirectory(prefix="base-serving-replay-") as root:
        sandbox = Path(root).resolve()
        for stamp in days:
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            wanted = flat._order(base.loc[base.race_date.eq(stamp), KEYS])
            for mode in vectors:
                args = (
                    originals[stamp],
                    day,
                    wanted,
                    cutoff,
                    now,
                    active,
                    parent,
                    models,
                    expected,
                )
                result = _replay_one(mode, sandbox / mode, *args)
                vectors[mode].append(flat._join(wanted, result, HEADS))
                if stamp == days[0]:
                    mutated = _replay_one(
                        mode, sandbox / f"{mode}-odds-mutated", *args, mutate=True
                    )
                    pd.testing.assert_frame_equal(result, mutated, check_exact=True)
            print(stamp, len(wanted), flush=True)
    output_data = {
        mode: pd.concat(values, ignore_index=True) for mode, values in vectors.items()
    }
    summary = {}
    for side, (_, morning) in controls.items():
        panel = p.Panel(morning)
        incumbent = flat._join(panel.rows[KEYS], output_data["v16"], HEADS)[
            HEADS
        ].to_numpy(float)
        np.testing.assert_allclose(incumbent, panel.p, atol=2e-12, rtol=0)
        summary[side] = {}
        for mode in ARMS:
            candidate = flat._join(panel.rows[KEYS], output_data[mode], HEADS)[
                HEADS
            ].to_numpy(float)
            panel.check(candidate)
            events = flat.comparison._vector_scores(panel, candidate)
            summary[side][mode] = flat.comparison._summary(
                {"morning": (panel.base, events, panel.days)}, ["morning"]
            )
    for path, sha in pins.items():
        c.require(c.file_sha(Path(path)) == sha, "BASE_SERVING_REPLAY_PIN_CHANGED")
    hashes = {
        mode: c.file_sha(store.write_parquet(f"{mode}.parquet", frame))
        for mode, frame in output_data.items()
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "saved_morning": summary,
                "all_three_better_in_both_surfaces": [
                    arm
                    for arm in ARMS
                    if all(
                        result[arm]["all_three_improved"] for result in summary.values()
                    )
                ],
                "signed_v16_control_reproduced": True,
                "candidate_base_matched_to_frozen_study_prediction": True,
                "same_day_odds_mutation_invariant": True,
                "mode": "research; no writes under production release or serving paths",
                "vector_sha": hashes,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
