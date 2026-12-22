"""Replay the fixed 75/25 turf foundation through the genuine v16 publisher."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_rival_meta_search as meta
from . import stable_turf_rival_serving_replay as prior

c, flat, p = prior.c, prior.flat, prior.p
KEYS, HEADS = prior.KEYS, prior.HEADS
NAME = "plain_25"
OUT = flat.production.ROOT / "stable-turf-rival-blend-serving-replay-20261203-v1"


def _load_evidence(pins, active):
    doc, table = flat.production._doc, flat.production._table
    report = doc(meta.OUT / "report.json", "report_sha", pins)
    registration = doc(meta.OUT / "registration.json", "registration_sha", pins)
    selection = doc(meta.OUT / "selection.json", "selection_sha", pins)
    prior_report = doc(prior.OUT / "report.json", "report_sha", pins)
    prior_registration = doc(prior.OUT / "registration.json", "registration_sha", pins)
    c.require(
        registration["registration_sha"]
        == selection["registration_sha"]
        == report["registration_sha"]
        and selection["selection_sha"] == report["selection_sha"]
        and NAME in report["confirmed"]
        and registration["fixed"][NAME] == [0.25, 0, 0]
        and registration["streams"][:2] == list(prior.ARMS)
        and registration["same_day_jra_odds_in_input"] is False
        and registration["serving_reference"] == active
        and prior_registration["active_control"] == active
        and prior_registration["registration_sha"] == prior_report["registration_sha"]
        and prior_report["dirt_unchanged_bitwise"]
        and prior_report["signed_v16_control_reproduced"]
        and prior_report["same_day_odds_mutation_invariant"],
        "TURF_BLEND_REPLAY_SIGNED_LINEAGE",
    )
    components, frozen = prior._load_candidates(pins)
    c.require(
        prior_registration["study_report_sha"]
        == registration["study_sha"]
        == frozen["report_sha"],
        "TURF_BLEND_REPLAY_COMPONENT_STUDY",
    )
    tape = table(meta.OUT / "components.parquet", report["source_prediction_sha"], pins)
    saved = tape.loc[tape.period.eq("morning")].reset_index(drop=True)
    cube = np.stack(
        [saved[meta._prefix(arm)].to_numpy(float) for arm in registration["streams"]],
        axis=2,
    )
    for arm, (_, _, expected) in components.items():
        np.testing.assert_array_equal(
            flat._join(saved[KEYS], expected, HEADS)[HEADS].to_numpy(float),
            saved[meta._prefix(arm)].to_numpy(float),
        )
    expected_mix = meta._apply(None, cube, "pooled", [registration["fixed"][NAME]])
    earlier = {
        arm: table(prior.OUT / f"{arm}.parquet", prior_report["vector_sha"][arm], pins)
        for arm in ("v16", meta.MAIN, meta.PLAIN)
    }
    return report, prior_report, components, saved, expected_mix, earlier


class BlendForecast:
    def __init__(self, components, signed):
        self.components = components
        self.signed = signed
        self.original = flat._predict
        self.max_component_error = 0.0

    def __call__(self, model, rows, spec):
        if model is not self:
            return self.original(model, rows, spec)
        values = []
        for arm, (estimator, contract, _) in self.components.items():
            result = self.original(estimator, rows, contract)[HEADS].to_numpy(float)
            columns = meta._prefix(arm)
            expected = flat._join(rows[KEYS], self.signed, columns)[columns].to_numpy(
                float
            )
            np.testing.assert_allclose(result, expected, atol=2e-12, rtol=0)
            self.max_component_error = max(
                self.max_component_error, float(np.abs(result - expected).max())
            )
            values.append(result)
        main, plain = values
        return rows[KEYS].assign(
            **dict(zip(HEADS, (main + 0.25 * (plain - main)).T, strict=True))
        )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(path): c.file_sha(path)
        for path in (
            Path(__file__).resolve(),
            *(
                Path(module.__file__).resolve()
                for module in (
                    prior,
                    meta,
                    prior.publisher,
                    prior.serving,
                    prior.replay,
                    prior.stack.deployed,
                )
            ),
        )
    }
    active, controls = flat.production.load(pins)
    evidence, previous, components, signed, expected, earlier = _load_evidence(
        pins, active
    )
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    manifest = prior.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    now = datetime.now(UTC)
    parent = prior.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        parent["release_sha"] == active["turf_connection_release_sha"],
        "TURF_BLEND_REPLAY_ACTIVE_PARENT",
    )
    all_fields = pd.concat([morning for _, morning in controls.values()])
    days = sorted(all_fields.race_date.unique())
    originals = prior.replay._morning_raw(manifest, days)
    sealed = c.seal(
        {
            "input_sha": pins,
            "active_control": active,
            "mixture_study_sha": evidence["report_sha"],
            "previous_native_replay_sha": previous["report_sha"],
            "method": "Native v16 publisher with only turf foundation probability replacement in temporary directories.",
            "arm": NAME,
            "weights": {meta.MAIN: 0.75, meta.PLAIN: 0.25},
            "saved_morning_days": days,
            "same_day_jra_odds_prediction_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", sealed)
    model = BlendForecast(components, signed)
    expected_frame = signed[KEYS].assign(**dict(zip(HEADS, expected.T, strict=True)))
    candidates = {NAME: (model, {}, expected_frame)}
    buckets = {name: [] for name in ("v16", NAME)}
    rival_report = c.sealed(c.read(prior.rival.OUT / "report.json"), "report_sha")
    receipts = rival_report["saved_morning_source_receipts"]["turf"]
    with TemporaryDirectory(prefix="turf-rival-mixture-serving-") as scratch:
        sandbox = Path(scratch).resolve()
        with patch.object(flat, "_predict", side_effect=model):
            for stamp in days:
                day = date.fromisoformat(stamp)
                cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
                wanted = flat._order(
                    all_fields.loc[all_fields.race_date.eq(stamp), KEYS]
                )
                outputs = prior._run_day(
                    day,
                    cutoff,
                    sandbox,
                    originals[stamp],
                    wanted,
                    (now, active, parent),
                    candidates,
                    receipts[stamp]["formal_sed"],
                )
                for choice, values in outputs.items():
                    buckets[choice].append(values)
                print(stamp, wanted.race_id.nunique(), flush=True)
    combined = {
        name: pd.concat(parts, ignore_index=True) for name, parts in buckets.items()
    }
    scores = {}
    for side, (_, morning) in controls.items():
        panel = p.Panel(morning)
        keys = panel.rows[KEYS]

        def align(tape):
            return flat._join(keys, tape, HEADS)[HEADS].to_numpy(float)

        initial = align(combined["v16"])
        np.testing.assert_array_equal(initial, align(earlier["v16"]))
        np.testing.assert_allclose(initial, panel.p, atol=2e-12, rtol=0)
        changed = align(combined[NAME])
        panel.check(changed)
        if side == "dirt":
            np.testing.assert_array_equal(changed, initial)
        changed_events = flat.comparison._vector_scores(panel, changed)
        scores[side] = {
            "vs_" + ref: flat.comparison._summary(
                {
                    "morning": (
                        flat.comparison._vector_scores(panel, align(tape)),
                        changed_events,
                        panel.days,
                    )
                },
                ["morning"],
            )
            for ref, tape in earlier.items()
        }
    for name, sha in pins.items():
        c.require(c.file_sha(Path(name)) == sha, "TURF_BLEND_REPLAY_PIN_CHANGED")
    files = {
        name: c.file_sha(store.write_parquet(f"{name}.parquet", frame))
        for name, frame in combined.items()
    }
    report = c.seal(
        {
            "registration_sha": sealed["registration_sha"],
            "saved_morning": scores,
            "dirt_unchanged_bitwise": True,
            "signed_v16_control_reproduced": True,
            "max_raw_component_delta": model.max_component_error,
            "same_day_odds_mutation_invariant": True,
            "vector_sha": files,
            "mode": "offline; no serving activation or writes",
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
