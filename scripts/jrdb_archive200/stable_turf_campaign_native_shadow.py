"""Replay exact production corrections with the frozen turf campaign probabilities."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_campaign_expanded_validation as expansion
from . import stable_turf_rival_serving_replay as native

campaign, flat, c = expansion.campaign, expansion.flat, expansion.c
KEYS, HEADS = campaign.KEYS, campaign.HEADS
OUT = campaign.OUT.with_name("stable-turf-campaign-native-shadow-20261204-v1")
V3 = campaign.history.locked.NATIVE
CHOICE = "frozen_campaign"


class FrozenFoundation:
    def __init__(self, tape):
        self.tape = tape
        self.original = flat._predict

    def __call__(self, model, rows, spec):
        if model is not self:
            return self.original(model, rows, spec)
        return flat._join(rows[KEYS], self.tape, HEADS)


def _native_proof(pins, active, original_days):
    read = flat.production._doc
    prior = read(V3 / "report.json", "report_sha", pins)
    c.require(
        prior["active_release_sha"] == active["release_sha"]
        and prior["active_model"] == active["model_version"]
        and prior["covered_days"] == original_days
        and prior["same_day_odds_mutation_replay"] is True
        and prior["dirt_unchanged_bitwise"] is True,
        "TURF_CAMPAIGN_NATIVE_V3_REFERENCE",
    )
    vectors = {
        v: flat.production._table(V3 / name, prior["prediction_sha"][name], pins)
        for v, name in (
            ("v16", "v16-control.parquet"),
            ("v3", "published-predictions.parquet"),
        )
    }
    return prior, vectors


def _expected(pins):
    proof, third, _, layers = expansion._locked(pins)
    frozen = flat.production._table(
        campaign.OUT / "morning-locked.parquet",
        proof["files"]["morning-locked.parquet"],
        pins,
    )
    metrics, reproduced = campaign._final_morning(pins, third, layers)
    pd.testing.assert_frame_equal(reproduced, frozen, check_exact=True)
    c.require(
        metrics == proof["reused_saved_morning_vs_adopted"],
        "TURF_CAMPAIGN_NATIVE_FROZEN_METRICS",
    )
    candidate = frozen[[*KEYS, *(f"candidate_{h}" for h in HEADS)]].rename(
        columns={f"candidate_{h}": h for h in HEADS}
    )
    return proof, candidate


def _summaries(controls, forecasts):
    report = {}
    for surface, (_, saved) in controls.items():
        panel = flat.p.Panel(saved)
        numbers = {
            key: flat._join(panel.rows[KEYS], frame, HEADS)[HEADS].to_numpy(float)
            for key, frame in forecasts.items()
        }
        np.testing.assert_allclose(numbers["v16"], panel.p, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(numbers["v16"], numbers["previous_replayed_v16"])
        if surface == "dirt":
            for values in numbers.values():
                np.testing.assert_array_equal(values, numbers["v16"])
        panel.check(numbers[CHOICE])
        report[surface] = {
            key: flat.comparison._summary(
                {
                    "saved": campaign.old.reference._observe(
                        panel, numbers[CHOICE], numbers[key]
                    )
                },
                ("saved",),
            )
            for key in ("v16", "v3")
        }
    return report


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(m).resolve()): c.file_sha(m)
        for m in (
            __file__,
            expansion.__file__,
            campaign.__file__,
            native.__file__,
            native.publisher.__file__,
            native.replay.__file__,
        )
    }
    reported, tape = _expected(pins)
    active, controls = flat.production.load(pins)
    all_fields = pd.concat([am for _, am in controls.values()], ignore_index=True)
    days = sorted(all_fields.race_date.unique())
    v3, old = _native_proof(pins, active, days)
    manifest = native.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    c.require(set(days) == set(manifest["days"]), "TURF_CAMPAIGN_NATIVE_SAVED_DAYS")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    now = datetime.now(UTC)
    parent = native.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        parent["release_sha"] == active["turf_connection_release_sha"],
        "TURF_CAMPAIGN_NATIVE_PARENT",
    )
    study = flat.production._doc(native.rival.OUT / "report.json", "report_sha", pins)
    source_receipts = study["saved_morning_source_receipts"]["turf"]
    originals = native.replay._morning_raw(manifest, days)
    registration = c.seal(
        {
            "sources": pins,
            "active_release": active,
            "fixed_candidate_sha": reported["report_sha"],
            "original_v3_native_sha": v3["report_sha"],
            "saved_morning_days": days,
            "method": "Only whole race turf foundation prediction was replaced. Existing native publisher, original odds-independent corrections, captured cards and official outcome remain unchanged.",
            "candidate_projection_supplied_from_signed_archival_morning": True,
            "same_day_jra_odds_in_predictors": False,
            "training_or_release_settings_modified": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    predictions = {name: [] for name in ("v16", CHOICE)}
    hashes = {}
    model = FrozenFoundation(tape)
    with TemporaryDirectory(prefix="turf-campaign-native-publisher-") as sandbox:
        with patch.object(flat, "_predict", side_effect=model):
            for stamp in days:
                day = date.fromisoformat(stamp)
                cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
                cut = flat._order(all_fields.loc[all_fields.race_date.eq(stamp), KEYS])
                rows = native._run_day(
                    day,
                    cutoff,
                    Path(sandbox).resolve(),
                    originals[stamp],
                    cut,
                    (now, active, parent),
                    {CHOICE: (model, {}, tape)},
                    source_receipts[stamp]["formal_sed"],
                )
                for version, values in rows.items():
                    predictions[version].append(values)
                print(stamp, cut.race_id.nunique(), "exact publisher races", flush=True)
    data = {k: pd.concat(v, ignore_index=True) for k, v in predictions.items()}
    results = _summaries(
        controls, {**data, "v3": old["v3"], "previous_replayed_v16": old["v16"]}
    )
    for version, frame in data.items():
        output = store.write_parquet(f"{version}.parquet", frame)
        hashes[output.name] = c.file_sha(output)
    c.require(
        all(c.file_sha(Path(p)) == h for p, h in pins.items()),
        "TURF_CAMPAIGN_NATIVE_PIN_CHANGED",
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "bounds": days,
                "results": results,
                "files": hashes,
                "dirt_unchanged_bitwise": True,
                "v16_native_control_reproduced_bitwise": True,
                "same_day_win_place_odds_mutation_invariance": True,
                "known_saved_days_reused": True,
                "actual_publisher_input_build_for_candidate": "verified captured odds-free vectors injected at foundation; no new feature adapter installed",
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
