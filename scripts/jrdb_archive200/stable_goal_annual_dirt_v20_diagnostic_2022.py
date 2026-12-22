"""Read existing 2022 raw and corrected v19/v20 tapes without fitting models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_annual_dirt_v20_soft_surface_2022 as v20

c, flat, protocol, fitting = v20.c, v20.flat, v20.protocol, v20.fitting
KEYS, LABELS, HEADS = v20.KEYS, v20.LABELS, v20.HEADS
V19 = v20.v19_before.CANDIDATE
V20 = v20.CONTROL
OUT = v20.OUT.with_name("stable-goal-annual-dirt-v20-diagnostic-2022-20261205-v1")
PINNED_V19 = "bd3a9edc48481ae73c037d5e19ba70c68f199802381a70265915336a6f29a405"
PINNED_V20 = "981381e631d7cabc410e4f15d7822df81bc0f268850a1620ebfae441d73a066b"


def _register(store):
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read = flat.production._doc
    old19 = read(v20.v19_before.OUT / "report.json", "report_sha", pins)
    reg19 = read(v20.v19_before.OUT / "registration.json", "registration_sha", pins)
    old20 = read(v20.OUT / "report.json", "report_sha", pins)
    reg20 = read(v20.OUT / "registration.json", "registration_sha", pins)
    c.require(
        (old19["report_sha"], old20["report_sha"]) == (PINNED_V19, PINNED_V20)
        and old19["registration_sha"] == reg19["registration_sha"]
        and old20["registration_sha"] == reg20["registration_sha"]
        and reg20["signed_2022_v19_witness"] == PINNED_V19
        and old20["witness_v19_all_correction_stages_bitwise"]
        and sorted(reg19["confirmation_races"]) == sorted(reg20["frozen_2022_fields"])
        and not old19["saved_morning_used"]
        and not old20["saved_morning_used"],
        "DIRT_V20_2022_DIAGNOSTIC_MATCHED_WITNESSES",
    )
    sources = {
        stage: {
            "v19": {
                "path": str(v20.v19_before.OUT / f"{stage}.parquet"),
                "sha": old19["tapes"][f"{stage}.parquet"],
            },
            "v20": {
                "path": str(v20.OUT / f"{stage}.parquet"),
                "sha": old20["files"][f"{stage}.parquet"],
            },
        }
        for stage in ("raw", "corrected")
    }
    register = c.seal(
        {
            "comparison": "Existing v19 peer/no-ID vs existing v20 peer/no-ID plus prior 365-day dirt rider/trainer reference residuals. Both use original equal training-surface weights.",
            "fixed_period": [v20.START, v20.STOP],
            "same_paired_graph": reg20["signed_2022_graph"],
            "comparison_scope": "Supplemental diagnostic only; do not use these 2022 results to replace or revise the frozen 2023 v20 adoption test. No new fits and no changes to an adopted model.",
            "corrected_vintage": "v13, dirt unchanged through v16",
            "official_fields": reg20["frozen_2022_fields"],
            "source_reports": {
                "v19": PINNED_V19,
                "v20": PINNED_V20,
                "separate_2023_v20_gate": v20.V20_SHA,
            },
            "files": sources,
            "same_day_jra_odds_predictors": False,
            "saved_morning_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", register)
    return register, pins


def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    reg, pins = _register(store)
    if register_only:
        return store.root / "registration.json"
    reports = {}
    for stage, files in reg["files"].items():
        previous, current = (
            flat.production._table(Path(ref["path"]), ref["sha"], pins)
            for ref in (files["v19"], files["v20"])
        )
        pd.testing.assert_frame_equal(
            previous[[*KEYS, *LABELS]],
            current[[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
        c.require(
            sorted(current.race_id.unique()) == reg["official_fields"]
            and current.place_training_eligible.all(),
            "DIRT_V20_2022_DIAGNOSTIC_OFFICIAL_FIELDS",
        )
        prefix = "v13_" if stage == "corrected" else ""
        cols = {f"{prefix}{V19}_{head}": f"{V19}_{head}" for head in HEADS}
        rows = previous[[*KEYS, *LABELS, *cols]].rename(columns=cols)
        rows = rows.assign(
            **{
                f"{V20}_{head}": current[f"{V20}_{head}"].to_numpy(float)
                for head in HEADS
            }
        )
        reports[stage] = fitting.measure(rows, reference=V19, arms=(V19, V20))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "diagnostic_only": True,
                "v20_qualification_stays_at_2023_sha": v20.V20_SHA,
                "scores": reports,
                "actual_model_fits": 0,
                "saved_morning_used": False,
                "production_changed": False,
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
