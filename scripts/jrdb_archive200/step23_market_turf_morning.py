"""Replay the paired turf start/form fits through the signed v16 morning graph."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_replay as native
from . import step23_market_turf as study


@threadpool_limits.wrap(limits=1)
def run(output):
    c, flat = study.c, study.flat
    keys, heads = study.KEYS, study.HEADS
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, study.__file__, native.__file__, native.REPLAY.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    raw_report = read(store.root / "raw-report.json", "report_sha", pins)
    plan = read(store.root / "registration.json", "registration_sha", pins)
    c.require(raw_report["registration_sha"] == plan["registration_sha"], "STEP23_MORNING_REGISTRATION")
    name = "saved-morning-paired-predictions.parquet"
    rows = table(store.root / name, raw_report["files"][name], pins)
    signed, witness, _ = native._witnesses(pins)
    release, certificate = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = native.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        signed["active_graph"] == release["release_sha"]
        and release["turf_connection_release_sha"] == parent["release_sha"],
        "STEP23_MORNING_RELEASE_IDENTITY",
    )
    manifest = native.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    members = native.REPLAY._morning_raw(manifest, sorted(rows.race_date.unique()))
    frames, details = [], {}
    for stamp, block in rows.groupby("race_date", sort=True):
        result = flat._order(block)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        arm_data = result.rename(columns=lambda name: name.removeprefix("raw_"))
        raw, corrected, details[stamp] = native._day(
            arm_data, date.fromisoformat(stamp), cutoff, members[stamp], release, parent, now, arms=study.ARMS
        )
        for stage, vectors in (("raw", raw), ("corrected", corrected)):
            native._assert_witness(vectors[native.PUBLIC], flat._join(result[keys], witness[stage], heads))
            for arm in study.ARMS:
                aligned = flat._join(result[keys], vectors[arm], heads)
                if stage == "raw":
                    labels = {f"raw_{arm}_{head}": head for head in heads}
                    native._assert_witness(aligned, result[[*keys, *labels]].rename(columns=labels))
                else:
                    result = result.assign(**{f"corrected_{arm}_{head}": aligned[head] for head in heads})
        frames.append(result)
        print(stamp, int(result.race_id.nunique()), "morning v16 witness verified", flush=True)
    all_days = flat._order(pd.concat(frames, ignore_index=True))
    pd.testing.assert_frame_equal(all_days[keys], flat._order(rows)[keys], check_exact=True)
    output_name = "saved-morning-corrected-paired-predictions.parquet"
    return store.write_json(
        "saved-morning-corrected-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "raw_report_sha": raw_report["report_sha"],
                "signed_v16_release_sha": release["release_sha"],
                "signed_v16_activation_receipt_sha": certificate["receipt_sha"],
                "scores": {stage: study._score(all_days, stage) for stage in ("raw", "corrected")},
                "files": {output_name: c.file_sha(store.write_parquet(output_name, all_days))},
                "source_receipts": details,
                "source_pins": pins,
                "same_day_jra_odds_mutation_bitwise": True,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.OUT)
    print(run(parser.parse_args().output), flush=True)
