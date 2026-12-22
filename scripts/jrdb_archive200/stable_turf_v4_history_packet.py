"""Package a verified forward-predicted v3 history for later turf v4 training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_turf_three_year_production_training as v4

c, flat = v4.c, v4.flat


def build(source, output):
    source = source.resolve()
    store = ArtifactStore(output.resolve())
    pins = {}
    source_path = source / "report.json"
    upstream = flat.production._doc(source_path, "report_sha", pins)
    c.require(
        upstream["expected"] == upstream["matched"]
        and not upstream["missing"]
        and upstream["no_same_day_odds_predictors"] is True,
        "TURF_V4_HISTORY_PACKET_INCOMPLETE_SOURCE",
    )
    columns = [*v4.KEYS, *v4.LABELS, *v4.HEADS, *v4.study.CARD]
    tables = [
        pd.read_parquet(
            flat._checked_file(source / name, upstream["files"][name], pins),
            columns=columns,
        )
        for name in ("training-warmup.parquet", "all-targets.parquet")
    ]
    rows = flat._order(pd.concat(tables, ignore_index=True))
    c.require(
        not rows.duplicated(v4.KEYS).any()
        and rows.race_date.max() <= upstream["period"]["end"],
        "TURF_V4_HISTORY_PACKET_INVALID_ROWS",
    )
    rule = rows.race_date.str[:4] + np.where(
        rows.race_date.str[5:7].lt("07"), "-01-01", "-07-01"
    )
    table = store.write_parquet("history.parquet", rows.assign(prediction_anchor=rule))
    proof = store.write_bytes("evidence/input-report.json", source_path.read_bytes())
    return store.write_json(
        "manifest.json",
        c.seal(
            {
                "schema": "stable-turf-v4-forward-history-v1",
                "source": "JRDB",
                "foundation": v4.v3.policy()["id"],
                "covered_through": upstream["period"]["end"],
                "forward_predicted": True,
                "same_day_jra_odds_used": False,
                "table": {"path": table.name, "sha256": c.file_sha(table)},
                "upstream": [
                    {
                        "path": str(proof.relative_to(store.root)),
                        "sha256": c.file_sha(proof),
                    }
                ],
                "v3_training_report_sha": upstream["v3_model_sha"],
            },
            "history_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=v4.study.inputs.OUT)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    print(build(arguments.source, arguments.output), flush=True)
