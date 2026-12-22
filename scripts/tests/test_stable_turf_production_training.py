from datetime import date

import pandas as pd
import pytest
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_turf_production_training as turf


@pytest.mark.parametrize("replace_runner", [False, True])
def test_turf_projection_joins_to_the_full_flat_training_population(
    tmp_path, monkeypatch, replace_runner
):
    store = ArtifactStore(tmp_path)
    rows = pd.DataFrame(
        [
            ("2016-01-05", "A", "horse-a", 1, 1),
            ("2025-06-01", "B", "horse-b", 1, 2),
            ("2026-12-20", "C", "horse-c", 1, 1),
        ],
        columns=[*turf.flat.KEYS, "track_code"],
    )
    projection = rows[turf.flat.KEYS].assign(past_rematch_margin=[0.2, 0.1, 0.0])
    if replace_runner:
        projection.loc[0, "horse_id"] = "different-horse"
    path = store.write_parquet("projection.parquet", projection)
    packet = store.write_json(
        "input-manifest.json",
        turf.c.seal(
            {
                "turf_projection": {
                    "path": path.name,
                    "sha256": turf.c.file_sha(path),
                    "source": "JRDB",
                    "history_lag_days": 7,
                    "columns": ["past_rematch_margin"],
                }
            },
            "projection_sha",
        ),
    )
    monkeypatch.setattr(
        turf.train,
        "_load_input_packet",
        lambda *_: ({"flat": rows}, {"flat": "2026-12-24"}),
    )
    rules = turf.train.period(date(2027, 1, 1), turf.train.policy())
    if replace_runner:
        with pytest.raises(ValueError, match="MISSING_EVALUATION_RUNNER"):
            turf._training_rows(packet, {}, ["past_rematch_margin"], {}, rules)
    else:
        learn, tune = turf._training_rows(
            packet, {}, ["past_rematch_margin"], {}, rules
        )
        assert learn.track_code.tolist() == [1, 2]
        assert learn.past_rematch_margin.tolist() == [0.2, 0.1]
        assert tune.past_rematch_margin.tolist() == [0.0]
