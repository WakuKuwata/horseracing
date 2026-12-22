import numpy as np
import pandas as pd
import pytest
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_dirt_production_training as dirt


def test_blend_is_dirt_only_and_requires_the_complete_field(monkeypatch):
    rows = pd.DataFrame(
        {
            "race_date": ["2026-11-21"] * 4,
            "race_id": ["r"] * 4,
            "horse_id": ["c", "d", "a", "b"],
            "horse_number": [3, 4, 1, 2],
            "track_code": [2] * 4,
            "field_size": [4] * 4,
        }
    )
    control = np.array(
        [[0.4, 0.6, 0.8], [0.3, 0.5, 0.8], [0.2, 0.5, 0.8], [0.1, 0.4, 0.6]]
    )
    margin = control[::-1]

    def predict(model, order, spec):
        assert spec == "inputs"
        return order[dirt.flat.KEYS].assign(
            **dict(zip(dirt.flat.HEADS, model.T, strict=True))
        )

    monkeypatch.setattr(dirt.flat, "_predict", predict)
    models = {dirt.CONTROL: (control, "inputs"), dirt.MARGIN: (margin, "inputs")}
    result = dirt._predict_blend(rows, models, 2)
    assert result.horse_number.tolist() == [1, 2, 3, 4]
    np.testing.assert_array_equal(result[dirt.flat.HEADS], (control + margin) / 2)
    with pytest.raises(ValueError, match="FIELD_INCOMPLETE"):
        dirt._predict_blend(rows.iloc[1:], models, 2)
    with pytest.raises(ValueError, match="PREDICTION_CONTRACT"):
        dirt._predict_blend(rows.assign(track_code=1), models, 2)


def test_result_teacher_only_joins_learning_keys(tmp_path):
    store = ArtifactStore(tmp_path)
    records = pd.DataFrame(
        [("2024-01-06", "r", "a", 1), ("2026-01-05", "s", "a", 1)],
        columns=dirt.flat.KEYS,
    )
    tape = store.write_parquet(
        "teacher.parquet", records.assign(finish_time=[75.3, 83.0], abnormal_code=0)
    )
    teacher = {
        "source": "JRDB",
        "path": tape.name,
        "sha256": dirt.c.file_sha(tape),
        "fields": ["finish_time", "abnormal_code"],
    }
    packet = store.write_json(
        "inputs.json", dirt.c.seal({"flat_result_teacher": teacher}, "projection_sha")
    )
    learn = records.iloc[:1]
    joined = dirt._packet_teacher(packet, learn, {})
    assert joined[dirt.study.TEACHER[0]].tolist() == [75.3]
    with pytest.raises(ValueError, match="TEACHER_COVERAGE"):
        dirt._packet_teacher(packet, learn.assign(horse_id="missing"), {})
