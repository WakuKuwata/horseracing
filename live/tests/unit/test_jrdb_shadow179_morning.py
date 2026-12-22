import pandas as pd

from tests._jrdb_shadow179_synth import base_rows
from horseracing_training.jrdb_feature_cycle179.features import make_morning_freeze


def test_late_or_unrecorded_start_cannot_become_original():
    for start in [None, "2026-11-08T00:01:00Z"]:
        f = make_morning_freeze(
            base_rows(),
            pd.DataFrame(),
            day="2026-11-08",
            groups=["E1"],
            started_at=start,
            completed_at="2026-11-08T00:02:00Z",
        )
        assert not f.eligible
