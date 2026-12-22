import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts import jrdb_10am_purchase_live as live
from scripts import jrdb_pedigree_41_inference as ped41
from scripts import jrdb_pedigree_161_inference as ped161


def test_native_dates_flow_through_both_adjustments():
    day = dt.date(2026, 11, 28)
    frame = pd.DataFrame({"race_id": ["a", "a"], "horse_id": ["h1", "h2"],
                          "race_date": pd.to_datetime([day, day]), "p_raw": [.4, .5]})
    candidate = frame[ped41.KEYS].copy()
    candidate["race_date"] = day.isoformat()
    first = candidate.assign(candidate_sire_turf_long=[1., -1.])
    second = candidate.assign(safe_161_contrast=[-.5, .5])
    stage = {"fold": {"status": "OK", "year": 2026, "mean": 0., "scale": 1., "coefficient": .1}}
    one, audit1 = live.apply_pedigree_with_dates(ped41, frame, first, stage, day)
    two, audit2 = live.apply_pedigree_with_dates(ped161, one, second, stage, day)
    assert audit1["status"] == audit2["status"] == "PROCESSED"
    assert two.race_date.dtype == frame.race_date.dtype
    assert two.race_date.equals(frame.race_date)
    assert not np.allclose(frame.p_raw, two.p_raw)
    assert two.p_raw.sum() == pytest.approx(frame.p_raw.sum())


@pytest.mark.parametrize("date", ["2026-11-27", None, "invalid"])
def test_rejects_invalid_or_different_dates(date):
    day = dt.date(2026, 11, 28)
    frame = pd.DataFrame({"race_date": pd.to_datetime([day, day])})
    candidate = pd.DataFrame({"race_date": [day.isoformat(), date]})
    with pytest.raises((ValueError, live.C.AutomationNotReady)):
        live.apply_pedigree_with_dates(ped41, frame, candidate, {}, day)
