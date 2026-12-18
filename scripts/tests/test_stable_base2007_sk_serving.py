import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_loop_probe197 import common as C
from scripts.stable_base2007 import candidates, sk_serving as sk


def test_k_rows_equal_the_training_table_on_a_stored_day():
    day = dt.date(2013, 6, 1)
    (_, path), = list(C.raw_days("KYI", start=day, end=day))
    made = sk.k_rows(path.read_bytes(), day)
    table = pd.read_parquet(candidates.JRDB197["K"][0])
    base = C.load_base([*sk.KEYS, "race_date"])
    keys = base.loc[base.race_date.eq(day.isoformat()), sk.KEYS].reset_index(drop=True)
    want = keys.merge(table, on=sk.KEYS, how="left")
    got = keys.merge(made, on=sk.KEYS, how="left")
    for name in sk.K_FEATURES:
        assert np.array_equal(got[name].to_numpy(), want[name].to_numpy(), equal_nan=True), name
    assert "jrdb197_k_log_odds_over_kijun" not in made


def test_sed_rows_keep_flat_started_runs_only():
    day = dt.date(2015, 1, 4)
    (_, path), = list(C.raw_days("SED", start=day, end=day))
    rows = sk.sed_rows(path.read_bytes(), day)
    base = C.load_base([*sk.KEYS, "race_date"])
    want = base.loc[base.race_date.eq(day.isoformat())]
    assert set(zip(rows.race_id, rows.horse_id)) == set(zip(want.race_id, want.horse_id))


def test_s_rows_take_one_day_and_never_a_card_as_history():
    cards = pd.DataFrame({"race_id": ["a", "b"], "horse_id": ["x", "y"], "race_date": ["2026-12-06", "2026-12-12"]})
    with pytest.raises(sk.SKError):
        sk.s_rows(cards, pd.DataFrame(columns=["race_id", "horse_id", "race_date"]))
    one = cards.iloc[:1]
    history = pd.DataFrame({"race_id": ["a"], "horse_id": ["x"], "race_date": ["2026-11-01"]})
    with pytest.raises(sk.SKError):
        sk.s_rows(one, history)


def test_same_race_odds_column_matches_the_candidates():
    assert tuple(candidates.SAME_RACE_ODDS) == sk.SAME_RACE_ODDS
