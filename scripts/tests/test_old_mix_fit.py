"""old_mix_fit の morning:朝に分かる馬場と天候への置き換え。"""
import numpy as np
import pandas as pd

from scripts.stable_base2007 import old_mix_fit as X


def test_every_race_gets_the_first_going_of_its_surface_and_the_change_moves_with_it():
    race = pd.DataFrame({"race_id": list("abcde"), "race_date": ["d1"] * 4 + ["d2"], "venue_code": ["05"] * 5, "track_type": ["芝", "ダート", "芝", "ダート", "芝"],
                         "race_number": [1, 2, 3, 4, 1], "going": ["良", "稍", "重", "稍", "重"], "weather": ["曇", "曇", "雨", "雨", "雨"]})
    rows = race.loc[race.index.repeat(2)].sample(frac=1, random_state=1).reset_index(drop=True)
    rows["going_change"] = np.where(np.arange(10) % 2, 1.0, np.nan)
    for c in ("venue_code", "track_type", "going", "weather"):
        rows[c] = rows[c].astype("category")
    out = X.morning(rows)
    assert dict(zip(out.race_id, out.going, strict=True)) == {"a": "良", "b": "稍", "c": "良", "d": "稍", "e": "重"}
    assert dict(zip(out.race_id, out.weather, strict=True)) == {"a": "曇", "b": "曇", "c": "曇", "d": "曇", "e": "雨"}
    moved = (out.going_change - rows.going_change)[rows.going_change.notna()]
    assert np.allclose(moved, np.where(rows.race_id[moved.index].eq("c"), -2, 0)) and out.going_change.isna().equals(rows.going_change.isna())
    assert out.going.dtype == rows.going.dtype and out.drop(columns=["going", "weather", "going_change"]).equals(rows.drop(columns=["going", "weather", "going_change"]))
