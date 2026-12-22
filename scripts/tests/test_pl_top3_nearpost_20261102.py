import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/pl_top3_nearpost_20261102.py"
spec = importlib.util.spec_from_file_location("pl_top3_nearpost", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_full_identity_alignment_and_same_quote_market_rebuild():
    morning = pd.DataFrame({"race_id": ["r", "r"], "horse_id": ["b", "a"], "horse_number": [2, 1],
                            "odds": [99., 99.], "popularity": [8, 9]})
    q = dict(race_id="r", field=[dict(horse_id="a", horse_number=1, win_odds=2., popularity=1),
                                 dict(horse_id="b", horse_number=2, win_odds=4., popularity=2)],
             pred=[dict(horse_id="a", horse_number=1), dict(horse_id="b", horse_number=2)])
    frame = m.restore_race(morning, q)
    assert frame.horse_id.tolist() == ["a", "b"]
    assert frame.odds.tolist() == [2., 4.]
    np.testing.assert_allclose(frame.q, [2 / 3, 1 / 3])
    q["field"][0]["horse_id"] = "wrong"
    with pytest.raises(ValueError, match="mismatch"):
        m.restore_race(morning, q)


def test_parity_requires_bits_not_numeric_tolerance():
    m.assert_bit_parity([.2, .8], [.2, .8])
    with pytest.raises(ValueError, match="bit-identical"):
        m.assert_bit_parity([np.nextafter(.2, 1), .8], [.2, .8])
