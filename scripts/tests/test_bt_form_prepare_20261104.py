"""Saved date32 price boundaries and separate scoring-label contracts."""
from datetime import date
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/bt_form_20261104/prepare.py"
spec = importlib.util.spec_from_file_location("bt_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_saved_date32_boundaries_are_typed_and_inclusive(tmp_path):
    source = pd.DataFrame(dict(race_id=["a", "b", "c", "d"], horse_id=["h"]*4,
        horse_number=[1]*4, race_date=[date(2026, 6, 26), date(2026, 6, 27), date(2026, 10, 30), date(2026, 10, 31)],
        odds=[5.]*4, odds_observed_fallback=[True]*4))
    path = tmp_path / "date32.parquet"
    source.to_parquet(path, index=False)
    got = P.read_saved_prices(path)
    assert got.race_id.tolist() == ["b", "c"]


def test_flat_aliases_preserve_short_dirt_and_exclude_jumps():
    surface = pd.Series(["芝", "ダ", "ダート", "turf", "dirt", "障", "障害", None])
    assert P.flat_mask(surface).tolist() == [True, True, True, True, True, False, False, False]


def test_unknown_topk_still_uses_official_winner_and_preserves_placeholder():
    source = pd.DataFrame(dict(race_id=["r", "r"], horse_id=["h1", "h2"],
                               won=[0, 0], payout_yen=[500, 0]))
    got = P.add_labels(source, pd.DataFrame(), official=True, unavailable=True)
    assert got.y_win.tolist() == [1, 0]
    assert not got.complete_results.any() and got.y_top2.isna().all()
    pd.testing.assert_frame_equal(source, got[source.columns])


def test_complete_labels_must_agree_with_official_winner():
    source = pd.DataFrame(dict(race_id=["r", "r"], horse_id=["h1", "h2"], payout_yen=[500, 0]))
    results = pd.DataFrame(dict(race_id=["r", "r"], horse_id=["h1", "h2"],
                                finish_order=[2., 1.], result_status=["finished", "finished"]))
    with pytest.raises(ValueError, match="winner disagrees"):
        P.add_labels(source, results, official=True)
