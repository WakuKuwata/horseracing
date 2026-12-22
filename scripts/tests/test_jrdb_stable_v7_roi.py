import numpy as np
import pandas as pd

from scripts.jrdb_archive200.stable_v7_roi import Book, _join


def _race():
    return pd.DataFrame(
        {
            "race_date": "2026-11-28",
            "race_id": "r",
            "horse_id": ["a", "b", "c"],
            "horse_number": [1, 2, 3],
            "price_low": [2, 4, 12],
            "price_high": [3, 6, 13],
            "probability": [0.45, 0.30, 0.10],
            "payout_yen": [220, 0, 100],
            "refunded": [False, False, True],
        }
    )


def test_sv7_roi_separates_quote_selection_and_paid_returns():
    frame = _race()
    book = Book(frame, "place", "t90")
    t90 = book.pick({"family": "current_t90_place"})
    assert not t90.any()  # 0.45 × (2 + 0.25 × 1) < 1.05
    frame.loc[0, "price_high"] = 4
    book = Book(frame, "place", "t90")
    t90 = book.pick({"family": "current_t90_place"})
    assert np.flatnonzero(t90).tolist() == [0]
    paid = book.stats(book.active, np.array([True]))
    assert paid["staked_yen"] == 300 and paid["paid_yen"] == 320
    assert paid["hits"] == 1 and paid["refund_tickets"] == 1
    assert paid["roi_without_largest"] == 0.5
    proxy = Book(frame.assign(price_high=np.nan), "place", "t90")
    assert not proxy.pick({"family": "current_t90_place"}).any()


def test_sv7_roi_requires_same_forecast_roster_per_market():
    frame = _race()
    market = frame.assign(source_book="official", slot="t90", market="win")
    partial = market.iloc[:2].assign(market="place")
    quotes = pd.concat([market, partial], ignore_index=True)
    forecast = frame.assign(
        win_probability=frame.probability,
        top2_probability=frame.probability,
        top3_probability=frame.probability,
    )
    matched, skipped = _join(quotes, forecast)
    assert len(matched) == 3 and matched.market.unique().tolist() == ["win"]
    assert skipped == [
        {
            "source_book": "official",
            "slot": "t90",
            "market": "place",
            "excluded_races": 1,
        }
    ]
