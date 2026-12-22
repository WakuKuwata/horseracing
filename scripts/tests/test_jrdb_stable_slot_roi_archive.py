from scripts.jrdb_archive200 import stable_slot_roi_archive as study


def test_tyb_bins_follow_the_nominal_boundaries_without_final_prices():
    post = 900
    for lead, slot in [
        (91, None),
        (90, "t90"),
        (61, "t90"),
        (60, "t60"),
        (30, "t30"),
        (16, "t30"),
        (15, "t15"),
        (6, "t15"),
        (5, "t5"),
        (1, "t5"),
        (0, None),
        (-1, None),
    ]:
        assert study._offset_window(post, post - lead) == slot


def test_sed_never_supplies_place_movement_and_late_quote_is_ignored():
    key = "2024-01-07", "race"
    sed = {key: {1: (8.0, 3.0)}}
    archive = {
        (key, "t60"): ({1: (10.0, 4.0)}, {"obtained_minute": 650}),
        (key, "t30"): ({1: (7.0, 2.5)}, {"obtained_minute": 670}),
        (key, "t15"): ({1: (5.0, 2.0)}, {"obtained_minute": 686}),
    }
    assert study._prior_values("t15", key, 700, 686, archive, sed) == {
        (1, "win"): (7.0, 7.0),
        (1, "place"): (2.5, 2.5),
    }
    assert study._prior_values(
        "t30", key, 700, 672, {(key, "t30"): archive[key, "t30"]}, sed
    ) == {
        (1, "win"): (8.0, 8.0),
    }
    assert study._prior_values("ten_am", key, 700, 600, archive, sed) == {}


def test_payout_book_reconciles_winners_and_does_not_accept_duplicates():
    assert study._book(((2, 420), (4, 130)), [2, 4]) == {2: 420, 4: 130}
    assert study._book(((2, 420), (2, 130)), [2]) is None
    assert study._book(((2, 99),), [2]) is None
    assert study._book(((2, 420),), [2, 4]) is None
