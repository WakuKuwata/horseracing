"""API planning is pure; all IDs and records here are generated fixtures."""

import datetime as dt

import pytest

from scripts.jrdb_archive200 import api_catalog as C


def test_exact_official_endpoint_sets():
    assert set(C.CURRENT) == {
        "tka",
        "tra",
        "tky",
        "tze",
        "tzk",
        "tcy",
        "tch",
        "tpd",
        "tpd_gear",
        "tse",
        "thj",
    }
    assert set(C.HISTORY) == {
        "dka",
        "dse",
        "dra",
        "dky",
        "dpd",
        "dpd_gear",
        "dzk",
        "dhj",
    }
    assert set(C.MASTERS) == {"muk", "mjk", "mtn"}
    assert "dze" not in C.HISTORY


@pytest.mark.parametrize("endpoint", tuple(C.HISTORY))
def test_history_explicit_range_and_upper_limit(endpoint):
    body = C.history_body(endpoint, dt.date(2026, 11, 1), "20261115")
    assert body["start_racedate"] == "20261101" and body["end_racedate"] == "20261115"
    assert body["limit"] == 50000 and "racedate" not in body
    assert ("changed_only" in body) == (endpoint == "dpd_gear")
    if endpoint == "dpd_gear":
        assert body["changed_only"] is False


def test_dse_single_day_never_racedate():
    assert C.history_body("dse", "20261115", "20261115") == {
        "start_racedate": "20261115",
        "end_racedate": "20261115",
        "limit": 50000,
    }


def test_tka_all_week_tpdgear_unchanged_rows_included():
    assert C.current_body("tka", "20261121") == {}
    assert C.current_body("tpd_gear", "20261121") == {
        "racedate": "20261121",
        "changed_only": False,
    }
    assert C.current_body("tra", "2026-11-21") == {"racedate": "20261121"}
    assert C.MASTERS["mjk"].allow_all and C.MASTERS["mtn"].allow_all
    assert not C.MASTERS["muk"].allow_all and C.MASTERS["muk"].master_key == "horse_id"
    assert C.CURRENT["tka"].parameters == ()
    assert C.CURRENT["tra"].parameters == ("racedate",)
    assert "racedate" not in C.HISTORY["dse"].parameters
    assert "racedate" in C.HISTORY["dka"].parameters


@pytest.mark.parametrize(
    "value", ["20260230", "bad", False, 20261121, dt.datetime(2026, 11, 21)]
)
def test_invalid_date_not_serialized(value):
    with pytest.raises(C.ApiCatalogRefused):
        C.current_body("tra", value)


def test_historical_coverage_floor_and_uncertainty():
    assert C.HISTORY["dpd"].first_date == dt.date(2007, 10, 1)
    assert "derives" in C.HISTORY["dpd_gear"].first_date_basis
    with pytest.raises(C.ApiCatalogRefused, match="BEFORE_DOCUMENTED"):
        C.history_body("dpd", "19990101", "19990131")
    with pytest.raises(C.ApiCatalogRefused, match="BEFORE_DOCUMENTED"):
        C.history_body("dse", "19981231", "19990101")


def test_365_inclusive_and_leap_year_split():
    assert C.history_body("dra", "20250101", "20251231")["limit"] == 50000
    with pytest.raises(C.ApiCatalogRefused, match="365"):
        C.history_body("dra", "20240101", "20241231")
    windows = C.history_windows("dra", "20240101", "20241231")
    assert windows == (
        (dt.date(2024, 1, 1), dt.date(2024, 12, 30)),
        (dt.date(2024, 12, 31), dt.date(2024, 12, 31)),
    )


@pytest.mark.parametrize(
    "endpoint,span",
    [
        ("dse", 90),
        ("dpd", 90),
        ("dky", 60),
        ("dzk", 14),
        ("dhj", 365),
        ("dpd_gear", 30),
    ],
)
def test_span_recommendations_and_partition_no_overlap(endpoint, span):
    assert C.HISTORY[endpoint].span_days == span
    windows = C.history_windows(endpoint, "20250101", "20260131")
    assert windows[0][0] == dt.date(2025, 1, 1) and windows[-1][1] == dt.date(
        2026, 1, 31
    )
    assert all((b - a).days + 1 <= span and a.year == b.year for a, b in windows)
    assert all(
        windows[i][1] + dt.timedelta(days=1) == windows[i + 1][0]
        for i in range(len(windows) - 1)
    )


def test_split_midpoint_and_single_day_refusal():
    assert C.split_history("dky", "20260101", "20260131") == (
        (dt.date(2026, 1, 1), dt.date(2026, 1, 16)),
        (dt.date(2026, 1, 17), dt.date(2026, 1, 31)),
    )
    with pytest.raises(C.ApiCatalogRefused, match="EXPLICIT_RACE_KEYS"):
        C.split_history("dky", "20260101", "20260101")


def test_master_targets_only_explicit_ids_no_legacy_translation():
    row = {
        "horse_id": " abc123ABC456 ",
        "jockey_cd": "00001",
        "trainer_cd": "10000",
        "pedigree_number": "12345678",
        "resultkey": "1234567820261121",
        "horse_number": "01",
    }
    result = C.master_targets("dky", [row, row])
    assert result == (
        ("mjk", {"jockey_cd": "00001"}),
        ("mtn", {"trainer_cd": "10000"}),
        ("muk", {"horse_id": "abc123ABC456"}),
    )
    assert (
        C.master_targets(
            "dky", [{"resultkey": "1234567820261121", "pedigree_number": "12345678"}]
        )
        == ()
    )


def test_documented_prior_winner_and_jockey_fields_only():
    assert C.master_targets(
        "tze",
        [
            {
                "race_back_1_winner_horse_id": "abc123ABC456",
                "race_back_6_winner_horse_id": "ignore_me",
            }
        ],
    ) == (("muk", {"horse_id": "abc123ABC456"}),)
    assert C.master_targets(
        "dzk", [{"race_back_5_jockey_cd": "00002", "race_back_6_jockey_cd": "wrong"}]
    ) == (("mjk", {"jockey_cd": "00002"}),)
    assert C.master_targets("dse", [{"winner_horse_id": "abc123ABC456"}]) == (
        ("muk", {"horse_id": "abc123ABC456"}),
    )


@pytest.mark.parametrize(
    "value", ["12345678", "2019100001", 123, "abc/12345678", False]
)
def test_opaque_id_malformed_does_not_queue(value):
    with pytest.raises(C.ApiCatalogRefused):
        C.master_targets("tky", [{"horse_id": value}])


def test_master_endpoint_scoped_and_nulls_not_enumerated():
    assert C.master_targets(
        "mjk", [{"jockey_cd": "00001", "horse_id": "abc123ABC456"}]
    ) == (("mjk", {"jockey_cd": "00001"}),)
    assert C.master_targets("muk", [{"horse_id": None}, {"horse_id": "  "}]) == ()
    with pytest.raises(C.ApiCatalogRefused):
        C.master_targets("unknown", [])
    with pytest.raises(C.ApiCatalogRefused):
        C.master_targets("dky", {"result": {"data": []}})


def test_no_unsupported_endpoint_or_range_widening():
    with pytest.raises(C.ApiCatalogRefused):
        C.history_body("dze", "20260101", "20260102")
    with pytest.raises(C.ApiCatalogRefused):
        C.history_body("dse", "20260102", "20260101")
    with pytest.raises(C.ApiCatalogRefused):
        C.current_body("dse", "20260101")
    assert C.PUBLISHED_REQUESTS_PER_MINUTE is None
