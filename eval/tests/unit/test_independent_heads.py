"""Display heads must never outlive their winner run, quote, field or activation."""

import copy
import datetime as dt
from decimal import Decimal

import pytest

from horseracing_eval import independent_heads as heads


@pytest.fixture
def bound_race():
    activation, checksum = heads.load_activation()
    rows = [
        dict(
            race_id="202611150511",
            horse_id=f"H{i}",
            horse_number=i,
            model_version=activation["winner_model_version"],
            run_id="run-1",
            computed_at=dt.datetime(2026, 11, 15, tzinfo=dt.UTC),
            win_prob=Decimal("0.1"),
            odds_used=Decimal("11.0"),
            booster="ensemble_2026.json",
            booster_sha256="a" * 64,
        )
        for i in range(1, 5)
    ]
    binding = heads.binding(rows)
    record = {
        "schema_version": 1,
        "race_id": binding["race_id"],
        "winner_model_version": binding["winner_model_version"],
        "win_run_id": binding["win_run_id"],
        "win_binding_sha256": binding["win_binding_sha256"],
        "model_version": activation["version"],
        "activation_sha256": checksum,
        "race_date": "2026-11-15",
        "computed_at": "2026-11-15T01:00:00+00:00",
        "feature_basis": "same_compute_features",
        "feature_sha256": "f" * 64,
        "horses": [
            {
                "horse_id": row["horse_id"],
                "horse_number": row["horse_number"],
                "top2_prob": 0.2,
                "top3_prob": 0.3,
            }
            for row in rows
        ],
    }
    return activation, checksum, rows, record


def validate(case):
    activation, checksum, rows, record = case
    return heads.validate_record(record, activation, checksum, rows, dt.date(2026, 11, 15))


def test_atomic_roundtrip_missing_and_display_metadata(tmp_path, bound_race):
    _, _, rows, record = bound_race

    def read():
        return heads.read_record("202611150511", rows, dt.date(2026, 11, 15), cache=tmp_path)

    assert read()["info"]["reason"] == "not_computed"
    heads.atomic_write(tmp_path / "202611150511.json", record)
    value = read()
    assert value["info"]["status"] == "available"
    assert value["info"]["basis"] == "accuracy_display"
    assert value["info"]["roi_validation"] == "not_confirmed"
    assert value["horses"]["H1"]["top2_prob"] == 0.2


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("run_id", "new-run"),
        ("win_prob", Decimal(".11")),
        ("odds_used", Decimal("12")),
        ("booster_sha256", "b" * 64),
        ("horse_number", 7),
    ],
)
def test_run_probability_quote_model_and_number_changes_reject_whole_cache(bound_race, key, value):
    if key == "run_id":
        for row in bound_race[2]:
            row[key] = value
    else:
        bound_race[2][0][key] = value
    assert validate(bound_race)["info"]["reason"] in {"stale_prediction", "invalid_cache"}
    assert not validate(bound_race)["horses"]


def test_full_field_and_activation_are_exact(bound_race):
    original = copy.deepcopy(bound_race)
    bound_race[3]["horses"].pop()
    assert validate(bound_race)["info"]["reason"] == "field_mismatch"
    original[3]["activation_sha256"] = "b" * 64
    assert validate(original)["info"]["reason"] == "activation_mismatch"


@pytest.mark.parametrize(("p2", "p3"), [(0.09, 0.3), (0.4, 0.3), (0.2, 1.1), (float("nan"), 0.3)])
def test_crossing_or_invalid_heads_mask_both_without_altering_other_horses(bound_race, p2, p3):
    bound_race[3]["horses"][0].update(top2_prob=p2, top3_prob=p3)
    value = validate(bound_race)
    assert value["info"]["status"] == "partial"
    assert value["horses"]["H1"] == {
        "top2_prob": None,
        "top3_prob": None,
        "heads_reason": "inconsistent_probabilities",
    }
    assert value["horses"]["H2"]["top2_prob"] == 0.2
    assert bound_race[2][0]["win_prob"] == Decimal(".1")


def test_year_is_strict_and_future_cutoff_activation_is_rejected(tmp_path, bound_race):
    activation, checksum, rows, record = bound_race
    value = heads.validate_record(record, activation, checksum, rows, dt.date(2027, 1, 1))
    assert value["info"]["reason"] == "unsupported_year"
    activation["years"]["2026"]["top2"]["members"][0]["training_cutoff"] = "2026-01-01"
    heads.atomic_write(tmp_path / "activation.json", activation)
    with pytest.raises(ValueError, match="future"):
        heads.load_activation(tmp_path / "activation.json")


def test_numeric_scale_and_timezone_equivalence_do_not_stale_cache(bound_race):
    rows = bound_race[2]
    expected = heads.binding(rows)
    rows[0]["odds_used"] = Decimal("11.00000000")
    rows[0]["computed_at"] = rows[0]["computed_at"].astimezone(dt.timezone(dt.timedelta(hours=9)))
    assert heads.binding(rows) == expected
