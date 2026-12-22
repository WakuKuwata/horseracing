from datetime import date

import pandas as pd
import pytest
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_production_training as training


@pytest.mark.parametrize(
    ("day", "anchor", "next_anchor", "calibration", "cutoff"),
    (
        ("2026-06-30", "2026-01-01", "2026-07-01", "2025-01-01", "2025-12-24"),
        ("2026-07-01", "2026-07-01", "2027-01-01", "2025-07-01", "2026-06-23"),
        ("2027-01-01", "2027-01-01", "2027-07-01", "2026-01-01", "2026-12-24"),
    ),
)
def test_halfyear_training_uses_january_and_july_boundaries(
    day, anchor, next_anchor, calibration, cutoff
):
    assert training.period(date.fromisoformat(day), training.policy()) == {
        "anchor": anchor,
        "next_anchor": next_anchor,
        "calibration_from": calibration,
        "results_through": cutoff,
    }


def test_stale_input_is_rejected_and_labels_after_cutoff_stay_out():
    config = training.policy()
    rules = training.period(date(2027, 1, 1), config)
    rows = pd.DataFrame(
        [
            ("2007-01-07", "A", "a", 1),
            ("2025-12-28", "B", "b", 1),
            ("2026-01-05", "C", "c", 1),
            ("2026-12-24", "D", "d", 1),
            ("2026-12-25", "E", "e", 1),
            ("2027-01-05", "F", "f", 1),
        ],
        columns=training.flat.KEYS,
    )
    with pytest.raises(ValueError, match="INCOMPLETE_JRDB"):
        training._split(rows, "obstacle", rules, config, "2026-11-08")
    learned, tuned = training._split(rows, "obstacle", rules, config, "2027-01-05")
    assert learned.race_id.tolist() == ["A", "B"]
    assert tuned.race_id.tolist() == ["C", "D"]


def test_saved_morning_from_next_half_is_not_scored():
    models = {family: (None, None) for family in training.FAMILIES}
    rows = pd.DataFrame({"race_date": ["2026-11-21"]})
    rules = training.period(date(2026, 6, 30), training.policy())
    assert training._replay(models, (rows, {}, rows, rows), rules) == {}


def test_coverage_claim_cannot_replace_recent_racing_rows(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path)
    calendar = store.write_json("calendar.json", {})
    source = store.write_json("upstream.json", {})
    rows = pd.DataFrame([("2026-11-08", "A", "a", 1)], columns=training.flat.KEYS)
    tape = store.write_parquet("rows.parquet", rows)
    monkeypatch.setattr(
        training.rolling_history,
        "load_calendar",
        lambda *_args, **_kwargs: {
            "coverage_from": "2026-12-01",
            "coverage_through": "2026-12-31",
            "venues_by_day": {"2026-12-20": ["06"]},
        },
    )

    def reference(path):
        return {"path": path.name, "sha256": training.c.file_sha(path)}

    contracts = {
        family: {"numeric": [], "categorical": [], "recipe": {"trees": 82}}
        for family in training.FAMILIES
    }
    packet = store.write_json(
        "inputs.json",
        training.c.seal(
            {
                "schema": "stable-production-training-inputs-v1",
                "source": "JRDB",
                "same_day_jra_odds_in_predictors": False,
                "upstream": [reference(source)],
                "official_calendar": reference(calendar),
                "families": {
                    name: {
                        **reference(tape),
                        "covered_through": "2026-12-31",
                        "contract": {**contract, "recipe": {"trees": 55}},
                    }
                    for name, contract in contracts.items()
                },
            },
            "projection_sha",
        ),
    )
    with pytest.raises(ValueError, match="LATEST_RACES_MISSING"):
        training._load_input_packet(
            packet, contracts, {}, training.period(date(2027, 1, 1), training.policy())
        )
