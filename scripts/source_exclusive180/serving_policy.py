"""The source policy as serving reads it (spec 206).

The training contract's ``validate_policy`` still carries spec 176's 10-second floor for the JRA
official interval. That file is pinned by the trained model's registration, so it cannot change
without re-registering the model. On 2026-12-05 the user lowered the JRA interval to 5 seconds;
serving owns that floor here and leaves every other field to the training contract unchanged.
"""

from __future__ import annotations

import math

from horseracing_training.source_exclusive180.contract import require, validate_policy

JRA_INTERVAL_KEY = "jra_official_interval_seconds"
JRA_OFFICIAL_INTERVAL_FLOOR_S = 5
TRAINING_CONTRACT_JRA_FLOOR_S = 10


def validate_serving_policy(value: dict) -> dict:
    interval = value.get(JRA_INTERVAL_KEY)
    require(
        type(interval) in (int, float)
        and math.isfinite(interval)
        and interval >= JRA_OFFICIAL_INTERVAL_FLOOR_S,
        "SOURCE_INTERVAL_INVALID",
    )
    validate_policy({**value, JRA_INTERVAL_KEY: max(interval, TRAINING_CONTRACT_JRA_FLOOR_S)})
    return value
